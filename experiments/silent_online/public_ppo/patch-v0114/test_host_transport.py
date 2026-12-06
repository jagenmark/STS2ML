"""Verify schema 10 and replay parity between both live v0.114.0 transports."""

from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def install(game, **command):
    from macro import MacroMemory

    state, fingerprint = game._game._request_observation(command)
    game._game._install_observation(state, fingerprint)
    game._state = state
    game.macro = MacroMemory(state)


def test_schema10_live_full_and_fast_transport(tmp_path, monkeypatch):
    if not os.getenv("PUBLIC_PATCH_RUNTIME"):
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to the built v0.114.0 runtime")
    from rollout import Rollout, native, numeric
    from schema10_features import ADDRESS
    from settings import PATCH_RUNTIME

    manifest = json.loads((PATCH_RUNTIME / "runtime.json").read_text(encoding="utf-8-sig"))
    schema11 = manifest.get("observation_schema") == 11
    monkeypatch.setattr(numeric, "SCHEMA", 11 if schema11 else 10)

    phases = Counter()
    with ExitStack() as stack:
        games = []
        raw_responses = {}
        for mode in ("full", "fast"):
            with monkeypatch.context() as environment:
                if mode == "full":
                    environment.setenv("STS2_FULL_JSON", "1")
                else:
                    environment.delenv("STS2_FULL_JSON", raising=False)
                game = Rollout(tmp_path / mode)
            stack.callback(game.close)
            games.append(game)
            get = game._game.responses.get

            def read(*args, original=get, transport=mode, **kwargs):
                line = original(*args, **kwargs)
                raw_responses[transport] = line
                return line

            monkeypatch.setattr(game._game.responses, "get", read)
        full, fast = games

        def verify_state():
            assert full._state == fast._state
            assert full._game._observation_digest() == fast._game._observation_digest() == native.digest(full._state)
            assert full.macro.snapshot() == fast.macro.snapshot()
            assert full.observed_history.export() == fast.observed_history.export()
            phases[full.phase] += 1

        def features(game):
            ticket, *rows = game.features(include_teacher=False, schema10_pair=schema11)
            actions = game._pending[1]
            features = [
                (board, candidates, prior.tobytes(), [ADDRESS.unpack_from(doc) for doc in candidates])
                for board, candidates, prior, _ in rows
            ]
            return ticket, (features, [(a.kind, a.args) for a in actions]), actions

        def observe():
            verify_state()
            if full.phase == "game_over":
                return None
            left, right = map(features, games)
            assert left[1] == right[1]
            return left, right

        def step(predicate, expected=None):
            (lt, _, actions), (rt, _, _) = observe()
            index = next(i for i, action in enumerate(actions) if predicate(action))
            assert full.step(lt, index) == fast.step(rt, index)
            observe()
            if expected:
                assert full.phase == expected

        def start(seed, **room):
            for game in games:
                game.reset(seed)
            observe()
            for game in games:
                install(game, cmd="enter_room", **room)
            observe()

        def choose(fragment):
            (idx,) = [row["index"] for row in full._state["options"]
                      if fragment in row.get("text_key", row.get("option_id", ""))]
            return lambda action: action.kind == "choose_option" and action.args["option_index"] == idx

        start("PPO10_31129_TRAIN_0025662", type="event", event="AMALGAMATOR")
        # An apostrophe in the localization table exercises the smaller wire form.
        differences = (raw_responses["full"], raw_responses["fast"])
        step(choose("COMBINE_STRIKES"), "card_select")
        step(lambda a: a.kind == "select_cards" and a.args["indices"] == "0,1", "map_select")

        start("SPRINT2-SMITH", type="rest_site")
        step(choose("SMITH"), "card_select")
        step(lambda a: a.kind == "select_cards", "map_select")
        assert sum(card["upgraded"] for card in full._state["player"]["deck"]) == 1

        for game in games:
            game.reset("SPRINT2-HEAL")
            game._game._request(dict(cmd="set_player", hp=25))
            install(game, cmd="enter_room", type="rest_site")
        step(choose("HEAL"), "map_select")
        assert full._state["player"]["hp"] > 25

        for game in games:
            game.reset("SPRINT2-REMOVE")
            game._game._request(dict(cmd="set_player", gold=150))
            install(game, cmd="enter_room", type="shop")
        before = len(full._state["player"]["deck"])
        step(lambda a: a.kind == "remove_card", "card_select")
        step(lambda a: a.kind == "select_cards", "shop")
        assert len(full._state["player"]["deck"]) == before - 1

        for game in games:
            game.reset("SPRINT2-SURVIVOR")
            game._game._request(dict(cmd="set_player", deck=["SURVIVOR", *["STRIKE_SILENT"] * 5]))
            install(game, cmd="enter_room", type="monster", encounter="SHRINKER_BEETLE_WEAK")
        assert full.phase == "combat_play"
        step(lambda a: a.kind == "play_card" and full._state["hand"][a.args["card_index"]]["id"] == "CARD.SURVIVOR",
             "card_select")
        assert full._state["combat_state"]["decision"] == "combat_play"
        step(lambda a: a.kind == "select_cards", "combat_play")
        step(lambda a: a.kind == "end_turn", "combat_play")

        for game in games:
            game.reset("SPRINT2-REPLAY")
        for _ in range(4):
            if full.phase == "map_select":
                break
            step(lambda _: True)
        assert full.phase == "map_select"
        step(lambda a: a.kind == "select_map_node")
        fork = full._game.fork()
        assert fork == fast._game.fork()
        assert full._game.restore(fork) == fast._game.restore(fork)

    assert {"map_select", "event_choice", "rest_site", "shop", "combat_play", "card_select"} <= phases.keys()
    assert differences[0] != differences[1]
    print(dict(phases))
