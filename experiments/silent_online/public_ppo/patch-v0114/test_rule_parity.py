"""Verify Package 1 through native v0.114.0 rules and the Schema 11 policy interface."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess

import pytest

from test_host_transport import install
from test_late_acts import action, at_act, choose, host, play
from settings import PATCH_RUNTIME, REPO, runtime_host


pytestmark = pytest.mark.skipif(PATCH_RUNTIME is None, reason="Set PUBLIC_PATCH_RUNTIME to built v0.114.0")


@pytest.fixture(scope="module")
def probe():
    assert runtime_host(PATCH_RUNTIME).parent.parent.name == "Release"
    dotnet = REPO / "artifacts/tools/dotnet/dotnet.exe"
    project = PATCH_RUNTIME / "tests/EngineProbe"
    built = subprocess.run(
        [dotnet, "build", project / "EngineProbe.csproj", "-c", "Release", "--nologo", "-m:1"],
        capture_output=True, text=True, timeout=120,
    )
    assert built.returncode == 0, built.stdout + built.stderr

    def run(scenario, tmp_path):
        disassembly = tmp_path / "jit.txt"
        result = subprocess.run(
            [dotnet, project / "bin/Release/net9.0/EngineProbe.dll", PATCH_RUNTIME, scenario, "Release"],
            cwd=PATCH_RUNTIME, capture_output=True, text=True, encoding="utf-8", timeout=60,
            env=dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_JitDisasm="Sts2Headless.RunSimulator:DetectDecisionPoint",
                     DOTNET_JitStdOutFile=str(disassembly)),
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "FullOpts code" in disassembly.read_text(encoding="utf-8")
        return json.loads(result.stdout.splitlines()[-1])

    return run


@pytest.mark.parametrize("from_act", [1, 2])
def test_act_transition_enters_ancient_and_heals_once(probe, from_act, tmp_path):
    assert probe(f"parity-act{from_act}", tmp_path) == dict(
        act=from_act + 1, hpBeforeAncient=19, hpAfterAncient=79,
    )


def test_calling_bell_draws_from_the_run_relic_bag(probe, tmp_path):
    assert probe("parity-calling-bell", tmp_path)["rewards"] == ["BRONZE_SCALES", "PEN_NIB", "CAPTAINS_WHEEL"]


def test_cauldron_draws_five_potions_from_the_reward_rng(probe, tmp_path):
    receipt = probe("parity-cauldron", tmp_path)
    assert len(receipt["rewards"]) == 5
    assert receipt["rewards"] != ["FLEX_POTION", "WEAK_POTION", "VULNERABLE_POTION", "STRENGTH_POTION",
                                  "DEXTERITY_POTION"]
    assert receipt["collected"] == 2  # A10 potion belt


def deck(state):
    return Counter(card["id"] for card in state["player"]["deck"])


def powers(rows):
    return {power["id"]: power["amount"] for power in rows or ()}


def test_neutralize_runs_attack_hooks(tmp_path):
    with host(tmp_path / "host") as game:
        game.reset("PARITY-NEUTRALIZE")
        request = game._game._request
        request(dict(cmd="set_player", deck=["PATTER", "NEUTRALIZE", *(["STRIKE_SILENT"] * 3)],
                     potions=["GIGANTIFICATION_POTION"]))
        state = request(dict(cmd="enter_room", type="elite", encounter="PHANTASMAL_GARDENERS_ELITE"))
        state = play(request, state, "PATTER")
        state = action(request, "use_potion", potion_index=0)
        attacker = powers(state["player_powers"])
        target = state["enemies"][0]
        assert attacker["POWER.VIGOR_POWER"] == 2
        assert attacker["POWER.GIGANTIFICATION_POWER"] == 1
        assert target["block"] == 0

        neutralize = next(card["index"] for card in state["hand"] if card["id"] == "CARD.NEUTRALIZE")
        after = action(request, "play_card", card_index=neutralize, target_index=target["index"])
        assert after["enemies"][0]["hp"] == target["hp"] - (3 + 2) * 3
        assert after["enemies"][0]["block"] == powers(target["powers"])["POWER.SKITTISH_POWER"]
        assert powers(after["enemies"][0]["powers"])["POWER.WEAK_POWER"] == 1
        assert {"POWER.VIGOR_POWER", "POWER.GIGANTIFICATION_POWER"}.isdisjoint(powers(after["player_powers"]))


@pytest.mark.parametrize("win", [True, False])
def test_battleworn_dummy_uses_its_event_rewards(tmp_path, win):
    with host(tmp_path / "host") as game:
        game.reset("PARITY-DUMMY")
        request = game._game._request
        action(request, "leave_room")
        request(dict(cmd="set_player", deck=["HYPERBEAM"] * 5,
                     potions=["GIGANTIFICATION_POTION"] if win else []))
        checkpoint = tmp_path / "odds.json"

        def potion_odds():
            request(dict(cmd="write_continue_save", path=str(checkpoint)))
            save = json.loads(checkpoint.read_text(encoding="utf-8"))
            return save["players"][0]["odds"]["potion_reward_odds_value"]

        odds_before = potion_odds()
        before = request(dict(cmd="enter_room", type="event", event="BATTLEWORN_DUMMY"))
        state = choose(request, before, "SETTING_1")
        if win:
            state = action(request, "use_potion", potion_index=0)
            state = play(request, state, "HYPERBEAM")
            state = action(request, "end_turn")
            state = play(request, state, "HYPERBEAM")
        else:
            for _ in range(3):
                state = action(request, "end_turn")
        assert state["decision"] == "map_select"
        assert state["player"]["gold"] == before["player"]["gold"]
        assert deck(state) == deck(before)
        assert len(state["player"]["potions"]) == int(win)
        assert potion_odds() == odds_before


@pytest.mark.parametrize(("relic", "encounter"), [
    ("PRAYER_WHEEL", "SHRINKER_BEETLE_WEAK"),
    ("WHITE_STAR", "PHANTASMAL_GARDENERS_ELITE"),
])
def test_combat_offers_each_card_reward(tmp_path, relic, encounter):
    with at_act(tmp_path, 1, f"PARITY-{relic}", relic=relic) as request:
        action(request, "leave_room")
        request(dict(cmd="set_player", deck=["HYPERBEAM"] * 5, potions=["GIGANTIFICATION_POTION"]))
        state = request(dict(cmd="enter_room", type="monster", encounter=encounter))
        state = action(request, "use_potion", potion_index=0)
        first = play(request, state, "HYPERBEAM")
        assert first["decision"] == "card_reward"
        assert len(first["cards"]) == 3
        option = first["cards"][0]
        expected = deck(first) + Counter([option["id"]])
        second = action(request, "select_card_reward", card_index=option["index"])
        assert second["decision"] == "card_reward"
        assert len(second["cards"]) == 3
        assert deck(second) == expected
        gold_after_pick = second["player"]["gold"]
        # Lucky Fysh can drop from the elite and grants gold when a card joins the deck.
        has_fysh = any(r["id"] == "RELIC.LUCKY_FYSH" for r in first["player"]["relics"])
        assert gold_after_pick - first["player"]["gold"] == (15 if has_fysh else 0)
        done = action(request, "skip_card_reward")
        assert done["decision"] == "map_select"
        assert deck(done) == expected
        assert done["player"]["gold"] == gold_after_pick


def test_map_rejects_repeated_combat_without_resetting_rewards(tmp_path):
    with host(tmp_path / "host") as game:
        game.reset("PARITY-MAP-REWARD")
        session = game._game
        request = session._request
        state = action(request, "leave_room")
        request(dict(cmd="set_player", deck=["HYPERBEAM"] * 5, potions=["GIGANTIFICATION_POTION"]))
        node = next(choice for choice in state["choices"] if choice["type"] == "Monster")
        args = {key: node[key] for key in ("col", "row")}
        combat = action(request, "select_map_node", **args)
        assert combat["decision"] == "combat_play"
        state = action(request, "use_potion", potion_index=0)
        reward = play(request, state, "HYPERBEAM")
        assert reward["decision"] == "card_reward"

        def reject(message):
            # Keep the RPC open to verify state after the host rejects the command.
            command = dict(cmd="action", action="select_map_node", args=args)
            session.process.stdin.write(json.dumps(command) + "\n")
            session.process.stdin.flush()
            error = session._read()
            assert error["type"] == "error"
            assert message in error["message"]

        reject("map decision phase")
        assert action(request, "proceed") == reward
        state = action(request, "skip_card_reward")
        assert state["decision"] == "map_select"
        reject("not travelable")
        assert action(request, "proceed") == state
        assert state["player"]["gold"] == reward["player"]["gold"]


@pytest.mark.parametrize("take", [True, False])
def test_thieving_hopper_special_reward_reaches_policy_and_can_be_skipped(tmp_path, monkeypatch, take):
    import numeric
    from rollout import Rollout
    from schema10_features import ADDRESS, collate
    from schema11_features import DTYPE

    monkeypatch.setattr(numeric, "SCHEMA", 11)
    game = Rollout(tmp_path / "host")
    try:
        game.reset("PARITY-THIEVING-HOPPER")
        request = game._game._request
        action(request, "leave_room")
        request(dict(cmd="set_player", deck=["LEG_SWEEP", *(["HYPERBEAM"] * 9)],
                     potions=["GIGANTIFICATION_POTION", "FIRE_POTION"]))
        install(game, cmd="enter_room", type="monster", encounter="THIEVING_HOPPER_WEAK")
        original = deck(game._state)

        def step(kind, predicate=lambda _: True):
            ticket, _ = game.features(include_teacher=False)
            index = next(i for i, action in enumerate(game._pending[1]) if action.kind == kind and predicate(action))
            game.step(ticket, index)

        step("end_turn")
        stolen = "CARD.LEG_SWEEP"
        assert original - deck(game._state) == Counter([stolen])
        step("use_potion", lambda a: a.args["potion_index"] == 1)
        step("use_potion", lambda a: a.args["potion_index"] == 0)
        step("play_card", lambda a: game._state["hand"][a.args["card_index"]]["id"] == "CARD.HYPERBEAM")
        assert game.phase == "card_reward"
        assert game._state["can_skip"]
        assert [card["id"] for card in game._state["cards"]] == [stolen]
        assert original - deck(game._state) == Counter([stolen])

        ticket, row = game.features(include_teacher=False)
        assert [(a.kind, a.args) for a in game._pending[1]] == [
            ("select_card_reward", {"card_index": 0}), ("skip_card_reward", {}),
        ]
        assert [ADDRESS.unpack_from(doc)[0] >= 0 for doc in row[1]] == [True, False]
        valid, _, _ = collate([row], dtype=DTYPE)[-3:]
        assert valid.tolist() == [[True, True]]
        game.step(ticket, 0 if take else 1)
        assert game.phase == "card_reward"
        assert len(game._state["cards"]) == 3
        step("skip_card_reward")
        assert game.phase == "map_select"
        assert deck(game._state) == (original if take else original - Counter([stolen]))
    finally:
        game.close()


def test_lantern_key_is_a_skippable_special_reward(tmp_path):
    with host(tmp_path / "host") as game:
        game.reset("PARITY-LANTERN-KEY")
        request = game._game._request
        action(request, "leave_room")
        request(dict(cmd="set_player", deck=["HYPERBEAM"] * 5,
                     potions=["GIGANTIFICATION_POTION", "GIGANTIFICATION_POTION"]))
        state = request(dict(cmd="enter_room", type="event", event="THE_LANTERN_KEY"))
        state = choose(request, state, "KEEP_THE_KEY")
        state = choose(request, state, "FIGHT")
        state = action(request, "use_potion", potion_index=0)
        state = play(request, state, "HYPERBEAM")
        state = action(request, "end_turn")
        state = action(request, "use_potion", potion_index=0)
        reward = play(request, state, "HYPERBEAM")
        assert reward["decision"] == "card_reward"
        assert reward["can_skip"]
        assert [card["id"] for card in reward["cards"]] == ["CARD.LANTERN_KEY"]
        assert "CARD.LANTERN_KEY" not in deck(reward)
        done = action(request, "skip_card_reward")
        if done["decision"] == "card_reward":
            done = action(request, "skip_card_reward")
        assert done["decision"] == "map_select"
        assert deck(done) == deck(reward)
