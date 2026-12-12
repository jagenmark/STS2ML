"""CPU integration cases for the opt-in Schema 13 campfire menu."""

import json
import os

import pytest

from eval_macro_choices import describe
from rollout import Rollout, SmithChoice, native, snapshot_memory
from verify_schema11 import choose, install, step


pytestmark = pytest.mark.skipif(
    os.getenv("PUBLIC_MODEL_SCHEMA") != "13" or not os.getenv("PUBLIC_PATCH_RUNTIME"),
    reason="Requires the Schema 13 v0.114 host",
)


@pytest.fixture
def camp(tmp_path, monkeypatch):
    from policy_options import ACTIVE

    # Each test opts into its own rule, including when started in the
    # current training shell with PUBLIC_COMMIT_SMITH already set.
    for mode in ("commit_smith", "retry_smith", "direct_smith"):
        monkeypatch.delitem(ACTIVE, mode, raising=False)
        monkeypatch.delenv("PUBLIC_" + mode.upper(), raising=False)
    monkeypatch.setenv("PUBLIC_DIRECT_SMITH", "1")
    game = Rollout(tmp_path / "host")

    def enter(*relics, deck=None):
        game.reset("DIRECT-SMITH")
        command = dict(cmd="set_player", relics=list(relics), hp=20)
        if deck is not None:
            command["deck"] = deck
        game._game._request(command)
        install(game, cmd="enter_room", type="rest_site")
        return game

    try:
        yield enter
    finally:
        game.close()


def menu(game):
    ticket, row = game.features(include_teacher=False)
    actions = game._pending[1]
    assert len(row[1]) == len(actions)
    assert not row[2].any()
    result = {}
    for i, action in enumerate(actions):
        if isinstance(action, SmithChoice):
            key = action.deck_index
            assert describe(game._state, action)["card_id"] == game._state["player"]["deck"][key]["id"]
        elif action.kind == "choose_option":
            key = game._state["options"][action.args["option_index"]]["option_id"]
            assert key != "SMITH"
        else:
            assert action.kind == "leave_room" and game._state["can_leave"]
            key = action.kind
        assert key not in result
        result[key] = i
    return ticket, result


def pick(game, key):
    ticket, options = menu(game)
    result = game.step(ticket, options[key])
    with pytest.raises(ValueError, match="Expired"):
        game.step(ticket, options[key])
    return result


def test_one_policy_choice_matches_both_native_commands(camp):
    deck = ["STRIKE_SILENT", "ASCENDERS_BANE", "NEUTRALIZE", "STRIKE_SILENT"]
    game = camp(deck=deck)
    prior = list(game._game.history)
    assert set(menu(game)[1]) == {"HEAL", 0, 2, 3}
    assert game._game.history == prior
    commands, digest = pick(game, 3)
    assert game.phase == "map_select"
    assert [c["upgrades"] for c in game._state["player"]["deck"]] == [0, 0, 0, 1]
    assert json.loads(commands) == game._game.history[-2:]
    assert json.loads(commands)[1]["args"] == {"indices": "2"}
    memory = snapshot_memory(game)
    game = camp(deck=deck)
    game.direct_smith = False
    choose(game, "SMITH")
    step(game, "select_cards", indices="2")
    assert game._game._observation_digest() == digest
    assert snapshot_memory(game) == memory


@pytest.mark.parametrize("heal_first", [False, True])
def test_tent_both_orders(camp, heal_first):
    game = camp("MINIATURE_TENT", deck=["NEUTRALIZE"])
    assert set(menu(game)[1]) == {"HEAL", 0}
    first, second = ("HEAL", 0) if heal_first else (0, "HEAL")
    pick(game, first)
    assert game.phase == "rest_site"
    assert set(menu(game)[1]) == {second, "leave_room"}
    pick(game, second)
    assert game.phase == "map_select"
    assert game._state["player"]["hp"] > 20
    assert game._state["player"]["deck"][0]["upgrades"] == 1


def test_tent_rebuilds_after_cook_and_preserves_lift_and_exit(camp):
    game = camp("MINIATURE_TENT", "MEAT_CLEAVER", "GIRYA",
                deck=["STRIKE_SILENT", "DEFEND_SILENT", "NEUTRALIZE", "SURVIVOR"])
    assert set(menu(game)[1]) == {"HEAL", "COOK", "LIFT", 0, 1, 2, 3}
    pick(game, "COOK")
    assert game.phase == "card_select" and game._state["min_select"] == 2
    step(game, "select_cards", indices="0,1")
    assert set(menu(game)[1]) == {"HEAL", "LIFT", "leave_room", 0, 1}
    pick(game, 1)
    assert game._state["player"]["deck"][1]["id"] == "CARD.SURVIVOR"
    assert game._state["player"]["deck"][1]["upgrades"] == 1
    pick(game, "LIFT")
    assert set(menu(game)[1]) == {"HEAL", "leave_room"}
    pick(game, "leave_room")
    assert game.phase == "map_select"


def test_no_targets_or_disabled_relic_actions(camp):
    game = camp("MINIATURE_TENT", "MEAT_CLEAVER", deck=["ASCENDERS_BANE"])
    assert set(menu(game)[1]) == {"HEAL"}


@pytest.mark.parametrize("heal_first", [False, True])
def test_committed_smith_retains_first_menu_and_tent(camp, monkeypatch, heal_first):
    from policy_options import ACTIVE
    from rollout import committed_upgrade

    game = camp("MINIATURE_TENT", deck=["STRIKE_SILENT", "NEUTRALIZE"])
    game.direct_smith = False
    _, old = game.features(include_teacher=False)
    monkeypatch.setitem(ACTIVE, "commit_smith", True)
    _, new = game.features(include_teacher=False)
    assert old[:2] == new[:2] and old[2].tobytes() == new[2].tobytes()
    if heal_first:
        choose(game, "HEAL")
    choose(game, "SMITH")
    _, _ = game.features(include_teacher=False, native_menu=True)
    legal = game._pending[1]
    assert any(a.kind == "skip_select" for a in legal)
    for edited in (dict(in_combat=True), dict(card_selection={"kind": "cook"}),
                   dict(context={"room_type": "Event"}), dict(min_select=0)):
        assert committed_upgrade(dict(game._state, **edited), game.previous_choice, legal) is legal
    assert committed_upgrade(game._state, None, legal) is legal
    ticket, _ = game.features(include_teacher=False)
    assert [a.kind for a in game._pending[1]] == ["select_cards", "select_cards"]
    game.step(ticket, 1)
    if not heal_first:
        assert game.phase == "rest_site"
        choose(game, "HEAL")
    assert game.phase == "map_select"
    assert game._state["player"]["deck"][1]["upgrades"] == 1
    assert game._state["player"]["hp"] > 20


@pytest.mark.parametrize("switch", [True, False])
def test_smith_retry_only_binds_an_immediate_second_attempt(camp, monkeypatch, switch):
    from policy_options import ACTIVE
    from rollout import immediately_reopened

    game = camp("MINIATURE_TENT", deck=["STRIKE_SILENT", "NEUTRALIZE"])
    game.direct_smith = False
    monkeypatch.setitem(ACTIVE, "retry_smith", True)
    choose(game, "SMITH")
    game.features(include_teacher=False)
    assert any(a.kind == "skip_select" for a in game._pending[1])
    step(game, "skip_select")
    if switch:
        choose(game, "HEAL")
    choose(game, "SMITH")
    game.features(include_teacher=False)
    assert immediately_reopened(game._game.history) == (not switch)
    assert any(a.kind == "skip_select" for a in game._pending[1]) == switch
    game.features(include_teacher=False, native_menu=True)
    assert any(a.kind == "skip_select" for a in game._pending[1])
    step(game, "select_cards", indices="1")
    if not switch:
        assert game.phase == "rest_site"
        choose(game, "HEAL")
    assert game.phase == "map_select"
    assert game._state["player"]["deck"][1]["upgrades"] == 1
    assert game._state["player"]["hp"] > 20


def test_mismatched_selection_never_upgrades_a_different_card(camp, monkeypatch):
    game = camp(deck=["STRIKE_SILENT", "NEUTRALIZE"])
    dispatch = game.dispatch

    def reordered(action):
        result = dispatch(action)
        game._state["cards"].reverse()
        return result

    monkeypatch.setattr(game, "dispatch", reordered)
    with pytest.raises(native.NativeError, match="SMITH prompt"):
        pick(game, 0)
    assert game.phase == "card_select"
    assert game._game.history[-1]["action"] == "choose_option"


@pytest.mark.parametrize("line", [
    ("HEAL", "SMITH", "select_cards"),
    ("SMITH", "select_cards", "HEAL"),
    ("SMITH", "select_cards", "leave_room"),
])
def test_committed_ema_campfire_log_uses_real_tent_actions(camp, monkeypatch, line):
    """Match the actual EMA card record to the policy menus at a two-service campfire."""
    from check_smith_ema import check_game
    from eval_macro_choices import MacroChoices
    from policy_options import ACTIVE
    from policy_pilot import ART

    monkeypatch.syspath_prepend(str(ART / "public-ppo-schema10-v114-main/ema-eval"))
    from observations import EpisodeTrace

    game = camp("MINIATURE_TENT", deck=["STRIKE_SILENT", "ASCENDERS_BANE", "STRIKE_SILENT"])
    game.direct_smith = False
    monkeypatch.setitem(ACTIVE, "commit_smith", True)
    act = str(game._state["context"]["act"])
    visit = dict(room="RestSite", floor=game._state["context"]["floor"])
    macro, trace = MacroChoices(), EpisodeTrace()
    for wanted in line:
        ticket, _ = game.features(include_teacher=False)
        macro.finish(0.)  # The scheduled evaluator closes the previous choice on the next inference.
        previous, state, actions = game.previous_choice, game._state, game._pending[1]
        menu = [describe(game._public_input, a) for a in actions]
        if wanted == "select_cards":
            assert [o["kind"] for o in menu] == ["select_cards", "select_cards"]
            picked = 1  # Second eligible Strike, deck index 2.
        else:
            picked = next(i for i, o in enumerate(menu) if o.get("id", o["kind"]) == wanted)
        view = game._public_input
        game.step(ticket, picked)
        if state["decision"] == "rest_site":
            trace.rest_site_action(state, actions[picked], game._state)
        else:
            trace.smith_action(actions[picked])
        macro.record(visit, view, actions, [1 / len(actions)] * len(actions), picked, 0., previous)
    macro.finish()
    route = dict(menus=macro.menus, acts={act: dict(visits=[visit])})
    counts = check_game(route, dict(rest_site=trace.rest_site, smith=trace.smith), True)
    assert counts["upgraded"] == counts["leave_offered"] == 1
    assert counts["checked_card_options"] == 2 and counts["cancel_offered"] == 0
    assert counts["healed_and_upgraded"] == int("HEAL" in line)
    assert game.phase == "map_select"
    assert [c["upgrades"] for c in game._state["player"]["deck"]] == [0, 0, 1]
