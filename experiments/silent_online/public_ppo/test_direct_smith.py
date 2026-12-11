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
