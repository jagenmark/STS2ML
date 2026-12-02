"""Verify that cancelling a room action leaves its choices available."""

import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_host_transport import install

pytestmark = pytest.mark.skipif(
    not os.getenv("PUBLIC_PATCH_RUNTIME"), reason="Set PUBLIC_PATCH_RUNTIME to built v0.114.0"
)


@pytest.fixture
def game(tmp_path):
    from rollout import Rollout

    run = Rollout(tmp_path / "host")
    try:
        yield run
    finally:
        run.close()


def choose(game, kind, **args):
    ticket, _ = game.features(include_teacher=False)
    index = next(i for i, action in enumerate(game._pending[1])
                 if action.kind == kind and all(action.args[k] == v for k, v in args.items()))
    game.step(ticket, index)


def test_remove_card_skip_keeps_gold_and_shop_open(game):
    game.reset("SPRINT3-REMOVE-SKIP")
    game._game._request(dict(cmd="set_player", gold=150))
    install(game, cmd="enter_room", type="shop")
    before = game._state["player"]
    cost = game._state["card_removal_cost"]
    choose(game, "remove_card")
    assert game.phase == "card_select"
    install(game, cmd="action", action="skip_select", args={})
    assert game.phase == "shop"
    assert game._state["player"]["gold"] == before["gold"]
    assert game._state["player"]["deck"] == before["deck"]
    assert game._state["card_removal_available"]

    choose(game, "remove_card")
    choose(game, "select_cards")
    assert game.phase == "shop"
    assert game._state["player"]["gold"] == before["gold"] - cost
    assert len(game._state["player"]["deck"]) == len(before["deck"]) - 1


def test_smith_skip_keeps_rest_site_options(game):
    game.reset("SPRINT3-SMITH-SKIP")
    install(game, cmd="enter_room", type="rest_site")
    before = game._state
    smith = next(row["index"] for row in before["options"] if row["option_id"] == "SMITH")
    choose(game, "choose_option", option_index=smith)
    assert game.phase == "card_select"
    install(game, cmd="action", action="skip_select", args={})
    assert game.phase == "rest_site"
    assert game._state["options"] == before["options"]
    assert game._state["player"]["deck"] == before["player"]["deck"]

    choose(game, "choose_option", option_index=smith)
    choose(game, "select_cards")
    assert game.phase == "map_select"
    assert sum(card["upgraded"] for card in game._state["player"]["deck"]) == 1
