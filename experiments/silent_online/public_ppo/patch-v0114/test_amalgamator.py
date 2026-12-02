"""Live regression for both Amalgamator branches on the v0.114.0 host."""

import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.parametrize(("option", "ingredient", "result"), [
    ("COMBINE_STRIKES", "CARD.STRIKE_SILENT", "CARD.ULTIMATE_STRIKE"),
    ("COMBINE_DEFENDS", "CARD.DEFEND_SILENT", "CARD.ULTIMATE_DEFEND"),
])
def test_amalgamator_select_cards(tmp_path, option, ingredient, result):
    if not os.getenv("PUBLIC_PATCH_RUNTIME"):
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to the built v0.114.0 runtime")
    from rollout import Rollout

    game = Rollout(tmp_path / "host", reference=True)
    try:
        game.reset("PPO10_31129_TRAIN_0025662")
        request = game._game._request
        entered = request(dict(cmd="enter_room", type="event", event="AMALGAMATOR"))
        assert entered["decision"] == "event_choice"
        (choice,) = [row["index"] for row in entered["options"] if option in row["text_key"]]
        selected = request(dict(cmd="action", action="choose_option", args={"option_index": choice}))
        assert selected["decision"] == "card_select"
        assert selected["min_select"] == selected["max_select"] == 2
        assert len(selected["cards"]) > 2
        assert all(card["id"] == ingredient for card in selected["cards"])
        before = [card["id"] for card in selected["player"]["deck"]]
        after = request(dict(cmd="action", action="select_cards", args={"indices": "0,1"}))
        assert after["decision"] == "map_select"
        deck = [card["id"] for card in after["player"]["deck"]]
        before.remove(ingredient)
        before.remove(ingredient)
        assert deck == [*before, result]
    finally:
        game.close()
