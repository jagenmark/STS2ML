"""Shop purchase commitment is restricted to the native removal service."""

import os

import pytest

from policy_options import ACTIVE
from rollout import Rollout, committed_removal
from verify_schema11 import install, step


pytestmark = pytest.mark.skipif(
    os.getenv("PUBLIC_MODEL_SCHEMA") != "13" or not os.getenv("PUBLIC_PATCH_RUNTIME"),
    reason="Requires the Schema 13 v0.114 host",
)


@pytest.fixture
def shop(tmp_path):
    game = Rollout(tmp_path / "host")
    try:
        game.reset("SCHEMA11-SHOP-5")
        game._game._request(dict(cmd="set_player", gold=1000))
        install(game, cmd="enter_room", type="shop")
        yield game
    finally:
        game.close()


def test_explicit_shop_choice_keeps_original_menu_and_legal_card_targets(shop, monkeypatch):
    monkeypatch.delitem(ACTIVE, "commit_removal", raising=False)
    _, original = shop.features(include_teacher=False)
    options = list(shop._pending[1])
    assert any(a.kind == "remove_card" for a in options)
    assert any(a.kind in ("leave_room", "proceed") for a in options)
    gold = shop._state["player"]["gold"]
    deck_size = len(shop._state["player"]["deck"])
    cost = shop._state["card_removal_cost"]
    step(shop, "remove_card")
    step(shop, "skip_select")
    assert shop.phase == "shop" and shop._state["player"]["gold"] == gold
    _, before = shop.features(include_teacher=False)
    monkeypatch.setitem(ACTIVE, "commit_removal", True)
    _, after = shop.features(include_teacher=False)
    assert before[:2] == after[:2] and before[2].tobytes() == after[2].tobytes()
    assert original[1] == before[1]
    step(shop, "remove_card")
    shop.features(include_teacher=False, native_menu=True)
    full = shop._pending[1]
    assert any(a.kind == "skip_select" for a in full)
    for change in (dict(in_combat=True), dict(card_selection={"kind": "duplicate"}),
                   dict(context={"room_type": "Event"}), dict(max_select=2), dict(min_select=0)):
        assert committed_removal(dict(shop._state, **change), shop.previous_choice, full) is full
    assert committed_removal(shop._state, None, full) is full
    assert committed_removal(shop._state, ["buy_relic"], full) is full
    empty = [a for a in full if a.kind == "skip_select"]
    assert committed_removal(shop._state, shop.previous_choice, empty) is empty
    ticket, _ = shop.features(include_teacher=False)
    assert [a.command() for a in shop._pending[1]] == [a.command() for a in full if a.kind == "select_cards"]
    shop.step(ticket, 0)
    assert shop.phase == "shop" and not shop._state["card_removal_available"]
    assert shop._state["player"]["gold"] == gold - cost
    assert len(shop._state["player"]["deck"]) == deck_size - 1


def test_relic_card_selection_is_not_a_removal(shop, monkeypatch):
    monkeypatch.setitem(ACTIVE, "commit_removal", True)
    mirror = next(r for r in shop._state["relics"] if r["id"] == "RELIC.DOLLYS_MIRROR")
    step(shop, "buy_relic", relic_index=mirror["index"])
    assert shop._state["card_selection"]["kind"] == "duplicate"
    shop.features(include_teacher=False, native_menu=True)
    full = [a.command() for a in shop._pending[1]]
    shop.features(include_teacher=False)
    assert full == [a.command() for a in shop._pending[1]]
