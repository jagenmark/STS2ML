import pytest

from .shop import shop_consequences, values

if "." in __package__:
    from ..schema15.tests.fixtures import macro_states, view
else:
    from schema15.tests.fixtures import macro_states, view


def project(state):
    baseline = view(state, calculate=True)
    fixed = shop_consequences(baseline)
    assert fixed.bindings == baseline.bindings and fixed.refs == baseline.refs
    assert fixed.board == baseline.board
    assert shop_consequences(fixed) == fixed
    return baseline, fixed


@pytest.mark.parametrize("price,stock,sozu,expected", [
    (40, True, False, True),
    (41, True, False, False),
    (40, False, False, False),
    (40, True, True, False),
])
def test_full_belt(price, stock, sozu, expected):
    state = macro_states()[3]
    state["player"].update(
        gold=40, potion_slots=[0, 1],
        potions=[dict(id="POTION.FIRE_POTION"), dict(id="POTION.FIRE_POTION")],
        relics=[dict(id="RELIC.SOZU")] if sozu else [],
    )
    state["potions"][0].update(cost=price, is_stocked=stock, can_procure=False)
    baseline, fixed = project(state)
    key = "shop.frees_slot_for_affordable_shop_potion"
    assert [values(r)[key] for r in baseline.menu if r.role == "discard_potion"] == [0, 0]
    assert [values(r)[key] for r in fixed.menu if r.role == "discard_potion"] == [expected] * 2
    assert not any(r.role == "buy_potion" for r in fixed.menu)
    # Model the next host reply once a slot opens.
    state["player"]["potions"].pop()
    state["player"]["potion_slots"][1] = -1
    state["potions"][0]["can_procure"] = not sozu
    _, after = project(state)
    assert any(r.role == "buy_potion" for r in after.menu) == expected


@pytest.mark.parametrize("price,left,available,expected", [
    (100, 50, True, True), (100, 49, True, False),
    (75, 37, True, True), (100, 50, False, False),
])
def test_membership_discount(price, left, available, expected):
    state = macro_states()[3]
    state.update(card_removal_cost=price, card_removal_available=available)
    state["relics"][0].update(id="RELIC.MEMBERSHIP_CARD", cost=150)
    state["player"]["gold"] = 150 + left
    baseline, fixed = project(state)
    for old, new in zip(baseline.menu, fixed.menu, strict=True):
        if old.role != "buy_relic":
            assert new == old
    row, = [r for r in fixed.menu if r.role == "buy_relic"]
    assert values(row)["shop.removal_affordable"] == expected
    assert values(row)["shop.gold_after"] == left


@pytest.mark.parametrize("relics,refund", [
    (["LUCKY_FYSH"], 15),
    (["LUCKY_FYSH", "BOWLER_HAT"], 18),
    (["LUCKY_FYSH", "ECTOPLASM"], 0),
    (["LUCKY_FYSH", "BOWLER_HAT", "ECTOPLASM"], 0),
    (["BOWLER_HAT"], 0),
])
def test_card_purchase_gold(relics, refund):
    state = macro_states()[3]
    state["player"].update(gold=160, relics=[dict(id="RELIC." + key) for key in relics])
    state["cards"][1]["cost"] = 161  # A future gain cannot fund the purchase.
    baseline, fixed = project(state)
    old, = [r for r in baseline.menu if r.role == "buy_card"]
    new, = [r for r in fixed.menu if r.role == "buy_card"]
    assert values(old)["shop.gold_after"] == 60
    expected = values(old)
    expected.update({
        "shop.gold_after": 60 + refund,
        "shop.gold_after_ratio": (60 + refund) / 160,
        "shop.removal_affordable": 60 + refund >= 75,
    })
    assert values(new) == expected
    for before, after in zip(baseline.menu, fixed.menu, strict=True):
        if before.role != "buy_card":
            assert before == after
