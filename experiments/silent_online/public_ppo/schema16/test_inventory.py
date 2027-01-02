from copy import deepcopy
import json
import math

import pytest

from . import additions, greedy, shop
from .test_deck import player, select, view, macro_states


def evaluate(state, nested=None):
    before = deepcopy(state)
    decision = view(state, calculate=True)
    _, actions = additions.describe(decision, state)
    shop.describe(decision, state, actions, nested)
    assert state == before
    for action in actions:
        assert action.keys() <= set(shop.ACTION_FIELDS + additions.ACTION_FIELDS)
    return decision, actions


def one(state, name, nested=None):
    decision, actions = evaluate(state, nested)
    (i,) = [i for i, row in enumerate(decision.menu) if row.role == name]
    return actions[i]


def merchant(*relics, gold=170):
    state = macro_states()[3]
    state["player"] = player(*relics, gold=gold, potions=[], potion_slots=[-1, -1])
    state["card_removal_cost"] = 100
    state["cards"][1]["cost"] = 200
    return state


def test_melted_bank_and_courier_do_not_affect_a_purchase():
    disabled = [
        dict(id="RELIC." + name, status="Disabled", is_used_up=False)
        for name in ("MAW_BANK", "THE_COURIER", "LUCKY_FYSH")
    ]
    row = one(merchant(*disabled), "buy_card")
    assert not row["shop.maw_active_after"] and not row["shop.maw_breaks"]
    assert not row["shop.courier_unknown"] and row["shop.gold_after"] == 70


def test_upfront_cost_and_refund_across_inventory():
    state = merchant("BING_BONG", "LUCKY_FYSH", "THE_COURIER")
    result = one(state, "buy_card")
    assert result["shop.gold_after"] == 100
    assert result["shop.removal_affordable"] and result["shop.courier_unknown"]
    assert result["shop.visible_card"] == 1 and not result["shop.affordable_card"]
    assert result["shop.affordable_potion"] == 1 and result["shop.affordable_relic"] == 0
    d = view(state, calculate=True)
    fixed = shop.shop_consequences(d)
    (row,) = [r for r in fixed.menu if r.role == "buy_card"]
    assert (
        shop.values(row)["shop.gold_after"] == 100 and shop.values(row)["shop.removal_affordable"]
    )
    assert d.bindings == fixed.bindings and d.refs == fixed.refs
    state["player"]["gold"] = 99
    assert not any(row.role == "buy_card" for row in evaluate(state)[0].menu)


def test_stock_discount_and_maw():
    state = merchant(dict(id="RELIC.MAW_BANK", is_used_up=False), gold=200)
    state["relics"][0].update(id="RELIC.MEMBERSHIP_CARD", cost=150)
    state["relics"].append(dict(id="RELIC.POTION_BELT", cost=101, is_stocked=True))
    d, rows = evaluate(state)
    out = rows[next(i for i, r in enumerate(d.menu) if r.role == "buy_relic")]
    assert out["shop.removal_affordable"] and out["shop.removal_cost"] == 50
    assert (
        out["shop.affordable_relic"]
        == out["shop.affordable_card"]
        == out["shop.affordable_potion"]
        == 1
    )
    assert out["shop.maw_breaks"] and not out["shop.maw_active_after"]
    state["potions"][0]["cost"] = 0
    free = one(state, "buy_potion")
    assert not free["shop.maw_breaks"] and free["shop.maw_active_after"]
    state["player"]["relics"][0]["is_used_up"] = True
    assert not one(state, "buy_potion")["shop.maw_active_after"]


def test_egg_upgrades_visible_stock_only():
    state = merchant(gold=260)
    state["relics"][0].update(id="RELIC.MOLTEN_EGG", cost=160)
    state["cards"].extend(
        [
            dict(id="CARD.SURVIVOR", cost=50, is_stocked=True),
            dict(id="CARD.STRIKE_SILENT", cost=50, upgrades=1, is_stocked=True),
            dict(id="CARD.STRIKE_SILENT", cost=50, is_stocked=False),
        ]
    )
    out = one(state, "buy_relic")
    # Merchant creation uses EggRelicHelper (including repeatable upgrades),
    # whereas MoltenEgg checks current level on an ordinary deck addition.
    assert out["shop.upgraded_stock"] == 2 and out["shop.affordable_upgraded"] == 1
    assert out["shop.affordable_card"] == 3


@pytest.mark.parametrize(
    "name,amount", [("STRAWBERRY", 7), ("PEAR", 10), ("MANGO", 14), ("LEES_WAFFLE", 7)]
)
def test_immediate_health_purchase(name, amount):
    state = merchant(gold=260)
    state["player"].update(hp=44, max_hp=71)
    state["relics"][0].update(id="RELIC." + name, cost=150)
    out = one(state, "buy_relic")
    assert out["shop.max_hp"] == amount
    assert out["shop.heal"] == amount + (27 if name == "LEES_WAFFLE" else 0)
    assert out["shop.gold_after"] == 110


def test_undisclosed_relics_and_slot_capacity_do_not_imply_procurement_or_refunds():
    state = merchant()
    state["player"].update(
        potion_slots=[0], potions=[dict(id="POTION.ENTROPIC_BREW", can_use=True)]
    )
    state["potions"][0]["can_procure"] = False
    state["player"].pop("relics")
    card = one(state, "buy_card")
    assert "shop.gold_after" not in card and "shop.courier_unknown" not in card
    discard = one(state, "discard_potion")
    assert discard["shop.empty_slots"] == 1 and discard["shop.within_gold_potion"] == 1
    assert (
        not {"shop.can_replace", "shop.affordable_potion", "shop.procurement_blocked"}
        & discard.keys()
    )
    use = one(state, "use_potion")
    assert use["shop.unknown_effect"]
    assert not {"shop.random_potions", "shop.potion_delta", "shop.empty_slots"} & use.keys()
    state["player"].pop("potion_slots")
    state["player"]["relics"] = []
    assert "shop.random_potions" not in one(state, "use_potion")
    state["player"]["relics"] = [dict(id="RELIC.SOZU")]
    assert one(state, "use_potion")["shop.random_potions"] == 0


@pytest.mark.parametrize("sozu", [True, False])
def test_belt_cauldron_and_brew(sozu):
    state = merchant(*(["SOZU"] if sozu else []))
    state["player"].update(
        potion_slots=[0], potions=[dict(id="POTION.ENTROPIC_BREW", can_use=True)]
    )
    state["potions"][0].update(can_procure=False)
    state["relics"][0].update(id="RELIC.POTION_BELT")
    belt = one(state, "buy_relic")
    assert belt["shop.empty_slots"] == belt["shop.slot_gain"] == 2
    assert belt["shop.affordable_potion"] == int(not sozu)
    discard = one(state, "discard_potion")
    assert discard["shop.can_replace"] == (not sozu)
    use = one(state, "use_potion")
    assert use["shop.random_potions"] == int(not sozu)
    assert use["shop.empty_slots"] == int(sozu) and not use["shop.can_replace"]
    state["player"]["potion_slots"].append(-1)
    assert one(state, "use_potion")["shop.random_potions"] == (0 if sozu else 2)
    state["relics"][0]["id"] = "RELIC.CAULDRON"
    out = one(state, "buy_relic")
    assert out["shop.offered_potions"] == 5
    assert out["shop.potion_overflow"] == (5 if sozu else 4)
    if not sozu:
        assert "shop.empty_slots" not in out
    assert not any(row.role == "buy_potion" for row in evaluate(state)[0].menu)


@pytest.mark.parametrize(
    "identity,heal,max_hp,gold",
    [
        ("BLOOD_POTION", 14, None, None),
        ("AMBERGRIS", 35, None, None),
        ("FRUIT_JUICE", 5, 5, None),
        ("FOUL_POTION", 1, 1, 125),
    ],
)
def test_only_bound_uses(identity, heal, max_hp, gold):
    state = merchant("BOWLER_HAT", "DRAGON_FRUIT")
    state["player"].update(
        max_hp=71, potion_slots=[0], potions=[dict(id="POTION." + identity, can_use=True)]
    )
    state["potions"][0].update(can_procure=False)
    action = one(state, "use_potion")
    assert action.get("shop.heal") == heal
    assert action.get("shop.max_hp") == max_hp
    assert action.get("shop.gold_gain") == gold
    if gold:
        assert action["shop.gold_after"] == 295
    state["player"]["potions"][0]["can_use"] = False
    assert not any(r.role == "use_potion" for r in evaluate(state)[0].menu)


@pytest.mark.parametrize("status,breaks", [("Normal", True), ("Disabled", False)])
def test_fake_merchant_throw_enters_fight_and_does_not_make_gold(status, breaks):
    state = merchant(dict(id="RELIC.MAW_BANK", status=status), "BELT_BUCKLE", "BOWLER_HAT")
    state.update(
        event_id="EVENT.FAKE_MERCHANT",
        context=dict(act=2, floor=8, room_type="Event"),
        cards=[],
        potions=[],
        card_removal_cost=None,
        card_removal_available=False,
    )
    state["player"].update(potion_slots=[0], potions=[dict(id="POTION.FOUL_POTION", can_use=True)])
    out = one(state, "use_potion")
    assert out["shop.fake_fight"] and out["shop.belt_buckle_ready"]
    assert out["shop.gold_after"] == 170 and "shop.gold_gain" not in out
    assert "shop.affordable_relic" not in out and "shop.maw_breaks" not in out
    assert one(state, "buy_relic")["shop.maw_breaks"] == breaks


def test_brew_occupancy_correction_and_cauldron_uncertainty():
    state = merchant("BELT_BUCKLE")
    state["player"].update(
        potion_slots=[0, -1], potions=[dict(id="POTION.ENTROPIC_BREW", can_use=True)]
    )
    decision, _ = evaluate(state)
    fixed = shop.shop_consequences(decision)
    (use,) = [r for r in fixed.menu if r.role == "use_potion"]
    assert fixed.bindings == decision.bindings and fixed.refs == decision.refs
    assert shop.values(use)["shop.empty_slots"] == 0 and shop.values(use)["shop.potion_delta"] == 1
    assert not one(state, "use_potion")["shop.belt_buckle_ready"]
    assert not any(row.role == "discard_potion" for row in decision.menu)
    state["player"]["potion_slots"] = [0]
    state["potions"][0]["can_procure"] = False
    assert one(state, "discard_potion")["shop.belt_buckle_ready"]
    state["player"]["potion_slots"] = [0, -1]
    state["relics"][0].update(id="RELIC.CAULDRON")
    state["player"].pop("relics")
    row = one(state, "buy_relic")
    assert "shop.potion_keep_capacity" not in row and "shop.empty_slots" not in row


def test_cancel_is_not_a_purchase_and_nested_mirror_not_double_debited():
    bank = dict(id="RELIC.MAW_BANK", is_used_up=False)
    state = merchant(bank)
    d, _ = evaluate(state)
    prompt = select(dict(id="CARD.SURVIVOR"), dict(entry="FromDeckForRemoval"), bank)
    prompt.update(can_skip=True)
    prompt["player"]["gold"] = 170
    ticket = shop.pending(d, next(i for i, r in enumerate(d.menu) if r.role == "remove_card"))
    cancel, confirm = (one(prompt, k, ticket) for k in ("skip_select", "select_cards"))
    assert cancel["shop.gold_after"] == 170 and cancel["shop.maw_active_after"]
    assert cancel["shop.removal_affordable"] and cancel["shop.cancel"]
    assert confirm["shop.gold_after"] == 70 and confirm["shop.maw_breaks"]
    assert not confirm["shop.removal_available"] and confirm["delta.size"] == -1
    state["relics"][0].update(id="RELIC.DOLLYS_MIRROR", cost=100)
    d, _ = evaluate(state)
    ticket = shop.pending(d, next(i for i, r in enumerate(d.menu) if r.role == "buy_relic"))
    prompt["selection_source"] = dict(id="RELIC.DOLLYS_MIRROR", entry="FromDeckGeneric")
    prompt["player"].update(
        gold=70, relics=[bank, dict(id="RELIC.LUCKY_FYSH"), dict(id="RELIC.BING_BONG")]
    )
    result = one(prompt, "select_cards", ticket)
    assert result["shop.gold_after"] == 100 and result["shop.removal_affordable"]
    assert result["shop.maw_breaks"]


def removals(deck, menu=None):
    state = select(deck[0], dict(entry="FromDeckForRemoval", purpose="remove"))
    state["player"]["deck"] = deck
    state["cards"] = deck if menu is None else menu
    return state


def test_proven_duplicates_stable_grouped_scores_and_receipts(tmp_path):
    strike = dict(id="CARD.STRIKE_SILENT")
    state = removals([strike] * 5 + [dict(id="CARD.POUNCE")])
    d = view(state, calculate=True)
    groups = greedy.removal_groups(state, d)
    assert groups == ((0, 1, 2, 3, 4), (5,))
    logits = [math.log(p) + 10_000 for p in ([0.12] * 5 + [0.31])]
    assert greedy.choose(logits) == (5, None)
    picked, receipt = greedy.choose(logits, groups=groups)
    assert picked == 0 and receipt.baseline == 5
    path = greedy.save_receipts(tmp_path, [receipt])
    assert json.loads(path.read_text())["rule"] == greedy.VERSION
    with pytest.raises(FileExistsError):
        greedy.save_receipts(tmp_path, [receipt])
    with pytest.raises(ValueError):
        greedy.choose(logits, groups=((0, 0),))
    with pytest.raises(ValueError):
        greedy.choose([float("nan")])
    with pytest.raises(ValueError):
        greedy.choose([0, 0], groups=((False, True),))
    assert greedy.choose([1e20, 1e20, 1e20], groups=((0,), (2, 1)))[0] == 1


@pytest.mark.parametrize("minimum", [0, 1])
def test_optional_permanent_removal_keeps_cancel_separate_and_menu_order(minimum):
    a = dict(id="CARD.STRIKE_SILENT")
    b = dict(id="CARD.INJURY")
    state = dict(removals([a, a, b], [b, a, a]), can_skip=True, min_select=minimum)
    d = view(state, calculate=True)
    groups = greedy.removal_groups(state, d)
    skip = 3 if minimum else 0
    assert d.menu[skip].role == "skip_select"
    assert groups == (((0,), (1, 2), (3,)) if minimum else ((0,), (1,), (2, 3)))
    scores = [0, 0.1, 0.2]
    scores.insert(skip, 1)
    assert greedy.choose(scores, groups=groups)[0] == skip
    scores[skip] = 0.5
    assert greedy.choose(scores, groups=groups)[0] == (1 if minimum else 2)
    for stale in (
        dict(state, cards=[b, a]),
        dict(state, card_selection=dict(kind="upgrade")),
        dict(state, player=dict(state["player"], deck=[a, b, a])),
    ):
        assert greedy.removal_groups(stale, d) == ((0,), (1,), (2,), (3,))


def test_sorted_removal_menu_and_incomplete_provenance_never_prove_equivalence():
    a, b = dict(id="CARD.STRIKE_SILENT"), dict(id="CARD.INJURY")
    for state in [
        removals([a, b, a], [b, a, a]),
        removals([a, dict(a, enchantment_state=dict(id="ENCHANTMENT.ADROIT", amount=2))]),
        removals([a, dict(a, upgrades=1)]),
        removals([dict(id="CARD.MAD_SCIENCE")] * 2),
        dict(removals([a, a]), selection_source=dict(entry="FromDeckForRemoval", family="EVENT")),
        dict(
            removals([a, a]),
            selection_source=dict(entry="FromDeckForRemoval", purpose="remove", level=1),
        ),
        dict(removals([a, a]), selection_source=dict(purpose="remove")),
        dict(
            removals([a, a]),
            selection_source=dict(entry="FromDeckForRemoval", id="RELIC.PAELS_TOOTH"),
        ),
        dict(
            removals([a, a]),
            selection_source=dict(entry="FromDeckForRemoval", id="EVENT.WELLSPRING"),
        ),
        dict(removals([a, a]), max_select=2),
        dict(removals([a, a]), subset_progress=dict(cursor=0, selected=[])),
        dict(
            removals([a, a]),
            selection_source=dict(entry="FromDeckGeneric", id="RELIC.DOLLYS_MIRROR"),
        ),
    ]:
        d = view(state, calculate=True)
        assert all(len(group) == 1 for group in greedy.removal_groups(state, d))


def test_stale_or_unverifiable_selector_never_changes_the_pick():
    a = dict(id="CARD.STRIKE_SILENT")
    for card in (
        dict(a, is_removable=0),
        dict(a, keywords=["Eternal"]),
        dict(a, enchantment_state=dict(id="ENCHANTMENT.TEZCATARAS_EMBER", amount=1)),
    ):
        state = removals([card] * 2)
        # S15's calculator rejects an ineligible removal before picking.
        # A caller supplying just the projection must still fall back.
        assert greedy.removal_groups(state, view(state)) == ((0,), (1,))
    state = removals([a, a])
    d = view(state, calculate=True)
    other = dict(entry="FromDeckForRemoval", id="EVENT.WELLSPRING")
    assert greedy.removal_groups(state, d) == ((0, 1),)
    plain = dict(state)
    plain.pop("selection_source")
    for source in (
        None,
        {},
        other,
        dict(entry="Bogus"),
        dict(entry="FromDeckForRemoval", id="RELIC.UNKNOWN"),
        dict(entry="FromDeckForRemoval", purpose="upgrade"),
        dict(entry="FromDeckForRemoval", id="RELIC.PRECISE_SCISSORS"),
    ):
        assert greedy.removal_groups(plain, d, source) == ((0,), (1,))
    assert greedy.removal_groups(
        dict(state, selection_source=other), d, state["selection_source"]
    ) == ((0,), (1,))
    assert greedy.removal_groups(dict(state, cards=[a, dict(a, is_removable=False)]), d) == (
        (0,),
        (1,),
    )
    assert greedy.removal_groups(dict(state, cards=[a, {}]), d) == ((0,), (1,))
