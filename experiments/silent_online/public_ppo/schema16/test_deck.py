from copy import deepcopy
from pathlib import Path

import pytest

from . import additions
from .base import calc, manifest
from .deck import Card, FLAGS, MECHANICS, summarize, evidence
from .host_reference import inspect_cards

if "." in __package__:
    from ..schema15.tests.fixtures import macro_states, selector, view
else:
    from schema15.tests.fixtures import macro_states, selector, view


def player(*relics, **kw):
    return (
        dict(
            hp=35,
            max_hp=70,
            deck=[],
            relics=[dict(id="RELIC." + r) if isinstance(r, str) else r for r in relics],
        )
        | kw
    )


def reward(deck, *offers):
    return dict(decision="card_reward", player=deck, cards=list(offers), can_skip=True)


def describe(state):
    before = deepcopy(state)
    decision = view(state, calculate=True)
    ctx, actions = additions.describe(decision, state)
    assert before == state
    assert set(ctx) <= set(additions.CONTEXT_FIELDS)
    assert all(set(row) <= set(additions.ACTION_FIELDS) for row in actions)
    return ctx, actions


def test_melted_wax_relics_remain_on_the_bar_but_have_no_addition_hooks():
    disabled = [
        dict(id="RELIC." + name, status="Disabled", is_used_up=False, counter=4)
        for name in ("LUCKY_FYSH", "BOWLER_HAT", "MOLTEN_EGG", "BOOK_OF_FIVE_RINGS")
    ]
    s = reward(player(*disabled), dict(id="CARD.STRIKE_SILENT"))
    row = describe(s)[1][0]
    assert row["add.gold"] == row["add.book_heal"] == row["add.egg_upgrades"] == 0
    disabled[0]["status"] = "Normal"
    assert describe(s)[1][0]["add.gold"] == 15
    disabled[1]["status"] = "Normal"
    assert describe(s)[1][0]["add.gold"] == 18


def test_reflections_clones_original_deck_before_curse_and_bing_bong():
    cards = [
        dict(id="CARD.SURVIVOR", enchantment_state=dict(id="ENCHANTMENT.SWIFT", amount=1)),
        dict(id="CARD.STRIKE_SILENT", upgrades=1),
    ]
    s = dict(
        decision="event_choice",
        event_id="EVENT.REFLECTIONS",
        player=player("BING_BONG", "LUCKY_FYSH", "TOXIC_EGG", "DARKSTONE_PERIAPT", deck=cards),
        options=[dict(text_key="REFLECTIONS.pages.INITIAL.options.SHATTER")],
    )
    _, (row,) = describe(s)
    assert row["add.originals"] == 3 and row["add.added"] == 6 and row["add.after_size"] == 8
    assert row["delta.curse"] == row["delta.draw"] == 2 and row["delta.upgraded"] == 4
    assert row["add.gold"] == 90 and row["add.periapt"] == 12
    s["player"].pop("deck")
    assert "add.gold" not in describe(s)[1][0]


def test_conditional_special_reward_and_random_curse_count_do_not_reveal_outcomes():
    p = player("BING_BONG", "LUCKY_FYSH", "DARKSTONE_PERIAPT")
    s = dict(
        decision="event_choice",
        event_id="EVENT.THE_LANTERN_KEY",
        player=p,
        options=[dict(text_key="THE_LANTERN_KEY.pages.INITIAL.options.KEEP_THE_KEY")],
    )
    assert "add.gold" not in describe(s)[1][0]  # future SpecialCardReward after the fight
    s.update(
        event_id="EVENT.OROBAS",
        options=[
            dict(
                text_key="OROBAS.pages.INITIAL.options.DISTINGUISHED_CAPE",
                vars=dict(Cards=3, Curses=2),
            ),
            dict(text_key="OROBAS.pages.INITIAL.options.HEFTY_TABLET", vars=dict(Cards=3)),
        ],
    )
    _, (cape, tablet) = describe(s)
    assert cape["add.originals"] == 5 and cape["add.unrevealed"] == cape["delta.curse"] == 4
    assert cape["add.periapt"] == 24 and cape["add.gold"] == 150
    assert cape["delta.skill"] == 6 and cape["delta.unresolved.draw"] >= 4
    assert tablet["add.pending_choice"] and "add.after_size" not in tablet
    assert tablet["add.added"] == tablet["delta.curse"] == 2


@pytest.mark.parametrize("counter", [0, 1, 2, None])
def test_unresolved_sacrifice_and_reroll_do_not_predict_a_final_deck(counter):
    wing = dict(id="RELIC.PAELS_WING")
    if counter is not None:
        wing["counter"] = counter
    card = dict(id="CARD.SURVIVOR")
    s = reward(player(wing, "BING_BONG", "LUCKY_FYSH", deck=[card]), card)
    s.update(reward_alternatives=["SACRIFICE"])
    decision = view(s, calculate=True)
    index = next(
        i for i, row in enumerate(decision.menu) if row.role == "choose_card_reward_alternative"
    )
    row = describe(s)[1][index]
    assert row["add.skip"] and row["add.gold"] == row["delta.size"] == 0
    if counter in (0, 1):
        assert row["add.pending_relic"] == bool(counter)
    else:
        assert "add.pending_relic" not in row
    assert ("add.after_size" in row) == (counter == 0)
    s["reward_alternatives"] = ["REROLL"]
    row = describe(s)[1][index]
    assert row["add.pending_choice"] and "add.after_size" not in row
    assert not row["add.skip"] and "add.pending_relic" not in row


def test_partial_evidence_and_unplayable_bane():
    cards = [
        "ASCENDERS_BANE",
        "SKEWER",
        "DEFLECT",
        "BACKFLIP",
        "SURVIVOR",
        "REFLEX",
        "BLADE_DANCE",
        "ACCURACY",
        "DEADLY_POISON",
        "NEUTRALIZE",
        "EXPOSE",
        "TACTICIAN",
        "WELL_LAID_PLANS",
        "WELL_LAID_PLANS",
    ]
    deck = [dict(id="CARD." + name) for name in cards]
    state = reward(player(deck=deck), deck[0], deck[2])
    ctx, (bane, block, skip) = describe(state)
    for k in MECHANICS:
        assert ctx["deck." + k] > 0
        assert ctx["deck.unresolved." + k] == 2
        assert ctx["deck.known." + k] == len(deck) - 2
    assert ctx["deck.unplayable"] == ctx["deck.cost_x"] == 1
    assert bane["delta.unplayable"] == 1 and bane["delta.cost_x"] == bane["delta.cost_0"] == 0
    assert block["delta.cost_0"] == block["delta.block"] == 1
    assert skip["add.skip"] and not any(skip["delta." + k] for k in MECHANICS)
    assert ctx["deck.size"] == skip["add.after_size"] == len(deck)
    assert "deck.draw" not in calc.values(view(state, calculate=True).board[0])
    state["player"].pop("deck")
    assert describe(state)[0] == {}


def test_host_trigger_evidence_keeps_penalties_and_conditional_effects_separate():
    cards = [
        dict(id="CARD." + name)
        for name in (
            "DOUBT",
            "VOID",
            "AMNESIA",
            "DANSE_MACABRE",
            "SHOCKWAVE",
            "DOUBLE_ENERGY",
            "SKIM",
        )
    ]
    ctx, (take, _) = describe(reward(player(deck=cards), dict(id="CARD.DOUBT")))
    assert ctx["deck.draw"] == ctx["deck.energy"] == 1
    assert ctx["deck.weak"] == ctx["deck.vulnerable"] == ctx["deck.artifact_strip"] == 1
    assert ctx["deck.self_weak"] == 1 and ctx["deck.energy_loss"] == 2
    assert take["delta.weak"] == take["delta.artifact_strip"] == 0
    assert take["delta.self_weak"] == 1
    for metric in ("weak", "vulnerable", "draw", "energy"):
        positive, unresolved = evidence(Card("CARD.MAD_SCIENCE"))
        assert metric not in positive and metric in unresolved


def test_tinker_time_resolves_live_type_separately_from_unknown_rider():
    raw = dict(id="CARD.MAD_SCIENCE")
    p = player("TOXIC_EGG", "FRESNEL_LENS", "DARKSTONE_PERIAPT", deck=[raw])
    ctx, (skill, attack, opaque, _) = describe(
        reward(p, dict(raw, type="Skill"), dict(raw, type="Attack"), raw)
    )
    for kind in ("skill", "attack", "power"):
        assert ctx["deck.unresolved." + kind] == opaque["delta.unresolved." + kind] == 1
        assert skill["delta.unresolved." + kind] == 0
    assert skill["delta.skill"] == skill["delta.block"] == skill["delta.enchanted"] == 1
    assert skill["add.egg_upgrades"] == skill["delta.upgraded"] == 1
    assert attack["delta.attack"] == 1 and attack["delta.enchanted"] == 0
    assert attack["delta.block"] == attack["delta.upgraded"] == 0
    assert opaque["delta.unresolved.enchanted"] == opaque["delta.unresolved.upgraded"] == 1
    assert "add.egg_upgrades" not in opaque and "add.after_upgrade_fraction" not in opaque
    assert opaque["add.periapt"] == opaque["delta.curse"] == 0
    assert all(r["delta.unresolved.weak"] == 1 for r in (skill, attack, opaque))


def test_modifier_dependent_cache_and_upgrade_live_values():
    strike = dict(id="CARD.STRIKE_SILENT", cost=1)
    state = reward(player(deck=[strike] * 2), strike)
    base, _ = describe(state)
    for key, fields in [
        ("ADROIT", ("block",)),
        ("SWIFT", ("draw",)),
        ("ROYALLY_APPROVED", ("retain", "innate")),
        ("INKY", ("weak", "artifact_strip")),
    ]:
        strike.update(enchantment_state=dict(id="ENCHANTMENT." + key, amount=2, status="Normal"))
        ctx, (offer, _) = describe(state)
        for k in fields:
            assert ctx["deck." + k] == 2 and offer["delta." + k] == 1
        if key == "SWIFT":
            strike["enchantment_state"]["status"] = "Disabled"
            assert describe(state)[0]["deck.draw"] == 0
    del strike["enchantment_state"]
    assert describe(state)[0] == base
    strike["keywords"] = ["Ethereal", "Retain"]
    strike["cost"] = 0
    ctx = describe(state)[0]
    assert ctx["deck.cost_0"] == ctx["deck.retain"] == ctx["deck.ethereal"] == 2
    ctx["deck.draw"] = 999
    assert describe(state)[0]["deck.draw"] == 0
    strike["stats"] = {"Block": 5}
    assert describe(state)[0]["deck.block"] == 2
    assert evidence.cache_info().hits > 0


def test_wire_overrides_carry_independent_flags_without_poisoning_plain_cards():
    strike = dict(id="CARD.STRIKE_SILENT", cost=1)
    live = dict(
        strike,
        retain_this_turn=True,
        exhaust_on_next_play=True,
        sly_this_turn=True,
        is_unplayable=True,
        affliction_state=dict(id="AFFLICTION.TAINTED", amount=1),
    )
    steady = dict(strike, enchantment_state=dict(id="ENCHANTMENT.STEADY", amount=1))
    ember = dict(strike, enchantment_state=dict(id="ENCHANTMENT.TEZCATARAS_EMBER", amount=1))
    souls = dict(
        id="CARD.ADRENALINE", enchantment_state=dict(id="ENCHANTMENT.SOULS_POWER", amount=1)
    )
    ctx, (take, other, _) = describe(
        reward(player(deck=[strike, live, steady, ember, souls]), live, strike)
    )
    assert ctx["deck.afflicted"] == ctx["deck.sly"] == ctx["deck.unplayable"] == 1
    assert ctx["deck.cost_0"] == ctx["deck.cost_1"] == ctx["deck.retain"] == 2
    assert ctx["deck.exhaust"] == 1 and ctx["deck.unresolved.draw"] == 1
    assert take["delta.unresolved.draw"] == 1 and take["delta.cost_1"] == 0
    assert other["delta.unresolved.draw"] == 0 and other["delta.cost_1"] == 1
    assert Card("CARD.STRIKE_SILENT", cost=0).upgrade().cost == 0
    assert Card("CARD.MAD_SCIENCE").with_egg(additions.EGGS).level == 1
    unknown, missing = evidence(Card("CARD.STRIKE_SILENT", enchant="UNRESOLVED"))
    assert "enchanted" not in unknown and {"retain", "innate", "exhaust"} <= set(missing)
    with pytest.raises(ValueError, match="pool"):
        evidence(Card(None, 0, "Other"))


def test_cap_clamps_only_the_actual_gain():
    p = player("DARKSTONE_PERIAPT", "LUCKY_FYSH", "DRAGON_FRUIT", max_hp=999_999_998)
    _, (out, _) = describe(reward(p, dict(id="CARD.INJURY")))
    assert out["add.periapt"] == 6 and out["add.dragon_fruit"] == 1
    assert out["add.max_hp"] == out["add.hp"] == 1


@pytest.mark.parametrize(
    "extra,refund,max_hp",
    [
        ([], 30, 14),
        (["BOWLER_HAT"], 36, 14),
        (["ECTOPLASM", "BOWLER_HAT"], 0, 12),
    ],
)
def test_per_copy_hooks(extra, refund, max_hp):
    owner = player(
        "BING_BONG",
        "LUCKY_FYSH",
        "DARKSTONE_PERIAPT",
        "DRAGON_FRUIT",
        dict(id="RELIC.BOOK_OF_FIVE_RINGS", counter=3),
        *extra,
        hp=67,
    )
    state = reward(owner, dict(id="CARD.INJURY"))
    _, (add, skip) = describe(state)
    assert add["add.gold"] == refund
    assert add["add.book_triggers"] == 1 and add["add.book_after"] == 0
    assert add["add.book_heal"] == 3 and add["add.max_hp"] == max_hp
    assert add["add.hp"] == 3 + max_hp
    assert add["delta.curse"] == add["add.added"] == 2
    assert skip["add.gold"] == skip["add.book_heal"] == 0
    del owner["relics"][4]["counter"]
    assert "add.hp" not in describe(state)[1][0]


def test_bundle_multiplicities_and_eggs():
    cards = [dict(id="CARD." + k) for k in ("STRIKE_SILENT", "SURVIVOR", "ACCURACY")]
    owner = player(
        "BING_BONG",
        "LUCKY_FYSH",
        "MOLTEN_EGG",
        "FROZEN_EGG",
        "TOXIC_EGG",
        dict(id="RELIC.BOOK_OF_FIVE_RINGS", counter=4),
    )
    state = dict(
        decision="bundle_select",
        player=owner,
        bundles=[dict(cards=cards * 2), dict(cards=[dict(id="CARD.DINGY_DAGGER", upgrades=4)])],
    )
    _, (bundle, dagger) = describe(state)
    assert bundle["delta.size"] == bundle["delta.upgraded"] == 12
    assert bundle["add.gold"] == 180 and bundle["add.egg_upgrades"] == 6
    assert bundle["add.book_triggers"] == 3 and bundle["add.book_after"] == 1
    assert dagger["add.egg_upgrades"] == 0 and dagger["delta.upgraded"] == 2
    assert dagger["delta.upgradeable"] == 2


def select(card, source, *relics):
    return dict(
        selector(1),
        player=player(*relics, deck=[card]),
        cards=[card],
        max_select=1,
        selection_source=source,
    )


def test_temporary_return_and_grid_grant_keep_separate_accounting():
    strike = dict(id="CARD.STRIKE_SILENT")
    temp = select(
        strike, dict(entry="FromDeckForRemoval", id="RELIC.PAELS_TOOTH"), "BING_BONG", "LUCKY_FYSH"
    )
    row = describe(temp)[1][0]
    assert row["add.removed"] == row["add.pending_return"] == 1
    assert row["add.gold"] == row["add.added"] == 0
    grid = select(
        strike,
        dict(entry="FromSimpleGridForRewards", purpose="choose_add"),
        "BING_BONG",
        "LUCKY_FYSH",
        "MOLTEN_EGG",
    )
    row = describe(grid)[1][0]
    assert row["add.gold"] == 30 and row["delta.upgraded"] == row["delta.size"] == 2
    assert "add.pending_return" not in row


def test_selectors_mirror_transform_and_edits():
    card = dict(id="CARD.STRIKE_SILENT")
    relics = ("BING_BONG", "LUCKY_FYSH", "MOLTEN_EGG")
    for source, delta in [
        (dict(entry="FromDeckGeneric", id="RELIC.DOLLYS_MIRROR"), 2),
        (dict(entry="FromDeckGeneric", id="EVENT.WOOD_CARVINGS", result_id="CARD.PECK"), 1),
        (dict(entry="FromDeckForTransformation", id="RELIC.CLAWS"), 1),
        (dict(entry="FromDeckForTransformation", id="RELIC.ASTROLABE"), 1),
    ]:
        out = describe(select(card, source, *relics))[1][0]
        assert out["delta.size"] == delta
        assert out["add.gold"] == 30
        assert out["delta.upgraded"] == 2
        if source["id"] == "RELIC.ASTROLABE":
            assert out["add.unrevealed"] == out["delta.unresolved.draw"] == 2
    for purpose, size, upgraded in [("remove", -1, 0), ("smith", 0, 1)]:
        out = describe(select(card, dict(purpose=purpose), *relics))[1][0]
        assert out["delta.size"] == size and out["delta.upgraded"] == upgraded
        assert out["add.gold"] == 0
    state = select(card, dict(entry="FromDeckForEnchantment"), *relics)
    state["card_selection"] = dict(enchantment_id="ENCHANTMENT.SWIFT", amount=2)
    out = describe(state)[1][0]
    assert out["delta.draw"] == 1 and out["add.gold"] == 0
    assert not any(describe(macro_states()[5])[1])  # Dual Wield is not a permanent addition.


def test_random_curse_transform_and_sequential_progress():
    src = dict(entry="FromDeckForTransformation", id="RELIC.ASTROLABE")
    state = select(dict(id="CARD.INJURY"), src, "BING_BONG", "DARKSTONE_PERIAPT")
    out = describe(state)[1][0]
    assert out["delta.curse"] == 1 and out["add.periapt"] == 12
    state = macro_states()[6]
    state["selection_source"] = src
    state["player"] = player(
        "LUCKY_FYSH", dict(id="RELIC.BOOK_OF_FIVE_RINGS", counter=3), deck=state["cards"]
    )
    _, (omit, include) = describe(state)
    assert include["add.book_triggers"] == 1 and include["add.gold"] == 15
    assert omit["add.book_triggers"] == omit["add.gold"] == 0
    assert omit["add.incremental"] and "add.after_size" not in include


def test_catalog_levels_finite_and_cache_bound():
    for key in manifest.CATALOG:
        if key.startswith("CARD."):
            card = Card(key)
            for item in (card, card.upgrade()):
                summary = summarize([item])
                assert summary["size"] == 1
                for field in MECHANICS:
                    assert 0 <= summary[field] + summary["unresolved." + field] <= 1
    assert evidence.cache_info().maxsize == 4096


def test_block_flag_reference_and_fresnel_lens_eligibility():
    root = Path("artifacts/v114-parity-inspect")
    if root.is_dir():
        assert inspect_cards(root) == FLAGS
    defense = dict(id="CARD.DEFEND_SILENT")
    state = reward(
        player("FRESNEL_LENS", "BING_BONG"),
        defense,
        dict(id="CARD.STRIKE_SILENT"),
        dict(id="CARD.AFTERIMAGE"),
        dict(id="CARD.SOVEREIGN_BLADE"),
    )
    block, attack, power, variable, _ = describe(state)[1]
    assert block["delta.enchanted"] == 2
    assert not attack["delta.enchanted"]
    # A triggered Power can generate block without CardModel.GainsBlock.
    assert power["delta.block"] == 2 and not power["delta.enchanted"]
    assert variable["delta.unresolved.enchanted"] == 2


def test_missing_amount_and_transient_counter_stay_unresolved():
    strike = dict(id="CARD.STRIKE_SILENT")
    cards = [
        dict(strike, enchantment_state=dict(id="ENCHANTMENT." + name))
        for name in ("ADROIT", "SOWN", "SWIFT", "MOMENTUM")
    ]
    ctx, (offer, _) = describe(
        reward(player(dict(id="RELIC.BOOK_OF_FIVE_RINGS", counter=5), deck=cards), strike)
    )
    for metric in ("block", "energy", "draw", "scaling"):
        assert ctx["deck." + metric] == 0
        assert ctx["deck.unresolved." + metric] == 1
        assert ctx["deck.known." + metric] == 3
    assert "add.book_after" not in offer and "add.book_heal" not in offer
    cards[1]["enchantment_state"].update(amount=2, status="Normal")
    assert describe(reward(player(deck=cards), strike))[0]["deck.energy"] == 1
    cards[1]["enchantment_state"]["status"] = "Disabled"
    assert describe(reward(player(deck=cards), strike))[0]["deck.energy"] == 0


def test_claws_retains_only_compatible_enchantments_and_recomputes_card():
    src = dict(entry="FromDeckForTransformation", id="RELIC.CLAWS")
    for name in ("SWIFT", "NIMBLE", "ROYALLY_APPROVED", "GOOPY"):
        original = dict(
            id="CARD.DEFEND_SILENT", enchantment_state=dict(id="ENCHANTMENT." + name, amount=1)
        )
        out = describe(select(original, src, "BING_BONG"))[1][0]
        assert out["delta.scaling"] == 2
        assert out["delta.enchanted"] == (1 if name in ("SWIFT", "ROYALLY_APPROVED") else -1)
        if name == "SWIFT":
            assert out["delta.draw"] == 1
        if name == "ROYALLY_APPROVED":
            assert out["delta.retain"] == out["delta.innate"] == 1


def test_hefty_tablet_skip_and_combat_temporary_choice():
    state = select(
        dict(id="CARD.ACCURACY"),
        dict(entry="FromChooseACardScreen", id="RELIC.HEFTY_TABLET"),
        "BING_BONG",
        "LUCKY_FYSH",
        "DARKSTONE_PERIAPT",
    )
    state["can_skip"] = True
    picked, skipped = describe(state)[1]
    assert picked["delta.size"] == 4 and skipped["delta.size"] == 2
    assert picked["add.periapt"] == skipped["add.periapt"] == 12
    assert skipped["add.gold"] == 30 and skipped["add.skip"]
    state["selection_source"]["id"] = "RELIC.MASSIVE_SCROLL"
    picked, skipped = describe(state)[1]
    assert picked["delta.size"] == 2 and skipped["delta.size"] == 0
    state["selection_source"]["id"] = "POTION.ATTACK_POTION"
    assert not any(describe(state)[1])


def test_rest_clone_snapshots_originals_before_bing_bong_duplicates():
    card = dict(id="CARD.STRIKE_SILENT", enchantment_state=dict(id="ENCHANTMENT.CLONE", amount=1))
    state = dict(
        decision="rest_site",
        player=player("BING_BONG", "LUCKY_FYSH", deck=[card, dict(id="CARD.DEFLECT"), card]),
        options=[dict(option_id="CLONE")],
    )
    out = describe(state)[1][0]
    assert out["delta.size"] == out["delta.enchanted"] == 4
    assert out["add.gold"] == 60 and out["add.after_size"] == 7


@pytest.mark.parametrize(
    "cause",
    [
        "EVENT.WELLSPRING",
        "EVENT.FIELD_OF_MAN_SIZED_HOLES",
        "EVENT.LUMINOUS_CHOIR",
        "RELIC.PRESERVED_FOG",
    ],
)
def test_removal_followed_by_one_curse_including_incremental_selection(cause):
    card = dict(id="CARD.STRIKE_SILENT")
    state = select(
        card,
        dict(id=cause, entry="FromDeckForRemoval"),
        "DARKSTONE_PERIAPT",
        "BING_BONG",
        "LUCKY_FYSH",
    )
    n = {"EVENT.WELLSPRING": 1, "RELIC.PRESERVED_FOG": 3}.get(cause, 2)
    state.update(min_select=n, max_select=n, cards=[card] * n)
    state["player"]["deck"] = state["cards"]
    if n == 3:
        state["subset_progress"] = dict(cursor=0, selected=[])
    (out,) = describe(state)[1]
    assert out["add.added"] == out["delta.curse"] == 2
    assert out["add.gold"] == 30 and out["add.periapt"] == 12
    if n == 3:
        state["subset_progress"] = dict(cursor=1, selected=[0])
        (more,) = describe(state)[1]
        assert more["delta.size"] == -1 and more["add.added"] == 0
    else:
        assert out["delta.size"] == 2 - n


@pytest.mark.parametrize(
    "basic,kind,egg", [("STRIKE", "attack", "MOLTEN_EGG"), ("DEFEND", "skill", "TOXIC_EGG")]
)
def test_amalgamator_follows_deck_addition_hooks(basic, kind, egg):
    card = dict(id="CARD." + basic + "_SILENT")
    state = select(
        card,
        dict(id="EVENT.AMALGAMATOR", entry="FromDeckForRemoval"),
        egg,
        "BING_BONG",
        "LUCKY_FYSH",
    )
    state.update(min_select=2, max_select=2, cards=[card, card])
    state["player"]["deck"] = state["cards"]
    (out,) = describe(state)[1]
    assert out["delta.size"] == out["delta." + kind] == 0
    assert out["add.gold"] == 30 and out["add.egg_upgrades"] == 1
    assert out["delta.upgraded"] == 2


def test_hatch_transforms_every_egg_then_applies_normal_addition_hooks():
    p = player(
        "BING_BONG",
        "LUCKY_FYSH",
        "MOLTEN_EGG",
        deck=[dict(id="CARD.BYRDONIS_EGG")] * 2 + [dict(id="CARD.POUNCE")],
    )
    state = dict(decision="rest_site", player=p, options=[dict(option_id="HATCH")])
    _, (out,) = describe(state)
    assert out["delta.quest"] == out["delta.unplayable"] == -2
    assert out["delta.attack"] == out["delta.upgraded"] == out["delta.cost_0"] == 4
    assert out["add.gold"] == 60 and out["add.after_size"] == 5
    assert out["add.egg_upgrades"] == out["delta.size"] == 2


def test_missing_relic_evidence_is_not_a_zero_refund():
    strike = dict(id="CARD.STRIKE_SILENT")
    ctx, (take, skip) = describe(reward(dict(deck=[strike]), strike))
    assert ctx["deck.size"] == take["add.originals"] == take["add.unknown_relics"] == 1
    assert "add.gold" not in take and "delta.size" not in take
    assert skip["add.gold"] == skip["delta.size"] == 0
