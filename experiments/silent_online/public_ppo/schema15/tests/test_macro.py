from copy import deepcopy
from dataclasses import replace
import pytest
from ..calc import Facts, values
from ..calc_macro import rest, filter_rest, gold_delta
from ..manifest import RULES
from ..routes import Memory, summaries
from ..selection import PAIRS, transform, transform_options, enchantment
from .fixtures import commands, event, macro_states, selector, view


def test_all_menus_keep_commands():
    for state in macro_states():
        before = deepcopy(state)
        d = view(state, calculate=True)
        assert state == before and d.bindings == tuple(commands(state))
        d.validate()


@pytest.mark.parametrize(
    "relics,actual",
    [((), 61), (("ECTOPLASM",), 0), (("BOWLER_HAT",), 76), (("BOWLER_HAT", "ECTOPLASM"), 0)],
)
def test_lost_wisp(relics, actual):
    s = dict(
        decision="event_choice",
        player=dict(gold=20, relics=[dict(id="RELIC." + r) for r in relics]),
        event_id="EVENT.LOST_WISP",
        options=[dict(text_key="LOST_WISP.pages.INITIAL.options.SEARCH", vars={"Gold": 61})],
    )
    d = view(s, calculate=True)
    data = values(d.board[d.refs[0][0]])
    assert data["event.gold_delta_displayed"] == 61
    assert data["event.gold_delta_effective"] == actual and data["event.gold_after"] == 20 + actual
    assert gold_delta(20, -60, ["RELIC.BOWLER_HAT"])["gold_delta_effective"] == -20


def test_transaction_refs():
    d = view(event(), calculate=True)
    a, b = d.refs[0]
    assert values(d.board[a])["event.bound"] and d.board[b].identity == "RELIC.NUNCHAKU"
    assert {(c.role, c.identity) for c in d.board[a].children if c.role.startswith("event_")} == {
        ("event_gain_item", "RELIC.HAPPY_FLOWER"),
        ("event_lose_item", "RELIC.NUNCHAKU"),
    }
    s = dict(
        decision="event_choice",
        event_id="EVENT.THE_FUTURE_OF_POTIONS",
        player=dict(
            potions=[dict(id="POTION.FIRE_POTION", index=i) for i in [3, 0]],
            potion_slots=[0, -1, 3],
        ),
        options=[
            dict(
                text_key="THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION",
                offer=dict(
                    slot=0,
                    potion="FIRE_POTION",
                    rarity="CARD_RARITY.COMMON",
                    type="CARD_TYPE.SKILL",
                ),
            )
        ],
    )
    d = view(s, calculate=True)
    assert d.refs[0][1] == [i for i, r in enumerate(d.board) if r.role == "potion"][1]
    s["options"][0]["offer"]["slot"] = 1
    with pytest.raises(ValueError, match="sacrifice"):
        view(s, calculate=True)


def test_card_factory():
    assert transform("CARD.INJURY", 0)["net_curse_delta"] == 0
    assert transform("CARD.WOUND", 0)["net_status_delta"] == 0
    assert transform("CARD.STRIKE_IRONCLAD", 1, own="SILENT")["transform_yields_off_class"]
    for key in ("CARD.DUAL_WIELD", "CARD.MAUL", "CARD.SHIV"):
        assert transform(key, 0)["transform_yields_colorless"]
    assert transform_options("CARD.INJURY", ["CARD.INJURY", "CARD.REGRET", "CARD.WOUND"]) == (
        "CARD.REGRET",
    )
    assert transform_options(
        "CARD.STRIKE_SILENT",
        ["CARD.DASH", "CARD.SURVIVOR", "CARD.DEFEND_SILENT"],
        combat_allowed={"CARD.DASH"},
    ) == ("CARD.DASH",)
    assert transform("CARD.STRIKE_SILENT", 0, astrolabe=True)["transform_result_upgraded"]
    result = transform("CARD.STRIKE_SILENT", 1, enchanted=True, claws=True, compatible=True)
    assert result["transform_result_upgraded"] and not result["loses_enchantment"]
    assert not result["loses_upgrade_levels"]
    assert (
        transform("CARD.DINGY_DAGGER", 999_999_999, enchanted=True)["loses_upgrade_levels"]
        == 999_999_999
    )
    for target in ("CARD.PECK", "CARD.TORIC_TOUGHNESS"):
        s = dict(
            selector(1),
            cards=[dict(id="CARD.STRIKE_SILENT", upgrades=1)],
            selection_source=dict(
                id="EVENT.WOOD_CARVINGS", entry="FromDeckGeneric", result_id=target
            ),
        )
        d = view(s, calculate=True)
        assert values(d.menu[0])["selection.loses_upgrade_levels"] == 1
        assert next(c.identity for c in d.menu[0].children if c.relation == "target") == target
    with pytest.raises(ValueError):
        enchantment("A", 1, "B", 1)
    assert enchantment("A", 1, "A", 2, stackable=True)["amount_after"] == 3
    assert enchantment("A", 1, "B", 2, replace=True)["replaces_existing_enchantment"]


def test_selector_sidecar_and_ambiguous_menus():
    assert len(RULES["selectors"]) == 13 and sum(map(len, RULES["selectors"].values())) == 135
    assert len(PAIRS) > 120
    outputs = []
    for key, strength in (("POWER.TYRANNY_POWER", 0), ("RELIC.TOASTY_MITTENS", 1)):
        s = dict(
            selector(),
            max_select=1,
            selection_source=dict(id=key, entry="FromHand", amounts=dict(amount=1)),
        )
        d = view(s, calculate=True)
        assert values(d.menu[0])["selection.strength"] == strength
        outputs.append(d.board[0])
    assert outputs[0] != outputs[1]
    for level in (0, 1):
        s = dict(
            selector(), selection_source=dict(id="CARD.DUAL_WIELD", level=level, entry="FromHand")
        )
        d = view(s, calculate=True)
        assert values(d.menu[0])["selection.copies"] == level + 1
        assert values(d.menu[-1])["selection.copies"] == 2 * (level + 1)
    for src in (None, dict(id="CARD.DUAL_WIELD", entry="FromHand"), dict(purpose="exhaust")):
        d = view(dict(selector(), selection_source=src), calculate=True)
        assert (
            d.menu[0].reasons
            and not {"selection.strength", "selection.copies"} & values(d.menu[0]).keys()
        )
    d = view(dict(selector(), subset_progress=dict(cursor=0, selected=[])), calculate=True)
    assert "selection.copies" not in values(next(r for r in d.menu if r.role == "omit_card"))
    with pytest.raises(ValueError):
        view(
            dict(
                selector(),
                selection_source=dict(id="CARD.DUAL_WIELD", level=0, amounts={"copies": 2}),
            ),
            calculate=True,
        )


def test_routes_coherent_prefixes_and_path_weighted_odds():
    graph = {(1, x): ("Unknown", ((2, 0), (2, 1))) for x in range(10)}
    graph.update(
        {
            (2, 0): ("Shop", ((3, 0),)),
            (2, 1): ("RestSite", ((3, 1), (3, 2))),
            (3, 0): ("Monster", ((4, 0),)),
            (3, 1): ("Treasure", ((4, 0),)),
            (3, 2): ("Unknown", ((4, 0),)),
            (4, 0): ("Elite", ((5, 0),)),
            (5, 0): ("Boss", ()),
            (1, 10): ("Monster", ()),
        }
    )
    result = summaries(graph, [(1, x) for x in range(11)], Memory())
    assert len(result) == 10
    last = result[1, 9]
    assert (
        last["route.paths"] == 3 and last["route.min_Shop"] == 0 and last["route.min_Unknown"] == 1
    )
    assert last["before_elite.shop"] == 1 and last["before_elite.rest"] == 0
    assert "before_elite.shop_rest" not in last
    assert last["odds.Monster"] == pytest.approx(0.10 + (1 + 0.1 * 0.1 + 0.9 * 0.2) / 3)

    # Independently enumerate complete paths. RestSite, Elite and Boss are
    # outside the four outcomes, including the two suffixes through the fire.
    def paths(point):
        room, children = graph[point]
        if room == "Boss":
            yield (room,)
        for child in children:
            for suffix in paths(child):
                yield (room, *suffix)

    all_paths = list(paths((1, 9)))
    counts = [
        sum(k in ("Unknown", "Monster", "Shop", "Treasure", "Event") for k in path)
        for path in all_paths
    ]
    assert counts == [3, 2, 2]
    assert sum(last[k] for k in last if k.startswith("odds.")) == pytest.approx(
        sum(counts) / len(counts)
    )
    assert "odds.Event" not in summaries(graph, [(1, 0)], Memory(odds=None))[1, 0]
    memory = Memory().advance("Unknown", "Event", blocked=True)
    assert memory.odds == (20, 4, 3) and memory.options(True)["Shop"] == 0
    assert Memory(no_monster=True).options(False)["Monster"] == 0
    assert Memory(event_only=True).options(False) == {"Event": 1}
    nodes = [dict(row=1, col=x, type="Monster", children=[dict(row=2, col=1)]) for x in range(10)]
    s = dict(
        decision="map_select",
        player={},
        choices=nodes,
        map_rows=[nodes, [dict(row=2, col=1, type="Boss")]],
    )
    d = view(s, calculate=True, facts=Facts(memory=Memory()))
    assert all(values(d.board[a])["route.paths"] == 1 for a, _ in d.refs)


def test_selector_origin_fixed_transform_and_delayed_effects():
    for card, target in (
        ("GUARDS", "MINION_SACRIFICE"),
        ("CHARGE", "MINION_DIVE_BOMB"),
        ("SEANCE", "SOUL"),
    ):
        entry = "FromHand" if card == "GUARDS" else "FromCombatPile"
        s = dict(selector(1), selection_source=dict(id="CARD." + card, entry=entry, level=1))
        menu = view(s, calculate=True).menu[0]
        child = next(c for c in menu.children if c.relation == "target")
        assert child.identity == "CARD." + target and child.prior.level == int(card != "SEANCE")
    for key, field, n in (
        ("CARD.NIGHTMARE", "next_copies", 3),
        ("POTION.LIQUID_MEMORIES", "from_discard", 1),
        ("CARD.TRANSFIGURE", "replay", 1),
        ("CARD.BURNING_PACT", "draw", 3),
    ):
        menu = view(
            dict(
                selector(1), selection_source=dict(id=key, level=1 if key.startswith("CARD") else 0)
            ),
            calculate=True,
        ).menu[0]
        assert values(menu)["selection." + field] == n


def test_rest_filter_and_shop():
    p = dict(hp=98, max_hp=100)
    info = rest(
        p, ["RELIC.REGAL_PILLOW", "RELIC.ETERNAL_FEATHER", "RELIC.BLOOD_VIAL", "RELIC.PANTOGRAPH"]
    )
    assert (info["nominal"], info["actual"], info["upcoming"], info["marginal"]) == (45, 2, 2, 0)
    assert rest(p, ["RELIC.STONE_HUMIDIFIER", "RELIC.BLOOD_VIAL"])["marginal"] == 5
    assert rest(p, [], night_terrors=True)["max_hp_delta"] == -5
    assert rest(p, [], night_terrors=True, mimicked=True)["max_hp_delta"] == 0
    s = macro_states()[-1]
    s["player"] = dict(
        hp=100,
        max_hp=100,
        deck=[
            dict(id="CARD.INJURY"),
            dict(id="CARD.WOUND"),
            dict(id="CARD.DINGY_DAGGER", upgrades=999_999_998),
            dict(id="CARD.DINGY_DAGGER", upgrades=999_999_999),
        ],
    )
    assert filter_rest(s, commands(s))[0].args == {"option_index": 1}
    assert view(s, calculate=True).bindings[0].args == {"option_index": 1}
    assert values(view(s, calculate=True).board[-1])["rest.upgradeable"] == 1
    s["player"]["relics"] = [dict(id="RELIC.DREAM_CATCHER")]
    assert len(filter_rest(s, commands(s))) == 3
    for sozu, price, expected in ((False, 40, 0), (True, 40, 0), (False, 2000, 0)):
        s = macro_states()[3]
        s["player"].update(
            potion_slots=[0],
            potions=[dict(id="POTION.FIRE_POTION", can_use=True)],
            relics=[dict(id="RELIC.SOZU")] if sozu else [],
        )
        s["potions"][0].update(cost=price, can_procure=False)
        d = view(s, calculate=True)
        discard = next(r for r in d.menu if r.role == "discard_potion")
        assert values(discard)["shop.frees_slot_for_affordable_shop_potion"] == expected
        assert any(r.role == "use_potion" for r in d.menu)
        assert values(d.menu[0])["shop.gold_after_ratio"] == 0.9


def test_reviewed_mechanics_and_unknown_histogram():
    from ..static_prior import priors

    for level in (0, 1):
        offers = [dict(id="CARD." + name, upgrades=level) for name in ("FINESSE", "EXPOSE")]
        s = dict(decision="card_reward", player=dict(deck=offers), cards=offers, can_skip=True)
        d = view(s, calculate=True)
        assert priors("CARD.FINESSE", level)[0].value("draw") == 1
        effects = next(p for p in priors("CARD.EXPOSE", level) if p.group == "effects")
        assert effects.value("artifact_strip") == 1 and effects.value("vulnerable") == level + 2
        for key in ("draw", "artifact_strip", "vulnerable"):
            assert values(d.board[0])["deck." + key] == 1
            assert values(d.menu[int(key != "draw")])["deck." + key] == 1
    s["cards"] = [dict(id="CARD.BURNING_PACT")]
    assert "deck.draw" not in values(view(s, calculate=True).menu[0])


def test_selector_overflow_and_sly_prevention():
    combat = dict(
        player=dict(hp=20),
        hand=[dict(id="CARD.SHIV", can_play=False)] * 9,
        draw_pile_count=3,
        discard_pile_count=0,
    )
    s = dict(selector(1), max_select=1, combat_state=combat)
    delta = values(view(s, calculate=True).menu[0])
    assert delta["selection.copies"] == 2 and delta["selection.hand_delta"] == 1
    s["selection_source"] = dict(id="CARD.SURVIVOR", entry="FromHandForDiscard")
    for name, effect, amount in (("TACTICIAN", "energy_now", 1), ("REFLEX", "draw", 2)):
        s["cards"] = [dict(id="CARD." + name, sly_this_turn=True)]
        for used in (5, 6, None):
            combat["player"]["relics"] = [dict(id="RELIC.VELVET_CHOKER", counter=used)]
            row = view(s, calculate=True).menu[0]
            delta = values(row)
            if used == 5:
                assert delta["selection." + effect] == amount
                assert delta["selection.hand_delta"] == (1 if name == "REFLEX" else -1)
            else:
                assert "selection." + effect not in delta
                if used is None:
                    assert "autoplay_hook" in row.reasons
                else:
                    assert delta["selection.hand_delta"] == -1
    combat["player"]["relics"] = []
    combat["player_powers"] = [dict(id="POWER.SLOTH_POWER", amount=1)]
    assert "selection.draw" not in values(view(s, calculate=True).menu[0])


def test_shop_procurement_and_missing_gold():
    from ..calc_macro import calculate

    s = macro_states()[3]
    s["player"].update(potion_slots=[0], potions=[dict(id="POTION.FIRE_POTION", can_use=True)])
    s["cards"] = s["relics"] = []
    s["card_removal_available"] = False
    for allowed in (None, True, False):
        if allowed is not None:
            s["potions"][0]["can_procure"] = allowed
        d = view(s)
        # Inspect a legal discard independent of the host's gold-dependent menu builder.
        i = next(i for i, r in enumerate(d.menu) if r.role == "discard_potion")
        d = replace(
            d, menu=(d.menu[i],), refs=(d.refs[i],), bindings=(d.bindings[i],), event_bias=(0.0,)
        )
        for gold in (1000, None):
            raw = dict(s, player=dict(s["player"], gold=gold))
            row = calculate(d, raw, None, Facts()).menu[0]
            assert values(row)["shop.frees_slot_for_affordable_shop_potion"] == (
                allowed is True and gold is not None
            )


def test_simultaneous_sly_cards_are_not_draw_supply():
    s = dict(
        selector(2),
        min_select=2,
        selection_source=dict(id="CARD.SURVIVOR", entry="FromHandForDiscard"),
        cards=[dict(id="CARD." + name, sly_this_turn=True) for name in ("REFLEX", "TACTICIAN")],
        combat_state=dict(
            player=dict(hp=20),
            hand=[
                dict(id="CARD.REFLEX", can_play=False),
                dict(id="CARD.TACTICIAN", can_play=False),
            ],
            draw_pile_count=0,
            discard_pile_count=0,
        ),
    )
    result = values(view(s, calculate=True).menu[0])
    assert result["selection.draw"] == 2 and result["selection.energy_now"] == 1
    assert result["selection.hand_delta"] == -2
