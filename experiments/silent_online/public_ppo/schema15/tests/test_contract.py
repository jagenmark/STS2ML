from collections import Counter
from copy import deepcopy
from dataclasses import replace
import math
import pytest

from ..manifest import (
    CATALOG,
    IDENTITIES,
    LAYOUTS,
    REGISTRY,
    VOCAB,
    VERBS,
    FIELD_INDEX,
    MAIN,
    layouts,
    manifest_hash,
    scale,
)
from ..projection import record, Hooks, Forecast, enrich, resolve
from ..staging import Sparse, stage, scatter, fp32
from ..static_prior import priors, static_table, variant, DAGGER, MAX_LEVEL
from .fixtures import commands, view, fight, selector, event, macro_states


def test_catalog_domains_and_variants():
    assert len(REGISTRY) == 1805 and len(VERBS) == 19
    assert len(VOCAB) < 3500 and len(set(VOCAB.values())) == len(VOCAB) and min(VOCAB.values()) == 1
    assert all("id:" + k in VOCAB for k in IDENTITIES)
    assert len(manifest_hash()) == 64
    rows = list(static_table())
    assert [p.key for p in rows] == sorted({p.key for p in rows})
    assert all(len(p.row) == 128 and all(x in (0.0, 1.0) for x in p.row[64:]) for p in rows)
    for identity, m in CATALOG.items():
        for level, preview in enumerate(m.get("variants", ())):
            assert variant(identity, level) == preview
            p = priors(identity, level)[0]
            assert p.value("cost") == preview["cost"] and p.value("valid_next") == int(
                level < m["max"]
            )
            if level + 1 < len(m["variants"]):
                nxt = m["variants"][level + 1]
                assert p.value("cost_delta") == nxt["cost"] - preview["cost"]
                for k in ("block", "damage"):
                    if k in preview["stats"]:
                        assert p.value(k) == preview["stats"][k]
    assert priors("CARD.BLADE_DANCE", 1)[0].value("shivs") == 4
    assert priors("CARD.ADRENALINE")[0].value("energy_now") == 1
    assert priors("POTION.FIRE_POTION")[0].value("damage") == 20
    assert priors("POWER.WEAK_POWER")[0].value("stack.Counter") == 1
    assert next(p for p in priors("RELIC.PEN_NIB") if p.group == "counter").value("threshold") == 10
    assert not any(priors("MONSTER.AXEBOT")[0].row)
    assert resolve("HAPPY_FLOWER.title", "RELIC") == "RELIC.HAPPY_FLOWER"
    for level in (-1, MAX_LEVEL + 1, 1.0, True):
        with pytest.raises(ValueError):
            priors(DAGGER, level)


def test_dagger_exact_variants_and_pool():
    for level in (2, 3, 5, 6, MAX_LEVEL - 1, MAX_LEVEL):
        p = priors(DAGGER, level)[0]
        assert p.value("fine") == int(3 <= level < 6) and p.value("pristine") == int(level >= 6)
        assert p.value("valid_next") == int(level < MAX_LEVEL)
        assert p.value("damage_delta") == (level + 4 if level < MAX_LEVEL else None)
    deck = [
        dict(
            id=DAGGER,
            upgrades=i,
            enchantment_state=dict(id="ENCHANTMENT.SHARP", amount=2, vars={"Damage": 3}),
        )
        for i in (MAX_LEVEL - 1, MAX_LEVEL, MAX_LEVEL)
    ]
    state = fight()
    state["player"]["deck"] = deck
    d = view(state)
    (pool,) = [r for r in d.board if r.role == "deck_pool"]
    assert pool.fields == dict(count=3, level_sum=3 * MAX_LEVEL - 1, upgraded_copies=3)
    a, b = pool.children
    assert a.prior.key != b.prior.key and a.fields["upgrades"] + 1 == b.fields["upgrades"]
    assert a.children[0].fields["vars.damage"] == 3
    assert fp32(MAX_LEVEL - 1) == fp32(MAX_LEVEL)
    with pytest.raises(ValueError):
        priors(DAGGER, depth=2)
    with pytest.raises(ValueError):
        record(
            "bundle",
            children=[record("bundle_card", children=[record("binding", identity=DAGGER)])],
        )


def test_all_layouts_sparse_dense_parity():
    rows = []
    for i, layout in enumerate(LAYOUTS):
        assert i == layout.layout_id and len(layout.scales) == 40
        pairs = tuple(
            (j, (0, 1, -800, 999, MAX_LEVEL - 1, MAX_LEVEL)[j % 6])
            for j in range(len(layout.fields))
        )
        mask = (
            int(dict(pairs)[layout.fields.index(layout.designated)] == 0)
            if layout.designated
            else 0
        )
        rows.extend([Sparse(i, pairs, mask), Sparse(i, (), 16 if layout.designated else 0)])
    csr = stage(rows)
    assert csr.payload_bytes == 5 * len(csr.values) + 3 * len(rows)
    saturation = Counter()
    for r, x in zip(rows, scatter(csr, saturation=saturation), strict=True):
        expected = [0.0] * 128
        for j, raw in r.pairs:
            k = LAYOUTS[r.layout_id].fields[j]
            y = fp32(raw)
            expected[3 * j : 3 * j + 3] = [
                1.0,
                fp32(min(4, max(-4, y / scale(k)))),
                fp32(math.copysign(math.log1p(abs(y)), y) / 8),
            ]
        expected[120:125] = [(r.mask >> b) & 1 for b in range(5)]
        assert list(x) == expected
    assert saturation and len(layouts(160)) < len(LAYOUTS)
    assert all(len(layout.scales) == 51 for layout in layouts(160))
    assert max(layout.page for layout in layouts(160)) > 0


def test_flags_saturation_and_corruption():
    for role, fields, mask in [
        ("hand", dict(payable_cost=0, free_by_waiver=True), 3),
        ("hand", dict(payable_cost=1, costs_x=True, is_unplayable=True), 12),
        ("hand", {}, 16),
        ("shop_card", dict(price=20, payable_cost=0), 0),
        ("shop_potion", dict(price=0), 1),
        ("context", dict(energy=0), 1),
        ("player", {}, 0),
    ]:
        row = record(role, fields)
        assert row.live.mask == mask
        stage([row.live])
    for key, n, s in [
        ("block", 999, 50),
        ("hp", 800, 50),
        ("gold", 1000, 300),
        ("poison", 200, 50),
    ]:
        role = "enemy" if key == "poison" else "player"
        r = record(role, {key: n})
        x = scatter(stage([r.live]))[0]
        j = FIELD_INDEX[role, key][1]
        assert x[3 * j + 1] == fp32(min(n / s, 4)) and x[3 * j + 2] == fp32(math.log1p(n) / 8)
    for attr, value in [
        ("offsets", 5),
        ("layouts", 65535),
        ("masks", 32),
        ("ordinals", 40),
        ("values", float("inf")),
    ]:
        batch = stage([record("player", {"gold": 0}).live])
        getattr(batch, attr)[0] = value
        with pytest.raises(ValueError):
            scatter(batch)
    with pytest.raises(ValueError):
        stage([Sparse(MAIN["player"].layout_id, ((0, 1), (0, 2)))])


def test_legal_bindings_all_verbs_and_progress():
    states = macro_states() + [fight()]
    states[-1]["player"]["potions"][0]["can_discard"] = True
    states[5]["can_skip"] = True
    seen = set()
    for s in states:
        original = deepcopy(s)
        d = view(s)
        assert s == original and d.bindings == tuple(commands(s))
        seen.update(c.role for c in d.menu)
    assert seen == set(VERBS)
    d = view(states[6])
    assert d.board[0].fields["undecided_count"] == 3
    assert d.board[0].fields["remaining_max"] == 2
    assert all(d.board[a].fields["upgrades"] == 2 for a, _ in d.refs)
    assert all(VOCAB["selection_purpose:duplicate"] in r.tags for r in d.menu)
    assert not view(dict(states[6], combat_state=fight())).macro
    with pytest.raises(ValueError):
        view(dict(selector(), selection_source=None))


def test_history_previews_modifiers_and_hooks():
    s = fight()
    s["hand"][0].update(
        after_upgrade={"stats": {"damage": 6}, "added_keywords": ["Sly"]},
        affliction_state={
            "id": next(k for k in CATALOG if k.startswith("AFFLICTION.")),
            "amount": 1,
        },
    )

    def calc(d):
        return replace(d, menu=tuple(enrich(c, {"calc.valid": 1}) for c in d.menu))

    d = view(
        s,
        hooks=Hooks(
            forecast=lambda b, i: (
                (Forecast("ZAP", "Attack", dict(certain=True)),) if i == 0 else None
            ),
            calc=calc,
        ),
    )
    past = next(r for r in d.board if r.role == "past_enemy")
    assert Counter(c.role for c in past.children) == {"enemy_power": 3, "intent": 2}
    assert [r.fields["rank"] for r in past.children if r.role == "intent"] == [1, 2]
    assert any(c.role == "enemy_forecast" for r in d.board for c in r.children)
    assert all(c.children[-1].fields == {"calc.valid": 1} for c in d.menu)
    assert any(c.fields.get("upgrade.stats.damage") == 6 for r in d.board for c in r.children)
    for stats in (
        {"new_number": 1},
        {"new_label": "A"},
        {"Damage": 1, "damage": 2},
        {"Damage": float("nan")},
    ):
        s["hand"][0]["stats"] = stats
        with pytest.raises(ValueError):
            view(s)


def test_trade_slot_and_invalid_links():
    s = event()
    s["player"].update(potion_slots=[1, -1, 0], potions=[dict(id="POTION.FIRE_POTION")] * 2)
    leg = dict(id="POTION.FIRE_POTION")
    s["options"][0].update(losses=[leg], gains=[dict(id="POTION.FIRE_POTION")])
    with pytest.raises(ValueError):
        view(s)
    leg["slot"] = 0
    d = view(s)
    assert d.refs[0][1] == [i for i, r in enumerate(d.board) if r.role == "potion"][1]
    assert {c.role for c in d.board[d.refs[0][0]].children} >= {
        "event_gain_item",
        "event_lose_item",
    }
    s = fight()
    s["hand"][0]["damage_by_target"][0]["target_index"] = 20
    with pytest.raises(ValueError):
        view(s)
    with pytest.raises(ValueError):
        replace(d, board=()).validate()
    with pytest.raises(ValueError):
        replace(d, refs=((len(d.board), -1), d.refs[1])).validate()


def test_catalog_pagination_both_widths():
    from ..audit import audit
    from ..projection import numeric
    from ..manifest import schema, field_catalog

    for width, flag_base in [(128, 120), (160, 153)]:
        summary = audit(width)
        assert summary["secondary_pages"] and summary["samples"] > 2000
        assert summary["max_record_occupancy"] <= 40
        assert len(list(field_catalog(width))) == len(FIELD_INDEX)
        fields = {"payable_cost": 0, "stats.damage": 0, "stats.weakpower": 8, "upgrades": MAX_LEVEL}
        primary, extra = numeric("hand", fields, width=width)
        rows = [primary, *(c.live for c in extra)]
        dense = scatter(stage(rows, width=width))
        assert list(dense[0][flag_base : flag_base + 5]) == [1, 0, 0, 0, 0]
        for k, v in fields.items():
            layout, j = schema(width)[2]["hand", k]
            pos = next(i for i, row in enumerate(rows) if row.layout_id == layout.layout_id)
            assert dense[pos][3 * j] == 1 and dense[pos][3 * j + 1] == fp32(
                min(4, fp32(v) / scale(k))
            )


def test_pinned_sequence_and_event_sidecars():
    s = fight()
    s["hand"][0].update(
        cost=0,
        sequence=dict(
            cost_without_free=1,
            target_plays=[dict(target_index=10, play_count=2), dict(target_index=20, play_count=1)],
        ),
    )
    hand = next(r for r in view(s).board if r.role == "hand")
    assert hand.live.mask == 3 and hand.fields["pre_waiver_cost"] == 1
    assert [c.fields["play_count"] for c in hand.children if c.role == "preview"] == [2, 1]
    d = view(event())
    assert d.board[d.refs[0][1]].identity == "RELIC.NUNCHAKU"
    for name, key, variables, expected in [
        ("WAR_HISTORIAN_REPY", "UNLOCK_CAGE", {}, {"CARD.LANTERN_KEY", "RELIC.HISTORY_COURSE"}),
        (
            "LOST_WISP",
            "CLAIM",
            dict(Curse="GUILTY.title", Relic="NUNCHAKU.title"),
            {"CARD.GUILTY", "RELIC.NUNCHAKU"},
        ),
    ]:
        s = dict(
            decision="event_choice",
            player={},
            event_id="EVENT." + name,
            options=[dict(text_key=f"{name}.pages.INITIAL.options.{key}", vars=variables)],
        )
        option = view(s).board[-1]
        assert {r.identity for r in option.children if r.role.startswith("event_")} == expected
    s = dict(
        decision="event_choice",
        event_id="EVENT.THE_FUTURE_OF_POTIONS",
        player=dict(potions=[dict(id="POTION.FIRE_POTION")] * 2, potion_slots=[1, -1, 0]),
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
    d = view(s)
    assert d.refs[0][1] == [i for i, r in enumerate(d.board) if r.role == "potion"][1]
    with pytest.raises(ValueError):
        view(dict(s, unreviewed_key=42))


def test_sources_and_unordered_pair_canonicalization():
    state = selector(2)
    state["min_select"] = 2
    state["cards"] = [dict(c, index=i) for i, c in enumerate(state["cards"])]
    first = view(state)
    second = view(dict(state, cards=state["cards"][::-1]))
    assert first.bindings[0].args != second.bindings[0].args
    assert [first.board[i] for i in first.refs[0]] == [second.board[i] for i in second.refs[0]]
    changed = view(
        dict(
            state,
            selection_source=dict(
                id="CARD.DUAL_WIELD", level=0, purpose="duplicate", amounts=dict(copies=1)
            ),
        )
    )
    assert first.board[0] != changed.board[0]
    for ident in ("POWER.TYRANNY_POWER", "RELIC.TOASTY_MITTENS"):
        d = view(
            dict(state, selection_source=dict(id=ident, purpose="exhaust", amounts=dict(amount=1)))
        )
        assert d.board[0].children[0].identity == ident
        assert VOCAB["selection_purpose:exhaust"] in d.menu[0].tags


def test_nested_dynamic_and_curse_lifetime():
    from ..projection import calc_fields

    s = fight()
    s["hand"][0].update(
        target_type="AnyEnemy",
        sequence=dict(
            target_plays=[dict(target_index=10, play_count=2), dict(target_index=20, play_count=3)]
        ),
    )
    s["hand"][1]["stats"] = {"Skills": 2}
    s["discard_pile"] = [
        dict(id="CARD.GUILTY", stats={"Combats": 0}, type="Curse", is_removable=False),
        dict(id="CARD.INJURY", type="Curse", is_removable=True),
    ]
    d = view(s)
    cards = [r for r in d.board if r.role == "discard_pile"]
    assert cards[0].fields["combats"] == 0 and cards[0].fields["is_temporary_curse"]
    assert VOCAB["curse_persistence:permanent_removable"] in cards[1].tags
    assert [(r.fields["damage"], r.fields["play_count"]) for r in d.menu[:2]] == [(3, 2), (7, 3)]
    assert any(child.fields.get("stats.skills") == 2 for row in d.board for child in row.children)
    calc = calc_fields(d.menu[0], dict(hp_loss=9, lethal=None), current_hp=0)
    assert calc.children[-1].fields == {"calc.hp_loss": 9, "calc.hp_loss_ratio": 9}
    with pytest.raises(ValueError):
        replace(d, refs=((0, 1), *d.refs[1:])).validate()


def test_arbitrary_map_roots_and_exact_eligibility():
    roots = [dict(row=1, col=i, type="Monster", children=[dict(row=2, col=1)]) for i in range(9)]
    d = view(
        dict(
            decision="map_select",
            player={},
            choices=roots,
            map_rows=[roots, [dict(row=2, col=1, type="Boss")]],
        )
    )
    boss = next(r for r in d.board if r.role == "map_node" and r.fields["row"] == 2)
    assert len(boss.children) == 9
    state = event()
    state["player"]["deck"] = [dict(id="CARD.SURVIVOR", type="Skill")]
    state["targets"] = [
        dict(tags=["upgrade", "remove"], type="Skill", cost=1, upgraded=False, enchanted=False)
    ]
    card = next(r for r in view(state).board if r.role == "deck")
    assert VOCAB["eligibility:remove"] in card.tags and card.fields["eligibility_cost"] == 1
    state["targets"][0]["upgraded"] = True
    with pytest.raises(ValueError):
        view(state)
