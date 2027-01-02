from copy import deepcopy
from itertools import product
import random

import pytest

from . import paths, travel
from .base import routes


def node(row, col, kind, *destinations, current=False):
    return dict(
        row=row,
        col=col,
        type=kind,
        current=current,
        children=[dict(row=r, col=c) for r, c in destinations],
    )


def layout():
    # The left option forks after two fights. A pre-elite rest and pre-elite
    # shop are mutually exclusive. The right option can avoid every elite.
    return [
        [node(1, 0, "Monster", (2, 0)), node(1, 1, "Unknown", (2, 2))],
        [node(2, 0, "Monster", (3, 0), (3, 1)), node(2, 2, "Shop", (3, 2))],
        [
            node(3, 0, "RestSite", (4, 0)),
            node(3, 1, "Shop", (4, 1)),
            node(3, 2, "RestSite", (4, 2)),
        ],
        [node(4, 0, "Elite", (5, 0)), node(4, 1, "Elite", (5, 1)), node(4, 2, "Unknown", (5, 2))],
        [node(5, 0, "Shop", (6, 0)), node(5, 1, "RestSite", (6, 0)), node(5, 2, "Unknown", (6, 0))],
        [node(6, 0, "Boss")],
    ]


def frame(rows=None, **kw):
    rows = rows or layout()
    return dict(
        decision="map_select",
        map_rows=rows,
        choices=rows[0],
        context=dict(act=1, floor=1, act_name="Overgrowth", room_type="Event"),
        player=dict(hp=20, max_hp=70, gold=100, deck=[], potions=[], relics=[]) | kw,
    )


def summarize(state):
    model = travel.Travel(1)
    model.sync(state)
    ctx, actions = model.describe(state, {})
    assert set(ctx) <= set(travel.CONTEXT_FIELDS)
    assert all(set(row) <= set(travel.ACTION_FIELDS) for row in actions.values())
    return model, ctx, actions


def test_feasible_paths_and_forks():
    _, ctx, actions = summarize(frame())
    left, right = actions.values()
    assert left["path.paths"] == 2 and left["path.forced_elite"] == 1
    assert left["path.fork.nearest"] == 2 and left["path.Elite.at.4"] == 1
    assert left["path.rest_before_elite"] == left["path.shop_before_elite"] == 1
    assert left["path.rest_both_sides"] == left["path.possible_prepared"] == 0
    assert left["path.joint.rest.shop"] == left["path.joint.shop.rest"] == 1
    assert left["path.joint.rest.rest"] == left["path.joint.both.none"] == 0
    assert left["path.before_elite.rest.min_hallways"] == 2
    assert left["path.fight.to_rest.min"] == 2 and left["path.fight.to_rest.max"] == 3
    assert left["path.Elite.to_rest.min"] == 0 and left["path.Elite.to_rest.max"] == 1
    assert left["path.Shop.at.5plus"] == left["path.Boss.at.5plus"] == 1
    assert right["path.escape_to_shop"] == right["path.escape_to_rest"] == 1
    assert ctx["path.possible_elite"] == ctx["path.no_elite"] == 1
    assert ctx["path.forced_elite"] == 0
    assert ctx["path.paths"] == 3 and ctx["path.fork_escape"] == 1


@pytest.mark.parametrize("distance", (1, 2, 3, 4, 5, 7))
def test_choose_distant_fork(distance):
    rows = [[node(i, 0, "Monster", (i + 1, 0))] for i in range(1, distance)]
    rows += [
        [node(distance, 0, "Unknown", (distance + 1, 0), (distance + 1, 1))],
        [
            node(distance + 1, 0, "Elite", (distance + 2, 0)),
            node(distance + 1, 1, "RestSite", (distance + 2, 0)),
        ],
        [node(distance + 2, 0, "Boss")],
    ]
    _, ctx, actions = summarize(frame(rows))
    row = actions[1, 0]
    assert ctx["path.fork.nearest"] == distance
    assert ctx["path.elite_fork.nearest"] == distance
    assert row["path.fork.at." + (str(distance) if distance < 5 else "5plus")] == 1
    assert row["path.elite_fork.at." + (str(distance) if distance < 5 else "5plus")] == 1
    assert row["path.fork_escape"] == 1


def test_persistent_frontier_refreshes_resources_and_rejects_stale_map():
    state = frame(
        relics=[{"id": "RELIC.BATH_ROBES", "is_used_up": False}, {"id": "RELIC.ETERNAL_FEATHER"}],
        deck=[{"id": "CARD.DEFEND_SILENT"}] * 11,
    )
    model, ctx, _ = summarize(state)
    assert ctx["path.boss_heal_if_now"] == 50 and ctx["path.feather_if_now"] == 6
    model.advance(state["player"], (1, 0), "Monster", "Monster")
    reward = dict(
        decision="card_reward", player=deepcopy(state["player"]), context=state["context"]
    )
    reward["player"].update(
        hp=68, potions=[{"id": "POTION.FIRE_POTION"}], deck=[{"id": "CARD.DEFEND_SILENT"}] * 9
    )
    reward["player"]["relics"][0]["is_used_up"] = True
    model.sync(reward)
    ctx, actions = model.describe(reward, {}, 1)
    assert ctx["path.Elite.nearest"] == 3 and ctx["path.fork.nearest"] == 1
    assert ctx["path.forced_elite"] == 1 and set(actions) == {(2, 0)}
    assert ctx["path.boss_heal_if_now"] == 0 and ctx["travel.potions"] == 1
    assert ctx["travel.feather"] == 3 and ctx["path.feather_if_now"] == 2
    assert ctx["path.max_single_upgrades"] == 1
    ctx["path.forced_elite"] = 0
    actions[2, 0]["path.forced_elite"] = 0
    assert all(row["path.forced_elite"] == 1 for row in model.describe(reward, {})[1].values())
    reward["player"]["relics"].append({"id": "RELIC.GOLDEN_COMPASS"})
    model.sync(reward)
    assert "path.paths" not in model.describe(reward, {})[0]
    new = [[node(1, 0, "Unknown", (2, 0), current=True)], [node(2, 0, "Boss")]]
    model.sync(reward, dict(type="map", rows=new, context=reward["context"]))
    assert model.describe(reward, {})[0]["path.Boss.nearest"] == 1
    with pytest.raises(ValueError):
        model.sync(reward, dict(type="map", rows=new, context={}))
    later = travel.Travel(2, compass_held=model.compass_held)
    later.sync(reward)
    assert not later.compass


def test_winged_boots_charge_only_for_skipped_edge_and_no_phantom_charges():
    rows = layout()
    rows[0][0]["current"] = True
    state = frame(rows, relics=[{"id": "RELIC.WINGED_BOOTS", "counter": 1}])
    state["choices"] = rows[1]
    model, ctx, actions = summarize(state)
    assert actions[2, 2]["travel.spend_boot"] == 1
    assert actions[2, 2]["path.jumps.min"] == actions[2, 2]["path.jumps.max"] == 1
    assert actions[2, 2]["path.possible_elite"] == 0
    assert actions[2, 0]["travel.spend_boot"] == 0
    assert actions[2, 0]["path.jumps.max"] == 1
    assert ctx["path.jumps.max"] == 1
    model.advance(state["player"], (2, 2), "Shop", "Shop")
    state["player"]["relics"][0].update(counter=0, is_used_up=True)
    state["decision"] = "shop"
    ctx, actions = model.describe(state, {})
    assert ctx["travel.boots"] == ctx["path.jumps.max"] == 0
    assert set(actions) == {(3, 2)}
    state["player"]["relics"] = [{"id": "RELIC.WINGED_BOOTS"}]
    assert "path.paths" not in model.describe(state, {})[0]


def test_melted_relics_do_not_change_travel_or_room_effects():
    disabled = [
        dict(id="RELIC." + name, status="Disabled", is_used_up=False)
        for name in ("JUZU_BRACELET", "BLOOD_VIAL", "PANTOGRAPH", "ETERNAL_FEATHER", "REGAL_PILLOW")
    ]
    state = frame(relics=disabled, deck=[dict(id="CARD.STRIKE_SILENT")] * 5)
    _, ctx, actions = summarize(state)
    assert actions[1, 1]["next.Monster"] == 0.1
    assert all(
        ctx["travel." + name] == 0 for name in ("vials", "pantograph", "feather", "regal_pillow")
    )
    disabled[2]["status"] = "Active"
    assert summarize(state)[1]["travel.pantograph"] == 25


def test_question_probabilities_event_conditional_and_memory():
    state = frame()
    model, _, actions = summarize(state)
    row = actions[1, 1]
    assert row["next.Shop"] == 0 and row["next.Event"] == pytest.approx(0.88)
    assert row["next.Monster"] == 0.1 and row["next.Treasure"] == 0.02
    assert actions[1, 0]["next.Monster"] == 1
    row = model.describe(state, {"event.next.BYRDONIS_NEST": 0.25})[1][1, 1]
    assert row["event.p.BYRDONIS_NEST"] == pytest.approx(0.22)
    model.advance(state["player"], (1, 1), "Unknown", "Event")
    assert model.memory.odds == (20, 4, 3)
    state["choices"] = [state["map_rows"][3][2]]
    assert model.describe(state, {})[1][4, 2]["next.Shop"] == 0.03
    model.memory = routes.Memory(shop=True)
    assert model.describe(state, {})[1][4, 2]["next.Shop"] == 0
    state["player"]["relics"] = [{"id": "RELIC.JUZU_BRACELET"}]
    assert model.describe(state, {})[1][4, 2]["next.Event"] == 0.98
    model.advance(state["player"], (4, 2), "Unknown", "Event")
    assert model.memory.odds == (10, 4, 3)
    state["player"]["relics"] = []
    state["player"]["deck"] = [{"id": "CARD.DOWSING", "stats": {"rooms": 1}}]
    model.sync(state)
    assert model.describe(state, {})[1][4, 2]["next.Monster"] == 0
    state["player"]["deck"] = [{"id": "CARD.LANTERN_KEY"}]
    model = travel.Travel.start(3, complete=False)
    model.sync(state)
    assert model.describe(state, {})[1][4, 2]["next.Event"] == 1
    state["player"]["deck"] = []
    model.sync(state)
    assert "next.Event" not in model.describe(state, {})[1][4, 2]


def test_public_map_before_first_choice_and_graph_validation():
    state = frame()
    subject = dict(context=state["context"], decision="event", player=state["player"])
    model = travel.Travel(1)
    assert model.describe(subject, {})[0]["travel.map_known"] == 0
    model.sync(subject, dict(type="map", rows=state["map_rows"], context=subject["context"]))
    assert model.describe(subject, {})[0]["path.paths"] == 3
    with pytest.raises(ValueError):
        paths.read([[node(1, 0, "Shop", (1, 0))]])
    with pytest.raises(ValueError):
        paths.read([[node(1, 0, "Shop", (2, 0))]])
    graph, _ = paths.read([[node(0, 0, "Ancient")], *layout()])
    assert paths.table(graph).next((0, 0), 0) == (((1, 0), 0), ((1, 1), 0))


def test_cached_topology_never_aliases_mutable_public_values():
    rows = layout()
    graph, _ = paths.read(rows)
    model = paths.table(graph)
    point = (1, 0)
    roots = model.next(None, 0)
    profile = model.visit(point, 0)
    ctx, branches = model.rows_from(roots, 0)
    rows[0][0]["type"] = "RestSite"
    ctx["paths"] = -1
    branches[point].clear()
    for data in (model.nodes, model.rows, profile.counts, profile.profiles, profile.depth):
        with pytest.raises(TypeError):
            data["unrelated"] = None
    again, branches = paths.table(graph).rows_from(roots, 0)
    assert again["paths"] == 3 and branches[point]["forced_elite"] == 1
    assert model.nodes[point][0] == "Monster"


def test_map_rejects_duplicate_contradictory_and_stale_points():
    a = node(1, 0, "RestSite")
    b = node(1, 1, "Shop")
    first = node(2, 0, "Boss")
    for rows, boss, choices in (
        ([[a, a]], None, ()),
        ([[dict(a, current=True), dict(b, current=True)]], None, ()),
        ([[a]], dict(a, type="Boss"), ()),
        ([[a]], None, (dict(a, type="Shop"),)),
        ([[node(3, 0, "Shop")]], first, ()),
        ([[node(1, 0, "Boss", (2, 0))], [node(2, 0, "Shop")]], None, ()),
    ):
        with pytest.raises(ValueError):
            paths.read(rows, boss, choices, second_boss=True)
    model, _, _ = summarize(frame())
    with pytest.raises(ValueError, match="Selected point"):
        model.advance(frame()["player"], (1, 0), "Shop", "Shop")
    assert model.current is None and model.opening


def test_public_second_boss_and_current_boss_follow_host_without_extra_commands():
    rows = [[node(1, 3, "RestSite", (2, 3))]]
    state = frame(rows, relics=[dict(id="RELIC.WINGED_BOOTS", counter=3)])
    state["map_boss"] = dict(type="Boss", row=2, col=3)
    _, ctx, _ = summarize(state)
    assert ctx["path.Boss.max"] == 1
    state["context"].update(act=3, act_name="Glory", second_boss_id="THE_KIN_BOSS")
    pristine = deepcopy(state)
    model, ctx, actions = summarize(state)
    assert state == pristine and set(actions) == {(1, 3)}
    assert ctx["path.Boss.min"] == ctx["path.Boss.max"] == 2
    assert ctx["path.fight_including_boss.max"] == 2 and ctx["path.fight.max"] == 0
    assert ctx["path.Boss.at.2"] == ctx["path.Boss.at.3"] == 1
    assert ctx["path.steps.min"] == 3 and ctx["path.jumps.max"] == 0
    model.advance(state["player"], (2, 3), "Boss", "Boss")
    nested = dict(decision="card_reward", context=state["context"], player=state["player"])
    ctx, branches = model.describe(nested, {})
    assert ctx["path.Boss.max"] == ctx["travel.options"] == 1
    assert branches[3, 3]["next.Boss"] == 1 and branches[3, 3]["travel.spend_boot"] == 0
    explicit = paths.read([[node(1, 3, "Boss", (2, 3))], [node(2, 3, "Boss")]])[0]
    assert paths.table(explicit).visit((1, 3), 0).counts["Boss"] == (2, 2)


def test_incomplete_branch_does_not_invent_guarantees_or_shop_adjacency():
    state = frame()
    state["map_rows"][0][1]["children"] = []
    model, ctx, actions = summarize(state)
    assert "path.forced_elite" not in ctx and ctx["travel.options"] == 2
    assert actions[1, 0]["path.forced_elite"] == 1
    assert "path.paths" not in actions[1, 1] and "next.Shop" not in actions[1, 1]
    assert actions[1, 1]["next.Elite"] == 0
    model.advance(state["player"], (1, 1), "Unknown", "Event")
    assert model.memory.odds is None
    state = frame()
    state["map_rows"][2][0]["children"] = []
    _, ctx, actions = summarize(state)
    assert "path.paths" not in ctx and "path.paths" not in actions[1, 0]
    assert actions[1, 0]["next.Monster"] == 1 and actions[1, 1]["path.paths"] == 1


def test_dowsing_partial_and_mixed_counters_do_not_promise_future_monsters():
    fresh = dict(id="CARD.DOWSING")
    known = dict(fresh, stats={"Rooms": 1})
    state = frame(deck=[fresh])
    model = travel.Travel.start(1, complete=False)
    model.sync(state)
    assert model.dowsing is None
    model, ctx, _ = summarize(state)
    assert ctx["travel.questions_to_dowsing"] == 4
    model.advance(state["player"], (1, 1), "Unknown", "Event")
    model.sync(state)
    assert model.dowsing == 3
    state["player"]["deck"] = [known, fresh]
    model.sync(state)
    assert model.dowsing == 1
    model.advance(state["player"], (1, 1), "Unknown", "Treasure")
    state["player"]["deck"] = [fresh]
    model.sync(state)
    ctx, actions = model.describe(state, {})
    assert "travel.questions_to_dowsing" not in ctx and "next.Monster" not in actions[1, 1]
    state["player"]["relics"] = [dict(id="RELIC.JUZU_BRACELET")]
    assert model.describe(state, {})[1][1, 1]["next.Monster"] == 0


def test_missing_inventory_preserves_only_defensible_exclusions():
    state = frame()
    state["player"].pop("relics")
    model, ctx, actions = summarize(state)
    row = actions[1, 1]
    assert row["next.Shop"] == row["next.Elite"] == 0
    assert "next.Event" not in row and "next.Monster" not in row
    assert (
        not {"travel.event_only", "travel.no_monster", "travel.bath_ready", "path.paths"}
        & ctx.keys()
    )
    assert "next.max.Monster" not in ctx and ctx["next.max.Elite"] == 0
    state["player"]["relics"] = [dict(id="RELIC.JUZU_BRACELET")]
    state["player"].pop("deck")
    model.sync(state)
    ctx, actions = model.describe(state, {})
    assert "travel.questions_to_dowsing" not in ctx
    assert actions[1, 1]["next.Monster"] == 0
    model = travel.Travel.start(3, complete=False)
    model.sync(state)
    ctx, actions = model.describe(state, {})
    assert "travel.event_only" not in ctx and "next.Event" not in actions[1, 1]
    assert actions[1, 1]["next.Monster"] == actions[1, 1]["next.Shop"] == 0


def test_visible_layout_cursor_partial_opening_and_unknown_boot_budget():
    state = frame()
    subject = dict(context=state["context"], decision="event_choice", player=state["player"])
    layout = dict(type="map", rows=state["map_rows"], context=subject["context"])
    model = travel.Travel.start(1, complete=False)
    model.sync(subject, layout)
    assert model.describe(subject, {})[0]["path.paths"] == 3
    layout["current_coord"] = {"row": 1, "col": 0}
    model.sync(subject, layout)
    assert model.describe(subject, {})[0]["path.paths"] == 2
    subject["player"]["relics"] = [dict(id="RELIC.WINGED_BOOTS")]
    ctx, actions = model.describe(subject, {})
    assert not actions and "travel.options" not in ctx and "next.max.Monster" not in ctx
    assert "travel.boots" not in ctx and "path.paths" not in ctx
    layout["rows"][0][1]["current"] = True
    with pytest.raises(ValueError, match="Inconsistent"):
        model.sync(subject, layout)


def test_random_paths_against_exhaustive_enumeration():
    rng = random.Random(423)
    for _ in range(18):
        matrix = [
            [
                node(
                    i,
                    j,
                    rng.choice(["Monster", "Shop", "Elite", "Unknown", "RestSite"]),
                    *((i + 1, k) for k in rng.sample(range(2), rng.randint(1, 2))),
                )
                for j in range(2)
            ]
            for i in range(1, 5)
        ]
        matrix += [[node(5, j, "Elite", (6, 0)) for j in range(2)], [node(6, 0, "Boss")]]
        graph = paths.table(paths.read(matrix)[0])
        for charges in (0, 1, 2):
            records = []
            for sequence in product(range(2), repeat=5):
                route = [(i + 1, c) for i, c in enumerate(sequence)] + [(6, 0)]
                jumps = sum(b not in graph.nodes[a][1] for a, b in zip(route, route[1:]))
                if jumps <= charges:
                    records.append(([graph.nodes[n][0] for n in route], jumps))
            ctx, _ = graph.rows_from((((1, 0), 0), ((1, 1), 0)), charges)
            assert ctx["paths"] == len(records)
            assert ctx["jumps.max"] == max(k for _, k in records)
            for name in ("Shop", "Elite", "Monster", "RestSite"):
                assert ctx[name + ".min"] == min(v.count(name) for v, _ in records)
                assert ctx[name + ".max"] == max(v.count(name) for v, _ in records)
            pairs = set()
            sides = []
            by_group = {}
            for v, _ in records:
                first = v.index("Elite")
                post = v[first + 1 :]
                pre = v[:first]
                post = post[: post.index("Elite")] if "Elite" in post else post
                sides.append((pre.count("RestSite"), post.count("RestSite")))
                n = v.count("Elite")
                group = str(n) if n < 3 else "3plus"
                for ready in (False, True):
                    armed = ready
                    missing = 0
                    for kind in v:
                        if kind == "RestSite":
                            armed = True
                        elif kind == "Elite":
                            missing += int(not armed)
                            armed = False
                    by_group.setdefault((group, ready), []).append(missing)
                pairs.add(
                    tuple(
                        paths.FLAGS[int("Shop" in seq) + 2 * int("RestSite" in seq)]
                        for seq in (pre, post)
                    )
                )
            assert pairs == {
                (a, b) for a in paths.FLAGS for b in paths.FLAGS if ctx[f"joint.{a}.{b}"]
            }
            for i, key in enumerate(("before_elite", "after_elite")):
                assert ctx["max_rests_" + key] == max(pair[i] for pair in sides)
                assert ctx["rest_forced_" + key] == all(pair[i] for pair in sides)
            for (group, ready), missed in by_group.items():
                key = "min_uncovered" + ("_with_previous" if ready else "")
                assert ctx[f"with_elites.{group}.{key}"] == min(missed)


def test_rest_and_boss_healing_and_real_smith_budget_on_one_branch():
    rows = [
        [node(i, 0, k, (i + 1, 0))]
        for i, k in enumerate(("RestSite", "RestSite", "Elite", "RestSite", "Elite"), start=1)
    ]
    rows.append([node(6, 0, "Boss")])
    state = frame(
        rows,
        deck=[dict(id="CARD.DINGY_DAGGER")] * 5,
        max_hp=71,
        hp=32,
        potion_slots=[-1, 0],
        relics=[
            dict(id="RELIC." + k)
            for k in ("BLOOD_VIAL", "PANTOGRAPH", "REGAL_PILLOW", "ETERNAL_FEATHER")
        ],
    )
    model, _, _ = summarize(state)
    ctx, actions = model.describe(state, {}, 10)
    row = actions[1, 0]
    assert ctx["travel.potion_capacity"] == 2 and ctx["travel.empty_slots"] == 1
    assert row["path.boss_heal_if_now"] == 27 and row["path.feather_if_now"] == 3
    assert row["path.heal_if_now"] == 36 and row["path.max_single_upgrades"] == 3
    assert row["path.smiths_with_heal"] == 2 and row["path.smiths_and_heal_before_elite"] == 1
    assert row["path.smiths_before_elite"] == 2 and row["path.smiths_after_elite"] == 1
    assert "path.smiths_avoiding_elites" not in row
    state["player"]["relics"].append(dict(id="RELIC.MINIATURE_TENT"))
    assert model.describe(state, {}, 10)[0]["path.smiths_and_heal_before_elite"] == 2
    assert model.describe(state, {}, 0)[0]["path.smiths_before_elite"] == 0
