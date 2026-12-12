"""Public route distinctions, wire invariants and an opt-in CPU host smoke test."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

import schema13_features as wire
from map_context import augment, relevant, summarize
from schema10_features import ADDRESS, HEADER, map_routes


def point(row, col=0):
    return dict(row=row, col=col)


def node(row, kind, *children, col=0):
    return dict(point(row, col), type=kind, children=list(children))


def layout(before="Unknown", after="Monster"):
    return dict(rows=[[node(1, "Monster", point(2))], [node(2, before, point(3))],
                      [node(3, "Elite", point(4))], [node(4, after, point(5))]],
                boss=node(5, "Boss"), current_coord=point(0))


def view(phase="map_select", **extra):
    return dict(decision=phase, context={"act": 1}, choices=[node(1, "Monster")], **extra)


def encoded(phase="map_select"):
    history = wire.record("history/end_turn", dict(age=2))
    board = HEADER.pack(0, 1, 1) + b"\x01\x00" + history + wire.record(f"phase/{phase}", {})
    action = ADDRESS.pack(-1, -1) + wire.record("action/select_map_node", point(1))
    return board, [action], np.array([-.12], np.float32), None


def test_before_elite_collision_is_resolved_for_board_and_choice():
    original, swapped = layout(), layout("Monster", "Unknown")
    legacy = [map_routes(dict(view(), map_rows=m["rows"], map_boss=m["boss"])) for m in (original, swapped)]
    assert legacy[0] == legacy[1]
    row = encoded()
    legal = [SimpleNamespace(kind="select_map_node", args=point(1))]
    a, b = [augment(row, view(), legal, m) for m in (original, swapped)]
    assert a[0] != b[0] and a[1] != b[1]
    assert a[1][0].startswith(row[1][0]) and a[2] is row[2] and a[3] is None
    _, lengths, history, board = wire.decode(a[0])
    assert lengths.tolist() == [1, 1, 1]
    assert history.tobytes() == wire.decode(row[0])[2].tobytes()
    assert board[1:]["ids"][:, 0].tolist() == [wire.ROLE_IDS["map_route"]] * 2
    assert a[1][0][len(row[1][0]):] == board[1:].tobytes()
    assert wire.collate([a, b])[4].sum() == 6
    assert summarize(view(), original)[1, 0][0]["room_Monster"] == 1
    assert summarize(view(), swapped)[1, 0][0]["room_Monster"] == 2


def test_merged_paths_and_elite_bypass_have_separate_bounds():
    graph = dict(rows=[
        [node(1, "Monster", point(2), point(2, 1), point(2, 2))],
        [node(2, "Shop", point(3)), node(2, "Monster", point(3), col=1),
         node(2, "Unknown", point(3, 1), col=2)],
        [node(3, "Elite", point(4)), node(3, "Monster", point(4), col=1)],
        [node(4, "RestSite", point(5))],
    ], boss=node(5, "Boss"))
    low, high = summarize(view(), graph)[1, 0]
    assert (low["paths_to_boss"], low["min_elites_on_path"], low["max_elites_on_path"]) == (3, 0, 1)
    assert (low["room_Monster"], high["room_Monster"]) == (1, 2)
    assert (low["room_Shop"], high["room_Shop"]) == (0, 1)
    assert high["room_Unknown"] == 0 and high["room_RestSite"] == 0
    assert high["distance_rest"] == 3 and low["distance_elite"] == 2
    graph["current_coord"] = point(2, 2)
    bypass = summarize(view("shop"), graph)[3, 1][0]
    assert "distance_elite" not in bypass
    assert bypass["room_Monster"] == bypass["room_RestSite"] == 1


def test_joint_options_resolve_mutually_exclusive_paths(monkeypatch):
    from policy_options import ACTIVE
    def graph(swap):
        return dict(rows=[
            [node(1, "Monster", point(2), point(2, 1))],
            [node(2, "Shop", point(3, swap)), node(2, "Monster", point(3, 1 - swap), col=1)],
            [node(3, "RestSite", point(4)), node(3, "Unknown", point(4), col=1)],
            [node(4, "Elite", point(5))],
            [node(5, "RestSite", point(6))],
        ], boss=node(6, "Boss"))

    together, apart = graph(0), graph(1)
    assert summarize(view(), together) == summarize(view(), apart)
    def combinations(layout):
        records = summarize(view(), layout, joint=True)[1, 0]
        return {(r["room_Shop"], r["room_RestSite"]): r["room_Monster"] for r in records[2:]}
    assert combinations(together) == {(0, 0): 2, (1, 1): 1}
    assert combinations(apart) == {(1, 0): 1, (0, 1): 2}
    monkeypatch.setitem(ACTIVE, "route_options", True)
    legal = [SimpleNamespace(kind="select_map_node", args=point(1))]
    a, b = [augment(encoded(), view(), legal, m) for m in (together, apart)]
    assert a[0] != b[0] and a[1] != b[1]
    assert wire.decode(a[0])[1].tolist() == [1] * 5
    assert wire.collate([a, b])[4].sum() == 10


def test_joint_minimum_after_facility_merge_excludes_elite_bypass():
    graph = dict(rows=[
        [node(1, "Shop", point(2), point(2, 1), point(2, 2))],
        [node(2, "Monster", point(3)), node(2, "Shop", point(3), col=1),
         node(2, "RestSite", point(3, 1), col=2)],
        [node(3, "Elite", point(4)), node(3, "Unknown", point(4), col=1)],
    ], boss=node(4, "Boss"))
    assert len(summarize(view(), graph, joint=True)[1, 0]) == 2
    graph["rows"][2][1]["type"] = "Elite"
    records = summarize(view(), graph, joint=True)[1, 0]
    assert [(r["room_RestSite"], r["room_Monster"]) for r in records[2:]] == [(0, 0), (1, 0)]


@pytest.mark.parametrize("phase", ["event_choice", "shop", "rest_site", "card_select", "card_reward", "bundle_select"])
def test_macro_inputs_keep_original_choices_and_only_follow_future_edges(phase):
    graph = layout()
    row = encoded(phase)
    result = augment(row, view(phase), [], graph)
    assert result[0] != row[0] and result[1] is row[1] and result[2] is row[2]
    graph["current_coord"] = point(2)
    graph["rows"][2][0]["enemy_id"] = "PRIVATE"
    graph["rows"][1][0]["type"] = "Monster"
    low = summarize(view(phase), graph)[3, 0][0]
    assert low["distance_elite"] == low["room_Monster"] == low["room_Unknown"] == 0
    assert augment(row, view(phase), [], graph)[0] == augment(
        row, view(phase), [], dict(layout(), current_coord=point(2)))[0]


def test_no_route_or_combat_is_a_noop():
    row = encoded()
    for state in (view("combat_play"), view("card_select", in_combat=True),
                  view("card_reward", combat_state={"round": 1}), view("game_over"), {"decision": "shop"}):
        assert not relevant(state)
        assert augment(row, state, [], layout()) is row
    for graph in (None, {}, dict(layout(), current_coord=None), dict(layout(), current_coord=point(5))):
        assert augment(row, view("shop"), [], graph) is row


def test_second_boss_and_ancient_are_allowed_outside_grid():
    for choice in (node(0, "Ancient"), node(6, "Boss")):
        state = dict(view(), choices=[choice])
        low, _ = summarize(state, layout())[choice["row"], 0]
        assert low["paths_to_boss"] == 1
        assert low["room_Monster"] == int(choice["type"] == "Ancient")


@pytest.mark.skipif(os.getenv("PUBLIC_MODEL_SCHEMA") != "13" or not os.getenv("PUBLIC_PATCH_RUNTIME"),
                    reason="Needs the Schema 13 CPU host")
def test_real_ancient_and_map_menu(tmp_path, monkeypatch):
    from rollout import Rollout
    game = Rollout(tmp_path / "host", act_list="seeded")
    try:
        game.reset("TIME1129_EVAL_0000000")
        for phase in ("event_choice", "map_select"):
            assert game.phase == phase
            digest = game._game._observation_digest()
            monkeypatch.delenv("PUBLIC_MAP_CONTEXT", raising=False)
            _, baseline = game.features()
            legal = list(game._pending[1])
            monkeypatch.setenv("PUBLIC_MAP_CONTEXT", "1")
            ticket, extended = game.features()
            assert digest == game._game._observation_digest()
            assert game._pending[1] == legal
            assert extended[0] != baseline[0]
            assert (extended[1] != baseline[1]) == (phase == "map_select")
            np.testing.assert_array_equal(extended[2], baseline[2])
            game.step(ticket, 0)
    finally:
        game.close()
