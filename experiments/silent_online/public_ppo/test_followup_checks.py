from copy import deepcopy
from types import SimpleNamespace

import pytest

from check_combat_branches import errors, outcome, ranking, snapshots, summarize
from check_route_sensitivity import variants
from policy_options import enable_smith_at_boundary


def test_smith_migration_requires_both_flags_and_rejects_other_protocol_changes(monkeypatch):
    old = dict(schema=13, host="test", layers=4)
    new = dict(old, commit_smith=True)
    monkeypatch.delenv("PUBLIC_COMMIT_SMITH_FROM", raising=False)
    assert not enable_smith_at_boundary(old, new, 50)
    monkeypatch.setenv("PUBLIC_COMMIT_SMITH_FROM", "50")
    assert enable_smith_at_boundary(old, new, 50)
    assert not enable_smith_at_boundary(new, new, 100)
    for source, target, gen in [(old, new, 51), (old, new, 0), (new, old, 50),
                                (old, dict(new, host="changed"), 50), (old, dict(new, no_type_prior=True), 50),
                                (dict(old, schema=12), dict(new, schema=12), 50),
                                (dict(old, direct_smith=True), dict(new, direct_smith=True), 50)]:
        with pytest.raises(ValueError):
            enable_smith_at_boundary(source, target, gen)


@pytest.mark.parametrize("origin", ["", "19926"])
def test_smith_migration_cannot_authorize_or_block_an_unrelated_runtime_upgrade(monkeypatch, origin):
    original = dict(schema=13, host="fast14", commit_smith=True)
    target = dict(original, host="fast16")
    monkeypatch.setenv("PUBLIC_COMMIT_SMITH_FROM", origin)
    assert not enable_smith_at_boundary(original, target, 20122)
    if not origin:
        assert not enable_smith_at_boundary(dict(schema=13, host="fast14"), original, 19926)


def test_snapshot_replays_the_latest_matching_prefix_and_pins_the_actual_lane_digest():
    move = dict(action="select_map_node")
    spec = dict(seed="x")
    game = dict(continue_save="mock", commands=[move], specification=spec, expected_digest="entry")
    lane = dict(ep={"replay_candidate": {"game": game}},
                fork=dict(history=[move, {"old": True}, move, {"new": True}],
                          expected_digest="later", specification=spec),
                history=[], macro={}, previous=None, selected=[], cursor=0)
    boundary = dict(actors=[dict(lanes=[None, lane, lane])])
    before = deepcopy(boundary)
    first, second = snapshots(boundary)
    assert first == ("entry", game)
    assert second[0] == "later" and second[1]["expected_digest"] == "later"
    assert second[1]["commands"] == [move, {"new": True}]
    assert boundary == before


def test_next_turn_censoring_and_explicit_death():
    def observe(phase, **fields):
        return outcome(SimpleNamespace(phase=phase, _state=fields), 1)
    assert observe("card_select") == ("card_select", None)
    assert observe("game_over", victory=True) == ("game_over", None)
    assert observe("game_over", victory=False) == ("death", 0)
    assert observe("combat_play", round=2, player=dict(hp=12)) == ("next_turn", 12)
    assert observe("combat_play", round=1, player=dict(hp=17)) == ("combat_play", None)


def test_combat_metrics_do_not_count_missing_predictions_as_matches_or_hide_omissions():
    row = dict(kind="play_card", uncertain=False, status="next_turn", hp=6, predicted=6)
    rows = [row, dict(row, hp=0), dict(row, predicted=None), dict(row, hp=None)]
    assert errors(rows, "hp", "predicted") == dict(n=2, exact=1, total_error=6, worst=6)
    result = summarize([dict(actions=rows), dict(skipped="digest_mismatch")])
    assert result["boards"] == 1 and result["skipped"]["digest_mismatch"] == 1
    r = result["actions"]["play_card"]
    assert (r["total"], r["coverage"], r["hp"]["n"], r["death_mismatch"]) == (4, 3, 2, 1)


def test_map_probe_keeps_current_choices_fixed_and_changes_relative_costs():
    def node(row, col, kind):
        return dict(row=row, col=col, type=kind, children=[dict(row=row+1, col=col)])
    rows = [[node(1, 0, "Monster"), node(1, 1, "Unknown")],
            [node(2, 0, "Unknown"), node(2, 1, "Monster")],
            [node(3, 0, "Elite"), node(3, 1, "Elite")]]
    state = dict(choices=rows[0], map_rows=rows)
    original = deepcopy(state)
    ((new, before, after),) = variants(state)
    assert state == original and new["choices"] == state["choices"]
    assert before == [1, 1] and after == [2, 0]
    assert [n["type"] for n in new["map_rows"][1]] == ["Monster", "Unknown"]


def test_hp_ranking_separates_ties_and_reversals_and_skips_unobservable_outcomes():
    rows = [dict(hp=h, predicted=p) for h, p in ((5, 6), (7, 6), (6, 4), (None, 12), (9, None))]
    result = ranking([dict(actions=rows), dict(actions=[rows[0], rows[0]])])
    assert result == dict(boards=2, informative=1, best_in_tie=1, all_tied_best=0,
                          worst_tie_loss_total=2, reversed=1, correct=1, tie=1, better_unscored=1)
