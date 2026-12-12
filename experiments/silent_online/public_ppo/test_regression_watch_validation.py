"""Fixed-grid RL-04 validation. No access to private histories or the simulator."""

import json

import pytest

import regression_watch as watch
import regression_watch_archive as archive
import regression_watch_validation as valid


def blocks(wins):
    return [(128*i, 5000, 4000, 3000, 2000, 1000, w, 0) for i, w in enumerate(wins)]


def test_segment_prefix_and_ambiguous_starts(tmp_path):
    p = tmp_path / "metrics-7-a.jsonl"
    p.write_bytes(b'{"version":7}\n{"version":8}\n{"version":9}\n')
    assert [r["version"] for r in archive.prefix(p.read_bytes(), 7, 9)] == [7, 8]
    with pytest.raises(ValueError, match="Unordered"):
        list(archive.prefix(b'{"version":8}\n{"version":7}\n', 7, 9))
    (tmp_path / "metrics-7-b.jsonl").write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match="Ambiguous"):
        list(archive.segments(tmp_path, 7, 9))


def cap():
    return dict(seed="TIME1129_TRAIN_0000000", source="TIME1129_TRAIN_0000000", version=0,
                status="step_limit", steps=3000, act=3, a1=True, a2=True, floors=[17, 16, 15],
                act_floor=15, start_floor=1, win=False)


@pytest.mark.parametrize("bad", [dict(win=True), dict(steps=2999), dict(status="truncated"),
                                 dict(replayed=True), dict(source="practice"), dict(a2=False)])
def test_bad_fresh_receipt(bad):
    assert archive.counts(cap()) == (1, 1, 1, 1, 0, 0, 1)
    with pytest.raises(ValueError):
        archive.counts(dict(cap(), **bad))


def test_training_reconciles_all_terminals_and_excludes_practice(tmp_path, monkeypatch):
    monkeypatch.setitem(archive.COHORTS, 12, (0, 32, ()))
    path = tmp_path / "metrics-0-a.jsonl"
    metrics = [dict(version=i, unique=2, combat_decisions=1, macro_decisions=1, terminal=int(i == 0))
               for i in range(32)]
    path.write_text("".join(json.dumps(m)+"\n" for m in metrics))
    ep = tmp_path / "episodes-0-a.jsonl"
    replay = dict(cap(), status="terminal", replayed=True, replay_kind="seed")
    rows = [cap(), replay, dict(cap(), status="host_error")]
    ep.write_text("".join(json.dumps(e)+"\n" for e in rows))
    source = archive.Sources(tmp_path)
    run = archive.training(source, 12, tmp_path, set())
    assert run["quarters"] == [[0, 1, 1, 1, 1, 0, 0, 1]]
    assert run["excluded"] == {"seed_terminal": 1, "host_error": 1}
    with pytest.raises(ValueError, match="repeated training seed"):
        archive.training(source, 12, tmp_path, {cap()["seed"]})
    ep.write_text(json.dumps(cap()))
    with pytest.raises(ValueError, match="Unreconciled"):
        archive.training(source, 12, tmp_path, set())


def test_grid_uses_absolute_starts_preserves_prefix_and_drops_partial_edges():
    rows = [[32*i, 500, 300, 200, 150, 100, i, 0] for i in range(1, 13)]
    run = dict(start=7, stop=416, quarters=rows)
    primary = valid.blocks(run, 0)
    assert [r[0] for r in primary] == [128, 256]
    assert [r[6] for r in primary] == [22, 38]
    assert [r[0] for r in valid.blocks(run, 32)] == [32, 160, 288]
    assert valid.blocks(dict(run, stop=401, quarters=rows[:-1]), 0) == primary
    with pytest.raises(ValueError):
        valid.blocks(dict(run, quarters=rows[1:]), 0)
    rows[-1][6] = 101
    with pytest.raises(ValueError):
        valid.blocks(run, 0)


def test_simple_is_immediate_and_recovery_is_disjoint():
    rows = blocks([600]*8 + [550]*2 + [575]*2 + [600]*2)
    assert [r["event"] for r in valid.simple(rows)] == ["alert", "ongoing", "recovered"]
    assert watch.confirmations(watch.monitor(rows, watch.WIN)) == []
    assert valid.simple(rows[:10]) == valid.simple(rows)[:1]
    assert [r["event"] for r in valid.simple(rows[:10]+rows[11:])] == ["alert"]


def test_first_crossing_must_begin_inside_interval_to_credit_lead():
    rows = blocks([500]*8+[350]*4)
    trace = watch.monitor(rows, watch.WIN)["trace"]
    assert valid.score(trace, 1024, 1792, "frozen")["first_lead"] == 256
    assert valid.score(trace, 1025, 1792, "frozen") == dict(
        tests=2, looks=2, alerts=[1536], first_lead=None)
    assert valid.score(trace, 1024, 1536, "frozen")["first_lead"] == 0
    assert valid.score(valid.simple(rows), 1024, 1792, "simple")["first_lead"] == 512


def test_paired_outcomes_are_keyed_and_incomplete_pairs_are_quarantined():
    old = {i: i < 10 for i in range(192)}
    new = {i: False for i in reversed(range(192))}
    pair = archive.paired_counts(old, new)
    assert valid.label(pair) == dict(label="verified_decline", p_loss=1/1024)
    assert valid.classify(8, 0) == "unresolved"
    assert valid.classify(9, 0) == "verified_decline"
    assert valid.classify(4, 4) == "control"
    new[0] = None
    status = valid.label(archive.paired_counts(old, new))
    assert status["label"] == "incomplete"
    assert [r["delta_wins"] for r in status["best_worst"]] == [-9, -10]
    with pytest.raises(ValueError):
        valid.label(dict(pair, lost=9))


def test_resampling_never_bridges_periods_or_sparse_blocks():
    rows = blocks([500]*60)
    labels = [dict(start=0, end=128*20, label="control"),
              dict(start=128*20, end=128*40, label="control"),
              dict(start=128*40, end=128*60, label="unresolved")]
    rows[10] = (1280, 400, 200, 100, 50, 20, 1, 0)
    assert list(valid.dense_controls(rows, labels)) == [rows[20:40]]
    sparse = blocks([5]*19)
    changed = valid.injection(sparse)
    assert changed[:8] == sparse[:8] and changed[8][6] == 0
    assert valid.resample([sparse], 2, 1)["frozen"]["scored_injected"] == 0
    result = valid.resample([blocks([500]*19)], 4, 42)
    assert result["actual_drop"] == .02
    for m in valid.METHODS:
        assert result[m]["any_control"] == 0
        assert result[m]["by_512"] == watch.DRAWS


def test_decision_requires_every_grid_and_eligible_denominators():
    control = dict(frozen=dict(looks=1, alerts=0), simple=dict(looks=1, alerts=1))
    totals = {str(o): dict(control=control, verified_decline=dict(frozen=dict(periods=1, early=1)))
              for o in valid.OFFSETS}
    path = dict(draws=256, frozen=dict(scored_control=256, any_control=25))
    runs = {"fixture": dict(paths=[path])}
    assert all(valid.gates(totals, runs).values())
    path["frozen"]["any_control"] = 26
    assert not valid.gates(totals, runs)["resampling"]
    totals["32"]["verified_decline"]["frozen"]["early"] = 0
    assert not valid.gates(totals, runs)["early_on_all_grids"]


def test_archive_reproduces_report_and_zero_coverage_is_not_a_pass():
    report = valid.report()
    assert report == valid.archived(valid.REPORT)
    assert report["family"] == 16
    assert report["recommend_read_only_trial"] is False
    assert report["checks"]["eligible_controls"] is False
    assert report["checks"]["no_possible_false_alarms"] is None
    assert report["checks"]["resampling"] is None
    assert report["checks"]["early_on_all_grids"] is None
    assert sum(g["frozen"]["tests"] for g in report["totals"]["0"].values()) == 730
    for periods in report["totals"].values():
        assert all(g[m]["looks"] == 0 for g in periods.values() for m in valid.METHODS)
    design = report["design_case_only"]
    assert design["alerts"] == dict(frozen=[20698], simple=[19930, 20442])
    assert [r["frozen"]["any_control"] for r in design["paths"]] == [9, 9]
