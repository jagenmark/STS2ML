"""Pure timing arithmetic, including a change of bottleneck within one window."""

import json

import pytest

from ..collection_model import ROWS, baseline, predict
from ..collection_report import combined, saving


@pytest.fixture
def run():
    rows = [
        dict(
            version=i,
            rows=ROWS,
            steps=24,
            micro=512,
            target=1024,
            epochs=2,
            nonfinite=0,
            loss=0.25,
            lag=int(i >= 4),
            critic_only=i <= 2,
            overlap=3 <= i < 6,
            gap=dict(gap_seed_rows=4000, gap_explore_rows=20576, human_rows=100),
            practice=20000,
            seed_replay=4000,
            fresh=ROWS - 24000,
            shard_bytes=340000000,
            stage_and_target_s=2,
        )
        for i in range(1, 7)
    ]
    rows[3].update(start_time=100, collect_s=17, next_collect_s=10, learner_s=4, learner_last=False)
    rows[4].update(start_time=111, collect_s=10, next_collect_s=3, learner_s=8, learner_last=True)
    rows[5].update(start_time=120, collect_s=3)
    return dict(shape=[4, 256, 768], updates=rows)


def test_measured_concurrency_and_ceiling(run):
    b = baseline(run)
    json.dumps(b, allow_nan=False)
    assert [r["version"] for r in b["intervals"]] == [4, 5]
    assert b["decisions_s"] == ROWS / 10
    assert (b["p50_s"], b["p95_s"]) == (10, 10.9)
    assert b["exposed_collect_s"] == 3
    assert b["fixed_s"] == 1
    assert b["learner_only_decisions_s"] == ROWS / 6
    assert b["ceiling_decisions_s"] == ROWS / 7
    assert [s["collection_factor"] for s in b["scenarios"]] == [1.25, 1.5, 2, 3]
    doubled = b["scenarios"][2]
    assert doubled["interval_s"] == 7.5
    assert doubled["learner_limited_count"] == 1
    assert doubled["speedup"] == 10 / 7.5
    assert b["scenarios"][-1]["decisions_s"] == b["ceiling_decisions_s"]
    assert predict(b["intervals"])["speedup"] == 1
    assert predict(b["intervals"], learner_saved_s=1)["saved_s"] == 0.5


@pytest.mark.parametrize(
    "changes",
    [
        dict(lag=0),
        dict(overlap=False),
        dict(micro=256),
        dict(nonfinite=1),
        dict(loss=float("nan")),
        dict(next_collect_s=17),
        dict(start_time=float("inf")),
        dict(learner_s=12),
        dict(gap=dict(gap_explore_rows=24576)),
        dict(practice=24000, fresh=ROWS - 28000),
    ],
)
def test_reject_incomparable_work(run, changes):
    run["updates"][3].update(changes)
    with pytest.raises(ValueError):
        baseline(run)


def test_single_interval_and_invalid_scenarios(run):
    run["updates"].pop()
    b = baseline(run)
    assert b["p95_s"] == 11
    for factor, saved in [(0, 0), (float("nan"), 0), (1, 4), (1, -1)]:
        with pytest.raises(ValueError):
            predict(b["intervals"], factor, saved)


def test_exposed_work_can_switch_the_last_group():
    def worker(arrival, wall, cpu, hidden):
        return dict(
            arrival_ns=arrival,
            self_ns=dict(stage=wall),
            self_cpu_ns=dict(stage=cpu),
            before_stall_ns=dict(stage=hidden),
        )

    workers = [worker(100, 50, 40, 10), worker(90, 2, 2, 0)]
    # First worker saves 16, second saves 1, so the second now gates collection.
    assert saving(workers, ["stage"], 0.5) == 11
    assert saving(workers, ["stage"], 0.5, waits=True) == 5
    assert saving(workers, ["stage"], 1, sensitivity=True) == 12
    assert saving(workers, ["missing"], 1) == 0


def test_joint_savings_are_computed_before_the_worker_maximum(run):
    workers = [
        dict(
            arrival_ns=100,
            self_ns={key: 20},
            self_cpu_ns={key: 20},
            before_stall_ns={},
        )
        for key in ("other_post", "combat_projection")
    ]
    # Neither edit alone can improve a tie. Combined, each worker saves ten.
    assert saving(workers, ["other_post"], 0.5) == 0
    result = combined(baseline(run), [workers], 100)["combat_projection"]
    assert result["central"]["collection_factor"] == pytest.approx(100 / 90)
    assert result["half"]["collection_factor"] == pytest.approx(100 / 95)
