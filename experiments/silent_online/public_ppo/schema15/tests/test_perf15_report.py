"""Guard the critical-path model against summing simultaneous savings."""

import pytest

from ..perf15_report import (
    adjust_shares,
    exposure,
    other_cpu,
    reference_cost,
    stage,
    staging,
    wait_budget,
)
from ..perf15_actor import MATRICES, PHASES, sizes


def test_recompute_both_maxima():
    interval = dict(d=10.2, c=10, l=9.8, arrival_s=[9.7, 9.2] + [8] * 6)
    assert exposure([interval], [0, 3] + [0] * 6)["training_saved_s"] == 0
    moved = exposure([interval], [2] + [0] * 7)
    assert moved["collector_s"] == pytest.approx(9.5)
    assert moved["training_saved_s"] == pytest.approx(0.2)
    assert moved["training_factor"] == pytest.approx(10.2 / 10)
    with pytest.raises(ValueError):
        exposure([interval], [-1] * 8)


def test_dont_sell_work_before_a_blocking_wait():
    row = dict(
        self_ns=dict(decode=200),
        self_cpu_ns=dict(decode=100),
        before_stall_ns=dict(decode=150),
        calls=dict(decode=1),
    )
    part = stage(row, "decode")
    assert part["cpu"] == pytest.approx(1e-7)
    assert part["eligible"] == pytest.approx(2.5e-8)
    assert stage(row, "absent")["eligible"] == 0


def test_actor_savings_capped_once_per_score_and_by_cpu():
    row = dict(
        inference_ns=3_000_000,
        actor_cpu_s=0.0015,
        calls=dict(score_wait=3),
        wait_10us={"0": 1, "10": 1, "120": 1},
        self_ns=dict(score_wait=1_300_000),
    )
    # A 250 us reduction can help the three drains by at most 0, 100 and 250 us.
    assert wait_budget(row, 0.5) == pytest.approx(0.00035)
    row["calls"]["score_wait"] = 2
    with pytest.raises(ValueError):
        wait_budget(row, 0.5)


def test_cpu_samples_clipped_to_concurrent_window():
    trace = [{"clock": t, "processes": [dict(pid=3, cpu=t * 0.8)]} for t in (0, 5, 10)]
    assert other_cpu(trace, 4, 8) == pytest.approx(0.8)
    assert other_cpu(trace, 4, 11) is None
    assert other_cpu(trace[1:], 4, 8) is None
    trace[1]["processes"] = []
    assert other_cpu(trace, 4, 8) == 0


def test_no_actor_reweighting_for_identical_workload():
    shapes = {"150,13,22,6,9": 2, "50,2,7,10,1": 1}
    prices = {k: list(range(1, 13)) for k in MATRICES}
    hist = sizes(shapes)[0]
    ledger = dict(
        shapes=hist, panel_cycles=prices, scored=3, shares={k: 1 / len(PHASES) for k in PHASES}
    )
    shares, scale = adjust_shares(ledger, shapes)
    assert scale == pytest.approx(1)
    assert shares == pytest.approx(ledger["shares"])


def test_wire_references_exclude_inline_rows_and_first_definitions():
    worker = dict(
        wire=dict(deck=dict(hit=3, definition=1, inline=5)),
        clone=dict(times=dict(clone=dict(calls=4, cpu_ns=1000000000))),
    )
    assert reference_cost(worker) == 0.75
    worker["wire"]["deck"]["hit"] = 4
    with pytest.raises(ValueError):
        reference_cost(worker)


def test_native_savings_are_weighted_by_repeated_rows():
    worker = dict(
        totals=dict(
            scores=2,
            board_roots=3,
            parts_miss=2,
            parts_hit=1,
            csr_miss=2,
            csr_hit=1,
            large_rows=300,
            large_pool_rows=300,
            cycles=1000,
            validate_cycles=50,
            large_pool_csr_cycles=110,
            large_pool_parts_cycles=190,
            cold_clock_cycles=0,
        ),
        large={"deck_pool": dict(roots=2, rows=300, repeated=100)},
    )
    run = dict(workers=[worker] * 8, native="x")
    assert staging(run, "x")["pool_repeat_fraction"] == pytest.approx(0.1)
    worker["totals"]["parts_miss"] = 0
    with pytest.raises(ValueError):
        staging(run, "x")
