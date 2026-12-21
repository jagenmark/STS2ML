"""Clock pairing and role-preserving exchange limits in the private crossover."""

import pytest

from ..perf14_results import balance, best_swap, clean_blocks, other_python, paired, swap_gain


def receipt(times):
    return dict(
        start_ns=0,
        end_ns=int((max(times) + 1) * 1e9),
        receipts={
            str(i): dict(
                received_ns=int(t * 1e9),
                panel_ns=int((max(times) + 0.5) * 1e9),
                lanes=dict.fromkeys(map(str, range(i, 24, 8))),
            )
            for i, t in enumerate(times)
        },
    )


def test_role_ceiling_and_learner_overlap():
    inputs = receipt([10] * 6 + [13, 15])
    result = balance(inputs, dict(c=16, l=6))
    assert result["last"] == 7
    assert result["same_role_s"] == pytest.approx(1)
    assert result["all_equal_s"] == pytest.approx(4)
    assert result["fresh_gap_s"] == pytest.approx(4)
    assert balance(inputs, dict(c=16, l=15.8))["same_role_s"] == pytest.approx(0.2)
    assert balance(inputs, dict(c=16, l=17))["all_equal_s"] == 0


def test_indivisible_lane_exchange_pins_ticket_owners():
    row = dict(arrival_s=[12.0] + [9.0] * 6 + [11.0], c=13.0, l=11.0)
    cpu = [5.0] + [2.0] * 7 + [3.0] + [2.0] * 15
    with pytest.raises(ValueError):
        swap_gain(row, cpu, (0, 9))
    pair, gain = best_swap(row, cpu)
    assert pair[0] >= 6 and pair[1] >= 6
    assert gain == 1.0
    assert best_swap(dict(row, l=15.0), cpu) == (None, 0.0)
    assert swap_gain(row, cpu, (8, 15)) == 0.0
    assert swap_gain(row, [2.0] * 9 + [3.0] + [2.0] * 14, (8, 9)) == -1.0


@pytest.mark.parametrize("n", [4, 7, 8, 9, 10, 11, 12])
def test_pairing_uses_wall_time_and_separate_collection(n):
    blocks = [dict(A=dict(d=38 + i, c=37 + i), B=dict(d=36 + i, c=34 + i)) for i in range(n)]
    stats = paired(blocks, "A", "B")
    assert stats["saved_s"] == 2
    assert stats["collector_saved_s"] == 3
    assert stats["positive"] == n
    assert stats["paired_interval_s"] == [2, 2]
    assert stats["throughput_change"] == pytest.approx(2 / (36 + (n - 1) / 2))
    with pytest.raises(ValueError):
        paired(blocks[:3], "A", "B")


def test_external_work_is_bracketed_and_charged_once():
    origin = dict(unix_s=1000, qpc_s=100)
    samples = [
        dict(unix_ms=(1000 + t) * 1000, processes=[dict(pid=1, cpu=t)] if t < 3 else [])
        for t in range(5)
    ]
    assert other_python(samples, origin, 101.2, 102.2) == dict(
        samples=3, present=2, peak=1, observed_cpu_s=1, max_gap_s=1
    )
    assert other_python(samples, origin, 103, 104)["present"] == 0
    with pytest.raises(ValueError, match="Incomplete contention trace"):
        other_python(samples, origin, 103, 105)


def test_contended_generation_removes_whole_four_way_block():
    rows = [dict(version=i, other_python=dict(present=int(i == 6))) for i in range(12)]
    assert clean_blocks(rows) == rows[:4] + rows[8:]
    with pytest.raises(ValueError, match="Incomplete crossover block"):
        clean_blocks(rows[:-1])
