"""Prevent an arm assignment or denominator error in the paired comparison."""

import pytest

from ..perf16_benchmark import SCHEDULE
from ..perf16_report import compare, pairs, quiet_pairs


def test_assignment_matches_overlapping_generation():
    rows = [dict(version=i, arm=arm) for i, arm in enumerate(SCHEDULE) if i >= 4]
    blocks = pairs(rows)
    assert len(blocks) == 10
    assert sum(b["A"]["version"] < b["B"]["version"] for b in blocks) == 5
    with pytest.raises(ValueError):
        pairs(rows[1:])
    with pytest.raises(ValueError):
        pairs([rows[0], rows[3]])
    with pytest.raises(ValueError):
        pairs(rows[1:3])


def test_exclude_whole_pair_for_missing_or_contended_samples():
    rows = [
        dict(version=g, arm=arm, external_cores=value)
        for g, (arm, value) in enumerate(
            zip("ABBABA", (0.0, None, 0.1, 0.0, 0.101, 0.0), strict=True)
        )
    ]
    assert quiet_pairs(rows) == [{"B": rows[2], "A": rows[3]}]


def test_elapsed_throughput_uses_ratio_of_sums():
    def row(arm, generation, seconds):
        return dict(
            arm=arm,
            version=generation,
            d=seconds,
            c=seconds - 0.1,
            l=5,
            last=3,
            staging_s=1,
            fixed_s=0.1,
            arrival_s=[seconds - 1] * 8,
            main_cpu_us=200,
            worker_cpu_s=[2] * 8,
            counts=[0] * 4 if arm == "A" else [9, 1, 9, 1],
            fresh_gap_s=0,
            max_mean_s=0,
            last_two_s=0,
            all_equal_s=0,
            same_role_s=0,
            post_primary_s=0.9,
            macro=100,
            board_tokens=28,
        )

    result = compare(pairs([row("A", 4, 10), row("B", 5, 9), row("B", 6, 21), row("A", 7, 24)]))
    assert result["d"]["diffs"] == [1, 3]
    assert result["d"]["gain"] == pytest.approx(34 / 30 - 1)
    assert result["B"]["hit_rate"] == 0.9
    assert result["A"]["hit_rate"] is None
    assert result["d"]["interval"][0] < 0
