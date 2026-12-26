"""Check reproducibility of paired milestone statistics."""

import random

import schema15_eval_milestone as ev


def test_block1_bootstrap_matches_reference():
    rng = random.Random(17664)
    diffs = [(i % 5 < 3) - (i % 7 < 2) for i in range(192)]
    reference = sorted(
        100.0 * sum(diffs[rng.randrange(192)] for _ in range(192)) / 192
        for _ in range(20000)
    )
    a = [d > 0 for d in diffs]
    b = [d < 0 for d in diffs]
    result = ev.paired_stats(a, b)
    assert result["ci95"] == [reference[500], reference[19500]]
    assert ev.paired_stats(a, a)["ci95"] == [0, 0]
    assert ev.paired_stats(a, b) == result
    assert ev.paired_stats([False] * 192, [True] * 192)["ci95"] == [-100, -100]
    assert ev.paired_stats([True], [False])["ci95"] == [100, 100]
