"""Byte parity with the original scalar stage attribution."""
import itertools
from math import prod

import numpy as np
import pytest

from win_trend import split_delta


def scalar_delta(old, new):
    before, after = [x[1:] / x[:-1] for x in (old, new)]
    attribution = np.zeros(len(before))
    orders = list(itertools.permutations(range(len(before))))
    for order in orders:
        rates = before.copy()
        for i in order:
            previous = prod(rates)
            rates[i] = after[i]
            attribution[i] += prod(rates) - previous
    return (attribution / len(orders)).tolist()


def check_delta(old, new):
    expected = scalar_delta(old, new)
    actual = split_delta(old, new)
    assert isinstance(actual, list)
    assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize("old,new", [
    ([32500, 27000, 18600, 12302, 9201, 4100], [31533, 27800, 18100, 13800, 9200, 4300]),
    ([1] * 6, [1] * 6),
    ([2**63 - 1, 2**53 + 1, 5, 3, 1, 0], [1] * 6),
    ([10, 8, 6, 4, 2, 0], [10, 8, 6, 4, 2, 1]),
    ([10, 8, 6, 4, 0, 0], [0] * 6),
    ([10, 7, 3], [9, 8, 2]),
])
def test_counts_in_both_directions(old, new):
    a, b = np.array([old, new], dtype=np.int64)
    with np.errstate(invalid="ignore"):
        check_delta(a, b)
        check_delta(b, a)


def test_random_counts():
    rng = np.random.default_rng(20261226)
    for a, b in rng.integers(1, 100000, (100, 2, 6), dtype=np.int64):
        check_delta(np.sort(a)[::-1], np.sort(b)[::-1])


def test_mixed_precision_keeps_scalar_assignment_rounding():
    a = np.array([100, 81, 57, 34, 23, 12], dtype=np.float32)
    b = np.array([110, 92, 63, 48, 34, 21], dtype=np.int64)
    check_delta(a, b)
