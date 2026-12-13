"""Isolated GAE checks without a game host or model."""

import numpy as np
import pytest

import schema10_credit
from schema14_credit import split_advantages


def trace():
    combat = np.array([False, True, True, False, False, True, True, False])
    terminal = np.arange(8) == 7
    cuts = terminal | (np.arange(8) == 5)
    v = np.arange(8, dtype=np.float32) / 10
    return (np.ones(8), v, v + .1, terminal, cuts, combat, np.r_[combat[1:], False],
            v + .2, v + .3)


def test_default_matches_original():
    args = trace()
    expected = schema10_credit.split_advantages(*args, gamma=1., lam=.95)
    for actual, original in zip(split_advantages(*args), expected, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("clock", ["combat_lambda", "macro_lambda"])
def test_clock_isolation(clock):
    args = trace()
    baseline, target = split_advantages(*args)
    changed, other_target = split_advantages(*args, **{clock: 0.0})
    selected = args[5] if clock == "combat_lambda" else ~args[5]
    assert np.any(changed[selected] != baseline[selected])
    np.testing.assert_array_equal(changed[~selected], baseline[~selected])
    np.testing.assert_array_equal(other_target, target)
    for bad in (-.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match=clock):
            split_advantages(*args, **{clock: bad})
