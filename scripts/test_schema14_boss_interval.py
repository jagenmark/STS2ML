import numpy as np
import pytest

import schema14_boss_report as br


@pytest.mark.parametrize("delta", [
    [1, -1, 0] * 64,
    [(i % 13 - 6) / 6 for i in range(192)],
    np.linspace(-1, 1, 384)[::-2],
])
def test_interval_preserves_every_trial_mean(monkeypatch, delta):
    expected = np.asarray(delta, dtype=float)[br.resamples(len(delta))].mean(axis=1)
    sort = np.sort

    def check_trials(trials):
        np.testing.assert_array_equal(trials, expected, strict=True)
        return sort(trials)

    monkeypatch.setattr(br.np, "sort", check_trials)
    assert br.interval(delta) == [round(100 * float(x), 3) for x in sort(expected)[[249, 9749]]]


def test_interval_empty_input():
    with pytest.warns(RuntimeWarning):
        assert np.isnan(br.interval([])).all()


@pytest.mark.parametrize("delta,error", [
    ([[1], [2, 3]], ValueError),
    ([[1, 2], [3, 4]], TypeError),
    (np.array(1.0), TypeError),
    (["bad"], ValueError),
])
def test_interval_preserves_input_errors(delta, error):
    with pytest.raises(error):
        br.interval(delta)
