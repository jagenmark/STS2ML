"""CPU-only checks for the paired report bootstrap."""

import numpy as np
import pytest

from expert_report import _bootstrap_means, effect


@pytest.mark.parametrize("roots,samples", [
    (1, 257), (3, 13), (7, 20000), (32, 20000), (191, 20000), (192, 20000),
    (32, 15999), (32, 16000), (32, 16001), (7, np.int64(259)), (7, np.array(259)),
])
def test_bootstrap_matches_every_single_matrix_trial(roots, samples):
    values = (np.arange(roots) - roots / 2) / 9
    expected = np.random.default_rng(17920).choice(values, (samples, roots)).mean(1)
    actual = _bootstrap_means(values, samples)
    assert actual.tobytes() == expected.tobytes()
    assert effect(values, samples)["bootstrap95"] == np.quantile(expected, [.025, .975]).tolist()


@pytest.mark.parametrize("roots,samples,batches", [
    (7, 20000, [20000]),
    (32, 15999, [15999]),
    (32, 16000, [16000]),
    (32, 16001, [1536] * 10 + [641]),
    (192, 2667, [256] * 10 + [107]),
    (50000, 11, [1] * 11),
])
def test_bootstrap_bounds_each_matrix(monkeypatch, roots, samples, batches):
    shapes = []
    rng = np.random.default_rng(17920)

    class Recorder:
        def choice(self, values, size):
            shapes.append(size)
            return rng.choice(values, size)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Recorder())
    _bootstrap_means(np.arange(roots, dtype=float), samples)
    assert shapes == [(count, roots) for count in batches]


@pytest.mark.parametrize("samples", [0, -1, True, None, 257.0, (257,), 2**65])
def test_bootstrap_keeps_numpy_sample_errors(samples):
    values = np.arange(3.)
    with pytest.raises((TypeError, ValueError, IndexError, OverflowError)) as original:
        draws = np.random.default_rng(17920).choice(values, (samples, len(values))).mean(1)
        np.quantile(draws, [.025, .975])
    with pytest.raises(type(original.value)) as actual:
        effect(values, samples)
    assert str(actual.value) == str(original.value)


@pytest.mark.parametrize("data", [[], 1, [[1, 2]], [np.inf], [1, np.nan]])
def test_effect_rejects_invalid_contrasts_before_sampling(data):
    with pytest.raises(ValueError, match="Expected finite per-root contrasts"):
        effect(data, None)
