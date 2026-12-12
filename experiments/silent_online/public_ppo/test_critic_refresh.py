"""Unit controls for the sparse value correction, independent of production actors."""
from copy import deepcopy

import numpy as np
import pytest

from critic_refresh import (analyze, carry, correct, difference, fit, inputs, refresh_mask, sample)
from test_critic_targets import assemble, example


def transformed():
    d = assemble(example())
    value, macro, combat = inputs(d)
    current = d["current"]
    current[:, :, 0] = np.where(combat, .6*value+.3, 1.15*value-.1)
    current[:, :, 1] = np.where(combat, 1.3*macro-.4, 1.15*value-.1)
    return d


def test_exact_affine_recovery_on_other_lane_including_the_final_successor():
    d = transformed()
    take = sample(d["combat"], d["seed"], 2, 2)
    scores = d["current"][np.arange(2)[:, None], take, :2]
    (v, m), _ = correct(inputs(d), take, scores, affine=True)
    np.testing.assert_allclose(v, d["current"][:, :, 0], atol=1e-12)
    np.testing.assert_allclose(m, d["current"][:, :, 1], atol=1e-12)
    metrics = analyze(d, 2, 2, width=3)
    assert metrics["sampled"] == 8
    for tag in ("macro", "combat", "continuation"):
        results = metrics["current"][tag]
        assert results["affine"]["target"]["fraction"] < 1e-5
        assert results["offset"]["estimate"]["residual_rms"] > 0.
        assert results["affine"]["target_return_mse"] == pytest.approx(results["full_return_mse"])


def test_sampling_is_fixed_disjoint_and_without_replacement():
    d = transformed()
    args = d["combat"], d["seed"], 2, 2
    indices = sample(*args)
    assert np.array_equal(indices, sample(*args))
    assert np.all(np.take_along_axis(d["combat"], indices, axis=1).sum(axis=1) == 2)
    assert all(len(set(ix)) == 4 for ix in indices)
    with pytest.raises(ValueError, match="Insufficient"):
        sample(d["combat"], d["seed"], 9, 2)
    d["seed"][1, 0] = d["seed"][0, 0]
    with pytest.raises(ValueError, match="disjoint"):
        sample(*args)


def test_no_same_game_fit_or_use_of_outcomes_for_corrections():
    d = transformed()
    result = analyze(d, 2, 2, width=3)
    changed = deepcopy(d)
    changed["current"][0, :, :2] += 4.
    changed["actual"][:] = -200.
    changed["reward"][:] = 700.
    alt = analyze(changed, 2, 2, width=3)
    assert result["sample_hash"] == alt["sample_hash"]
    for key in ("affine", "offset"):
        baseline = result["current"]["fits_by_destination"][key]
        other = alt["current"]["fits_by_destination"][key]
        assert baseline[0] == other[0] and baseline[1] != other[1]
    assert result["ema"]["fits_by_destination"] == alt["ema"]["fits_by_destination"]


def test_reference_scores_outside_sample_cannot_affect_fit():
    d = transformed()
    indices = sample(d["combat"], d["seed"], 2, 2)
    take = np.ones_like(d["combat"])
    take[np.arange(2)[:, None], indices] = False
    before = analyze(d, 2, 2, width=3)["current"]
    d["current"][:, :-1, :2][take] += 2.
    after = analyze(d, 2, 2, width=3)["current"]
    assert before["fits_by_destination"] == after["fits_by_destination"]
    assert before["combat"]["affine"]["target_return_mse"] == after["combat"]["affine"]["target_return_mse"]
    assert before["combat"]["full_return_mse"] != after["combat"]["full_return_mse"]


def test_degenerate_slope_and_missing_difference():
    x = np.ones(3)
    assert fit(x, x*4, True) == (3., 1.)
    assert difference(x, x, x)["fraction"] is None
    with pytest.raises(ValueError):
        fit(x, x*np.inf, True)


def test_rejects_bad_scores_or_indices_and_never_mutates_input():
    d = transformed()
    original = deepcopy(d)
    rows = sample(d["combat"], d["seed"], 2, 2)
    scores = np.ones((2, 4, 2))
    bad = scores.copy()
    bad[:, :, 1] = 0.
    with pytest.raises(ValueError, match="Inconsistent"):
        correct(inputs(d), rows, bad, affine=True)
    for problem in (np.zeros_like(rows), rows+10, rows-10):
        with pytest.raises(ValueError):
            correct(inputs(d), problem, scores, affine=False)
    analyze(d, 2, 2, width=3)
    for k in d:
        np.testing.assert_array_equal(original[k], d[k])


def test_local_offset_resets_on_domain_change_cut_and_stride():
    combat = np.array([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]], dtype=bool)
    cut = np.array([[0, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1]], dtype=bool)
    take = refresh_mask(combat, cut, stride=2)
    np.testing.assert_array_equal(take, [[1, 0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]])
    assert refresh_mask(combat, cut, stride=1).all()
    with pytest.raises(ValueError):
        refresh_mask(combat, cut, stride=0)


def test_local_deltas_cannot_cross_lanes_or_propagate_backward():
    old = np.arange(24, dtype=float).reshape(2, 6, 2)
    take = np.array([[1, 0, 1, 0, 0, 0], [1, 1, 0, 1, 0, 1]], dtype=bool)
    score = old[take] + np.arange(1, 7)[:, None]
    new = carry(old, take, score)
    np.testing.assert_array_equal((new-old)[:, :, 0], [[1, 1, 2, 2, 2, 2], [3, 4, 4, 5, 5, 6]])
    np.testing.assert_array_equal(new[take], score)
    score[1] += 5.
    alternative = carry(old, take, score)
    np.testing.assert_array_equal(alternative[0, :2], new[0, :2])
    np.testing.assert_array_equal(alternative[1], new[1])
    with pytest.raises(ValueError):
        carry(old, take, score[:-1])


def test_matched_estimates_retain_exact_cut_bootstraps():
    d = transformed()
    result = analyze(d, 2, 2, width=3, local_trial=True)
    assert result["local_rows"] == 11
    assert result["local_combat"] == 5
    c = result["current"]["combat"]
    # The affine fit is exact on sampled and unsampled states, yet a held
    # horizon bootstrap still differs from a full refresh across blocks.
    assert c["matched_affine"]["estimate"]["residual_rms"] < 1e-10
    assert c["matched_affine"]["target"]["residual_rms"] > .01
    assert c["local"]["estimate"]["residual_rms"] > 0.
    assert c["affine"]["target"]["residual_rms"] < 1e-5
