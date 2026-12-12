"""Controls for the REG-02 target and PPO coefficient decomposition."""

import numpy as np
import pytest

from critic_signal import (after_combat, analyze, coefficients, policy_signal, refresh_rows,
                           target_sources, trace)
from critic_targets import variants
from test_critic_targets import assemble, example


def test_clipping_direction_and_boundaries():
    ratio = np.array([.7, .7, .8, 1., 1.2, 1.3, 1.3, 1.3], np.float32)
    a = np.array([2, -2, -2, 2, 2, 2, -2, 0], np.float32)
    coef, muted = coefficients(ratio, a)
    np.testing.assert_array_equal(muted, [False, True, False, False, False, True, False, False])
    np.testing.assert_allclose(coef, [1.4, 0., -1.6, 2., 2.4, 0., -2.6, 0.])


def test_sign_counts_do_not_measure_gradient_mass():
    reference = np.array([.01, -.01, 1.99, -1.99])
    other = reference.copy()
    other[:2] *= -1
    r = policy_signal(np.zeros(4), np.log([.5, 1.4, 1.6, 1.]), dict(behavior=reference, other=other))
    assert r["choices"] == 4 and r["outside"] == 3
    assert (r["clipped_positive"], r["clipped_negative"]) == (1, 0)
    old = r["alternatives"]["behavior"]
    assert old["clipped"] == 1 and old["relative_coefficient_change"] == 0.
    alt = r["alternatives"]["other"]
    assert alt["clipped"] == 3 and alt["sign_changes"] == 2
    assert alt["original_magnitude_flipped"] == pytest.approx(.005)
    assert alt["coefficient_cosine"] > .999


def test_undefined_coefficient_ratio_and_bad_inputs():
    v = np.zeros(2)
    result = policy_signal(v, v, dict(behavior=v))["alternatives"]["behavior"]
    assert result["coefficient_cosine"] is None and result["original_magnitude_flipped"] is None
    with pytest.raises(ValueError):
        policy_signal(v, v, dict(behavior=v, current=np.array([0., np.nan])))
    with pytest.raises(ValueError):
        policy_signal(v, np.zeros(1), dict(behavior=v))


def test_target_decomposition_follows_macro_boundary_and_terminal():
    d = assemble(example())
    parts = target_sources(d, width=3)
    # Lane 0 ends its first game on a combat action. Its next combat at
    # step 3 hands off to macro at step 4, then another fight crosses a cut.
    np.testing.assert_allclose(parts["boundary"]["target"][0], [0., 0., .3, 0., .3, .3], atol=1e-6)
    np.testing.assert_allclose(parts["macro"]["target"][0], [0., 0., 0., .3, 0., 0.], atol=1e-6)
    # Lane 1 has two consecutive combat actions before a cut. Lambda splits
    # the .3 gap into an immediate .015 and .285 from the bootstrap at the cut.
    np.testing.assert_allclose(parts["combat"]["target"][1], [0., .015, 0., 0., 0., 0.], atol=1e-6)
    np.testing.assert_allclose(parts["boundary"]["target"][1], [.3, .285, .3, 0., 0., 0.], atol=1e-6)
    full = analyze(d, width=3)
    assert all(r["max_error"] < 1e-6 for r in full.values())
    for domain in full.values():
        assert sum(domain["projections"].values()) == pytest.approx(domain["total"], abs=1e-6)
    with pytest.raises(ValueError, match="reproduce"):
        trace(np.ones(2), np.ones(2), dict(bad=np.array([1.5, .5])))


def test_only_linked_combat_exits_and_no_source_mutation():
    d = assemble(example())
    take = after_combat(d)
    np.testing.assert_array_equal(take, [[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0]])
    original = {k: v.copy() for k, v in d.items()}
    plain = variants(d, width=3)["behavior"]
    same = refresh_rows(d, take, np.column_stack((d["value"][take], d["macro_v"][take])), 3)
    for k in ("target", "continuation", "standardized"):
        np.testing.assert_array_equal(same[k], plain[k])
    new = refresh_rows(d, take, d["current"][:, :-1, :2][take], 3)
    assert new["target"][0, 3] - plain["target"][0, 3] == pytest.approx(-.3, abs=1e-6)
    for key in original:
        np.testing.assert_array_equal(original[key], d[key])


def test_rollout_cut_never_reprices_a_successor_from_the_next_block():
    d = assemble(example())
    take = np.zeros_like(d["combat"])
    take[:, 3] = True
    b = variants(d, width=3)["behavior"]
    changed = refresh_rows(d, take, np.ones((2, 2))*7., 3)
    for key in ("target", "continuation"):
        np.testing.assert_array_equal(changed[key][:, :3], b[key][:, :3])
    with pytest.raises(ValueError, match="inconsistent"):
        refresh_rows(d, after_combat(d), np.ones((1, 2))*[1., 2.], 3)
    with pytest.raises(ValueError, match="rollout"):
        refresh_rows(d, take, np.ones((2, 2)), 5)


def test_different_noncombat_values_can_only_enter_at_the_next_decision():
    d = assemble(example())
    rng = np.random.default_rng(9987)
    for _ in range(24):
        d["current"][:, :, :2] = rng.normal(size=d["current"][:, :, :2].shape)
        d["current"][:, :, 1] = d["current"][:, :, 0]
        d["current"][:, :-1, 1][d["combat"]] = rng.normal(size=d["combat"].sum())
        result = analyze(d, width=3)
        for tag in ("combat", "continuation"):
            group = result[tag]
            assert group["projections"]["macro"] == pytest.approx(
                group["selective"]["after_combat"]["projection"], abs=2e-6)
