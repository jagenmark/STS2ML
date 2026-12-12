"""Controls for the offline actor/learner comparison."""
import numpy as np
import pytest

from policy_lag import exposure, measure, precision


def menus():
    old = np.full(8, -1.5)
    new = old + np.log([.5, .5, 1.4, 1.4, .5, 1.2, .8, 1.])
    advantage = np.array([1., -2., 3., -4., -1., 1., -1., 1.])
    combat = np.arange(8) < 4
    multi = np.arange(8) != 4
    return old, new, advantage, combat, multi


def test_outside_and_muted_are_different_and_missing_domains_stay_missing():
    a, b, adv, c, m = menus()
    result = measure(a, b, adv, c, m, ratio=np.array([.5, .5, 1.4, 1.4, .5, 1.2, .8, 1.]))
    assert result["combat"]["outside"] == 1.
    assert result["combat"]["muted"] == .5
    assert result["combat"]["muted_magnitude"] == .5
    assert result["macro"]["decisions"] == 3
    assert result["macro"]["muted"] == result["macro"]["outside"] == 0.
    m[:] = False
    assert measure(a, b, adv, c, m)["combat"] == dict(rows=4, decisions=0)


def test_separate_epochs_are_aligned_with_the_actual_permutation():
    old, new, adv, combat, multi = menus()
    old = old+np.arange(8)*.04
    new = new+np.arange(8)*.04
    order = np.array([[5, 0, 3, 2], [6, 1, 4, 7], [3, 4, 1, 5], [2, 6, 7, 0]])
    fields = dict(old=old, advantage=adv, combat=combat)
    lp = new[order]
    lp[2:] = old[order[2:]]
    trace = {"arm": np.stack((lp, np.exp(lp-old[order])), axis=-1)}
    result = exposure(trace, fields, multi, order)
    assert result["first"]["arm"]["combat"]["decisions"] == 3
    assert result["first"]["arm"]["combat"]["muted"] == 1/3
    assert result["epoch1"]["arm"]["combat"]["muted_magnitude"] == .5
    assert result["epoch2"]["arm"]["combat"]["sampled_kl"] == 0.
    with pytest.raises(ValueError, match="ratios"):
        exposure(trace, fields, multi, order[::-1])
    order[0] = order[1]
    with pytest.raises(ValueError, match="complete epochs"):
        exposure(trace, fields, multi, order)


def test_precision_on_complete_population_is_exact():
    args = menus()
    result = precision(args, np.random.default_rng(1), samples=12, size=8)
    for domain in result["samples"].values():
        assert domain["valid"] == 12
        for key in ("sampled_kl", "outside", "muted", "muted_magnitude"):
            assert domain[key]["abs_error95"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="sampling design"):
        precision(args, np.random.default_rng(1), samples=12, size=9)


def test_no_muted_fraction_for_zero_advantages_and_invalid_ratios_fail():
    a, b, adv, c, m = menus()
    assert measure(a, b, adv*0, c, m)["combat"]["muted_magnitude"] is None
    with pytest.raises(ValueError, match="Invalid PPO ratios"):
        measure(a, b, adv, c, m, ratio=np.ones_like(a))
    with pytest.raises(ValueError, match="Invalid sampled actions"):
        measure(a[:-1], b, adv, c, m)


def test_value_shift_includes_forced_decisions():
    gap = np.array([-.5]*4 + [2., 0., 0., 0.])
    out = measure(*menus(), gap)
    assert out["combat"]["value_shift"] == -.5
    assert out["macro"]["value_shift"] == .5
    assert out["macro"]["value_rms"] == 1.
    assert out["macro"]["decisions"] == 3
    with pytest.raises(ValueError):
        measure(*menus(), gap[1:])
