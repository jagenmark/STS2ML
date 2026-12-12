"""Check the total variation identity against the action vectors directly."""
from copy import deepcopy

import numpy as np
import pytest

from policy_retrace import decompose, path_stats, shared_mass, summarize


def test_retrace_ignores_overshoots_and_incompatible_changes():
    assert shared_mass(.3, .7, .4) == pytest.approx(.3)
    assert shared_mass(.2, .4, .6) == pytest.approx(0.)
    assert shared_mass(.2, 0., .2) == 0.
    for row in ((.1, .2, .9), (.7, .2, .1), (np.nan, 0., .2), (.2, -1., .3), (2., .9, .8)):
        with pytest.raises(ValueError):
            shared_mass(*row)


def test_pooled_formula_matches_action_level_intersection():
    rng = np.random.default_rng(21618)
    distances, overlap = [], []
    for n in range(2, 60):
        start, actor, final = rng.dirichlet(np.ones(n), size=3)
        x, y = actor - start, final - start
        overlap.append(.5*np.minimum(abs(x), abs(y))[x*y > 0].sum())
        distances.append([.5*abs(d).sum() for d in (x, y, x-y)])
    assert shared_mass(*np.mean(distances, axis=0)) == pytest.approx(np.mean(overlap))


def test_equal_interventions_and_fixed_baseline():
    def tv(z):
        return dict(n=6, tv=z)

    change = dict(vs_start=tv(.2), vs_actor=tv(.1))
    row = dict(initial_policy=tv(.3), behavior=change, current=change, local=change,
               behavior_vs_current=tv(0.), behavior_vs_local=tv(0.))
    out = decompose(row)
    assert out["behavior"]["fraction_of_gap"] == pytest.approx(2/3)
    assert out["current"]["fraction_of_control_change"] == 1.
    probes = {str(n): deepcopy(dict(combat=row, macro=row)) for n in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48)}
    report = dict(updates=[{}]*48, probes=probes, info=dict(iterations=48))
    assert summarize(report)["48"]["combat"] == out
    probes["2"]["macro"]["initial_policy"] = tv(.12)
    with pytest.raises(ValueError, match="distribution"):
        summarize(report)
    with pytest.raises(ValueError, match="counts"):
        decompose(dict(row, behavior_vs_local=dict(n=7, tv=0.)))
    with pytest.raises(ValueError, match="complete"):
        summarize(dict(report, updates=[]))


def test_clipping_reverses_direction_and_peak_can_be_interior():
    # Two positive advantages, one above the cap. The flat contribution
    # becomes linear at 1 - 0.2/0.8 = 0.75.
    out = path_stats(np.array([1.8, .9]), np.ones(2), np.arange(2))
    assert out["muted"] == 1
    assert out["clipped"]["mean"] == pytest.approx(.05)
    assert out["unclipped"]["mean"] == pytest.approx(-.35)
    assert out["clipped"]["omit_one"] == pytest.approx([0., .1])
    assert out["peak_at"] == pytest.approx(.75)
    assert out["peak_gain"] == pytest.approx(.0375)
    assert out["to_actor"]["mean"] == pytest.approx(-.05)


def test_probability_mixture_matches_complete_action_distributions():
    rng = np.random.default_rng(21618)
    for _ in range(25):
        actor, learner = rng.dirichlet(np.ones(6), size=(2, 60))
        take = (np.arange(60), [rng.choice(6, p=x) for x in actor])
        a = rng.normal(size=60)
        s = path_stats(learner[take]/actor[take], a, np.repeat(np.arange(12), 5))

        def exact(t):
            ratio = ((1.-t)*learner + t*actor)[take]/actor[take]
            return np.minimum(a*ratio, a*np.clip(ratio, .8, 1.2)).mean()

        assert s["clipped"]["mean"] == pytest.approx((exact(1e-7)-exact(0.))/1e-7, abs=1e-7)
        assert s["curve"] == pytest.approx([exact(t)-exact(0.) for t in (0., .1, .25, .5, .75, 1.)])
        assert s["peak_gain"] == pytest.approx(exact(s["peak_at"])-exact(0.))
        assert s["peak_gain"]+1e-12 >= max(exact(t)-exact(0.) for t in np.linspace(0, 1, 21))


def test_clipping_endpoints_and_invalid_inputs():
    a = np.array([-.1, .2, 1.])
    for dtype in (np.float32, np.float64):
        s = path_stats(np.array([.8, 1.2, 1.], dtype=dtype), a, np.arange(3))
        assert s["muted"] == 0
        assert s["peak_at"] == 0.
        assert path_stats(np.array([.7, 1.4, .9], dtype=dtype), -a, np.arange(3))["peak_at"] == 1.
    for invalid in ([1., 2.], [1., 2., np.inf], [1., -.1, 1.]):
        with pytest.raises(ValueError):
            path_stats(np.array(invalid), a, np.arange(3))
    with pytest.raises(ValueError, match="episode"):
        path_stats(np.ones(3), a, np.zeros(3))
