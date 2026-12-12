"""REG-03 tests on tiny CPU arrays without actor or learner startup."""

import json

import numpy as np
import pytest

from credit_trial import calculate, completed_returns
from credit_trial_compare import compare, example, prepare
from schema10_credit import split_advantages, standardize


def data():
    return prepare(example(), 4)


def run(d, **options):
    return calculate(d, width=4, **options)


def test_control_reproduces_learner_blocks_and_does_not_mutate_inputs():
    d = data()
    for x in d.values():
        x.flags.writeable = False
    expected, continuation = np.empty((2, 2, 8), np.float32)
    for lane in range(2):
        for start in (0, 4):
            i = lane, slice(start, start+4)
            expected[i], continuation[i] = split_advantages(
                d["reward"][i], d["value"][i], d["next_v"][i], d["done"][i], d["cut"][i],
                d["combat"][i], d["next_combat"][i], d["macro_v"][i], d["next_macro_v"][i],
                gamma=1., lam=.95)
    base = run(d)
    for key, value in (("target", d["value"].astype(np.float32) + expected), ("adv", expected),
                       ("continuation", continuation)):
        np.testing.assert_array_equal(base[key], value, strict=True)
    policy = dict(advantage=standardize(expected, d["combat"]), action=d["action"], old=d["logp"])
    for arm in (base, run(d, refresh=True), run(d, macro_lambda=1.), run(d, outcome_mix=.5)):
        for key in policy:
            np.testing.assert_array_equal(arm["policy"][key], policy[key], strict=True)
    base["policy"]["action"][0, 0] = 99
    assert d["action"][0, 0] != 99


def test_refresh_replaces_both_critics_at_horizon_and_keeps_actor_advantages():
    d = data()
    base, refreshed = run(d), run(d, refresh=True)
    np.testing.assert_array_equal(refreshed["adv"], base["adv"])
    # Mid-fight horizon, next macro after combat, and cut on entry to combat.
    for arm, scale in ((base, 1.), (refreshed, .8)):
        assert arm["target"][0, 7] == pytest.approx(2 * scale)
        assert arm["continuation"][0, 7] == pytest.approx(1 * scale)
        assert arm["target"][0, 1] == pytest.approx(.3 * scale)
        assert arm["target"][1, 3] == pytest.approx(.02 + .65 * scale)
    d["current"] = d["current"][:, :-1]
    with pytest.raises(ValueError, match="successor"):
        run(d, refresh=True)


def test_macro_clock_skips_combat_and_never_crosses_a_cut():
    d = data()
    base, full, one = run(d), run(d, macro_lambda=1.), run(d, macro_lambda=0.)
    # First command includes the following combat's reward before bootstrapping.
    d["reward"][0, 1] = .5
    assert run(d, macro_lambda=0.)["target"][0, 0] == pytest.approx(.02 + .5 + .3)
    assert one["target"][0, 0] == pytest.approx(.02 + .3)
    assert full["target"][0, 0] == pytest.approx(.02 + .5)
    assert full["target"][0, 4] == pytest.approx(.02)
    assert full["target"][0, 6] == pytest.approx(1.)
    assert not np.array_equal(full["trace_advantage"], base["policy"]["advantage"])
    combat = d["combat"]
    np.testing.assert_array_equal(full["target"][combat], base["target"][combat])
    np.testing.assert_array_equal(full["continuation"], base["continuation"])
    np.testing.assert_array_equal(full["trace_advantage"][combat], base["policy"]["advantage"][combat])


def test_late_labels_use_original_row_once_and_only_after_completion():
    d = data()
    base, mixed = run(d), run(d, outcome_mix=.25)
    late = mixed["delayed"]
    assert list(zip(late["lane"], late["step"], late["block"])) == [(0, 0, 1), (0, 2, 1), (1, 3, 1)]
    loc = late["lane"], late["step"]
    np.testing.assert_allclose(late["target"], .75 * base["target"][loc] + .25 * np.array([.04, .02, .04]))
    inline = d["direct"] & ~d["combat"]
    np.testing.assert_allclose(mixed["target"][inline], .75 * base["target"][inline] + .25 * d["actual"][inline])
    np.testing.assert_array_equal(mixed["target"][~inline], base["target"][~inline])
    # Repeated floor and open game with private future truth are ineligible.
    d["actual"][:] = np.nan
    d["direct"][0, 4] = False
    d["delayed"][0, 2] = False
    limited = run(d, outcome_mix=1.)
    np.testing.assert_array_equal(limited["target"][0], base["target"][0])
    np.testing.assert_allclose(limited["delayed"]["target"], [.04, .04])
    assert np.isnan(completed_returns(d)[0][0, 6:]).all()


def test_cap_in_combat_and_macro_has_no_bootstrap_or_observed_outcome():
    d = data()
    for i in ((0, 5), (1, 7)):
        d["step_limit"][i] = True
        d["reward"][i] = -1.
        d["next_v"][i] = d["next_macro_v"][i] = 99.
    for arm in (run(d), run(d, outcome_mix=1.), run(d, refresh=True), run(d, macro_lambda=1.)):
        assert arm["target"][0, 5] == pytest.approx(-1.)
        assert arm["target"][1, 7] == pytest.approx(-1.)
        assert arm["continuation"][0, 5] == pytest.approx(-1.)
        assert arm["target"][0, 4] == pytest.approx(.02 - 1.)
    assert not run(d, outcome_mix=1.)["delayed"]["target"].size


@pytest.mark.parametrize("origin", ["encounter", "seed", "practice"])
def test_replay_can_bootstrap_without_labels_even_with_stale_masks(origin):
    d = data()
    d["origin"] = np.full(d["done"].shape, origin)
    d["done"][0, 5] = False
    d["interrupted"][0, 5] = True
    d["next_v"][0, 5], d["next_macro_v"][0, 5] = 7., 3.
    d["next_combat"][0, 5] = True
    base = run(d)
    assert base["target"][0, 5] == pytest.approx(7.)
    assert base["continuation"][0, 5] == pytest.approx(3.)
    assert base["target"][0, 4] == pytest.approx(.02 + 3.)
    for arm in (run(d, outcome_mix=1.), run(d, macro_lambda=1.)):
        np.testing.assert_array_equal(arm["target"], base["target"])
    assert not run(d, outcome_mix=1.)["delayed"]["step"].size
    with pytest.raises(ValueError, match="contiguous"):
        run(d, refresh=True)


def test_interrupt_cancels_pending_return_and_keeps_new_segment():
    d = data()
    d["interrupted"][0, 3] = True
    d["reward"][0, 5] = 4.
    out = run(d, outcome_mix=1.)
    assert out["delayed"]["lane"].tolist() == [1]
    assert out["target"][0, 4] == pytest.approx(4.02)
    assert np.isnan(completed_returns(d)[0][0, :4]).all()


def test_delayed_emission_spans_multiple_horizons_and_never_uses_an_open_prefix():
    panel = example()
    panel["cut"] = panel["done"] | (np.arange(8) % 2 == 1)
    d = prepare(panel, 2)
    full = calculate(d, width=2, outcome_mix=1.)
    late = full["delayed"]
    assert late["block"][0] == 2 and late["target"][0] == pytest.approx(.04)
    prefix = {k: v[:, :4] for k, v in d.items()}
    # Even supplied eventual masks may not reveal the future.
    before = calculate(prefix, width=2, outcome_mix=1.)
    # Game C in the second lane has already ended. A is still open.
    assert before["delayed"]["lane"].tolist() == [1]
    assert before["delayed"]["block"].tolist() == [1]
    np.testing.assert_array_equal(before["target"], full["target"][:, :4])


def test_comparison_rejects_relabelled_replay():
    d = data()
    d["origin"][0, 0] = "seed"
    with pytest.raises(ValueError, match="fresh"):
        prepare(d, 4)


@pytest.mark.parametrize("kwargs", [
    dict(macro_lambda=np.nan), dict(outcome_mix=-.1), dict(macro_lambda=1.1),
    dict(macro_lambda=.99, refresh=True), dict(macro_lambda=1., outcome_mix=.25),
    dict(refresh=True, outcome_mix=.5),
])
def test_one_factor_only(kwargs):
    with pytest.raises(ValueError):
        run(data(), **kwargs)


@pytest.mark.parametrize("key, value", [
    ("cut", False), ("episode_step", 0), ("seed", "X"), ("direct", True),
    ("next_combat", True), ("step_limit", True),
])
def test_reject_broken_horizon_or_label(key, value):
    d = data()
    d[key][0, 3] = value
    with pytest.raises(ValueError):
        run(d, outcome_mix=.25)


def test_comparison_counts_unique_decisions_and_noop_is_exact():
    report = compare(example(), 4, macro_lambda=.95, outcome_mix=0.)
    assert report["control_exact"] and report["fixed_policy"]
    assert report["coverage"] == dict(macro=9, direct=4, delayed=3, unfinished=1, unknown=2)
    assert report["trace"]["completed_macro"]["all"]["rms"] == 0.
    assert report["blend"]["inline"]["changed"] == report["blend"]["backfill"]["changed"] == 0
    assert report["refresh"]["continuation"]["changed"] > 0
    assert report["trace"]["completed_macro"]["without_direct_label"]["paired"]["seeds"] == 2
    json.dumps(report, allow_nan=False)
