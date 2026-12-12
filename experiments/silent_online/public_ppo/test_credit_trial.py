"""REG-03 tests on tiny CPU arrays and public aggregates without actor or learner startup."""

import json
from pathlib import Path

import numpy as np
import pytest

import credit_trial_compare as trial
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


def test_scored_trace_does_not_read_later_rewards_or_open_followup():
    d = example()
    before = compare(d, 4, macro_lambda=.99, outcome_mix=.25)
    # Different return after the cut. Hold the stored bootstrap prediction fixed.
    d["reward"][0, 5] += .02
    d["actual"][0, :6] += .02
    after = compare(d, 4, macro_lambda=.99, outcome_mix=.25)
    primary = [r["trace"]["completed_macro"]["without_direct_label"] for r in (before, after)]
    assert primary[0]["trace_mse"] != primary[1]["trace_mse"]
    for key in ("rms", "trace_raw_variance", "control_raw_variance", "raw_variance_ratio"):
        assert primary[0][key] == primary[1][key]
    d["actual"][0, 6:] += .02
    assert compare(d, 4, macro_lambda=.99, outcome_mix=.25) == after


def test_compare_stops_on_incorrect_delayed_emission(monkeypatch):
    def wrong_block(*args, **kwargs):
        result = calculate(*args, **kwargs)
        if result["delayed"] is not None:
            result["delayed"]["block"][0] -= 1
        return result

    monkeypatch.setattr(trial, "calculate", wrong_block)
    with pytest.raises(AssertionError):
        compare(example(), 4, macro_lambda=.99, outcome_mix=.25)


def test_isolated_block_check_catches_a_cross_cut_trace(monkeypatch):
    def leaked(d, **kwargs):
        result = calculate(d, **kwargs)
        if "macro_lambda" in kwargs:
            assert {"actual", "current", "direct", "delayed"}.isdisjoint(d)
            for key in ("adv", "target"):
                result[key][0, 3] += d["reward"][0, 4]
        return result

    monkeypatch.setattr(trial, "calculate", leaked)
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        compare(example(), 4, macro_lambda=.99, outcome_mix=.25)


def sample_panels():
    panels = {}
    for v in (*trial.DEVELOPMENT, *trial.RESERVED):
        d = example()
        names = {s: f"PPO13_{trial.TRAIN_SEEDS[v]}_TRAIN_{i:07d}" for i, s in enumerate("ABCD")}
        d["seed"] = np.array([[names[x] for x in lane] for lane in d["seed"]])
        panels[v] = d
    return panels


@pytest.mark.parametrize("other", [21119, 21292])
def test_seed_audit_includes_open_tails_and_both_lag_directions(other):
    panels = sample_panels()
    audit = trial.audit_seeds(panels)
    assert audit["distinct"] == 12 and audit["shared"]["21119-21160"] == 4
    assert sum(audit["shared"].values()) == 4
    panels[21503]["seed"][0, 6:] = panels[other]["seed"][0, 6:]
    with pytest.raises(ValueError, match="Reserved"):
        trial.audit_seeds(panels)


@pytest.mark.parametrize("bad", ["PPO13_12345_TRAIN_0000000", "PPO13_21163_TRAIN_0000000"])
def test_wrong_or_repeated_seed_is_rejected(bad):
    panels = sample_panels()
    panels[21292]["seed"][0, 6:] = bad
    with pytest.raises(ValueError, match="seeds"):
        trial.audit_seeds(panels)


def test_screen_thresholds_and_missing_evidence():
    primary = dict(paired=dict(bootstrap95=[-.2, -.01]), raw_variance_ratio=1.25)
    act1 = dict(primary, control_mse=1., trace_mse=1.)
    groups = dict(without_direct_label=primary, act1_choices=act1)
    assert trial.screen(groups)["status"] == "pass"
    primary["paired"]["bootstrap95"][1] = 0.
    primary["raw_variance_ratio"] += .001
    act1["trace_mse"] += .001
    assert trial.screen(groups) == dict(status="fail", checks=dict(error=False, variance=False, act1=False))
    for missing in (None, dict(primary, raw_variance_ratio=None), dict(primary, paired=dict(bootstrap95=None))):
        assert trial.screen(dict(groups, without_direct_label=missing))["status"] == "inconclusive"
    assert trial.screen(dict(groups, act1_choices=None))["status"] == "inconclusive"


def test_archive_decides_only_on_both_reserved_panels(monkeypatch, tmp_path):
    panels = sample_panels()
    monkeypatch.setattr(trial, "WIDTH", 4)
    monkeypatch.setattr(trial, "load_capture", lambda path, v: (panels[v], str(v)))
    result = trial.archive_report(tmp_path)
    assert list(result["screens"]) == ["21292", "21503"]
    assert result["decision"] == "keep_control"
    assert all(r["isolated_blocks"] == 4 for r in result["panels"].values())
    assert all(r["trace"]["macro_lambda"] == .99 for r in result["panels"].values())
    json.dumps(result, allow_nan=False)
    for second, decision in (("fail", "keep_control"), ("inconclusive", "keep_control"),
                             ("pass", "propose_frozen_optimizer_comparison")):
        statuses = iter(("pass", second))
        monkeypatch.setattr(trial, "screen", lambda comparisons: dict(status=next(statuses)))
        assert trial.archive_report(tmp_path)["decision"] == decision


def test_published_screen_matches_reg02_and_aux01_without_private_files():
    evidence = Path(__file__).resolve().parents[3] / "docs" / "evidence"

    def read(name):
        return json.loads((evidence / name).read_text(encoding="utf-8"))

    report = read("credit-trial-v21503.json")
    aux = read("aux-coverage-v21292.json")
    assert report["decision"] == "keep_control"
    assert report["seeds"]["shared"]["21119-21160"] == aux["shared_21119_21160"]
    assert sum(report["seeds"]["shared"].values()) == aux["shared_21119_21160"]
    for v in (*trial.DEVELOPMENT, *trial.RESERVED):
        result = report["panels"][str(v)]
        original = read(f"critic-targets-v{v}.json")
        assert result["arrays"] == original["capture"]["arrays"]
        assert result["starts"] == original["episodes"]
        assert result["current_minus_behavior_macro_value"] == pytest.approx(-original["macro"]["shift"])
        for domain in ("macro", "combat", "continuation"):
            assert result["refresh"][domain]["rms"] == pytest.approx(original[domain]["target_rms"])
        coverage = result["coverage"]
        groups = result["trace"]["completed_macro"]
        primary = coverage["delayed"] + coverage["unknown"] - coverage["unfinished"]
        assert groups["without_direct_label"]["rows"] == primary
        for stats in groups.values():
            assert stats["paired"]["delta"] == pytest.approx(stats["trace_mse"] - stats["control_mse"])
            ratio = stats["trace_raw_variance"] / stats["control_raw_variance"]
            assert stats["raw_variance_ratio"] == pytest.approx(ratio)
        if str(v) in aux["panels"]:
            closed = aux["panels"][str(v)]["reconstructed"]["closed"]
            counts = [sum(closed[k][i] for k in ("macro_win", "macro_loss")) for i in range(3)]
            assert counts == [groups["all"]["rows"], coverage["direct"], coverage["delayed"]]
        if v in trial.RESERVED:
            assert trial.screen(groups) == report["screens"][str(v)]
            assert trial.screen(groups)["checks"] == dict(error=False, variance=False, act1=True)
