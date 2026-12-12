"""Controls for the shared-seed checkpoint comparison. No models or hosts needed."""
from copy import deepcopy

import numpy as np
import pytest

from checkpoint_comparison import (ARMS, BLOCK, FIRST, SOURCES, check_bridge, check_panel,
                                   contrasts, estimates, summarize)


def make_rows(n, shift=0):
    def row(i):
        name = f"TIME1129_EVAL_{i+FIRST:07d}"
        return dict(seed=name, status="terminal", source=name, start_floor=1,
                    act1_name="Overgrowth", act=3, act_floor=16, floors=[17, 16, 16],
                    steps=530, floor=49, reached_a1_boss=True, a1=True, a2=True,
                    win=bool((i+shift) % 4 == 0))

    return [row(i) for i in range(n)]


def test_preserve_complete_outcome_vectors_and_directions():
    rows = {k: make_rows(16) for k in ARMS}
    rows["ema21618"][1]["win"] = True
    rows["raw21618"][0]["win"] = False
    rows["raw21617"].reverse()
    result = summarize(rows, n=16, draws=1000)
    out = result["contrasts"]
    assert len(out) == 14
    assert result["arms"]["ema21618"]["counts"] == [16]*5+[5]
    assert result["arms"]["raw21617"]["stages"] == "5444"*4
    assert out["ema21618-ema19903"]["gained"] == 1
    assert out["raw21618-raw21617"]["lost"] == 1
    assert out["ema21618-raw21618"]["delta"] == 2/16
    assert out["change_in_ema_gap_since_18583"]["delta"] == 2/16
    assert out["ema18583-raw18583"]["pointwise95"] == [0., 0.]
    assert out["raw21617-raw19903"]["pointwise95"] == [0., 0.]


def test_simultaneous_interval_uses_largest_centered_error_on_shared_seeds():
    from checkpoint_comparison import SEED

    x = np.random.default_rng(42).integers(0, 2, (32, len(ARMS)))
    results = estimates(x, 512)
    patterns, sizes = np.unique(x, axis=0, return_counts=True)
    draws = np.random.default_rng(SEED).multinomial(len(x), sizes/len(x), size=512)
    errors = []
    for key, coef in contrasts().items():
        assert coef.sum() == 0
        observed = (x @ coef).mean()
        sample = (draws @ patterns) @ coef / len(x)
        assert results[key]["delta"] == observed
        assert np.allclose(results[key]["pointwise95"], np.quantile(sample, [.025, .975]))
        errors.append(abs(sample-observed))
    width = np.quantile(np.max(errors, axis=0), .95)
    assert all(np.isclose(r["simultaneous95"][1]-r["delta"], width) for r in results.values())


@pytest.mark.parametrize("damage", ["wrong_map", "missing", "duplicate", "bad_status", "absent_arm"])
def test_require_matching_games_and_arms(damage):
    d = {k: make_rows(16) for k in ARMS}
    r = d["raw21617"]
    if damage == "wrong_map":
        r[0]["act1_name"] = "Underdocks"
    elif damage == "missing":
        r.pop()
    elif damage == "duplicate":
        r[-1] = r[0]
    elif damage == "bad_status":
        r[0]["status"] = "host_error"
    else:
        d.pop("ema19903")
    with pytest.raises(ValueError):
        summarize(d, n=16, draws=64)


def test_control_checks_trajectory_even_when_outcomes_match():
    source = make_rows(BLOCK)
    check_bridge(source, source)
    with pytest.raises(ValueError, match="Missing"):
        check_bridge(source[:-1], source)
    other = deepcopy(source)
    other[1]["steps"] += 1
    with pytest.raises(ValueError, match="steps"):
        check_bridge(other, source)


def test_standard_runner_requires_same_source_and_frozen_policy_options():
    cfg = dict(schema=13, weights="raw", act_list="seeded", panel="TIME1129_EVAL",
               rng_entropy=[21129, 2, "index"], max_episode=3000, search_gamma=None,
               policy_options=dict(commit_smith=True), host_sha256="host", actor_dll_sha256="dll",
               runtime_sha256="runtime", checkpoint_sha256="model", lanes=2, block=BLOCK,
               seeds=128, seed_start=FIRST, action_selection={"sample": [1., 1.]},
               source=dict.fromkeys(SOURCES, "same"))
    ref = dict(cfg, weights="ema", source=dict(cfg["source"], extra="boss tracing"))
    check_panel(cfg, ref, "raw18583", "model", FIRST, 128)
    for change in (dict(runtime_sha256="other"), dict(checkpoint_sha256="different"),
                   dict(policy_options={}), dict(action_selection={"sample": [1., .5]}),
                   dict(source={**cfg["source"], "ppo_actor.py": "new"}), dict(seed_start=FIRST+1)):
        with pytest.raises(ValueError):
            check_panel({**cfg, **change}, ref, "raw18583", "model", FIRST, 128)
