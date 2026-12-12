"""Shadow estimates must follow the actual split clocks and horizon bootstraps."""

from copy import deepcopy

import numpy as np
import pytest

from critic_targets import flatten, paired_errors, projection, summarize, variants
from schema10_credit import split_advantages


def example():
    # Two lanes. The last evaluated action on the first lane is followed by
    # another combat action in the next block. The second lane ends at the cut.
    done = np.array([[0, 1, 0, 0, 0, 0, 1, 0, 0],
                     [0, 0, 0, 1, 0, 1, 0, 1, 0]], dtype=bool)
    combat = np.array([[0, 1, 0, 1, 0, 1, 1, 0, 1],
                       [0, 1, 1, 0, 0, 1, 0, 1, 0]], dtype=bool)
    seed = np.array([list("aabbbbbcc"), list("ddddeeffg")])
    steps = np.array([[1, 2, 1, 2, 3, 4, 5, 1, 2], [1, 2, 3, 4, 1, 2, 1, 2, 1]])
    reward = np.array([[.1, 0., .02, 0., .02, 0., 4., 0., 0.],
                       [0., .02, 0., .5, 0., -1., 0., 0., 0.]])
    rng = np.random.default_rng(2026)
    value = rng.uniform(.3, 1., size=done.shape)
    macro = np.where(combat, value * .8, value)
    cut = done.copy()
    cut[:, 2::3] = True
    zeros = np.zeros_like(steps)

    def following(v):
        return np.roll(v, -1, axis=1) * ~done

    data = dict(seed=seed, episode_step=steps, done=done, cut=cut, combat=combat, multi=~zeros.astype(bool),
                step_limit=reward < 0, reward=reward, value=value, macro_v=macro, action=zeros, logp=zeros,
                next_combat=following(combat), next_macro_v=following(macro), next_v=following(value))
    blocks = []
    for i in range(3):
        part = {k: v[:, i*3:i*3+3].flatten() for k, v in data.items()}
        scores = np.column_stack((part["value"], part["macro_v"], part["logp"]))
        if i == 2:
            scores = scores[::3]
        part.update(current=scores-.3, ema=scores-.1)
        blocks.append(part)
    return blocks


def assemble(blocks):
    return flatten(blocks, count=2, width=3, lanes=2)


def test_return_across_real_terminal_horizon_and_cap():
    d = assemble(example())
    np.testing.assert_allclose(d["actual"], [[.1, 0., 4.04, 4.02, 4.02, 4.],
                                             [.52, .52, .5, .5, -1., -1.]])
    assert d["current"].shape == (2, 7, 3)
    assert d["ema"].shape == (2, 7, 3)
    out = summarize(d, width=3)
    assert out["steps"] == 12 and out["episodes"] == 4 and out["caps"] == 1
    assert out["horizon_cuts"] == 3
    assert out["combat"]["shift"] == pytest.approx(.3)
    assert out["macro"]["shift"] == pytest.approx(.3)
    assert out["combat"]["alternatives"]["behavior"]["sign_changes"] == 0


def test_rebuilds_every_original_gae_and_continuation_target():
    d = assemble(example())
    variants_by_name = variants(d, width=3)
    reference = variants_by_name["behavior"]
    fields = ("reward", "value", "next_v", "done", "cut", "combat", "next_combat", "macro_v", "next_macro_v")
    for lane in range(2):
        for start in (0, 3):
            loc = (lane, slice(start, start+3))
            a, m = split_advantages(*(d[k][loc] for k in fields), gamma=1., lam=.95)
            np.testing.assert_array_equal(reference["adv"][loc], a)
            np.testing.assert_array_equal(reference["continuation"][loc], m)
            np.testing.assert_array_equal(reference["target"][loc], a+d["value"][loc].astype(np.float32))
    for k in ("target", "adv", "continuation"):
        midpoint = (reference[k]+variants_by_name["current"][k])*.5
        np.testing.assert_allclose(variants_by_name["midpoint"][k], midpoint, atol=1e-6)


def test_terminal_rewards_survive_refresh_and_nonterminal_cuts_bootstrap():
    d = assemble(example())
    modes = variants(d, width=3)
    for name in modes:
        t = modes[name]["target"]
        np.testing.assert_allclose(t[d["done"]], d["reward"][d["done"]], atol=1e-6)
        assert t[0, 5] == pytest.approx(d["next_v"][0, 5] - {
            "behavior": 0., "ema": .1, "midpoint": .15, "current": .3}[name], abs=1e-6)


@pytest.mark.parametrize("key", ["next_v", "next_macro_v", "next_combat", "seed", "episode_step"])
def test_corrupt_link_fails(key):
    blocks = example()
    if key == "seed":
        blocks[1][key][0] = "z"
    elif key == "episode_step":
        blocks[1][key][0] += 1
    else:
        blocks[0][key][2] = 0  # first lane cut bootstraps into a combat state
    with pytest.raises(ValueError):
        assemble(blocks)


def test_censored_tail_is_rejected():
    blocks = example()
    with pytest.raises(ValueError, match="next state"):
        assemble(blocks[:2])
    bad = deepcopy(blocks)
    bad[2]["done"][0] = False
    bad[2]["seed"][:3] = "b"
    bad[2]["episode_step"][:3] = [5, 6, 7]
    with pytest.raises(ValueError, match="future outcomes"):
        assemble(bad)


def test_no_predicted_change_is_no_evidence_of_transfer():
    d = assemble(example())
    for j, field in enumerate(("value", "macro_v")):
        d["current"][:, :-1, j] = d[field]
        d["current"][:, -1, j] = d["next_v" if j == 0 else "next_macro_v"][:, -1]
    result = summarize(d, width=3)
    for name in ("combat", "macro", "continuation"):
        assert result[name]["projection"] is None
        assert result[name]["target_rms"] == 0.
    assert projection(np.array([1., -1.]), np.array([.5, -.5])) == .5


def test_error_bootstrap_keeps_a_whole_seed_together():
    actual = np.zeros(3)
    old = np.ones(3)
    new = np.array([.5, .5, 2.])
    out = paired_errors(np.array(["a", "a", "b"]), old, new, actual)
    assert out["seeds"] == 2 and out["delta"] == .5
    assert out["bootstrap95"] == [-.75, 3.]
    assert paired_errors(np.array(["a"]*3), old, new, actual)["bootstrap95"] is None
