"""Short hand-built episodes, without actors or checkpoints."""
import numpy as np
import pytest

from aux_coverage import compare_blocks, episode, reconstruct, summarize


def sample(width=4):
    # First game through row 5. The second game ends at the boundary.
    # Row 2 is the first macro entry on floor two, row 3 is a repeat.
    data = dict(reward=[0., .02, 0., 0., 0., 0., 0., 0.],
                done=[False]*5+[True, False, True],
                combat=[False, True, False, False, True, True, True, True],
                seed=["a"]*6+["b"]*2, episode_step=[1, 2, 3, 4, 5, 6, 1, 2],
                actual=[.02, .02]+[0.]*6)
    d = {k: np.array([v]) for k, v in data.items()}
    d["cut"] = d["done"] | (np.arange(8) % width == width-1)
    d["step_limit"] = np.zeros_like(d["done"])
    d["next_combat"] = np.roll(d["combat"], -1, axis=1) & ~d["done"]
    return d


def test_repeated_floor_and_boundary_terminal():
    x, seeds = reconstruct(sample(), width=4)
    assert seeds == {"a", "b"}
    assert np.flatnonzero(x["direct"][0, :, 2]).tolist() == [4, 5, 6, 7]
    assert np.flatnonzero(x["added"][0, :, 2]).tolist() == [0, 2]
    stats = summarize(x, 4)["reconstructed"]
    assert stats["closed"]["all"] == [8, 4, 2, 4, 2, 0, 4.25, 1.75]
    assert stats["per_emission_block"][1]["backfill"] == dict(rows=2, known=[2]*3, win_positive=0)
    assert not x["pending"].any()


def test_only_first_macro_per_floor_across_multiple_cuts():
    x, _ = reconstruct(sample(2), width=2)
    assert np.flatnonzero(x["added"][0, :, 2]).tolist() == [0, 2]
    assert x["emitted"][:, 2].tolist() == [0, 0, 2, 0]


def test_block_comparison_checks_counts_and_identity():
    x, _ = reconstruct(sample(), width=4)
    panel = dict(arrays="sha", **summarize(x, 4))
    blocks = summarize(x, 4)["reconstructed"]["per_emission_block"]
    obs = dict(behavior=21292, arrays="sha", known_fields=["floors", "boss", "win"], blocks=blocks)
    assert compare_blocks(obs, panel) == 2
    with pytest.raises(ValueError, match="capture"):
        compare_blocks(dict(obs, arrays="other"), panel)
    blocks[0]["macro"]["known"][1] += 1
    with pytest.raises(ValueError, match="block 1"):
        compare_blocks(obs, panel)


def test_open_episode_has_no_direct_or_emitted_outcomes():
    d = sample()
    d["done"][0, 7] = False
    d["actual"][0, 6:] = 7.06
    d["combat"][0, 6] = False
    x, _ = reconstruct(d, width=4)
    assert summarize(x, 4)["reconstructed"]["open"]["win"] == [2, 0, 0, 0, 0, 1, None, None]
    with pytest.raises(ValueError, match="cap"):
        reconstruct(d, 4, followup=2998)
    d["actual"][0, 6:] = 4.
    with pytest.raises(ValueError, match="tail"):
        reconstruct(d, 4)


def test_act_and_boss_before_payment():
    rewards = np.array([2]*16+[0, 10]+[2]*16+[0, 50]+[2]*15+[150, 2, 400])
    combat = np.isin(rewards, [0, 150, 400])
    acts, _, clear, win = episode(rewards, combat, 7.06, True, 4)
    assert win and acts[17] == 1 and acts[18] == 2 and acts[36] == 3
    assert np.flatnonzero(clear).tolist() == [16, 34, 51, 53]
    combat[16] = False
    with pytest.raises(ValueError, match="boss"):
        episode(rewards, combat, 7.06, True, 4)


@pytest.mark.parametrize("field,value", [
    ("step_limit", True), ("cut", True), ("episode_step", 0), ("actual", 1.), ("next_combat", False),
])
def test_bad_panel(field, value):
    data = sample()
    data[field][0, 0] = value
    with pytest.raises(ValueError):
        reconstruct(data, 4)
