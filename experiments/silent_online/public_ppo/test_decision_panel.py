"""Statistical and action-selection contracts without a live game."""

import numpy as np
import pytest

from decision_panel import MODES, choose
from decision_report import compare_rules, factorial, load_panel, report
from policy_pilot import digest, write


@pytest.mark.parametrize("p", [[1.], [.05, .5, 0., .45], [.5, .5]])
def test_uniform_alignment_and_sample_parity(p):
    p = np.array(p)
    original = np.random.default_rng([21129, 2, 60000])
    rng = np.random.default_rng([21129, 2, 60000])
    for temp in (1, 0, .5, 1, 0, 1):
        baseline = original.choice(len(p), p=p)
        actual = choose(p, temp, rng)
        assert p[actual] > 0
        if temp == 1:
            assert actual == baseline
        elif temp == 0:
            assert actual == int(p.argmax())
    assert original.random() == rng.random()


def create_panel(path):
    modes = {k: MODES[k] for k in ("sample", "macro", "combat", "greedy")}
    cfg = path / "manifest.json"
    write(cfg, dict(seed_start=0, seeds=2, block=1, action_selection=modes, lanes=2, weights="ema",
                    schema=13, actor_dll_sha256="dll", host_sha256="host", runtime_sha256="files",
                    checkpoint_sha256="ck", act_list="seeded", panel="eval", max_episode=3000, rng_entropy=[42]))
    for i in range(2):
        seed = f"TIME1129_EVAL_{i:07d}"
        for mode in modes:
            win = mode in ("combat", "greedy") and i == 0
            row = dict(seed=seed, source=seed, status="terminal" if not i else "step_limit",
                       steps=500 if not i else 3000, phases={"combat_play": 500 if not i else 3000},
                       floor=49, start_floor=1, a1=True, a2=True, act1_name="Overgrowth", win=win,
                       bosses=[dict(key=[3, 15]), dict(key=[3, 16])], first_repeat=None,
                       choices={}, last=["combat_play", "Boss", "end_turn"])
            write(path / f"{mode}-{i:07d}.json", dict(manifest=digest(cfg), mode=mode, rows=[row]))


def test_factorial_effect_separates_combat_from_macro_and_counts_caps(tmp_path):
    create_panel(tmp_path)
    result = report(tmp_path)
    assert result["modes"]["greedy"]["win"] == 1
    assert result["modes"]["greedy"]["boss2"] == 2
    assert len(result["modes"]["greedy"]["caps"]) == 1
    assert result["paired"]["greedy"]["gained"] == 1
    effects = result["factorial"]["win"]
    assert effects["combat"]["delta"] == .5
    assert effects["macro"]["delta"] == effects["interaction"]["delta"] == 0
    assert effects["combat"]["bootstrap95"] == [0, 1]
    assert report(tmp_path, export=True)["seed_rows"]["greedy"][0][:6] == [0, 1, 1, 1, 1, 1]
    assert all(r["changed"] == 0 for r in compare_rules(tmp_path, tmp_path).values())


def test_partial_analysis_only_includes_complete_pairs(tmp_path):
    create_panel(tmp_path)
    _, panel = load_panel(tmp_path)
    panel["combat"][1]["seed"] = "unpaired"
    with pytest.raises(ValueError, match="Unpaired"):
        factorial(panel)
    (tmp_path / "macro-0000001.json").unlink()
    with pytest.raises(FileNotFoundError):
        report(tmp_path)
    assert all(arm["seeds"] == 1 for arm in report(tmp_path, True)["modes"].values())
    wrong = tmp_path / "greedy-0000000.json"
    wrong.write_bytes((tmp_path / "sample-0000000.json").read_bytes())
    with pytest.raises(ValueError, match="protocol"):
        report(tmp_path, True)
