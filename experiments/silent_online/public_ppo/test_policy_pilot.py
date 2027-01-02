import json
import math

import pytest

from policy_pilot import ARMS, FOLLOWUP, digest, environment, paired, paired_win_summary, report, validate, write
from policy_shift import compare


def receipt(i, won=False, floor=11):
    seed = f"TIME1129_EVAL_{i:07d}"
    return dict(seed=seed, source=seed, start_floor=1, win=won, floor=floor,
                act1_name="Overgrowth", a1=False, a2=False, steps=68, status="terminal")


def test_environment_excludes_inherited_experiments_and_uses_same_potion_host(monkeypatch):
    monkeypatch.setenv("PUBLIC_NO_TYPE_PRIOR", "1")
    monkeypatch.setenv("PUBLIC_POISON_MASK", "ban")
    monkeypatch.setenv("SILENT_NIGHT_TARGET", "1")
    cfg = dict(first=20, seeds=12, train_seed=154, horizon=128, minibatch=128)
    control = environment("control", cfg)
    assert not set(("PUBLIC_NO_TYPE_PRIOR", "PUBLIC_POISON_MASK", "SILENT_NIGHT_TARGET")) & control.keys()
    assert control["PUBLIC_EVAL_SEEDS"] == "32"
    assert environment("kind", cfg) == control | {"PUBLIC_NO_TYPE_PRIOR": "1"}
    assert environment("potions", cfg) == environment("potions_control", cfg) | {"PUBLIC_POTION_CHOICES": "1"}
    assert environment("fraction", cfg) == control | {"PUBLIC_TURN_HP_FRACTION": "1"}


def test_eval_fails_closed_on_errors_and_wrong_seeds():
    rows = [receipt(12), receipt(13)]
    cfg = dict(first=12, seeds=2)
    validate(rows, cfg)
    validate([rows[0], dict(rows[1], steps=3000, status="step_limit")], cfg)
    for bad in (rows[0], receipt(14), dict(rows[1], source="another"),
                dict(rows[1], status="host_error"), dict(rows[1], steps=3001),
                dict(rows[1], steps=3000, win=True, status="step_limit")):
        with pytest.raises(ValueError):
            validate([rows[0], bad], cfg)


def test_exact_pairing_uses_seed_and_handles_no_discordances():
    a = [receipt(i, i == 0) for i in range(5)]
    b = [receipt(i, True) for i in reversed(range(5))]
    assert paired(a, a)["exact_two_sided_p"] == 1
    assert paired(a, b) == dict(gained=4, lost=0, floor_delta=0, exact_two_sided_p=.125)
    with pytest.raises(ValueError):
        paired(a, b[1:])
    with pytest.raises(ValueError):
        paired(a, [*b[:-1], dict(b[-1], act1_name="Underdocks")])


@pytest.mark.parametrize("gained,lost", [
    (0, 0), (0, 1), (6, 0), (2, 2), (3, 2), (1, 7), (9, 3),
    (550, 550), (501, 600), (1075, 0), (2048, 2),
])
def test_paired_matches_exact_binomial_tail(gained, lost):
    n = gained + lost
    # Include a shared loss and a shared win outside the discordant pairs.
    before = [receipt(i, gained <= i < n or i == n + 1) for i in range(n + 2)]
    after = [receipt(i, i < gained or i == n + 1) for i in reversed(range(n + 2))]
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    assert paired(before, after) == dict(
        gained=gained, lost=lost, floor_delta=0, exact_two_sided_p=min(1., 2 * tail / (1 << n)))


def test_paired_numpy_wins_avoid_fixed_width_coefficient_overflow():
    import numpy as np

    before = [receipt(i, np.bool_(28 <= i < 62)) for i in range(63)]
    after = [receipt(i, np.bool_(i < 28)) for i in range(63)]
    expected = 2 * sum(math.comb(62, i) for i in range(29)) / (1 << 62)
    assert paired(before, after) == dict(
        gained=28, lost=34, floor_delta=0, exact_two_sided_p=expected)


def test_paired_rejects_empty_or_duplicate_panels():
    rows = [receipt(0), receipt(1)]
    duplicate = [*rows, rows[0]]
    for before, after in [([], []), (duplicate, rows), (rows, duplicate)]:
        with pytest.raises(ValueError, match="Incomplete pairing"):
            paired(before, after)


def test_shift_aligns_choices_and_handles_new_actions():
    a = dict(x=dict(phase="card_reward", mass={"card": .6, "skip": .4}))
    b = dict(x=dict(phase="card_reward", mass={"skip": .4, "card": .1, "use_potion/0": .5}))
    with pytest.raises(ValueError):
        compare(a, b)
    result = compare(a, b, allow_new=True)["card_reward"]
    assert result["changed"] == result["expanded"] == 1
    assert result["mean_tv"] == .5
    assert result["mean_probability"]["use_potion/"] == [0, .5]


def test_seed_interval_uses_pairs_and_does_not_depend_on_order():
    a = [receipt(i, i < 8) for i in range(64)]
    b = [receipt(i, 6 <= i < 12) for i in range(64)]
    result = paired_win_summary(a, b)
    assert result == paired_win_summary(a[::-1], b)
    assert result["win_delta"] == -2 / 64
    assert result["bootstrap95"][0] < 0 < result["bootstrap95"][1]
    assert (result["gained"], result["lost"]) == (4, 6)


def test_report_checks_checkpoint_chain_and_randomization(tmp_path):
    cfg = dict(first=10, seeds=1, generations=1, horizon=128, minibatch=128,
               files={"initial.npz": "input"}, arms=ARMS)
    write(tmp_path / "manifest.json", cfg)
    for arm, options in ARMS.items():
        path = tmp_path / arm
        path.mkdir()
        (path / "v001.npz").write_bytes(b"fixture")
        sha = digest(path / "v001.npz")
        write(path / "panel.json", dict(arm=arm, options=dict.fromkeys(options, True), checkpoint=sha,
                                        seconds=1., rows=[receipt(10, arm.startswith("potions"))]))
        metrics = dict(version=0, behavior_sha="input", epochs=2, unique=512, optimizer_steps=8,
                       gamma=1, fresh_decision_fraction=1, minibatch_order_sha256="same",
                       prefight_rows=2, behavior_logp_max_error=1e-6)
        write(path / "training.json", [dict(seconds=2., metrics=metrics, sha256=sha)])
    report(tmp_path)
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["arms"]["potions"]["paired"]["gained"] == 0
    write(tmp_path / "manifest.json", dict(cfg, panel_arms=FOLLOWUP))
    report(tmp_path)
    result = json.loads((tmp_path / "report.json").read_text())
    assert set(result["arms"]) == set(FOLLOWUP)
    assert "vs_map" not in result["arms"]["routes"]
    assert result["arms"]["routes"]["paired"]["bootstrap95"] == [0, 0]
    write(tmp_path / "manifest.json", cfg)
    (tmp_path / "kind/v001.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed weights"):
        report(tmp_path)
