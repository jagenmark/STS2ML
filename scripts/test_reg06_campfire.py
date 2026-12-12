"""REG-06 offline checks. The frozen lab and game engines are unnecessary."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reg06_campfire as trial
import reg06_report as report


def game(phase="rest_site"):
    legal = [SimpleNamespace(kind="choose_option", args={"option_index": i}) for i in [1, 0]]
    return SimpleNamespace(phase=phase, _pending=(object(), legal),
                           _state={"options": [dict(option_id="SMITH"), dict(option_id="HEAL")]})


def draw(p, t, rng):
    assert t == 1.
    return int(rng.choice(len(p), p=p))


def test_menu_uses_original_action_order_and_advances_rng_once():
    rng = np.random.default_rng(128)
    shadow = deepcopy(rng)
    original, other = np.array([1., 0.]), np.array([0., 1.])
    audit = Counter()
    seen = game()
    index, used = trial.decide(seen, rng, original, lambda offered: other if offered is seen else None,
                               draw, audit, False)
    assert index == draw(other, 1., shadow) == 1 and used is other
    assert rng.random() == shadow.random()
    assert audit == {"menus": 1, "changes": 1, "HEAL>SMITH": 1}


@pytest.mark.parametrize("phase", ["card_select", "card_reward", "map_select", "event_choice", "combat_play"])
def test_other_decisions_stay_with_recipient(phase):
    def forbidden(*args):
        pytest.fail("Donor queried outside rest_site")

    rng, audit, p = np.random.default_rng(88), Counter(), np.array([.56, .44])
    prior = deepcopy(rng)
    index, used = trial.decide(game(phase), rng, p, forbidden, draw, audit, False)
    assert index == draw(p, 1., prior) and used is p
    assert not audit and rng.random() == prior.random()


def test_same_model_catches_probability_drift_even_if_action_unchanged():
    with pytest.raises(ValueError, match="probabilities"):
        trial.decide(game(), np.random.default_rng(12), np.array([1., 0.]),
                     lambda g: np.array([.99999, .00001]), draw, Counter(), True)
    with pytest.raises(ValueError, match="legal menu"):
        trial.decide(game(), np.random.default_rng(12), np.array([1., 0.]),
                     lambda g: np.array([1.]), draw, Counter(), False)


def test_forced_site_consumes_one_draw():
    forced = game()
    forced._pending[1].pop()
    rng, p, audit = np.random.default_rng(12), np.ones(1), Counter()
    prior = deepcopy(rng)
    assert trial.decide(forced, rng, p, lambda g: p, draw, audit, True)[0] == draw(p, 1., prior)
    assert audit == {"menus": 1} and rng.random() == prior.random()


def test_block_gate_and_phase_order():
    assert len(trial.tasks("identity")) * trial.BLOCK == 192
    for arm in trial.ARMS:
        ids = [first for who, donor, first in trial.tasks("identity") if who == donor == arm]
        assert ids == [trial.FIRST + 16 * x for x in (0, 51, 102, 153, 204, 255)]
        jobs = trial.tasks(arm)
        assert all(a == arm and d != arm for a, d, _ in jobs)
        assert [x for _, _, x in jobs] == list(range(8347000, 8351096, 16))
    assert len({trial.receipt(job) for phase in ("identity", *trial.ARMS) for job in trial.tasks(phase)}) == 524


@pytest.mark.parametrize("stamp", [trial.OPEN - 1, trial.LAST, trial.STOP])
def test_no_launch_outside_original_window(monkeypatch, stamp):
    monkeypatch.setattr(trial.time, "time", lambda: stamp)
    with pytest.raises(ValueError, match="launch window"):
        trial.check_launch()


def test_identity_checks_every_field_and_menu_coverage(monkeypatch):
    # The frozen validator separately enforces unique seeds, fresh runs and termination.
    monkeypatch.setitem(sys.modules, "policy_pilot", SimpleNamespace(validate=lambda rows, cfg: None))
    ref = dict(seed="seed", act1_name="Act1", win=False, status="terminal", phases={"rest_site": 2},
               steps=2, choices={"macro_top_sum": 1.25})
    original = {"start": [ref]}
    task = trial.tasks("identity")[0]
    record = dict(task=task, rows=[deepcopy(ref)], audit=[{"menus": 2}])
    trial.verify(task, record, original)
    record["rows"][0]["choices"]["macro_top_sum"] += 1e-10
    with pytest.raises(ValueError, match="Identity mismatch"):
        trial.verify(task, record, original)
    record["audit"][0]["menus"] = 1
    with pytest.raises(ValueError, match="Incomplete menu trace"):
        trial.verify(task, record, original)
    record["rows"][0]["act1_name"] = "Another"
    with pytest.raises(ValueError, match="Unpaired seed"):
        trial.verify(task, record, original)


def test_control_gains_losses_and_interval_reproduce_reg04():
    baseline = trial.read(trial.PROOF)["panels"]
    before, after = [baseline[arm]["stages"] for arm in trial.ARMS]
    result = report.comparisons({"start": before}, {"start": after}, 4096)
    assert result == {"start": dict(gained=354, lost=158, delta=196/4096, ci95=[152/4096, 240/4096])}


def test_stages_orient_both_directions_toward_a():
    base = {"start": "40555", "A": "51505"}
    swaps = {"start": "55045", "A": "35055"}
    out = report.by_stage(base, swaps)
    assert out["start"]["4"] == {"gained": 1, "lost": 1}
    assert out["A"]["3"] == {"gained": 1, "lost": 0}
    assert out["shared"] == {"both_gain": 1, "both_lose": 1, "opposite": 2}
    with pytest.raises(ValueError):
        report.by_stage(base, {"start": "55045"})


def test_paired_joint_resampling_preserves_shared_seed_signs():
    example = {"start": "00515", "A": "51510"}
    same = {"start": "51515", "A": "51515"}
    effects = report.comparisons(example, same, 5)
    assert effects["start"]["gained"] == effects["A"]["gained"] == 1
    assert effects["average_A_menu"]["delta"] == 0.
    assert effects["interaction"]["delta"] == -.4
    aligned = np.array([1, -1, 0, 1, 0])
    assert report.joint(aligned, aligned)["average_A_menu"]["ci95"] == [0., 0.]
    assert report.joint(aligned, -aligned)["interaction"]["ci95"] == [0., 0.]


@pytest.mark.parametrize("swaps", [{}, {"A": "125"}, {"start": "12"}, {"start": "156"}])
def test_omit_incomplete_directions(swaps):
    with pytest.raises(ValueError):
        report.comparisons({"start": "125"}, swaps, 3)


def test_log_budget_only_decreases_when_storage_tightens():
    assert trial.log_allowance(25) == .65
    assert trial.log_allowance(23.95) == pytest.approx(.38)
    for free in (23.95, 24., 24.5):
        assert free - trial.log_allowance(free) - .04 - .03 - .20 >= 23.3 - 1e-10


def test_no_action_change_requires_same_outcome(monkeypatch):
    monkeypatch.setitem(sys.modules, "policy_pilot", SimpleNamespace(validate=lambda rows, cfg: None))
    ref = dict(seed="seed", act1_name="Act1", win=False, status="terminal", phases={"rest_site": 1},
               act=3, floors=[17, 16, 16], floor=49, steps=1, bosses=[], last=["rest_site", "", ""],
               a1=True, a2=True)
    task = trial.tasks("start")[0]
    record = dict(task=task, rows=[dict(ref, win=True)], audit=[{"menus": 1}])
    with pytest.raises(ValueError, match="Unchanged game drift"):
        trial.verify(task, record, {"start": [ref]})
    record["audit"] = [dict(menus=1, changes=1, **{"HEAL>SMITH": 1})]
    trial.verify(task, record, {"start": [ref]})


def test_public_result_reproduces_both_directions_and_their_interaction():
    data = trial.read(report.EVIDENCE)
    effects = report.reproduce(data)
    assert data["identity"]["games"] == 192 and data["identity"]["menus"] == 1383
    for arm, gains, losses, wins, low, high in [
        ("start", 167, 124, 293, 9, 77),
        ("A", 173, 248, 371, -115, -35),
    ]:
        assert data["hybrid"][arm]["counts"][-1] == wins
        assert effects[arm] == dict(gained=gains, lost=losses, delta=(gains-losses)/4096,
                                    ci95=[low/4096, high/4096])
        assert len(data["hybrid"][arm]["cap_seeds"]) == 1
    assert effects["average_A_menu"]["delta"] == 59/4096
    assert effects["interaction"]["delta"] == 32/4096
    lo, hi = effects["interaction"]["ci95"]
    assert lo < 0 < hi


def test_reproduction_detects_different_seed_pairing_with_identical_marginals():
    data = trial.read(report.EVIDENCE)
    s = data["hybrid_stages"]["start"]
    data["hybrid_stages"]["start"] = s[1:] + s[:1]
    with pytest.raises(ValueError, match="intervals differ"):
        report.reproduce(data)
