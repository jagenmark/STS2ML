"""The offline budget comparison must never train, branch the main episode or score on its search worlds."""

from dataclasses import replace
from types import SimpleNamespace
import pytest

import pimc_v2 as v
from pimc_budget_probe import Panel, compare_rows


class FrozenPanel(Panel):
    def __init__(self):
        super().__init__(SimpleNamespace(budget=v.Budget()), SimpleNamespace(digest="trial", stage="other"))
        self.jobs = []

    def simulate(self, jobs, budget):
        self.jobs.extend((a, s, budget.rollout_turns) for a, s in jobs)
        return [dict(steps=2, score=float(a), won=False, resolved=True, cleared=a == 5, hp=2*a)
                for a, _ in jobs]


def test_fresh_worlds_and_full_charge_for_each_schedule():
    p = FrozenPanel()
    res = p.compare([9, 8, 7, 6, 5, 4], 0, {"wide": ((6, 1),), "also": ((6, 1),)}, 3, salt="new")
    assert [r["action"] for r in res["choices"].values()] == [3, 5, 5]
    assert len(set(p.jobs)) == len(p.jobs)
    assert res["choices"]["wide"]["jobs"] == res["choices"]["also"]["jobs"] == 6
    assert res["choices"]["wide"]["steps"] == res["choices"]["also"]["steps"] == 12
    trained = {s for _, s, k in p.jobs if k == 2}
    scored = {s for _, s, k in p.jobs if k == 32}
    assert not trained.intersection(scored) and len(scored) == 3
    assert len(res["outcomes"]["5"]) == 3
    assert len(p.jobs) < sum(r["jobs"] for r in res["choices"].values()) + 6
    report = compare_rows([dict(res, index=2), dict(res, index=2)], "wide")
    assert report["represented_seeds"] == 1
    assert report["improved"] == 6 and report["worsened"] == 0
    assert report["clear"] == [1, 1, 1]
    assert report["hp"] == [4, 4, 4]


def test_tied_actions_skip_validation_and_still_count_in_deltas():
    same = FrozenPanel().compare([5, 3], 0, {"wide": ((6, 1),)}, 2, salt="new")
    assert same["outcomes"] == {}
    changed = FrozenPanel().compare([9, 8, 7, 6, 5, 4], 0, {"wide": ((6, 1),)}, 2, salt="new")
    rows = [dict(same, index=1), dict(changed, index=2)]
    report = compare_rows(rows, "wide")
    assert report["roots"] == 2 and report["pairs"] == 2 and report["disagreements"] == 1
    assert report["clear"][0] == 0.5
    assert report["score"][0] == 1.
    changed["outcomes"]["5"][0].update(resolved=False, cleared=False)
    report = compare_rows(rows, "wide")
    assert report["unresolved"] == 1 and report["clear_bounds"] == [.25, .5]
    assert report["clear"] is None and report["hp"] is None
    changed["outcomes"]["3"].pop()
    with pytest.raises(ValueError, match="Unpaired"):
        compare_rows(rows, "wide")


def test_reject_reuse_of_search_world():
    with pytest.raises(ValueError, match="independent"):
        FrozenPanel().compare([9, 8, 7, 6, 5, 4], 0, {"wide": ((6, 1),)}, 3, salt=v.Budget().experiment_salt)


@pytest.mark.parametrize("stage", v.BOSS_STAGES)
def test_nonfinal_stop_is_paired_and_never_skips_final_worlds(stage, monkeypatch):
    root = SimpleNamespace(stage=stage, digest="frozen")
    spec = v.EarlyStopBudget(nonfinal_stop_gain=0.001)
    monkeypatch.setattr(v, "beam_search", lambda *args: list(range(6)))
    seen = []

    def drive(lanes, jobs, inference, executor, make_rollout, *, stream):
        seen.append(jobs)
        # All absolute scores differ greatly between worlds. Each paired gain is tiny.
        return [float(seed % 10) + 0.0005 * (a != 5) for a, seed in jobs]

    monkeypatch.setattr(v, "drive", drive)
    result = v.search(root, [1.] * 6, 0., spec, [], None, None, v.Profile(), baseline=5)
    assert result[0] == 5 and len(seen[0]) == 8
    assert all(any(a == 5 and seed == world for a, seed in jobs) for jobs in seen for _, world in jobs)
    if stage == "act3_boss2":
        assert spec.at_stage(stage) == v.Budget()
        assert len(seen) == 3 and result[2][-1]["extra_turns"] == 1
        assert result[3]["reason"] == "insufficient_gain"
    else:
        assert len(seen) == 1 and result[3]["paired_worlds"] == 2
        assert result[3]["reason"] == "early_baseline"


def test_one_gain_in_a_previous_world_keeps_the_extension():
    spec = v.EarlyStopBudget(nonfinal_stop_gain=0.001)
    world = v.world_seed(spec.experiment_salt, "frozen", 0)

    def simulate(jobs, extra_turns):
        # The average is below the stopping gain, but one paired trial exceeds it.
        return [0.0015 if seed == world and a == 1 else 0. for a, seed in jobs]

    args = [1, 0, 2, 3]
    reference = v.sequential_halving(args, v.Budget(), "frozen", simulate, baseline=0)
    trial = v.sequential_halving(args, spec, "frozen", simulate, baseline=0)
    assert trial == reference and len(trial[2]) == 3


def test_early_stop_waits_for_two_worlds_and_records_only_real_savings():
    spec = v.EarlyStopBudget(nonfinal_stop_gain=0., halving_schedule=((4, 1), (2, 1)))

    def zero(jobs, extra_turns):
        return [0.] * len(jobs)

    for extra, reason in [(0, "baseline_best"), (1, "early_baseline")]:
        _, _, rounds, gate = v.sequential_halving(
            [0, 1, 2, 3], replace(spec, extra_worlds=extra), "frozen", zero, baseline=0)
        assert len(rounds) == 2 and gate["reason"] == reason
    with pytest.raises(ValueError):
        spec.at_stage("unknown")
    for bad in (-1., float("nan"), float("inf"), spec.min_switch_gain):
        with pytest.raises(ValueError):
            v.EarlyStopBudget(nonfinal_stop_gain=bad)


def test_probe_counts_actual_saved_jobs_even_without_any_change_of_action():
    p = FrozenPanel()
    result = p.compare([9, 8, 7, 6], 3, {}, 4, salt="new", nonfinal_stop_gain=.001)
    assert result["choices"]["stop-0.001"]["jobs"] == 8
    assert result["choices"]["default"]["jobs"] == 16
    assert result["choices"]["stop-0.001"]["reason"] == "early_baseline"
    assert result["outcomes"] == {}


def test_nonfinal_override_preserves_the_full_act3_final_budget():
    schedule = v.parse_schedule("8x1,4x1,2x2")
    budget = v.StageBudget(nonfinal_schedule=schedule, close_gap=0.1, boss_extra_turns=3)
    assert budget.at_stage("act3_boss2") is budget
    for stage in ("other", "act3_boss1"):
        adjusted = budget.at_stage(stage)
        assert adjusted.halving_schedule == schedule and adjusted.close_gap == 0
        assert adjusted.experiment_salt == budget.experiment_salt
    assert budget.halving_schedule == v.Budget().halving_schedule
    with pytest.raises(ValueError):
        budget.at_stage("unknown")
    p = FrozenPanel()
    p.root.stage = "act3_boss2"
    r = p.compare([9, 8, 7, 6, 5, 4], 0, {"wide": schedule}, 3, salt="new", keep_final=True)
    assert r["choices"]["default"] == r["choices"]["wide"]
    assert not r["outcomes"]


@pytest.mark.parametrize("stage", v.BOSS_STAGES)
def test_real_search_applies_stage_override_before_halving(stage, monkeypatch):
    seen = []
    root = SimpleNamespace(stage=stage, digest="frozen")
    spec = v.StageBudget(nonfinal_schedule=v.parse_schedule("8x1,4x1,2x2"))
    monkeypatch.setattr(v, "beam_search", lambda *args: list(range(8)))

    def drive(lanes, jobs, inference, executor, make_rollout, *, stream):
        seen.append(len({a for a, _ in jobs}))
        return [0.] * len(jobs)

    monkeypatch.setattr(v, "drive", drive)
    result = v.search(root, [1.] * 8, 0., spec, [], None, None, v.Profile(), baseline=0)
    assert result[0] == 0
    if stage == "act3_boss2":
        assert seen == [4, 2, 2] and result[2][-1]["extra_turns"] == 1
    else:
        assert seen == [8, 4, 2] and all(r["extra_turns"] == 0 for r in result[2])
