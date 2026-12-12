"""The offline budget comparison must never train, branch the main episode or score on its search worlds."""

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
