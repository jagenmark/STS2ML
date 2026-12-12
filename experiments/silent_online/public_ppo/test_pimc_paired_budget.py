from collections import Counter

import pytest

from pimc_paired_budget import choose_order, compare, conservative_win_interval, summarize


def test_conservative_interval_still_covers_unseen_disagreements():
    radius = 1 - .0125 ** (1 / 1536)
    assert conservative_win_interval(1536, 0, 0) == pytest.approx([-radius, radius])
    assert conservative_win_interval(2, 1, 0) == pytest.approx(
        [1 - .9875 ** .5 - (1 - .0125 ** .5), .9875 ** .5])
    low, high = conservative_win_interval(20, 2, 16)
    assert low < -.7 < high < 0
    assert conservative_win_interval(20, 16, 2) == pytest.approx([-high, -low])
    with pytest.raises(ValueError):
        conservative_win_interval(2, 2, 1)


def test_each_schedule_occupies_each_slot_equally():
    arms = ["default", "early", "wide"]
    rows = [choose_order(arms, i) for i in range(6)]
    assert len(set(rows)) == 6 and choose_order(arms, 6) == rows[0]
    for slot in zip(*rows, strict=True):
        assert Counter(slot) == dict.fromkeys(arms, 2)
    with pytest.raises(ValueError):
        choose_order(arms + ["more"], 0)


def arm(won, searches, cost, cap=False):
    return dict(receipt=dict(win=won, floor=30, a2=True, reached_a3_boss=False,
                             act3_boss1_clear=False, status="step_limit" if cap else "terminal"),
                seconds=10, search_ms=cost, roots=[{"switch": False}] * searches, skipped={})


def test_optional_commit_headroom_protects_the_training_supervisor(monkeypatch):
    from types import SimpleNamespace
    import sys
    from pimc_paired_budget import low_memory

    memory = dict(available=9 * 2**30, commit_free=6 * 2**30)
    monkeypatch.setitem(sys.modules, "ppo_long", SimpleNamespace(system_memory=lambda: memory))
    assert not low_memory(5., 6.)
    assert low_memory(5., 6.01)
    assert low_memory(9.01, 5.)


def test_paired_results_use_games_and_account_for_cost_per_root():
    rows = [dict(arms=dict(default=arm(False, 2, 20), other=arm(True, 4, 20))),
            dict(arms=dict(default=arm(True, 1, 10), other=arm(False, 2, 10)))]
    report = compare(rows, "default", "other", draws=256)
    assert report["won_instead"] == report["lost_instead"] == 1
    assert report["win"][0] == 0.
    assert report["relative_search_ms"] == pytest.approx([-.5] * 3)
    assert report["seconds"] == [0] * 3
    assert report["relative_episode_seconds"] == pytest.approx([0.] * 3)
    for row in rows:
        row["arms"]["other"]["seconds"] = 8
    assert compare(rows, "default", "other", draws=256)["relative_episode_seconds"] == pytest.approx([-.2] * 3)


def test_no_eligible_roots_and_step_limit_remain_visible():
    rows = [dict(arms=dict(default=arm(False, 0, 0, cap=True), policy=arm(False, 0, 0)), retries=["retry"])]
    report = summarize(rows, ["default"])
    assert report["arms"]["default"]["caps"] == report["retries"] == 1
    assert report["vs_policy"]["default"]["seeds"] == 1
    assert "relative_search_ms" not in report["vs_policy"]["default"]
    assert report["vs_policy"]["default"]["conservative_win_95"] == pytest.approx([-.9875, .9875])
    assert compare([], "default", "other") is None
