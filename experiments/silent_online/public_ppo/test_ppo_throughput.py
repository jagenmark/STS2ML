import pytest

from ppo_throughput import progress, summarize


def segment(version, start):
    def row(i, dispatch, barrier, learn, end):
        return dict(version=version + i, unique=120, dispatch=start + dispatch, barrier=start + barrier,
                    learner_start=start + learn, learner_end=start + end)

    return [row(0, 0, 5, 5, 25), row(1, 5, 16, 25, 34),
            row(2, 25, 37, 37, 51), row(3, 37, 47, 51, 60)]


def test_overlap_is_not_summed_and_restarts_count_once():
    a, b = segment(0, 0), segment(4, 90)
    a[2]["behavior_logp_max_error"] = 0
    result = summarize([a, b])
    first = result["windows"][0]
    assert first["actors_last"] == first["learner_last"] == first["diagnostics"] == 1
    assert first["overlap_intervals_s"] == 26
    assert first["learner_wait_s"] == 3
    assert first["actor_wait_s"] == first["actor_wait_diagnostics_s"] == 4
    assert result["windows"][1]["actor_wait_diagnostics_s"] == 0
    assert first["decisions_per_second"] == 240 / 26
    assert result["wall_decisions_per_second"] == 960 / 150
    assert summarize([a], 1)["windows"][0]["decisions_per_second"] == 120 / 12


def test_actor_progress_belongs_to_second_endpoint_and_excludes_replays():
    a = segment(10, 0)
    for r in a:
        r.update(combat_decisions=90, macro_decisions=30)
    a[2].update(combat_decisions=80, macro_decisions=70, unique=150)
    end = dict(status="terminal", floor=40, steps=660)
    receipts = [dict(end, version=11), dict(end, version=12), dict(end, version=12, replayed=True),
                dict(version=12, status="step_limit"), dict(version=13, status="host_error")]
    result = summarize([a], 1, episodes=receipts)
    w = result["windows"][0]
    assert w["decisions_per_second"] == 150 / 12
    assert w["combat_per_second"] == 80 / 12 and w["macro_fraction"] == 70 / 150
    assert w["fresh_terminals"] == w["fresh_step_limits"] == 1
    assert w["fresh_other"] == 0
    assert w["fresh_terminal_floors_per_hour"] == 40 * 300
    assert w["fresh_steps_per_floor"] == 16.5
    assert result["wall_progress"]["fresh_terminals"] == 2
    assert summarize([a], episodes=receipts)["windows"][0]["fresh_other"] == 1
    assert summarize([a], episodes=[])["windows"][0]["fresh_steps_per_floor"] is None


def test_one_pass_over_unordered_receipts_across_restarts():
    a, b = segment(10, 0), segment(14, 90)
    receipts = [
        dict(version=17, status="step_limit"),
        dict(version=14, status="terminal", floor=5, steps=50),
        dict(version=12, status="terminal", floor=2, steps=10),
        dict(version=16, status="terminal", replayed=True),
        dict(version=15, status="host_error"),
        dict(version=9), dict(version=18),
        dict(version=16, status="terminal", floor=0, steps=7),
        dict(version=12, status="terminal", floor=1, steps=8),
        dict(version=13, status="host_error"),
    ]
    report = summarize([a, b], episodes=iter(receipts))
    first, second = report["windows"]
    assert (first["fresh_terminals"], first["fresh_step_limits"], first["fresh_other"]) == (2, 0, 1)
    assert first["fresh_steps_per_floor"] == 6
    assert (second["fresh_terminals"], second["fresh_step_limits"], second["fresh_other"]) == (1, 1, 0)
    assert second["fresh_steps_per_floor"] is None
    # Both leading updates of the restart count only towards wall progress.
    assert report["wall_progress"] == dict(
        fresh_terminals=4, fresh_step_limits=1, fresh_other=2,
        fresh_terminals_per_hour=4 * 3600 / 150, fresh_terminal_floors_per_hour=8 * 3600 / 150,
        fresh_steps_per_floor=75 / 8,
    )
    assert progress(a + b, 150, receipts) == report["wall_progress"]


def test_rejects_missing_versions_reset_clocks_and_nonoverlap():
    a = segment(0, 0)
    with pytest.raises(ValueError):
        summarize([a, segment(4, 90)], 1)
    for b in (segment(5, 90), segment(4, 0)):
        with pytest.raises(ValueError):
            summarize([a, b])
    a[2]["dispatch"] = 34
    with pytest.raises(ValueError):
        summarize([a])
