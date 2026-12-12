import pytest

from ppo_throughput import summarize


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
