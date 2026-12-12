"""Synthetic data for the main-run audit. No host, weights or GPU."""
import json

import numpy as np
import pytest

from win_trend import audit, check_dashboard, interval, logs, split_delta


def example(tmp_path):
    def save(name, records):
        (tmp_path / name).write_bytes(b"".join(json.dumps(x).encode() + b"\n" for x in records))

    def game(v, i):
        seed = f"train_{v}_{i}"
        capped, replayed = i == 2, i == 3
        return dict(version=v, win=(i == 0 and v < 5) or replayed, act1_name="Docks", act=3, floor=49,
                    floors=[17, 16, 16], act_floor=16, seed=seed, source=seed, start_floor=1,
                    status="step_limit" if capped else "terminal", steps=3000 if capped else 900,
                    replayed=replayed, replay_kind="seed" if replayed else None, a1=True, a2=True)

    for a, b in ((1, 5), (5, 10)):
        save(f"metrics-{a}-ok.jsonl",
             [dict(version=v, unique=10, combat_decisions=9, macro_decisions=1, step_limits=1,
                   components=[5, 2, 1, 0], reward=3.2,
                   terminal=3, gamma=1., learning_rate=.001, optimizer_steps=4, gradient_norm_max=1.)
              for v in range(a, b)])
        save(f"episodes-{a}-ok.jsonl", [game(v, i) for v in range(a, b) for i in range(4)])


def test_segments_exclude_seed_replay_count_caps_once_and_pin_stop(tmp_path):
    example(tmp_path)
    (tmp_path / "metrics-5-aborted.jsonl").touch()
    report = audit(tmp_path, 1, 9, widths=(4,), blocks=(2,), draws=20)
    assert report["fresh"] == 24 and report["excluded_replays"] == {"seed": 8}
    w = report["windows"]["4"]
    assert w["previous"]["counts"] == [12, 12, 12, 12, 12, 4]
    assert w["previous"]["terminal_only_rate"] == .5
    assert w["recent"]["caps"] == 4 and w["recent"]["decisions"] == 40
    assert w["recent"]["all_sources_mean_update_reward"] == pytest.approx(3.2)
    assert w["recent"]["fresh_mean_floor"] == 49 and w["recent"]["fresh_mean_steps"] == 1600
    assert w["delta"] == w["delta_common_map_mix"] == -1/3
    assert w["block_bootstrap95"]["2"] == [-1/3, -1/3]
    assert w["stage_contributions"] == pytest.approx([0, 0, 0, 0, -1/3])


def test_dashboard_checks_prior_rolling_windows_without_step_limits(tmp_path):
    example(tmp_path)
    ms, fresh, _ = logs(tmp_path, 1, 9)
    points = [[i, *([0]*7), pct] for i, pct in ((10, 0), (40, 50), (50, 25), (80, 0))]
    snapshot = dict(generation=9, decisions=80, current=dict(n=4, decisions=80, points=points, win=0))
    assert check_dashboard(snapshot, ms, fresh, 4)["points_verified"] == 3
    points[2][-1] = 50
    with pytest.raises(ValueError, match="dashboard point"):
        check_dashboard(snapshot, ms, fresh, 4)


@pytest.mark.parametrize("reason", ["credit", "repeated", "ambiguous", "incomplete", "budget", "host", "reward"])
def test_broken_evidence_fails_closed(tmp_path, reason):
    example(tmp_path)
    if reason == "ambiguous":
        (tmp_path / "metrics-5-extra.jsonl").write_text("{}\n")
    else:
        metric = reason in ("credit", "budget", "reward")
        file = tmp_path / (("metrics" if metric else "episodes") + "-5-ok.jsonl")
        rows = list(map(json.loads, file.read_bytes().splitlines()))
        if reason == "incomplete":
            rows.pop(0)
        elif reason == "credit":
            rows[0]["step_limits"] += 1
        elif reason == "budget":
            rows[0].update(unique=11, combat_decisions=10)
        elif reason == "reward":
            rows[0]["reward"] += .02
        elif reason == "host":
            rows[0]["status"] = "host_error"
        else:
            rows[0]["seed"] = rows[0]["source"] = rows[1]["seed"]
        file.write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError):
        logs(tmp_path, 1, 9)


def test_stage_contributions_are_symmetric_and_sum_to_rate_change():
    a, b = np.array([100, 80, 50, 40, 20, 10]), np.array([150, 100, 80, 50, 30, 12])
    assert sum(split_delta(a, b)) == pytest.approx(12/150 - 10/100)
    assert split_delta(a, b) == pytest.approx(-np.array(split_delta(b, a)))
    with pytest.raises(ValueError, match="whole blocks"):
        interval(a[:, None], b[:, None], 4, 10, 123)
