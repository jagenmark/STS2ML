"""Single-process PERF-05 scheduling and interval checks. No simulator or learner."""
import os
from unittest.mock import MagicMock, patch

import pytest

from perf05 import summarize
from pipeline_state import Rollout
import ppo_timed as timed


def test_private_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(timed, "REPO", tmp_path.resolve())
    trial = tmp_path / "artifacts" / "perf05-runs" / "candidate" / "train"
    config = dict(target=2500, schema=13, actors=6, save_backed=True, pinned=True, mode="overlap")
    monkeypatch.delenv("PUBLIC_PERF05", raising=False)
    assert not timed.paced_trial(trial, **config)
    monkeypatch.setenv("PUBLIC_PERF05", "1")
    assert timed.paced_trial(trial, **config)
    with pytest.raises(ValueError):
        timed.paced_trial(tmp_path / "artifacts" / "main" / "train", **config)
    for invalid in [dict(target=None), dict(target=675), dict(schema=12), dict(actors=8),
                    dict(save_backed=False), dict(pinned=None), dict(mode="serial-lag")]:
        with pytest.raises(ValueError):
            timed.paced_trial(trial, **(config | invalid))


def test_both_margins_required():
    gib = 2**30
    assert timed.paced_slots(None) == 3
    assert timed.paced_slots(dict(available=8*gib)) == 3
    assert timed.paced_slots(dict(available=5*gib-1, commit_free=9*gib)) == 3
    assert timed.paced_slots(dict(available=9*gib, commit_free=7*gib-1)) == 3
    assert timed.paced_slots(dict(available=5*gib, commit_free=7*gib)) == 6


def test_worker_preserves_lag_and_trimming(tmp_path):
    pipe, slots, actor = MagicMock(), MagicMock(), MagicMock()
    batches = [Rollout(i, i-1, str(i-1)) for i in range(10, 13)]
    pipe.recv.side_effect = [(mode, batch.header(0), None)
                             for mode, batch in zip(("train", "train_six", "train"), batches)] + [None]
    actor.shard_publisher = None
    actor.save_replay_failures = []
    actor.replay_restore_seconds = []
    with patch.dict(os.environ, PUBLIC_SCHEMA13_FASTWIRE="0"), patch.object(timed, "SCHEMA", 13), \
            patch.object(timed, "TimedActor", return_value=actor), patch.object(timed, "read_weights") as read, \
            patch("prior_withdrawal.read"), patch("schema13_native.panel_status"):
        timed.worker(0, tmp_path, pipe, [], None, None, None, None, None, None,
                     save_replay_host=True, half_speed=True, rollout_slots=slots)
    assert [call.args[0][0] for call in pipe.send.call_args_list] == [True]*3
    assert [call.args[1:] for call in read.call_args_list] == [(9, "9"), (10, "10"), (11, "11")]
    assert [call.kwargs["rollout"] for call in actor.collect.call_args_list] == batches
    assert slots.__enter__.call_count == slots.__exit__.call_count == 2
    assert actor.trim_idle_hosts.call_count == 3


def test_report_includes_wait_and_rejects_gaps():
    rows = [dict(version=i, behavior_version=i-1, unique=24576, seconds=t, target_unique_per_second=2500,
                 sha=str(i+1), behavior_sha=str(i-1), shared_shards=6, idle_trim_hosts=24,
                 pacing_wait_seconds=1, actor_seconds=[6], actor_queue_seconds=[0],
                 dispatch=0, barrier=6, learner_start=7, learner_end=10,
                 update_seconds=3, memory_deferred_rollout=True, actor_concurrency=6, optimizer_steps=48,
                 replay_save_capture_failures=0, replay_save_restore_failures=0, segment_restore_resets=0,
                 critic_refresh=dict(mode="local", anchors=1, successors=0))
            for i, t in enumerate([20, 23, 33, 45])]
    result = summarize(rows)
    assert result["actual_dps"] == 49152 / 22
    assert result["estimated_without_pacing_dps"] == 49152 / 20
    assert result["six"] == 2
    assert result["lag_errors"] == result["resource_mismatches"] == 0
    rows[-1]["behavior_sha"] = "wrong"
    assert summarize(rows)["lag_errors"] == 1
    with pytest.raises(ValueError):
        summarize(rows[:2] + rows[3:])
