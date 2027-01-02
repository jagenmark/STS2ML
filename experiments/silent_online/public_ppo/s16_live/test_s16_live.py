"""CPU unit tests for the clean Schema 16 live runtime, supervisor, and watchdog."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest
import torch

PUBLIC_PPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"
for p in (str(PUBLIC_PPO), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from s16_live import config, win_head  # noqa: E402
import s16_supervisor as sup  # noqa: E402
import s16_watchdog as wd  # noqa: E402


def test_schema16_execution_fingerprint_compatible():
    from schema16 import migration

    compat = migration.compatible_executions()
    assert config.EXPECTED_EXECUTION in compat
    assert migration.execution() in compat


def test_win_head_roundtrip_and_seal(tmp_path: Path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    version = win_head.WIN_START_VERSION + 1
    parent_receipt = "a" * 64
    ckpt_meta = {
        "contract": {"lineage": {"parent": parent_receipt, "version": version}},
        "sha256": "b" * 64,
    }
    ckpt_bytes = (json.dumps(ckpt_meta, sort_keys=True) + "\n").encode()
    (train_dir / f"trained-v{version}.s16.json").write_bytes(ckpt_bytes)
    receipt = win_head._sha256_bytes(ckpt_bytes)

    class DummyLearner:
        def __init__(self):
            self.version = version
            self.model = torch.nn.Linear(4, 2)

    learner = DummyLearner()
    win_head.install(learner, None if version == win_head.WIN_START_VERSION else {
        "format": win_head.WIN_FORMAT,
        "version": version,
        "steps": 0,
        "head": {k: p.detach().cpu() for k, p in win_head.WinHead(seed=win_head.WIN_START_VERSION).named_parameters()},
        "optimizer": {"skipped": 24, "slots": {}},
    })
    saved = win_head.extract_state(learner)
    pt_sha = win_head.stage_win_state(train_dir, version, saved)
    win_head.seal_win_state(train_dir, version, receipt, pt_sha, "test-run", parent_receipt, saved["steps"])

    restored = win_head.restore_win_state(train_dir, version, receipt)
    assert restored is not None
    assert restored["version"] == version
    assert restored["steps"] == 0
    assert restored["optimizer"]["skipped"] == 24


def test_supervisor_milestone_and_pruning(tmp_path: Path):
    assert sup.next_milestone(11712) == 11776
    assert sup.next_milestone(11776) == 12288

    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for v in (11264, 11328, 11392, 11456, 11520, 11584, 11648, 11712, 11776):
        for suffix in ("trained-v{v}.s16.pt", "trained-v{v}.s16.json", "win-v{v}.pt", "win-v{v}.json"):
            (train_dir / suffix.format(v=v)).write_bytes(b"x")
    (train_dir / "latest.s16.json").write_text(json.dumps({"version": 11776, "receipt": "r"}))

    removed = sup.prune_old_checkpoints(tmp_path, keep_recent=2)
    assert removed > 0
    # Milestones 11264 and 11776 are preserved, along with newest 2 unpinned (11648, 11712).
    assert (train_dir / "trained-v11264.s16.pt").exists()
    assert (train_dir / "trained-v11776.s16.pt").exists()
    assert (train_dir / "trained-v11712.s16.pt").exists()
    assert (train_dir / "trained-v11648.s16.pt").exists()
    assert not (train_dir / "trained-v11328.s16.pt").exists()


def test_watchdog_diagnose_states(tmp_path: Path):
    # STOP takes precedence
    (tmp_path / "STOP").write_text("user stop\n")
    state, _ = wd.diagnose(tmp_path, train_stall_s=240, eval_stall_s=600, grace_s=0, started_at=0)
    assert state == "stopped"
    (tmp_path / "STOP").unlink()

    # Healthy live process + fresh heartbeat
    import os
    import psutil

    me = psutil.Process(os.getpid())
    (tmp_path / "supervisor_state.s16.json").write_text(
        json.dumps({"status": "training_v11712_to_v11776", "pid": me.pid, "created": me.create_time()})
    )
    (tmp_path / "runner_heartbeat.json").write_text(
        json.dumps({"at": time.time(), "phase": "update", "status": "running", "nonfinite_updates": 0, "progress": {"version": 11740}})
    )
    state, _ = wd.diagnose(tmp_path, train_stall_s=240, eval_stall_s=600, grace_s=0, started_at=0)
    assert state == "ok"

    # Nonfinite triggers immediate alert
    (tmp_path / "runner_heartbeat.json").write_text(
        json.dumps({"at": time.time(), "phase": "update", "status": "failed", "nonfinite_updates": 1, "error": "Nonfinite loss"})
    )
    state, detail = wd.diagnose(tmp_path, train_stall_s=240, eval_stall_s=600, grace_s=0, started_at=0)
    assert state == "alert" and "nonfinite" in detail.lower()

    # Stale heartbeat triggers alert
    (tmp_path / "runner_heartbeat.json").write_text(
        json.dumps({"at": time.time() - 500, "phase": "update", "status": "running", "nonfinite_updates": 0, "progress": {"version": 11740}})
    )
    state, detail = wd.diagnose(tmp_path, train_stall_s=240, eval_stall_s=600, grace_s=0, started_at=0)
    assert state == "alert" and "stale" in detail.lower()
