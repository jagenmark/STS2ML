"""ROCm Schema 16 continuous training runner.

Runs lag-1 overlapped PPO + WinHead updates continuously until target_version,
STOP file, or memory recycle — saving atomic checkpoints every 64 updates and
on clean exit, with live heartbeat output for the dashboard and watchdog.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter, time

from .config import (
    CHECKPOINT_EVERY,
    DEFAULT_LIVE_ROOT,
    EXPECTED_EXECUTION,
    LEARNING_RATE,
    ORIGIN_S15_RECEIPT,
    ORIGIN_S15_VERSION,
    PER_LANE_ROWS,
    ROWS_PER_UPDATE,
    apply_runtime_env,
    atomic_write_json,
    ensure_import_paths,
    free_disk_gib,
    free_ram_commit_gib,
    load_runtime,
    restore_inherited_acl,
    runtime_dir,
)
from .journal import Journal
from .workers import worker_groups


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Heartbeat:
    """Writes runner_heartbeat.json atomically for both sts2notes and s16_watchdog."""

    def __init__(self, root: Path, run_id: str, start_version: int, receipt: str, target: int):
        self.path = root / "runner_heartbeat.json"
        self.run_id = run_id
        self.pid = os.getpid()
        import psutil

        self.created = psutil.Process(self.pid).create_time()
        self.seq = 0
        self.version = start_version
        self.progress_version = start_version
        self.receipt = receipt
        self.target = target
        self.metric_lines = 0
        self.rows = 0
        self.blocks = 0
        self.last_update_s: float | None = None
        self.nonfinite_updates = 0

    def emit(self, phase: str, status: str = "running", *, error: str | None = None, reason: str | None = None):
        self.seq += 1
        ram, commit = free_ram_commit_gib()
        disk = free_disk_gib()
        payload = {
            "schema": "s16-runner-heartbeat-v2",
            "run_id": self.run_id,
            "pid": self.pid,
            "created": self.created,
            "at": time(),
            "utc": _utc_now(),
            "seq": self.seq,
            "phase": phase,
            "status": status,
            "reason": reason,
            "error": error,
            "version": self.version,
            "receipt": self.receipt,
            "stop_version": self.target,
            "metric_lines": self.metric_lines,
            "nonfinite_updates": self.nonfinite_updates,
            "last_update_s": self.last_update_s,
            "origin_s15_version": ORIGIN_S15_VERSION,
            "origin_s15_receipt": ORIGIN_S15_RECEIPT,
            "progress": {
                "version": self.progress_version,
                "rows": self.rows,
                "blocks": self.blocks,
                "games": 0,
                "inventory": 0,
            },
            "evaluation": {"panel": 0, "karta_ema": 0, "karta_raw": 0},
            "eval_sha256": None,
            "karta": {},
            "free_gib": {"ram": ram, "commit": commit, "disk": disk},
        }
        atomic_write_json(self.path, payload)


def _latest_checkpoint(train_dir: Path) -> tuple[int, str]:
    latest = json.loads((train_dir / "latest.s16.json").read_text(encoding="utf-8"))
    return int(latest["version"]), str(latest["receipt"])


def run_segment(
    live_root: Path = DEFAULT_LIVE_ROOT,
    *,
    target_version: int,
    run_id: str,
    gap: str = "gap-v10",
) -> str:
    """Train continuously from latest.s16.json up to target_version (or STOP / recycle)."""
    ensure_import_paths()
    apply_runtime_env(live_root, gap=gap)

    import torch
    from . import win_head
    from schema14_main import release_update_cache
    from schema15 import overlap_runner as run
    from schema15.accelerated import kernels
    from schema16 import checkpoint, learner as impl, migration

    if not (torch.version.hip and torch.cuda.is_available()):
        raise RuntimeError("ROCm GPU required for S16 training")
    torch.set_num_threads(1)
    torch.manual_seed(515)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    kernels()

    train_dir = live_root / "train"
    start_version, start_receipt = _latest_checkpoint(train_dir)
    if start_version >= target_version:
        return "complete"

    hb = Heartbeat(live_root, run_id, start_version, start_receipt, target_version)
    hb.emit("restore", "running")

    runtime = load_runtime(live_root)
    state = checkpoint.restore(train_dir, runtime, device="cuda", expected_receipt=start_receipt)
    if state.contract["execution"] not in migration.compatible_executions():
        raise RuntimeError(f"Execution fingerprint mismatch: {state.contract['execution']}")

    learner, ema = state.learner, state.ema
    if learner.version != start_version:
        raise RuntimeError(f"Version mismatch: latest={start_version}, restored={learner.version}")
    if learner.rate_for_update(start_version + 1) != LEARNING_RATE:
        raise RuntimeError(f"Unexpected LR: {learner.rate_for_update(start_version + 1)}")

    saved_win = win_head.restore_win_state(train_dir, start_version, start_receipt)
    win_head.install(learner, saved_win)
    bank, cursors = checkpoint.cursors(state)
    checkpoint.install_rng(state)

    stop_file = live_root / "STOP"
    if stop_file.exists():
        hb.emit("terminal", "stopped_by_user", reason="stop")
        return "stopped_by_user"

    scratch_dir = Path(tempfile.mkdtemp(prefix=f"s16-lanes-{run_id}-", dir=live_root))
    journal = Journal(live_root, start_version, run_id)
    reason = "failed"
    last_row: dict = {}

    def publish_checkpoint(version: int) -> None:
        hb.emit("publish", "running")
        parent_receipt = state.published
        win_obj = win_head.extract_state(learner)
        if last_row["version"] != version or last_row["win_head"]["total_steps"] != win_obj["steps"]:
            raise RuntimeError("Win head step count does not match last update")
        win_pt_sha = win_head.stage_win_state(train_dir, version, win_obj)
        _, new_receipt = checkpoint.publish(
            train_dir, state, groups, runtime, expected_previous=parent_receipt
        )
        last_row["win_seal_sha256"] = win_head.seal_win_state(
            train_dir, version, new_receipt, win_pt_sha, run_id, parent_receipt, win_obj["steps"]
        )
        restore_inherited_acl(
            train_dir / "latest.s16.json",
            train_dir / f"trained-v{version}.s16.json",
            train_dir / f"trained-v{version}.s16.pt",
            train_dir / f"win-v{version}.json",
            train_dir / f"win-v{version}.pt",
        )
        state.published = new_receipt
        hb.version = version
        hb.receipt = new_receipt
        hb.emit("published", "running")

    try:
        with run.Monitor(mp.get_context("spawn").Event()) as monitor:
            hb.emit("workers", "running")
            with worker_groups(scratch_dir, monitor, bank, cursors, runtime, runtime_dir(live_root)) as groups:
                batch = None
                lag = 0
                age = 0
                with ThreadPoolExecutor(1) as pool:
                    try:
                        while learner.version < target_version:
                            monitor.check()
                            v = learner.version
                            if batch is None:
                                if stop_file.exists():
                                    reason = "stopped_by_user"
                                    break
                                hb.emit("collect", "running")
                                batch = groups.collect(v, impl.snapshot(learner), PER_LANE_ROWS, 1024)
                                lag = 0
                            age += 1
                            t0 = perf_counter()
                            stopping = stop_file.exists()
                            episodes = [e for x in batch.lanes.values() for e in x["episodes"]]
                            actor = impl.snapshot(learner)
                            boundary = (v + 1) % CHECKPOINT_EVERY == 0
                            ahead = (v + 1 < target_version) and not boundary and not stopping
                            hb.emit("update", "running")
                            pending = (
                                pool.submit(groups.collect, v, actor, PER_LANE_ROWS, 1024)
                                if ahead
                                else None
                            )
                            try:
                                row = win_head.update(batch, learner, ema, monitor, device="cuda")
                                t_end = perf_counter()
                                last_row = row
                                if (
                                    (age == 1 or age % 16 == 0)
                                    and torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                                    >= 1.5 * run.GIB
                                ):
                                    row["trim"] = release_update_cache(torch, desktop=False)
                                batch.close()
                                batch = None
                                if pending is not None:
                                    batch = pending.result()
                                    row.update(learner_last=t_end >= batch.finished, next_collect_s=batch.seconds)
                                    lag = 1
                            except BaseException:
                                monitor.cancel.set()
                                if pending is not None and not pending.cancel():
                                    try:
                                        other = pending.result()
                                    except BaseException:
                                        pass
                                    else:
                                        if other is not batch:
                                            other.close()
                                raise

                            monitor.check()
                            next_v = v + 1
                            stopping = stopping or stop_file.exists()
                            if not ahead:
                                publish_checkpoint(next_v)
                                monitor.check()

                            elapsed = perf_counter() - t0
                            row.update(
                                start_time=t0,
                                elapsed=elapsed,
                                overlap=ahead,
                                private=monitor.process.memory_info().private,
                                learner_start=t0,
                                learner_end=t_end,
                                s16_manifest=state.contract["manifest"],
                            )
                            run.archive_live_ema(journal, next_v, ema, learner.ema5m)
                            journal.record(row, episodes, run.free())

                            hb.metric_lines += 1
                            hb.rows += ROWS_PER_UPDATE
                            hb.blocks += 96
                            hb.last_update_s = elapsed
                            hb.progress_version = next_v
                            hb.emit("update", "running")

                            if not ahead:
                                if stopping or stop_file.exists():
                                    reason = "stopped_by_user"
                                    break
                                if next_v == target_version:
                                    reason = "complete"
                                    break
                                if run.recycle(start_version, next_v, row["private"]):
                                    reason = "recycle"
                                    break
                    finally:
                        if batch is not None:
                            batch.close()
        torch.cuda.synchronize()
        status = "stopped_by_user" if reason == "stopped_by_user" else "attempt_completed"
        hb.emit("terminal", status, reason=reason)
        return reason
    except BaseException as exc:
        if "nonfinite" in str(exc).lower():
            hb.nonfinite_updates += 1
        hb.emit("terminal", "failed", error=repr(exc)[:1024], reason="failed")
        raise
    finally:
        journal.close(reason)
        shutil.rmtree(scratch_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one continuous Schema 16 training segment.")
    parser.add_argument("--root", type=Path, default=DEFAULT_LIVE_ROOT)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gap", default="gap-v10")
    args = parser.parse_args(argv)
    reason = run_segment(args.root.resolve(), target_version=args.target, run_id=args.run_id, gap=args.gap)
    print(json.dumps({"reason": reason, "run_id": args.run_id, "target": args.target}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
