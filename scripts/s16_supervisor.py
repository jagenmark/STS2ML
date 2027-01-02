"""Simple, persistent Schema 16 live supervisor.

Replaces the multi-layer %TEMP% lease/relay/cycle/guard/backup tower with one boring loop:
- Exclusive single-instance lockfile (one GPU job at a time).
- Continuous training across milestones via .venv/rocm (no 45-min leases, no worker thrashing).
- Runs standard Block 1 CPU milestone evaluation + Karta export at each 512-update milestone.
- Stops immediately on STOP file, nonfinite weights/losses, disk < 12 GiB, or 3 failures at one checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_PPO = REPO_ROOT / "experiments" / "silent_online" / "public_ppo"
if str(PUBLIC_PPO) not in sys.path:
    sys.path.insert(0, str(PUBLIC_PPO))

from s16_live.config import (  # noqa: E402
    CPU_PYTHON,
    DEFAULT_LIVE_ROOT,
    MILESTONE_STEP,
    ORIGIN_S15_RECEIPT,
    ORIGIN_S15_VERSION,
    ROCM_PYTHON,
    atomic_write_json,
    free_disk_gib,
    free_ram_commit_gib,
)

MIN_DISK_GIB = 12.0
MAX_FAILURES_PER_VERSION = 3
KEEP_UNPINNED_CHECKPOINTS = 6


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def next_milestone(version: int) -> int:
    return (version // MILESTONE_STEP + 1) * MILESTONE_STEP


def current_checkpoint(live_root: Path) -> tuple[int, str]:
    latest = json.loads((live_root / "train" / "latest.s16.json").read_text(encoding="utf-8"))
    return int(latest["version"]), str(latest["receipt"])


def is_milestone_evaluated(live_root: Path, version: int, state: dict | None = None) -> bool:
    if not (live_root / f"eval-v{version}.json").is_file():
        return False
    if state is not None and f"v{version}" in state.get("milestones", {}):
        return True
    idx_path = live_root / "notes-index.json"
    if idx_path.is_file():
        try:
            entries = json.loads(idx_path.read_text(encoding="utf-8")).get("entries", {})
            return any(k.startswith(f"s16-v{version}-") for k in entries)
        except Exception:
            return False
    return True


def load_state(path: Path) -> dict:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "schema": "s16-supervisor-state-v2",
        "milestones": {},
        "failure_counts_by_version": {},
    }


def save_state(path: Path, state: dict) -> None:
    state["updated_at"] = utc_now()
    state["pid"] = os.getpid()
    import psutil

    state["created"] = psutil.Process(os.getpid()).create_time()
    state["origin_s15_version"] = ORIGIN_S15_VERSION
    state["origin_s15_receipt"] = ORIGIN_S15_RECEIPT
    atomic_write_json(path, state)


def prune_old_checkpoints(live_root: Path, keep_recent: int = KEEP_UNPINNED_CHECKPOINTS) -> int:
    """Prune old unpinned non-milestone checkpoints while preserving milestones and EMA archives."""
    train_dir = live_root / "train"
    latest_v, _ = current_checkpoint(live_root)
    versions = sorted(
        int(p.stem.removeprefix("trained-v").removesuffix(".s16"))
        for p in train_dir.glob("trained-v*.s16.pt")
        if p.stem.removeprefix("trained-v").removesuffix(".s16").isdigit()
    )
    pinned = {latest_v} | {v for v in versions if v % MILESTONE_STEP == 0}
    candidates = [v for v in versions if v not in pinned]
    to_remove = candidates[:-keep_recent] if len(candidates) > keep_recent else []
    removed = 0
    for v in to_remove:
        for name in (f"trained-v{v}.s16.pt", f"trained-v{v}.s16.json", f"win-v{v}.pt", f"win-v{v}.json"):
            p = train_dir / name
            if p.is_file() and not p.is_symlink():
                p.unlink()
                removed += 1
    return removed


def acquire_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        raise RuntimeError(f"Another S16 supervisor already holds {lock_path}")
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n".encode())
    handle.flush()
    return handle


def run_child(cmd: list[str], log_path: Path) -> tuple[int, str]:
    """Run a child training or evaluation process, teeing output to a rolling log."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PUBLIC_PPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with log_path.open("ab") as log_file:
        header = f"\n=== [{utc_now()}] CMD: {' '.join(cmd)} ===\n".encode("utf-8")
        log_file.write(header)
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        tail_lines: list[str] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            log_file.write(raw_line)
            log_file.flush()
            text = raw_line.decode("utf-8", errors="replace").rstrip()
            tail_lines.append(text)
            if len(tail_lines) > 40:
                tail_lines.pop(0)
        rc = proc.wait()
    return rc, "\n".join(tail_lines)


def supervise(
    live_root: Path = DEFAULT_LIVE_ROOT,
    *,
    gap: str = "gap-v10",
    max_version: int | None = None,
    eval_workers: int = 6,
) -> int:
    lock = acquire_lock(live_root / "supervisor.lock")
    state_path = live_root / "supervisor_state.s16.json"
    log_path = live_root / "supervisor.log"
    stop_file = live_root / "STOP"
    state = load_state(state_path)
    state["schema"] = "s16-supervisor-state-v2"
    state.setdefault("failure_counts_by_version", {})
    state.setdefault("milestones", {})

    try:
        while True:
            if stop_file.exists():
                state["status"] = "stopped_by_user"
                save_state(state_path, state)
                return 0

            version, receipt = current_checkpoint(live_root)
            state["current_version"] = version
            state["current_receipt"] = receipt

            if max_version is not None and version >= max_version:
                if version % MILESTONE_STEP != 0 or is_milestone_evaluated(live_root, version, state):
                    state["status"] = "completed_target"
                    save_state(state_path, state)
                    return 0

            disk = free_disk_gib(REPO_ROOT)
            if disk < MIN_DISK_GIB:
                state["status"] = "failed"
                state["last_error"] = f"Low disk space: {disk:.2f} GiB < {MIN_DISK_GIB} GiB"
                save_state(state_path, state)
                return 2

            # 1. If we are at an unevaluated 512-update milestone, run CPU evaluation first.
            if version > ORIGIN_S15_VERSION and version % MILESTONE_STEP == 0 and not is_milestone_evaluated(live_root, version, state):
                run_id = f"s16-v{version}-eval-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
                state["run_id"] = run_id
                state["status"] = f"eval_v{version}"
                state["stop_version"] = version
                save_state(state_path, state)

                cmd = [
                    str(CPU_PYTHON),
                    "-B",
                    "-u",
                    "-m",
                    "s16_live.evaluator",
                    "--root",
                    str(live_root),
                    "--version",
                    str(version),
                    "--run-id",
                    run_id,
                    "--workers",
                    str(eval_workers),
                ]
                rc, tail = run_child(cmd, log_path)
                if stop_file.exists():
                    state["status"] = "stopped_by_user"
                    save_state(state_path, state)
                    return 0
                if rc != 0:
                    key = f"eval-v{version}"
                    count = int(state["failure_counts_by_version"].get(key, 0)) + 1
                    state["failure_counts_by_version"][key] = count
                    state["last_error"] = f"Evaluation failed (rc={rc}): {tail[-400:]}"
                    if count >= MAX_FAILURES_PER_VERSION:
                        state["status"] = "failed"
                        save_state(state_path, state)
                        return 1
                    save_state(state_path, state)
                    time.sleep(15)
                    continue
                state["failure_counts_by_version"].pop(f"eval-v{version}", None)
                state["milestones"][f"v{version}"] = {
                    "evaluated_at": utc_now(),
                    "receipt": receipt,
                    "eval_file": str(live_root / f"eval-v{version}.json"),
                }
                prune_old_checkpoints(live_root)
                save_state(state_path, state)
                continue

            # 2. Otherwise train continuously toward the next 512-update milestone (or max_version).
            target = next_milestone(version)
            if max_version is not None:
                target = min(target, max_version)
            ram, commit = free_ram_commit_gib()
            if ram < 5.0 or commit < 8.0:
                state["status"] = "waiting_headroom"
                save_state(state_path, state)
                time.sleep(30)
                continue

            run_id = f"s16-v{version}-to-v{target}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
            state["run_id"] = run_id
            state["status"] = f"training_v{version}_to_v{target}"
            state["stop_version"] = target
            state["gap"] = gap
            save_state(state_path, state)

            cmd = [
                str(ROCM_PYTHON),
                "-B",
                "-u",
                "-m",
                "s16_live.trainer",
                "--root",
                str(live_root),
                "--target",
                str(target),
                "--run-id",
                run_id,
                "--gap",
                gap,
            ]
            rc, tail = run_child(cmd, log_path)
            if stop_file.exists():
                state["status"] = "stopped_by_user"
                save_state(state_path, state)
                return 0

            new_version, new_receipt = current_checkpoint(live_root)
            state["current_version"] = new_version
            state["current_receipt"] = new_receipt

            if rc == 0:
                state["failure_counts_by_version"].pop(str(version), None)
                state["last_error"] = None
                prune_old_checkpoints(live_root)
                save_state(state_path, state)
                time.sleep(3)
                continue

            # Immediate halt on nonfinite weights or losses (AGENTS.md safety rule).
            if "nonfinite" in tail.lower():
                state["status"] = "failed_nonfinite"
                state["last_error"] = tail[-600:]
                save_state(state_path, state)
                return 3

            key = str(new_version)
            count = int(state["failure_counts_by_version"].get(key, 0)) + 1
            state["failure_counts_by_version"][key] = count
            state["last_error"] = f"Trainer exited rc={rc} at v{new_version}: {tail[-400:]}"
            if count >= MAX_FAILURES_PER_VERSION:
                state["status"] = "failed"
                save_state(state_path, state)
                return 1
            save_state(state_path, state)
            time.sleep(15)
    finally:
        try:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        lock.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent Schema 16 training & milestone supervisor.")
    parser.add_argument("--root", type=Path, default=DEFAULT_LIVE_ROOT)
    parser.add_argument("--gap", default="gap-v10")
    parser.add_argument("--max-version", type=int, default=None)
    parser.add_argument("--eval-workers", type=int, default=6)
    args = parser.parse_args(argv)
    return supervise(
        args.root.resolve(),
        gap=args.gap,
        max_version=args.max_version,
        eval_workers=args.eval_workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
