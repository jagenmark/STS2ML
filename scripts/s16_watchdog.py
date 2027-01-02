"""Lightweight, independent Schema 16 watchdog.

Polls the supervisor PID and runner_heartbeat.json every 30s.
- Exits cleanly (zero notifications) on intentional STOP or completed_target.
- Sends ONE alert to the configured recovery thread ONLY on actual crash, stall, or nonfinite error.
- Zero routine heartbeats, zero verification ACK spam, zero rolling wakes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_ROOT = REPO_ROOT.parent / "STS2ML-s16-live-main"
T3_CLI = Path.home() / ".t3" / "bin" / "t3.cmd"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_health(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def send_wake(thread_id: str, message: str, cli: Path = T3_CLI) -> tuple[bool, str]:
    """Deliver a recovery wake via T3 CLI. Returns (ok, output)."""
    if not cli.is_file():
        return False, f"Missing T3 CLI at {cli}"
    proc = subprocess.run(
        ["cmd.exe", "/d", "/c", str(cli), "thread", "send", thread_id, "-"],
        input=message + "\n",
        text=True,
        capture_output=True,
        timeout=30,
    )
    out = (proc.stdout + proc.stderr).strip()
    ok = proc.returncode == 0 and ("Queued" in out or "Sent" in out or not out)
    return ok, out


def pid_alive(pid: int | None, created: float | None = None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if created is not None and abs(proc.create_time() - created) > 1.0:
            return False
        return True
    except psutil.Error:
        return False


def diagnose(live_root: Path, *, train_stall_s: int, eval_stall_s: int, grace_s: int, started_at: float) -> tuple[str, str]:
    """Return (state, detail) where state is one of: ok, stopped, completed, alert."""
    now = time.time()
    if (live_root / "STOP").exists():
        return "stopped", "STOP file present"

    sup = read_json(live_root / "supervisor_state.s16.json")
    if sup is None:
        if now - started_at < grace_s:
            return "ok", "waiting for supervisor startup"
        return "alert", "supervisor_state.s16.json missing or unreadable"

    status = str(sup.get("status", ""))
    if status == "stopped_by_user":
        if now - started_at < grace_s and not (live_root / "STOP").exists():
            return "ok", "waiting for supervisor startup"
        return "stopped", "supervisor stopped cleanly by user"
    if status == "completed_target":
        return "completed", f"completed target at v{sup.get('current_version')}"
    if status.startswith("failed"):
        return "alert", f"supervisor status={status} error={sup.get('last_error')}"

    if not pid_alive(sup.get("pid"), sup.get("created")):
        if now - started_at < grace_s:
            return "ok", "waiting for supervisor pid"
        return "alert", f"supervisor process pid={sup.get('pid')} exited unexpectedly (status={status})"

    if status == "waiting_headroom":
        return "ok", "supervisor waiting for RAM/commit headroom"

    hb = read_json(live_root / "runner_heartbeat.json")
    if hb is None:
        if now - started_at < grace_s:
            return "ok", "waiting for initial runner heartbeat"
        return "alert", "runner_heartbeat.json missing"

    if hb.get("nonfinite_updates"):
        return "alert", f"nonfinite update detected at v{hb.get('version')}: {hb.get('error')}"
    if hb.get("status") == "failed" or hb.get("error"):
        return "alert", f"runner failed at v{hb.get('version')}: {hb.get('error')}"

    age = now - float(hb.get("at", 0))
    limit = eval_stall_s if hb.get("phase") == "evaluation" else train_stall_s
    if age > limit and (now - started_at) > grace_s:
        return "alert", f"heartbeat stale for {int(age)}s (phase={hb.get('phase')}, version={hb.get('progress', {}).get('version')})"

    return "ok", f"healthy phase={hb.get('phase')} v={hb.get('progress', {}).get('version')} age={int(max(0, age))}s"


def watch(
    live_root: Path,
    *,
    wake_thread: str,
    poll_s: int = 30,
    train_stall_s: int = 240,
    eval_stall_s: int = 600,
    grace_s: int = 180,
) -> int:
    health_path = live_root / "watchdog_health.json"
    started_at = time.time()
    consecutive_alerts = 0
    last_progress = None
    changed_at = started_at

    while True:
        state, detail = diagnose(
            live_root,
            train_stall_s=train_stall_s,
            eval_stall_s=eval_stall_s,
            grace_s=grace_s,
            started_at=started_at,
        )
        hb = read_json(live_root / "runner_heartbeat.json") or {}
        progress = (hb.get("run_id"), hb.get("phase"), hb.get("progress"), hb.get("evaluation"))
        if progress != last_progress or state != "ok":
            last_progress, changed_at = progress, time.time()
        limit = eval_stall_s if hb.get("phase") == "evaluation" else train_stall_s
        if state == "ok" and time.time() - changed_at > limit:
            state, detail = "alert", f"No training or evaluation progress for {limit}s ({detail})"
        write_health(
            health_path,
            {
                "pid": os.getpid(),
                "utc": utc_now(),
                "at": time.time(),
                "state": state,
                "detail": detail,
                "wake_thread": wake_thread,
            },
        )
        if state in ("stopped", "completed"):
            return 0
        if state == "alert":
            consecutive_alerts += 1
            if consecutive_alerts >= 2:
                msg = (
                    f"[S16 WATCHDOG ALERT] {detail}. "
                    f"Inspect {live_root}\\supervisor.log, supervisor_state.s16.json and runner_heartbeat.json, "
                    "Follow AGENTS.md. Stop and escalate for STOP, nonfinite results or three failures "
                    "at one checkpoint. Otherwise diagnose, fix, test, re-arm and verify the watchdog "
                    "before safe recovery from the latest verified checkpoint. Verify progress and report."
                )
                try:
                    ok, out = send_wake(wake_thread, msg)
                except (OSError, subprocess.SubprocessError) as exc:
                    ok, out = False, str(exc)
                write_health(
                    health_path,
                    {
                        "pid": os.getpid(),
                        "utc": utc_now(),
                        "at": time.time(),
                        "state": "woken" if ok else "wake_failed",
                        "wake_thread": wake_thread,
                        "detail": detail,
                        "wake_ok": ok,
                        "wake_out": out[:300],
                    },
                )
                if ok:
                    return 1
        else:
            consecutive_alerts = 0
        time.sleep(poll_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent lightweight Schema 16 watchdog.")
    parser.add_argument("--root", type=Path, default=DEFAULT_LIVE_ROOT)
    parser.add_argument("--wake-thread", required=True, help="T3 thread ID to wake on failure.")
    parser.add_argument("--poll-s", type=int, default=30)
    parser.add_argument("--train-stall-s", type=int, default=240)
    parser.add_argument("--eval-stall-s", type=int, default=600)
    parser.add_argument("--check-cli", action="store_true", help="Verify T3 CLI and diagnose logic without waking.")
    args = parser.parse_args(argv)
    if args.check_cli:
        state, detail = diagnose(args.root.resolve(), train_stall_s=args.train_stall_s, eval_stall_s=args.eval_stall_s, grace_s=0, started_at=0)
        ok = T3_CLI.is_file()
        print(json.dumps({"cli_exists": ok, "cli": str(T3_CLI), "state": state, "detail": detail}))
        return 0 if ok else 1
    return watch(
        args.root.resolve(),
        wake_thread=args.wake_thread,
        poll_s=args.poll_s,
        train_stall_s=args.train_stall_s,
        eval_stall_s=args.eval_stall_s,
    )


if __name__ == "__main__":
    raise SystemExit(main())
