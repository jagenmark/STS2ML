"""Session-independent indefinite live supervisor for Schema 15 (T=0.5, normuon_lr=5e-5).

Intended to be launched by Windows Scheduled Task `STS2ML-S15-Live`.
- Resumes `artifacts/public-ppo-schema15-v114-main` continuously indefinitely until `STOP` exists.
- Runs paired 192-seed greedy evaluations at v128, v256, v512, v896, and every 512 updates thereafter.
- Never stops based on playing strength, regression, or disappointing learning curves.
- Preserves original v51.pin, every milestone checkpoint (v128/v256/v512/v896/...), and best-performing
  raw/EMA checkpoints independently of routine rotation.
- Automatically recovers from transient failures with bounded retries (max 3 consecutive failures
  at the same checkpoint without progress). Stops immediately on STOP file, numerical instability
  (Nonfinite/NaN/Inf), critical disk (<12 GiB free), or persistent unrecoverable failure.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter, sleep

REPO = Path(__file__).resolve().parent.parent
LIVE = REPO / "artifacts" / "public-ppo-schema15-v114-main"
TRAIN = LIVE / "train"
PYTHON = REPO / ".venv" / "rocm" / "Scripts" / "python.exe"
EVAL_SCRIPT = REPO / "scripts" / "schema15_eval_milestone.py"
STATE_PATH = LIVE / "supervisor_state.json"

INITIAL_MILESTONES = (128, 256, 512, 896)
MILESTONE_STEP = 512
MIN_DISK_GIB = 12.0
MAX_SAME_CKPT_RETRIES = 3


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def next_milestone(v: int) -> int:
    for m in INITIAL_MILESTONES:
        if v < m:
            return m
    k = ((v - 896) // MILESTONE_STEP) + 1
    return 896 + k * MILESTONE_STEP


def current_version() -> int:
    latest = json.loads((TRAIN / "latest.json").read_text(encoding="utf-8"))
    return int(latest["version"])


def free_disk_gib() -> float:
    return shutil.disk_usage(REPO).free / (1 << 30)


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return dict(
        started_at=now_iso(),
        status="starting",
        pid=os.getpid(),
        config=dict(
            optimizer="normuon",
            normuon_lr=5e-5,
            adam_peak_lr=5e-5,
            temperature=0.5,
            micro=512,
            combat_lambda=0.95,
            macro_lambda=0.95,
            entropy=[0.01, 0.05],
        ),
        best_raw=dict(version=51, wins=93, n=192),
        best_ema=dict(version=51, wins=101, n=192),
        milestones={},
        events=[],
    )


def save_state(state: dict):
    state["updated_at"] = now_iso()
    state["pid"] = os.getpid()
    state["current_version"] = current_version()
    state["free_disk_gib"] = round(free_disk_gib(), 2)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


def pin_version(v: int):
    pin = TRAIN / f"v{v}.pin"
    if not pin.exists():
        pin.touch()
    if not (TRAIN / f"v{v}.pt").exists():
        raise FileNotFoundError(f"Expected checkpoint missing: v{v}.pt")
    if not (TRAIN / "v51.pin").exists() or not (TRAIN / "v51.pt").exists():
        raise FileNotFoundError("Original v51.pt / v51.pin must remain intact")


def run_eval(v: int, state: dict):
    out = LIVE / f"eval_v{v}_192.json"
    if not out.exists():
        print(f"[{now_iso()}] [SUPERVISOR] Running paired 192-seed greedy eval for v{v}...", flush=True)
        state["status"] = f"evaluating_v{v}"
        save_state(state)
        cmd = [
            str(PYTHON),
            "-u",
            str(EVAL_SCRIPT),
            "--ckpt",
            str(TRAIN / f"v{v}.pt"),
            "--out",
            str(out),
            "--label",
            f"t05_v{v}",
            "--workers",
            "6",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO))
        if proc.returncode != 0:
            raise RuntimeError(f"Milestone eval failed at v{v} (exit {proc.returncode})")
    ev = json.loads(out.read_text(encoding="utf-8"))
    rw = int(ev["summary_raw"]["wins"])
    ew = int(ev["summary_ema"]["wins"])
    state["milestones"][f"v{v}"] = dict(
        evaluated_at=now_iso(),
        raw_wins=rw,
        ema_wins=ew,
        raw_vs_v0_pp=round(ev["paired_raw_vs_v0"]["delta_pp"], 2),
        ema_vs_v0_pp=round(ev["paired_ema_vs_v0"]["delta_pp"], 2),
        eval_file=str(out),
    )
    if rw > state["best_raw"]["wins"]:
        state["best_raw"] = dict(version=v, wins=rw, n=192)
        pin_version(v)
    if ew > state["best_ema"]["wins"]:
        state["best_ema"] = dict(version=v, wins=ew, n=192)
        pin_version(v)
    save_state(state)
    print(
        f"[{now_iso()}] [SUPERVISOR] Milestone v{v} eval: raw={rw}/192 ({100*rw/192:.2f}%) | "
        f"ema={ew}/192 ({100*ew/192:.2f}%) | best_raw=v{state['best_raw']['version']}({state['best_raw']['wins']}/192)",
        flush=True,
    )


def has_nonfinite_error() -> bool:
    for p in (LIVE / "resume.json", LIVE / "run.json"):
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "Nonfinite" in txt or "NaN" in txt or "nan" in txt.lower() and "error" in txt.lower():
                try:
                    err = str(json.loads(txt).get("error") or "")
                    if any(tok in err.lower() for tok in ("nonfinite", "nan", "inf")):
                        return True
                except Exception:
                    pass
    return False


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "experiments" / "silent_online" / "public_ppo")
    pin_version(51)
    state = load_state()
    state["status"] = "running"
    state["events"].append(dict(time=now_iso(), event="supervisor_start", version=current_version()))
    save_state(state)

    same_ckpt_failures = 0
    last_failed_v = None

    while True:
        if (LIVE / "STOP").exists():
            state["status"] = "stopped_by_user"
            state["events"].append(dict(time=now_iso(), event="stop_file_detected", version=current_version()))
            save_state(state)
            print(f"[{now_iso()}] [SUPERVISOR] STOP file detected; exiting cleanly.", flush=True)
            return

        disk = free_disk_gib()
        if disk < MIN_DISK_GIB:
            state["status"] = "stopped_low_disk"
            state["events"].append(dict(time=now_iso(), event="critical_low_disk", free_disk_gib=round(disk, 2)))
            save_state(state)
            raise RuntimeError(f"Critical disk space: {disk:.2f} GiB < {MIN_DISK_GIB} GiB")

        cur = current_version()
        target = next_milestone(cur)
        seg = min(256, target - cur)
        state["status"] = f"training_v{cur}_to_v{target}"
        save_state(state)
        print(
            f"\n[{now_iso()}] [SUPERVISOR] Launching s15_main: v{cur} -> milestone v{target} "
            f"(--updates {seg}, normuon_lr=5e-5, T=0.5, disk={disk:.2f} GiB)",
            flush=True,
        )
        t0 = perf_counter()
        cmd = [
            str(PYTHON),
            "-u",
            "-m",
            "schema15.s15_main",
            "--live",
            str(LIVE),
            "--resume",
            "--optimizer",
            "normuon",
            "--normuon-lr",
            "5e-5",
            "--temperature",
            "0.5",
            "--micro",
            "512",
            "--updates",
            str(seg),
        ]
        proc = subprocess.run(cmd, cwd=str(REPO), env=env)
        new_v = current_version()
        dt = perf_counter() - t0
        print(
            f"[{now_iso()}] [SUPERVISOR] s15_main exited code={proc.returncode} in {dt/60:.1f}m | v{cur} -> v{new_v}",
            flush=True,
        )

        if proc.returncode != 0:
            if has_nonfinite_error():
                state["status"] = "stopped_nonfinite"
                state["events"].append(dict(time=now_iso(), event="nonfinite_stop", version=new_v))
                save_state(state)
                raise RuntimeError(f"Numerical instability detected at v{new_v}; stopping immediately.")
            if new_v == cur:
                same_ckpt_failures = (same_ckpt_failures + 1) if last_failed_v == cur else 1
                last_failed_v = cur
                state["events"].append(
                    dict(time=now_iso(), event="transient_failure", version=cur, attempt=same_ckpt_failures, code=proc.returncode)
                )
                save_state(state)
                if same_ckpt_failures >= MAX_SAME_CKPT_RETRIES:
                    state["status"] = "stopped_persistent_failure"
                    save_state(state)
                    raise RuntimeError(f"Checkpoint v{cur} failed {same_ckpt_failures} times without progress.")
                print(
                    f"[{now_iso()}] [SUPERVISOR] Transient failure at v{cur} ({same_ckpt_failures}/{MAX_SAME_CKPT_RETRIES}); retrying in 60s...",
                    flush=True,
                )
                sleep(60)
                continue
            same_ckpt_failures = 0
            last_failed_v = None
        else:
            same_ckpt_failures = 0
            last_failed_v = None
            if new_v == cur and not (LIVE / "STOP").exists():
                state["status"] = "stopped_no_progress"
                save_state(state)
                raise RuntimeError(f"s15_main exited 0 without advancing from v{cur}")

        if new_v == target:
            pin_version(target)
            run_eval(target, state)


if __name__ == "__main__":
    main()
