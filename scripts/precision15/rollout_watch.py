"""Independent parent for one PERF-19 pilot. Use the existing recovery route."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "artifacts/public-ppo-schema15-v114-main"
WATCH = LIVE / "mech_guard.py"
PILOT = Path(__file__).with_name("rollout.py")
GPU = ROOT / ".venv/rocm/Scripts/python.exe"


def load_guard():
    spec = importlib.util.spec_from_file_location("mechanical_guard", WATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def watch(out):
    guard = load_guard()
    stop = LIVE / "STOP"
    proof = json.loads((out / "watch.json").read_bytes())
    if (
        hashlib.sha256(WATCH.read_bytes()).hexdigest() != proof["hash"]
        or not 0 <= time.time() - proof["verified"] < 3600
        or not stop.is_file()
    ):
        raise RuntimeError("Need a verified, current recovery route and planned stop")
    import os

    with (out / "watch.pid").open("x") as f:
        f.write(str(os.getpid()))
    if (out / "progress.jsonl").exists():
        raise FileExistsError("Use a new private pilot directory")
    log = out / "progress.jsonl"
    deadline = stop.stat().st_mtime + 18 * 60
    last = time.time()
    print("Watch active", os.getpid(), "deadline", deadline, flush=True)
    job = subprocess.Popen(
        [str(GPU), "-B", "-u", str(PILOT), str(out), *sys.argv[2:]],
        cwd=ROOT,
        stdout=sys.stdout,
        stderr=sys.stderr,
        stdin=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    alerted = False

    def wake(reason):
        print("Alert", reason, flush=True)
        return guard.send_wake(
            "[PERF-19 private pilot incident] "
            + reason
            + f" at {out}. Check progress.jsonl and run.log. Main is deliberately stopped. "
            "Notify the operator and coordinate recovery. Never promote experimental weights. "
            "Keep main STOP and evaluator PAUSE in place for the operator. "
            "Escalate nonfinite weights/loss, repeated failures or a separate intentional stop.",
            guard.RECOVERY_THREAD_ID,
        )

    while job.poll() is None:
        if log.exists():
            last = max(last, log.stat().st_mtime)
        if time.time() >= deadline or time.time() - last > 125:
            (out / "ABORT").touch()
            if not alerted:
                alerted = wake("Time limit or stalled private pilot")
        try:
            job.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    if (
        job.returncode
        or not log.exists()
        or json.loads(log.read_bytes().splitlines()[-1])["phase"] != "done"
    ):
        if not alerted:
            wake(f"Private pilot exited unexpectedly, code {job.returncode}")
        raise SystemExit(job.returncode or 1)
    print("Private pilot exited cleanly", flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve(strict=True)
    if folder.parent != ROOT / "artifacts" or not folder.name.startswith("perf19-"):
        raise ValueError("Unexpected output directory")
    if sys.argv[2:] == ["--verify"]:
        guard = load_guard()
        if not guard.send_wake(
            "[PERF-19 VERIFY] Testing the independent recovery route for the user-approved "
            "25 minute private selective INT8 benchmark. Timed pilot only. Live is still running. "
            "No action required. The operator owns the planned STOP and restart.",
            guard.RECOVERY_THREAD_ID,
        ):
            raise RuntimeError("Wake failed")
        with (folder / "watch.json").open("x") as f:
            json.dump(
                dict(hash=hashlib.sha256(WATCH.read_bytes()).hexdigest(), verified=time.time()), f
            )
        print("VERIFY_WAKE_OK")
    elif sys.argv[2:] in ([], ["--late-only"]):
        watch(folder)
    else:
        raise ValueError("Unknown argument")
