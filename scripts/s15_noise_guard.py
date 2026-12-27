"""Independent CPU guardian for the one-off v4608 private replay."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

BASE = Path(__file__).resolve().parents[1]
LIVE = BASE / "artifacts/public-ppo-schema15-v114-main"
OUT = BASE / "artifacts/s15-noise-v4381/gpu4608"
MARKER = "GNS-02 approved pause v4608"
sys.path.insert(0, str(LIVE))
import mech_guard as guard  # noqa: E402


def wake(message):
    if not guard.send_wake("[GNS-02] " + message, guard.RECOVERY_THREAD_ID):
        raise RuntimeError("Recovery wake failed")


def verify():
    wake(
        "Preflight and operations notice for Astra. User approved a private GPU replay during a planned STOP at v4608. This thread owns pause, restart and checks. Please acknowledge and stand by. Do not clear STOP or start jobs."
    )
    OUT.parent.joinpath("gns02-wake.txt").write_text(str(time.time()))


def check():
    if not 0 <= time.time() - float((OUT.parent / "gns02-wake.txt").read_text()) < 10800:
        raise RuntimeError("Wake verification expired")
    if (LIVE / "STOP").read_text().strip() != MARKER:
        raise RuntimeError("Missing owned STOP")
    state = json.loads((LIVE / "supervisor_state.json").read_bytes())
    latest = json.loads((LIVE / "train/latest.json").read_bytes())
    if (
        latest["version"] != 4608
        or state["status"] != "stopped_by_user"
        or psutil.pid_exists(state["pid"])
    ):
        raise RuntimeError("Main not drained")
    for p in psutil.process_iter(["name", "cmdline"]):
        if not (p.info["name"] or "").lower().startswith("python"):
            continue
        command = " ".join(p.info["cmdline"] or []).lower()
        if any(
            s in command
            for s in (
                "schema15.s15_main",
                "schema15_live_supervisor",
                "schema15_scratch_eval",
                "schema15_full_eval",
                "s15_noise_arms.py",
                "\\rocm\\scripts",
            )
        ):
            raise RuntimeError(f"GPU or training process {p.pid}")


def run():
    check()
    OUT.mkdir()
    log = OUT / "run.log"
    with log.open("xb") as f:
        proc = subprocess.Popen(
            [BASE / ".venv/rocm/Scripts/python.exe", "-u", BASE / "scripts/s15_noise_arms.py"],
            cwd=BASE,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ,
                GNS_GUARD=str(os.getpid()),
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="2",
            ),
        )
        last = 0
        changed = time.monotonic()
        alerted = False
        while proc.poll() is None:
            size = log.stat().st_size
            if size != last:
                changed = time.monotonic()
                last = size
            if not alerted and time.monotonic() - changed > 180:
                (OUT / "STOP").touch()
                wake(
                    "Private replay stalled. Inspect gpu4608/run.log and alert owner. Preserve main STOP."
                )
                alerted = True
            time.sleep(3)
    if (
        proc.returncode
        or len(list(OUT.glob("arm_*.json"))) != 10
        or "complete {" not in log.read_text()
    ):
        raise RuntimeError(f"Replay incomplete, exit {proc.returncode}")
    print("All ten private runs complete")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-wake"]:
        verify()
    elif len(sys.argv) == 1:
        try:
            run()
        except BaseException:
            wake(
                "Private GPU replay failure. Inspect gpu4608/run.log. Owner handles restart. Preserve main STOP and escalate nonfinite results."
            )
            raise
    else:
        raise SystemExit("Unexpected arguments")
