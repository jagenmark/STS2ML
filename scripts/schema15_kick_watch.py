"""Bounded KICK supervisor. No main-run writes, automatic strength retuning or final games."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
PPO = REPO / "experiments/silent_online/public_ppo"
sys.path.insert(0, str(PPO))
from schema15.fading import ROOT, CAL, ARM, LOCK, HASH, SHA256, HORIZON, KEEP  # noqa: E402
from schema15.overlap_runner import digest, isolated, write_json  # noqa: E402

PYTHON = REPO / ".venv/rocm/Scripts/python.exe"
CPU = REPO / ".venv/cpu/Scripts/python.exe"
TRAIN = ARM / "train"
STATE = ROOT / "status.json"
MILESTONES = (51, 128, 256, 512)
BRANCH = None


def read(path):
    return json.loads(path.read_bytes())


def lock():
    if BRANCH:
        BRANCH.prepare()
        return
    result = read(CAL / "measure.json")
    # Prefer the screened grid point satisfying both definitions of the shared trunk.
    b = 0.3
    if (
        not result["behavior_exact"]
        or result["zero_max_abs"] >= 2e-5
        or not 0.20 <= result["ratios"][str(b)]["blocks"] <= 0.30
        or not 0.20 <= result["ratios"][str(b)]["shared"] <= 0.30
        or result["coverage"]["failures"]
        or len(result["cloned_steps"]) != 3
    ):
        raise ValueError("Calibration did not pass")
    record = dict(
        beta0=b,
        horizon=HORIZON,
        teacher=HASH,
        student=SHA256,
        measurement=digest(CAL / "measure.json"),
        criterion="20-30% for both blocks and all shared actor parameters",
        keep=list(KEEP),
        safety="raw v51 vs initial on safety, drop <= 10 pp",
        extension="both raw and EMA v256 vs v0 on Block 1, each drop <= 10 pp",
    )
    if LOCK.exists():
        if read(LOCK) != record:
            raise ValueError("Changed experiment lock")
    else:
        with LOCK.open("x") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)


def version():
    return read(TRAIN / "latest.json")["version"] if (TRAIN / "latest.json").exists() else 0


def disk():
    return shutil.disk_usage(ROOT).free / 2**30


def decision(v, result):
    paired = result["paired"]
    if v == 51:
        return paired["safety"]["n"] == 192 and paired["safety"]["delta_pp"] >= -10
    if v == 256:
        return all(
            paired[k + "_vs_v0"]["n"] == 192 and paired[k + "_vs_v0"]["delta_pp"] >= -10
            for k in ("raw", "ema")
        )
    return True


def failed_disk(output, gib):
    return gib < 15.25 or any(
        x in output.lower()
        for x in ("no space left", "disk full", "winerror 112", "errno 28", "not enough space")
    )


def audit(v):
    for point in KEEP:
        if point > v:
            break
        path = TRAIN / f"v{point}.pt"
        receipt = read(path.with_suffix(".json"))
        contract = receipt["contract"]
        if (
            not path.with_suffix(".pin").exists()
            or digest(path) != receipt["sha256"]
            or not {"raw", "ema"} <= contract["hashes"].keys()
            or contract["fading"]["lock"] != digest(LOCK)
            or contract["clock"]["policy_updates"] != max(0, point - 2)
            or (BRANCH and contract["fading"] != BRANCH.Arm().contract(contract["clock"]))
        ):
            raise ValueError(f"Checkpoint integrity failure at v{point}")


def supervise():
    state = read(STATE) if STATE.exists() else dict(retries=0, failed_version=None)

    def save(status, **extra):
        state.update(
            status=status,
            version=version(),
            disk_gib=disk(),
            pid=os.getpid(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            **extra,
        )
        write_json(STATE, state)

    env = dict(os.environ, PYTHONPATH=str(PPO), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    try:
        isolated()
        lock()
        while True:
            isolated()
            v = version()
            if (ARM / "STOP").exists() or (ROOT / "STOP").exists():
                return save("paused")
            if state["retries"] >= 3 and state["failed_version"] == v:
                return save("retry_limit")
            # Full files are ~91 MiB. Include EMA, journal and previous measured host logs.
            if disk() < 15.5 + (MILESTONES[-1] - v) * 0.013 + sum(0.12 for x in KEEP if x > v):
                save("disk_wait")
                time.sleep(60)
                continue
            for target in MILESTONES:
                out = ARM / f"eval-v{target}.json"
                if v < target:
                    phase = "train"
                    cmd = [PYTHON, "-u", "-m", "schema15.fading", "online", "--until", str(target)]
                    if BRANCH:
                        cmd = [PYTHON, "-u", "-m", "schema15.no_entropy"]
                    break
                audit(target)
                if not out.exists():
                    if v != target:
                        raise ValueError("Missing milestone evaluation")
                    phase = "eval"
                    cmd = [CPU, "-u", REPO / "scripts/schema15_kick_eval.py", str(v)]
                    if BRANCH:
                        cmd.append("--no-entropy")
                    break
                result = read(out)
                if (
                    result["version"] != target
                    or result["checkpoint"] != read(TRAIN / f"v{target}.json")["sha256"]
                ):
                    raise ValueError("Stale evaluation")
                if BRANCH:
                    from schema15_kick_report import compare

                    compare()
                elif not decision(target, result):
                    return save("strength_stop", gate=target)
            else:
                return save("complete")

            log = ROOT / f"{phase}-{v}-{time.time_ns()}.log"
            save(phase, target=target, log=log.name)
            with log.open("xb") as file:
                code = subprocess.run(
                    cmd, env=env, cwd=REPO, stdout=file, stderr=subprocess.STDOUT
                ).returncode
            now = version()
            if now != v:
                state.update(retries=0, failed_version=None)
            if code == 0:
                if phase == "eval" and not out.exists():
                    raise ValueError("No evaluation receipt")
                if phase == "train" and now == v and not (ARM / "STOP").exists():
                    raise ValueError("No training progress")
                continue
            output = log.read_text(errors="replace")[-12000:]
            if failed_disk(output, disk()):
                save("disk_wait")
                time.sleep(60)
                continue
            if any(
                k in output.lower()
                for k in (
                    "nonfinite",
                    "nan or inf",
                    "valueerror",
                    "assertionerror",
                    "integrity",
                    "mismatch",
                    "permissionerror",
                    "fileexistserror",
                )
            ):
                return save("integrity_stop", failure=output[-1600:])
            if not any(
                k in output.lower()
                for k in (
                    "timeout",
                    "timed out",
                    "brokenpipe",
                    "eoferror",
                    "connectionreset",
                    "host exited",
                    "helmer guard tripped",
                    "restart gate unavailable",
                )
            ):
                return save("unexpected_stop", failure=output[-1600:])
            retries = state["retries"] + 1 if state["failed_version"] == now else 1
            save("backoff", retries=retries, failed_version=now, failure=output[-1600:])
            if retries < 3:
                time.sleep(300 if "guard" in output.lower() else 30)
    except Exception as exc:
        save("supervisor_stop", failure=str(exc))
        raise


if __name__ == "__main__":
    import argparse
    import msvcrt

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-entropy", action="store_true")
    if parser.parse_args().no_entropy:
        from schema15 import no_entropy as BRANCH

        ROOT, ARM, KEEP = BRANCH.ROOT, BRANCH.ARM, BRANCH.KEEP
        TRAIN, STATE = ARM / "train", ROOT / "status.json"
        MILESTONES = (256,)
        ROOT.mkdir(exist_ok=True)

    with (ROOT / "supervisor.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        supervise()
