"""Exclusive, bounded PERF-07 screens. No STOP changes or main publication."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from perf06_bench import ART, PPO


OWNER = b"Temporary pause owned by Astra for authorized PERF-07 "


def verify_stop(marker, expected):
    raw = marker.read_bytes()
    if not raw.startswith(OWNER) or hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError("Not the owned PERF-07 maintenance window")


def preflight(m, expected):
    import psutil
    verify_stop(m.OUT / "STOP", expected)
    m.guard()
    m.stopped()
    if (m.OUT / "paired-evals/cpu.lock").exists():
        raise RuntimeError("Wait for the paired evaluator to release its CPU lock")
    train = m.OUT / "train"
    latest = json.loads((train / "latest.json").read_bytes())
    m.check_publication(train, latest["version"])
    watch = json.loads((m.OUT / "watch-state.json").read_text(encoding="utf-8-sig"))
    end = json.loads((m.OUT / "segments.jsonl").read_bytes().splitlines()[-1])
    if (m.published_contract(train, latest) != m.COMBAT_MANIFEST
            or latest["version"] <= m.PHASE_TWO or latest["version"] % 16
            or end.get("event") != "end" or end.get("end_generation") != latest["version"]
            or watch["status"] != "pause"):
        raise RuntimeError("Wait for a complete supervised drain")
    for proc in psutil.process_iter(["name", "pid"]):
        name = (proc.info["name"] or "").lower()
        if name in {"dotnet.exe", "sts2headless.exe"}:
            raise RuntimeError("A simulator may still be running")
        if name.startswith("python") and proc.pid != os.getpid():
            try:
                args = {Path(arg).name.lower() for arg in proc.cmdline()}
            except psutil.NoSuchProcess:
                continue
            if args & {"schema14_main.py", "schema14_speed.py", "schema14_pilot.py",
                       "schema14_device.py", "schema14_eval.py", "schema14_ema.py",
                       "schema14_paired.py", "ppo_long.py", "ppo_timed.py", "ppo_learner.py"}:
                raise RuntimeError("Competing Schema 14 process")
    return latest


@contextmanager
def exclusive(expected, seconds):
    if os.name != "nt" or not 1 <= seconds <= 240:
        raise ValueError("This screen requires a bounded Windows maintenance slot")
    if str(PPO) not in sys.path:
        sys.path.append(str(PPO))
    import schema14_main as m
    begin = time.monotonic()
    lock = os.open(ART / "s14-cpu.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        published = preflight(m, expected)

        def guard():
            if time.monotonic() - begin > seconds:
                raise TimeoutError("PERF-07 screen reached its deadline")
            verify_stop(m.OUT / "STOP", expected)
            return m.guard()

        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[key] = "1"
        m.configure_practice()
        guard()
        yield guard
        if preflight(m, expected) != published:
            raise RuntimeError("Publication changed during private screen")
    finally:
        os.close(lock)
