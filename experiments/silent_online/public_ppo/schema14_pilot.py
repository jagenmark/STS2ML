"""Private ARCH-11 overnight pilot. Requires an owned manual pause and external recovery."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
MAIN = ROOT / "artifacts/public-ppo-schema13-v114-main"
STOP = MAIN / "STOP"
BASE = ROOT / "perf04-runs"
GIB = 1024**3


def check(sha):
    marker = STOP.read_bytes()
    if (hashlib.sha256(marker).hexdigest() != sha or not marker.startswith(
            b"Manual pause requested by Astra for authorized Schema 14")):
        raise RuntimeError("Pause ownership changed")
    if any(p.exists() for p in (BASE / "main01.lock", BASE / "cancel-main01",
                               ROOT / "artifacts/batch-walltime-ab/gpu-reserved.json")):
        raise RuntimeError("Reservation changed")
    mem = (ctypes.c_ulonglong * 8)()
    mem[0] = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise OSError("Memory guard unavailable")
    free = dict(ram=mem[2]/GIB, commit=mem[4]/GIB, disk=shutil.disk_usage(ROOT).free/GIB)
    if free["ram"] < 4 or free["commit"] < 7.5 or free["disk"] < 15:
        raise RuntimeError(f"Pilot headroom: {free}")
    return free


def train(out, dll, sha, hours):
    check(sha)
    import torch
    from schema14_pipeline import Plan, fast18b_pipeline

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = Plan(micro_rows=128)
    deadline = time.monotonic() + 3600 * hours
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as folder, fast18b_pipeline(
            folder, lane_count=24, dll=dll, seed=141, plan=plan, device="cuda",
            capture_private=True) as p:
        print("ready", p.manifest, check(sha), flush=True)
        while time.monotonic() < deadline and not (out / "STOP").exists():
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            def on_lane(index):
                print("lane", p.run.version, index, round(time.monotonic()-start, 2), check(sha), flush=True)
                if (out / "STOP").exists():
                    raise RuntimeError("Pilot stopped before update")
            times = []
            def guard():
                check(sha)
                if not times:
                    times.append(time.monotonic())
            metrics = p.step(on_lane=on_lane, guard=guard)
            collected = times[0]
            torch.cuda.synchronize()
            if metrics["optimizer_steps"] != 12 or metrics["behavior_version"] != max(0, p.run.version-2):
                raise RuntimeError("Unexpected update schedule")
            check(sha)
            if p.run.version <= 3 or p.run.version % 4 == 0:
                p.save(out / f"v{p.run.version}.pt")
            metrics.update(collect_seconds=collected-start, seconds=time.monotonic()-start,
                           peak=torch.cuda.max_memory_allocated(),
                           free=check(sha))
            line = json.dumps(metrics, allow_nan=False)
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(line + "\n")
            print(line, flush=True)
        if not (out / f"v{p.run.version}.pt").exists() and p.clean:
            p.save(out / f"v{p.run.version}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--hours", type=float, required=True)
    args = parser.parse_args()
    train(args.out, args.dll, args.sha, args.hours)
