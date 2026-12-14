"""Bounded private GPU benchmark. Requires the pinned retirement marker."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from schema14_pilot import check, MAIN, ROOT


def stopped():
    import psutil
    if not (MAIN / "train/boundary-29640.json").is_file():
        raise RuntimeError("Missing retired main boundary")
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").lower().startswith("python"):
            try:
                args = proc.cmdline()
            except psutil.NoSuchProcess:
                continue
            if any(Path(arg).name.lower() in {"ppo_long.py", "ppo_timed.py",
                                               "ppo_actor.py", "ppo_learner.py"} for arg in args):
                raise RuntimeError("Main PPO process still running")


def benchmark(out, dll, sha, groups, generations, micro):
    check(sha, retired=True)
    stopped()
    import torch
    from schema14_pipeline import Plan, fast18b_pipeline

    from schema14_env import _codec, _writer
    from schema14_packed import projection
    compiled = projection() is not None
    codec = _codec()
    if codec is None or codec.__version__ != "0.23.0":
        raise RuntimeError("Install msgspec 0.23.0 in artifacts/schema14-wire-py311")
    canonical = _writer() is not None
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = Plan(micro_rows=micro, half_life=10_000_000)
    out.mkdir(exist_ok=False)
    deadline = time.monotonic() + 240

    def guard():
        if time.monotonic() > deadline or (out / "STOP").exists():
            raise InterruptedError("Private benchmark budget exhausted")
        return check(sha, retired=True)

    with tempfile.TemporaryDirectory(dir=out) as folder, fast18b_pipeline(
            folder, lane_count=24, groups=groups, guard=guard, dll=dll, seed=141,
            plan=plan, device="cuda", capture_private=True) as p:
        print("ready", p.manifest, guard(), flush=True)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        completed = []
        targets_done = []
        calls = 0

        def learner_guard():
            nonlocal calls
            guard()
            # One prepass guard and then one guard per optimizer step.
            if calls % (1 + 2 * plan.initial_rows // plan.effective_rows) == 1:
                targets_done.append(time.monotonic() - start)
            calls += 1

        def lane(index):
            completed.append(time.monotonic() - start)
            if len(completed) % 8 == 0:
                print("lanes", len(completed), completed[-1], guard(), flush=True)

        def updated(metrics):
            now = time.monotonic() - start
            if (metrics["optimizer_steps"] != 12 or
                    metrics["behavior_version"] != max(0, metrics["version"] - 2)):
                raise RuntimeError("Incorrect training schedule")
            entry = dict(metrics, elapsed=now, targets_done=targets_done[-1],
                         wire="msgspec-0.23.0-rows-v1", canonical=canonical,
                         interleaved=True, ready_to_run=False, compiled_public=compiled,
                         groups=groups, shared_shards=groups, peak=torch.cuda.max_memory_allocated(),
                         lane_times=completed[23::24],
                         lanes_done=len(completed), free=guard(), manifest=p.manifest)
            print(json.dumps(entry, allow_nan=False), flush=True)
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, allow_nan=False) + "\n")

        p.run_block(generations, on_lane=lane, guard=learner_guard, on_update=updated)
        guard()
        p.save(out / f"v{p.run.version}.pt")
        print("saved", p.run.version, time.monotonic() - start, guard(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--groups", type=int, choices=(1, 2, 3, 4, 6, 8), default=8)
    parser.add_argument("--generations", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--micro", type=int, choices=(128, 256, 512), default=128)
    args = parser.parse_args()
    # Share the exclusive private benchmark/build lock. Windows releases the
    # marker on process exit even if a worker fails or this trial is cancelled.
    lock = os.open(ROOT / "artifacts/s14-cpu.lock",
                   os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        benchmark(**vars(args))
    finally:
        os.close(lock)
