"""Bounded PERF-08 parent-only timing check. No real actor, learner or device."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median, quantiles
import sys
import tempfile
import time
from types import SimpleNamespace
import zlib

ROOT = Path(__file__).resolve().parents[1]
PPO = ROOT / "experiments/silent_online/public_ppo"
CONTROL_SHA = "f80186286d8882395e36acfecd522e9abf19524d604faabaaeb6d1c067ea0055"


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def parent(path):
    """Load each arm separately, changing dependencies only in the local test module."""
    spec = importlib.util.spec_from_file_location("cost_arm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "torch" not in sys.modules
    descriptor = ("dummy", (1, 1, 1), zlib.crc32(b"abc"))
    replies = [()] * 21 + [(7,), (5,), (6, 4), (3,), (0,), (2, 1)]

    class Pipe:
        def send(self, job):
            if type(job) is int:
                assert self.seq == job
            else:
                self.seq, _, size = job
                assert size == 2048

        def recv(self):
            return self.seq, *descriptor

    class Block:
        def __init__(self, *, name):
            self.size, self.buf = 3, memoryview(b"abc")

        def close(self):
            self.buf.release()

    class Lane:
        def __init__(self, number):
            self.number = number

        def __len__(self):
            return 2048

    pipes = [Pipe() for _ in range(8)]
    def wait(active, timeout):
        return [pipes[i] for i in next(schedule)]

    module._panel = lambda _: nullcontext("panel")
    module.SharedMemory = Block
    module.decode_flat = lambda buf, i, v, m, **kw: (Lane(i), dict(lane=i, last_version=v))
    module.FlatBatch = lambda shards: [s.number for s in shards]
    module.wait = wait
    p = SimpleNamespace(run=SimpleNamespace(device=SimpleNamespace(type="cuda")))
    w = module.Workers(p, None, 8, guard=lambda: dict(ram=9, commit=14, disk=28))
    w.processes = {c: (None, tuple(range(i, 24, 8))) for i, c in enumerate(pipes)}
    behavior = SimpleNamespace(version=31, manifest="dummy")

    def step():
        nonlocal schedule
        schedule = iter(replies)
        result = w.collect(behavior, 2048, None)
        assert next(schedule, None) is None
        row = dict(collection_min_headroom_gib=dict(w.collection_min_headroom_gib))
        if (stamp := getattr(w, "collection_group_times", None)) is not None:
            row["collection_group_times"] = stamp
        return result, row

    schedule = None
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path, help="Local copy of schema14_workers.py from 39350dee")
    parser.add_argument("--candidate", type=Path, default=PPO / "schema14_workers.py")
    args = parser.parse_args()
    if not __debug__ or sha(args.control) != CONTROL_SHA or sys.prefix != str(ROOT / ".venv/cpu"):
        raise RuntimeError("Require the CPU environment, checked control and assertions")
    import psutil
    from perf06_workers import MAIN, resources
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p.cpu_affinity([max(p.cpu_affinity())])
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    sys.path.insert(0, str(PPO))
    start = time.monotonic()
    initial = resources()[0]
    owner = (MAIN/"supervisor.pid").read_bytes()

    def guard():
        sid, ram, commit, disk = resources()
        if (sid != initial or (MAIN/"supervisor.pid").read_bytes() != owner or ram < 6.5 or commit < 11
                or disk < 18 or (MAIN/"paired-evals/cpu.lock").exists()
                or any((MAIN/"paired-evals").glob("*.request")) or time.monotonic() - start > 20):
            raise RuntimeError("End isolated measurement")

    guard()
    arms = [parent(args.control), parent(args.candidate)]
    from schema14_main import append
    assert "torch" not in sys.modules
    a, b = [step() for step in arms]
    assert a[0] == b[0] and a[0][0] == list(range(24)) and a[0][2] == 24
    trace = b[1].pop("collection_group_times")
    assert a[1] == b[1] and [r["group"] for r in trace["responses"]] == [7, 5, 6, 4, 3, 0, 2, 1]
    result = dict(control=sha(args.control), candidate=sha(args.candidate), waits=trace["wait_calls"],
                  cpu=p.cpu_affinity(), paired_blocks=16, calls_per_block=32)
    for disk in (False, True):
        times = [[], []]
        sizes = [[], []]
        # Exercise the production JSON append in a new disposable file only.
        with tempfile.TemporaryDirectory(dir=ROOT / "artifacts", prefix="perf08-group-cost-") as tmp:
            output = Path(tmp) / "injected.jsonl"
            for block in range(18):
                for arm in ((0, 1) if block % 2 == 0 else (1, 0)):
                    guard()
                    step = arms[arm]
                    before = time.perf_counter_ns()
                    for _ in range(32):
                        value, row = step()
                        if disk:
                            append(output, [row])
                        else:
                            json.dumps(row, allow_nan=False, separators=(",", ":"))
                    us = (time.perf_counter_ns() - before) / 32000
                    assert value == a[0]
                    if block >= 2:
                        times[arm].append(us)
                        sizes[arm].append(len(json.dumps(row, allow_nan=False, separators=(",", ":"))))
        deltas = [b-a for a, b in zip(*times, strict=True)]
        summary = dict(control_us=round(median(times[0]), 3), timed_us=round(median(times[1]), 3),
                       paired_median_us=round(median(deltas), 3),
                       paired_p90_us=round(quantiles(deltas, n=10, method="inclusive")[8], 3),
                       max_extra_bytes=max(sizes[1])-min(sizes[0]))
        if summary["paired_p90_us"] >= 1000 or summary["max_extra_bytes"] > 4096:
            raise RuntimeError(f"Unacceptable observer cost {summary}")
        result["append" if disk else "serialize"] = summary
    guard()
    result.update(wall_s=round(time.monotonic()-start, 3), peak_mib=round(p.memory_info().peak_wset/2**20, 2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
