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


def check(sha, *, retired=False):
    marker = STOP.read_bytes()
    allowed = (sha == "d2cedd93565b92a58e4238bd5a6c3e3dc2adad0befae5d5fa21bce3b1da543e9"
               if retired else marker.startswith(
                   b"Manual pause requested by Astra for authorized Schema 14"))
    if not allowed or hashlib.sha256(marker).hexdigest() != sha:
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


def stage(directory, dll, guard, plan=None, lane_count=24, seed=141):
    """Collect initial CPU lanes one at a time with an injected resource guard."""
    from contextlib import closing
    from schema14_pipeline import Pipeline, Plan
    from schema14_env import Lane, _RUNTIME, _HOST_SHA
    from schema14_private import build_private_vocab
    from schema14_vocab import build_public_vocab, public_vocab_manifest
    from schema14_collect import FrozenBehavior
    from schema14_transport import _encode

    plan = plan or Plan(micro_rows=128)
    guard()
    directory.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(dir=directory) as folder, closing(Lane.fast18b(folder)) as env:
        pipeline = Pipeline([object() for _ in range(lane_count)], dll=dll, seed=seed, plan=plan,
                            vocab=build_public_vocab(), private_vocab=build_private_vocab(_RUNTIME),
                            runtime_id=dict(host=_HOST_SHA, public=public_vocab_manifest()),
                            capture_private=True)
        behavior = FrozenBehavior.from_training(dll, pipeline.run)
        for i, collector in enumerate(pipeline.collectors):
            guard()
            collector.env = env
            rows = collector.collect(plan.initial_rows // lane_count, behavior)
            payload, raw = _encode(rows)
            meta = dict(manifest=pipeline.manifest, raw=raw, digest=hashlib.sha256(payload).hexdigest(),
                        stream=collector.checkpoint())
            (directory / f"{i}.z").write_bytes(payload)
            (directory / f"{i}.json").write_text(json.dumps(meta), encoding="utf-8")


def initial_batch(pipeline, directory, on_lane, guard):
    """Import a complete locally staged v0 rollout, never a partial or mixed generation."""
    from schema14_transport import _decode, _check_rows
    run = pipeline.run
    if run.version or run.decisions or run.streams or pipeline.clean:
        raise ValueError("Initial collection only")
    count = run.plan.initial_rows // len(pipeline.collectors)
    rows, streams, nbytes = [], {}, 0
    for i, collector in enumerate(pipeline.collectors):
        on_lane(i)
        meta = json.loads((directory / f"{i}.json").read_bytes())
        payload = (directory / f"{i}.z").read_bytes()
        if (meta["manifest"] != pipeline.manifest or meta["stream"]["last_version"] != 0
                or hashlib.sha256(payload).hexdigest() != meta["digest"]
                or not 0 < meta["raw"] <= 256 * 1024**2):
            raise ValueError("Incompatible staged shard")
        batch = _decode(payload, meta["raw"])
        _check_rows(batch, 0)
        if (len(batch) != count or any(r.observation.lane != i for r in batch)
                or batch[0].observation.trajectory != 0 or batch[0].observation.step != 0):
            raise ValueError("Unexpected initial lane")
        collector.restore(meta["stream"])
        last = batch[-1]
        if (last.terminal != (meta["stream"]["active"] is None)
                or meta["stream"]["trajectory"] != last.observation.trajectory + int(last.terminal)):
            raise ValueError("Inconsistent lane boundary")
        if not last.terminal:
            from schema14_collect import _menu_digest
            if (last.cut_successor is None or _menu_digest(last.cut_successor) != meta["stream"]["active"]["menu"]
                    or last.cut_successor.step != meta["stream"]["step"]):
                raise ValueError("Inconsistent staged successor")
        rows.extend(batch)
        streams[i] = meta["stream"]
        nbytes += len(payload)
    metrics = run.update(rows, guard=guard)
    run.streams = streams
    pipeline.clean = True
    return dict(metrics, transport_bytes=nbytes)


def train(out, dll, sha, hours, staged=None):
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
            imported = staged is not None and not p.run.version
            metrics = (initial_batch(p, staged, on_lane, guard) if imported
                       else p.step(on_lane=on_lane, guard=guard))
            collected = times[0]
            torch.cuda.synchronize()
            if metrics["optimizer_steps"] != 12 or metrics["behavior_version"] != max(0, p.run.version-2):
                raise RuntimeError("Unexpected update schedule")
            check(sha)
            if p.run.version <= 3 or p.run.version % 4 == 0:
                p.save(out / f"v{p.run.version}.pt")
            metrics.update(staged=imported, collect_seconds=collected-start, seconds=time.monotonic()-start,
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
    parser.add_argument("--staged", type=Path)
    args = parser.parse_args()
    train(args.out, args.dll, args.sha, args.hours, args.staged)
