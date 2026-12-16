"""Compare matched 24-stream workers. Requires an owned STOP. Never saves a model."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from perf06_bench import ART, cpu
from perf07_compare import snapshot
from perf07_window import exclusive


def fingerprint(batch, streams):
    import numpy as np
    arrays = hashlib.sha256()
    for key, arr in sorted(vars(batch).items()):
        if isinstance(arr, np.ndarray):
            if arr.dtype.hasobject or not arr.flags.c_contiguous:
                raise ValueError("Non-numeric collection array")
            arrays.update(repr((key, arr.dtype.str, arr.shape)).encode())
            arrays.update(memoryview(arr).cast("B"))
    stream_data = json.dumps(streams, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return dict(arrays=arrays.hexdigest(),
                streams=hashlib.sha256(stream_data.encode()).hexdigest())


def usage():
    import psutil
    parent = psutil.Process()
    times, hosts, workers, resident = {}, 0, 0, 0
    for proc in [parent, *parent.children(recursive=True)]:
        try:
            with proc.oneshot():
                name = proc.name().lower()
                if name in ("dotnet.exe", "sts2headless.exe"):
                    hosts += 1
                elif name.startswith("python") and proc.pid != parent.pid:
                    workers += 1
                t = proc.cpu_times()
                times[proc.pid] = t.user + t.system
                resident += proc.memory_info().private
        except psutil.NoSuchProcess:
            pass
    return times, dict(hosts=hosts, python_children=workers,
                       private_mib=round(resident / 2**20, 1))


def pipeline(path, torch):
    import schema14_main as m
    from schema14_collect import _digest, FrozenBehavior
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    contract, train = state["contract"], state["training"]
    manifest = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    actor, vocab, version = snapshot(path, torch)
    streams = train["streams"]
    if (manifest != m.COMBAT_MANIFEST or train["manifest"] != manifest
            or set(streams) != set(range(24))
            or any(s["last_version"] != version - 1 for s in streams.values())):
        raise ValueError("Incomplete or incompatible 24-stream boundary")
    # Only request the learner's normal flat wire format. No GPU device is opened.
    run = SimpleNamespace(streams=streams, device=SimpleNamespace(type="cuda"))
    p = SimpleNamespace(contract=contract, manifest=manifest, dll=m.DLL, run=run)
    return p, FrozenBehavior(actor, version, manifest, _digest(vocab))


def arm(p, behavior, guard, label, counts, reference=None, *, broker=None, joint=None, retain=None):
    from schema14_env import Lane
    from schema14_workers import Workers
    desktop = label.startswith("desktop")
    os.environ["STS2_S14_OVERLAP_NATIVE"] = "1" if label.endswith("-overlap") else "0"
    os.environ["STS2_S14_GROUP_CACHE"] = "0" if label in ("full", "full-reference") else "1"
    samples = []
    with tempfile.TemporaryDirectory(dir=ART, prefix="perf07-private-") as work:
        factory = partial(Lane.fast18b, work, combat_v2=True, desktop=desktop)
        with Workers(p, factory, 8, guard, desktop=desktop, broker=broker) as workers:
            for index, count in enumerate(counts):
                guard()
                before, _ = usage()
                training = None
                if joint is not None and index == len(counts) - 1:
                    result, seconds, training = joint(workers, behavior, count)
                    batch, streams, nbytes = result
                    del result
                else:
                    started = time.perf_counter()
                    batch, streams, nbytes = workers.collect(behavior, count, None)
                    seconds = time.perf_counter() - started
                after, info = usage()
                free = guard()
                if (len(batch) != 24 * count or set(streams) != set(range(24))
                        or batch.behavior_version != behavior.version or info["hosts"] != 24):
                    raise ValueError("Incomplete worker sample")
                receipt = fingerprint(batch, streams)
                if reference is not None:
                    check = reference[index]
                    if (check["version"] != behavior.version or check["index"] != index
                            or check["rows"] != len(batch) or receipt != check["receipt"]):
                        raise ValueError(f"{label} changed the training stream at slice {index}: {receipt}")
                matched = before.keys() & after.keys()
                used = sum(after[pid] - before[pid] for pid in matched)
                children = sum(after[pid] - before[pid] for pid in matched if pid != os.getpid())
                sample = dict(arm=label, index=index, cold=index == 0, rows=len(batch), bytes=nbytes,
                              active_groups=workers.active_groups, version=behavior.version,
                              seconds=seconds, decisions_per_second=len(batch)/seconds,
                              cpu_seconds=used, actor_cpu_seconds=children,
                              same_process_set=before.keys() == after.keys(),
                              free=free, receipt=receipt, **info)
                if broker is not None:
                    sample["device"] = dict(broker.stats)
                if training is not None:
                    sample["concurrent_update"] = training
                print(json.dumps(sample, allow_nan=False), flush=True)
                samples.append(sample)
                del batch, streams
            if retain is not None:
                # This distinct collection never enters the matched actor timing.
                training_batch, _, _ = workers.collect(behavior, 2048, None)
                if len(training_batch) != 49152:
                    raise ValueError("Incomplete learner workload")
                retain.append(training_batch)
    guard()
    return samples


def main(args):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    with exclusive(args.stop_sha, args.seconds) as guard:
        torch = cpu()
        p, behavior = pipeline(args.checkpoint, torch)
        counts = [128] + [args.rows] * args.repeats
        reference = arm(p, behavior, guard, "full", counts)
        for label in args.arms:
            arm(p, behavior, guard, label, counts, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stop_sha")
    parser.add_argument("--rows", type=int, choices=(256, 512, 1024, 2048), default=512)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--arms", nargs="+", choices=("full-grouped", "full-overlap", "desktop", "desktop-overlap"),
                        default=("full-grouped", "full-overlap", "desktop"))
    parser.add_argument("--seconds", type=int, default=128)
    main(parser.parse_args())
