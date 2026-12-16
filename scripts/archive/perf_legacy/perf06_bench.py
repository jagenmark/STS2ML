"""PERF-06 offline CPU fixture and guarded timing tools. No simulator or learner."""
import argparse
import ctypes as C
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from perf06_workers import resources, ROOT

PPO = ROOT / "experiments/silent_online/public_ppo"
ART = ROOT / "artifacts"
CONTROL = ART / "schema14-native-ig9b1bb4/schema14_native.dll"
ARCHIVE = ART / "s14-check-dec13"
PIN = "b2c1efece42d93d635d1822354eb941b7bc7e575394fc15f822977c67db94169"


def setup():
    import psutil
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([max(proc.cpu_affinity())])
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
                 "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    sys.path.insert(0, str(PPO))
    values = []
    def check():
        info = resources()
        if values and info[0] != values[0][0]:
            raise RuntimeError("Segment changed")
        values.append(info)
        return info
    check()
    return check, values


def clock():
    query = C.WinDLL("kernel32", use_last_error=True).QueryThreadCycleTime
    query.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
    query.restype = C.c_int
    cycles = C.c_uint64()
    def read():
        if not query(-2, C.byref(cycles)):
            raise C.WinError(C.get_last_error())
        return cycles.value
    return read


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("Use the CPU-only venv")
    return torch


def frozen_rows(lane):
    from schema14_transport import _decode

    source = ARCHIVE / "pre5"
    m = json.loads((source / f"{lane}.json").read_bytes())
    raw = (source / f"{lane}.z").read_bytes()
    if hashlib.sha256(raw).hexdigest() != m["digest"]:
        raise ValueError("Check archive digest")
    rows = _decode(raw, m["raw"])
    if len(rows) != 1024 or any(r.observation.lane != lane or r.behavior_version != 0 for r in rows):
        raise ValueError("Unexpected frozen lane")
    return rows, m["digest"]


def load_actor(torch):
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    from schema14_packed import Encoder

    archive = torch.load(ARCHIVE/"speed16/v6.pt", map_location="cpu", mmap=True, weights_only=True)
    state = archive["training"]
    if state["version"] != 6 or digest(CONTROL) != PIN or archive["contract"]["dll"] != PIN:
        raise ValueError("Unexpected control")
    vocab = state["vocab"]
    with torch.device("meta"):
        trunk = PublicTrunk(len(vocab), **archive["contract"]["shape"])
        policy = PublicPolicy(trunk.width)
    actor = NativeActor(CONTROL, trunk, policy, behavior=state["behavior"])
    encoder = Encoder(vocab)
    if not encoder.compiled or actor.config != (256, 4, 4, 512):
        raise ValueError("Wrong deployment dimensions or missing compiled projection")
    return actor, encoder, state["behavior_version"]


def summary(samples):
    import numpy as np
    return dict(n=len(samples), mean=statistics.fmean(samples), p50=float(np.median(samples)),
                p95=float(np.percentile(samples, 95)), total=sum(samples))


def freeze(lane, guard):
    torch = cpu()
    guard()
    import numpy as np
    from schema14_packed import compact
    from schema14_collect import _sample
    from schema14_shard import encode, decode

    actor, encoder, version = load_actor(torch)
    guard()
    rows, sha = frozen_rows(lane)
    guard()
    counts, frames = [], []
    rng = np.random.default_rng(20261214)
    ticks = clock()
    timings = {k: [] for k in ("matrix", "score", "sample", "compact")}
    for row in rows[-32:]:
        obs = row.observation
        actor.encode_and_score(encoder, obs.public, obs.actions)
    from unittest.mock import patch
    original_encode = type(encoder).__call__
    stamp = [0]

    def timed_encode(*args):
        data = original_encode(*args)
        stamp[0] = ticks()
        return data

    with patch.object(type(encoder), "__call__", timed_encode):
        for i, row in enumerate(rows):
            if i % 64 == 0:
                guard()
            obs = row.observation
            begin = ticks()
            data, values = actor.encode_and_score(encoder, obs.public, obs.actions)
            after = stamp[0]
            forward = ticks()
            index, logp = _sample(values, rng)
            sampled = ticks()
            cut = row.cut_successor
            if cut is not None:
                cut = compact(cut, encoder(cut.public, cut.actions))
            frames.append(replace(row, observation=compact(obs, data), action=index,
                                  behavior_version=version, behavior_logp=logp, cut_successor=cut))
            end = ticks()
            for name, dt in zip(timings, (after-begin, forward-after, sampled-forward, end-sampled)):
                timings[name].append(dt)
            counts.append(len(values))
    stream = dict(lane=lane, last_version=version, manifest="offline")
    t0 = ticks()
    payload = encode(frames, stream)
    t1 = ticks()
    recovered, info = decode(payload, lane, version, "offline")
    t2 = ticks()
    if info != stream or len(recovered) != len(frames):
        raise ValueError("Shard mismatch")
    guard()
    cache = encoder.packed_record.cache_info()
    return dict(lane=lane, rows=len(rows), source_sha=sha, behavior_version=version, seed=20261214,
                packed_cache=cache._asdict(),
                phases={k: summary(v) for k,v in timings.items()},
                forced=counts.count(1), choices=sum(counts),
                shard_cycles=[t1-t0, t2-t1], shard_bytes=len(payload))


def finish(folder, name, result, values):
    import psutil
    result.update(segment=values[0][0], processor=psutil.Process().cpu_affinity(),
                  minimum_gib=list(map(min, zip(*(v[1:] for v in values)))),
                  peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    with (folder/f"{name}.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("lane", type=int, choices=range(24))
    args = parser.parse_args()
    folder = args.folder.resolve(strict=True)
    if folder.parent != ART or not folder.name.startswith("perf06-"):
        parser.error("Use a new private folder under artifacts/perf06-*")
    guard, values = setup()
    result = freeze(args.lane, guard)
    guard()
    finish(folder, f"inputs-{args.lane}", result, values)
    print(result)
