"""Pair the CPU candidate and control on identical public observations without simulators."""
import argparse
from dataclasses import replace
import gc
import hashlib
from pathlib import Path
import time

from perf06_bench import clock, cpu, finish, frozen_rows, load_actor, setup, summary


def same(x, y):
    if (x.dtype != y.dtype or x.shape != y.shape or x.strides != y.strides or
            x.tobytes() != y.tobytes()):
        raise ValueError("Encoded bytes, C layout, or logits differ")


def contrast(blocks):
    import numpy as np
    # Resample whole pairs, preserving their common machine load.
    pairs = np.asarray(blocks, dtype=np.float64)
    denom, numer = pairs.sum(0)
    rng = np.random.default_rng(20261214)
    draws = pairs[rng.integers(len(pairs), size=(4000, len(pairs)))].sum(1)
    savings = 1 - draws[:, 1] / draws[:, 0]
    return dict(control=float(denom), candidate=float(numer), saved=float(1-numer/denom), pairs=len(blocks),
                wins=int(sum(pairs[:, 0] > pairs[:, 1])),
                interval=np.quantile(savings, [.025, .975]).tolist())


def fixture(folder, lane, order, check, *, single=False):
    import numpy as np
    from schema14_cpu import configure
    from schema14_packed import compact, Encoder
    from schema14_collect import _sample
    from schema14_shard import encode
    import torch

    actor, reference, version = load_actor(torch)
    check()
    from schema14_vocab import build_public_vocab
    vocab = build_public_vocab()
    if actor.vocab != len(vocab):
        raise ValueError("Unexpected frozen vocabulary")
    alternate = Encoder(vocab)
    configure(alternate, vocab, folder, single=single)
    encoders = reference, alternate
    rows, sha = frozen_rows(lane)
    check()
    clock_read = clock()
    rng = [np.random.default_rng(614) for _ in encoders]
    phases = ("matrix", "actor", "sample_compact")
    times = [{key: [] for key in (*phases, "single_actor", "all")} for _ in encoders]
    packed = [[], []]
    blocks = {"cycles": [], "wall_ns": [], "cpu_ns": [], "matrix": []}
    # The class is called explicitly by the validated native actor.
    from unittest.mock import patch
    original = Encoder.__call__
    stamp = [0]

    def measured(*args):
        data = original(*args)
        stamp[0] = clock_read()
        return data

    # Warm the DLL and math libraries but start both row caches empty.
    for row in rows[-16:]:
        obs = row.observation
        actor.encode_and_score(reference, obs.public, obs.actions)
    reference.packed_record.cache_clear()

    collection = []
    def trace(phase, info):
        if phase == "start":
            collection.append([info["generation"], time.perf_counter_ns()])
        elif collection:
            collection[-1][1] = time.perf_counter_ns() - collection[-1][1]

    from contextlib import ExitStack
    # Clear import-time cycles once before either measured arm. Leave all GC
    # generations enabled and account for every collection during the trial.
    gc.collect()
    with ExitStack() as stack:
        stack.enter_context(patch.object(Encoder, "__call__", measured))
        gc.callbacks.append(trace)
        stack.callback(gc.callbacks.remove, trace)
        gc_times = []
        for j in range(0, len(rows), 32):
            check()
            metrics = {k: [0, 0] for k in blocks}
            logits = [[], []]
            first = (j // 32 + order) % 2
            for k in (first, 1-first):
                collection.clear()
                enc = encoders[k]
                phase = times[k]
                start_cpu = time.thread_time_ns()
                start_wall = time.perf_counter_ns()
                begin = clock_read()
                for row in rows[j:j+32]:
                    obs = row.observation
                    t = clock_read()
                    if len(obs.actions["bindings"]) == 1 and hasattr(enc, "training_single"):
                        batch, score = enc.training_single(actor, enc, obs.public, obs.actions)
                    else:
                        batch, score = actor.encode_and_score(enc, obs.public, obs.actions)
                    a = stamp[0]
                    b = clock_read()
                    index, logp = _sample(score, rng[k])
                    cut = row.cut_successor
                    if cut is not None:
                        cut = compact(cut, enc(cut.public, cut.actions))
                    packed[k].append(replace(row, observation=compact(obs, batch), action=index,
                                             behavior_version=version, behavior_logp=logp, cut_successor=cut))
                    c = clock_read()
                    logits[k].append(score)
                    phase["matrix"].append(a-t)
                    phase["actor"].append(b-a)
                    phase["sample_compact"].append(c-b)
                    phase["all"].append(c-t)
                    if len(score) == 1:
                        if index != 0 or logp.hex() != 0.0.hex():
                            raise ValueError("Nontrivial singleton behavior")
                        phase["single_actor"].append(b-a)
                metrics["cycles"][k] = clock_read()-begin
                metrics["wall_ns"][k] = time.perf_counter_ns()-start_wall
                metrics["cpu_ns"][k] = time.thread_time_ns()-start_cpu
                metrics["matrix"][k] = sum(phase["matrix"][-32:])
                gc_times.extend((j // 32, k, gen, dt) for gen,dt in collection)
            for key, values in metrics.items():
                blocks[key].append(values)
            for x, y in zip(*logits, strict=True):
                if single and len(x) == 1:
                    if len(y) != 1 or not np.isfinite(x).all():
                        raise ValueError("Invalid singleton")
                else:
                    same(x, y)
            for left, right in zip(packed[0][j:], packed[1][j:], strict=True):
                if left.action != right.action or left.behavior_logp.hex() != right.behavior_logp.hex():
                    raise ValueError("Sampling changed")
                for attr in ("observation", "cut_successor"):
                    x, y = getattr(left, attr), getattr(right, attr)
                    if x is None and y is None:
                        continue
                    a, b = x.public["packed"], y.public["packed"]
                    if a.keys() != b.keys():
                        raise ValueError("Batch schema changed")
                    for key in a:
                        same(a[key], b[key])
            if rng[0].bit_generator.state != rng[1].bit_generator.state:
                raise ValueError("Sampler state changed")
    check()
    streams = dict(lane=lane, last_version=version, manifest="frozen")
    receipts = [encode(batch, streams) for batch in packed]
    if receipts[0] != receipts[1]:
        raise ValueError("Numeric lane shard differs")
    for key in phases:
        if len(times[0][key]) != len(rows):
            raise RuntimeError("Panel coverage")
    return dict(lane=lane, order=order, source=sha, behavior=version, rows=len(rows), single=single,
                choices=sum(len(row.observation.actions["bindings"]) for row in rows),
                singletons=len(times[0]["single_actor"]), cuts=sum(r.cut_successor is not None for r in rows),
                shard_sha=hashlib.sha256(receipts[0]).hexdigest(), shard_bytes=len(receipts[0]),
                phases=[{k: summary(v) for k,v in arm.items()} for arm in times],
                cache=[e.packed_record.cache_info()._asdict() for e in encoders],
                paired={k:contrast(v) for k,v in blocks.items()}, blocks=blocks, gc_ns=gc_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("lane", type=int, choices=range(24))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    check, reads = setup()
    cpu()
    check()
    from schema14_cpu import private_dir
    path = private_dir(args.folder)
    order = int(args.reverse)
    name = f"{'single' if args.single else 'paired'}-{args.lane}-{order}"
    if (path/(name+".json")).exists():
        raise FileExistsError(name)
    result = fixture(path, args.lane, order, check, single=args.single)
    check()
    finish(path, name, result, reads)
    print({k:result[k] for k in ("lane", "singletons", "cuts", "choices", "paired")})


if __name__ == "__main__":
    main()
