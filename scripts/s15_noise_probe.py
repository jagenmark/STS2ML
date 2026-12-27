"""Measure frozen gradients and replay the scratch optimizer on private CPU copies."""

import copy
import json
import time
import multiprocessing as mp
from unittest.mock import patch
from dataclasses import fields, is_dataclass, replace
import numpy as np

import psutil
from s15_noise import ROOT, V, RECEIPT, load, save, restore, r, DiagnosticMonitor
import torch
from schema15 import mix
from schema15.packed_learner import targets


class Replay(r.Rollout):
    def pop(self, key):
        if self.blocks[key] is None:
            group = key[0] % 8
            blocks = load(f"group{group}")[1]
            if set(blocks) != {k for k in self.blocks if k[0] % 8 == group}:
                raise ValueError("Unexpected group alignment")
            self.blocks.update(blocks)
        return self.blocks.pop(key)


def compact(x):
    # Views of one micro may retain an entire forest. Copy only logical elements.
    if isinstance(x, torch.Tensor):
        return x.detach().clone(memory_format=torch.contiguous_format)
    if is_dataclass(x):
        return replace(x, **{f.name: compact(getattr(x, f.name)) for f in fields(x)})
    if isinstance(x, tuple):
        return tuple(map(compact, x))
    return x


def load_slice(i, prefix="slice"):
    # Legacy torch pickle stores uint16 tensors as raw bytes plus a separate
    # tensor dtype. Limit the byte-storage adapter to our verified CPU slices.
    with patch.object(torch.UntypedStorage, "dtype", torch.uint8, create=True):
        return load(f"{prefix}{i}")


def stream_targets(batch, learner, monitor):
    pool = mix.Transfers("cpu", prefetch=False)
    order, predictions = [], []
    try:
        for i, (ids, micro) in enumerate(mix.training_batches(batch, V, pool, mix.Bounds())):
            monitor.check()
            name = f"slice{i}"
            if (ROOT / (name + ".sha256")).exists():
                saved_ids, _, pred = load_slice(i)
                np.testing.assert_array_equal(saved_ids, ids)
            else:
                pred = mix.target_pass(learner.model, micro)
                save(name, (ids.copy(), compact(micro), pred))
            order.append(ids)
            predictions.append(pred)
            if i % 16 == 0:
                print("slice", i, time.ctime(), r.free())
    finally:
        pool.close()
    perm = torch.from_numpy(np.concatenate(order))
    if batch.blocks or not torch.equal(perm.sort().values, torch.arange(r.ROWS)):
        raise ValueError("Incomplete rollout")
    values = torch.cat(predictions)
    values = torch.empty_like(values).index_copy_(0, perm, values)
    macro = batch.join("macro")
    cuts = [batch.lanes[i] for i in range(24) if batch.lanes[i]["cut"] is not None]
    if cuts:
        private = tuple(
            mix.pad_sequence(
                [torch.from_numpy(row["private"][k, -1]).long() for row in cuts], batch_first=True
            )
            for k in (0, 1)
        )
        rows = [row["cut"] for row in cuts]
        boot = mix.target_pass(learner.model, mix.collate(rows, private=private))
        values = torch.cat((values, boot))
        macro = np.concatenate((macro, [row.macro for row in rows]))
    return perm, values, macro


def stage(learner, monitor):
    if load("complete") != RECEIPT:
        raise ValueError("Wrong source")
    batch = Replay(V, r.PER_LANE)
    for i in range(8):
        monitor.check()
        lanes, blocks, metrics, counts, keys, samples = load(f"group{i}")
        batch.lanes.update(lanes)
        batch.blocks.update(dict.fromkeys(blocks))
        batch.metrics.update(metrics)
        del blocks, samples
    if (
        sum(v for k, v in batch.metrics.items() if k.startswith("gap_") and k.endswith("_rows"))
        != 6 * r.PER_LANE
    ):
        raise ValueError("Invalid curriculum")
    print("rollout", batch.metrics, time.ctime(), r.free())
    practice = sum(x["practice"] for x in batch.lanes.values())
    replay = sum(x["replay"] for x in batch.lanes.values())
    print("fresh/practice/replay", r.ROWS - practice - replay, practice, replay)
    perm, predicted, macro = stream_targets(batch, learner, monitor)
    terminal = batch.join("terminal")
    cuts, successor = r.successors(terminal, batch.count)
    labels = targets(
        predicted,
        torch.from_numpy(batch.join("logp")),
        batch.join("reward"),
        terminal,
        cuts,
        macro,
        successor,
    )
    save("training", (RECEIPT, labels[perm]))


def report(key, data):
    print(key, data, time.ctime(), r.free(), flush=True)
    with (ROOT / "results.jsonl").open("a") as out:
        out.write(json.dumps(dict(key=key, data=data), allow_nan=False) + "\n")


class Cached:
    def __init__(self):
        receipt, labels = load("training")
        if receipt != RECEIPT or len(labels) != r.ROWS:
            raise ValueError("Unexpected staged data")
        self.labels = labels.split(512)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        target = self.labels[i]
        ids, micro, pred = load_slice(i)
        if not torch.equal(pred[:, 0], target[:, 4]) or not torch.equal(pred[:, 1], target[:, 5]):
            raise ValueError("Mismatched policy or value targets")
        return replace(micro, targets=target)


def split_cache(monitor):
    # Keep the original 8-row shuffle and 512-row sort. Only split the public
    # forward/backward pass, never the loss or gradient denominator.
    for group in range(8):
        names = [f"small{24 * group + j}" for j in range(24)]
        if all((ROOT / (k + ".sha256")).exists() for k in names):
            continue
        monitor.check()
        lanes, blocks, *_ = load(f"group{group}")
        ids = np.concatenate([load_slice(group * 24 + j)[0] for j in range(24)])
        ordered = [blocks[i, j] for i in sorted(lanes) for j in range(0, r.PER_LANE, 1024)]
        local = (ids // r.PER_LANE // 8) * r.PER_LANE + ids % r.PER_LANE
        forest = mix.merge(ordered, local)
        for j, key in enumerate(names):
            monitor.check()
            if (ROOT / (key + ".sha256")).exists():
                continue
            start = j * 512
            pieces = [compact(forest.public(k, k + 64)) for k in range(start, start + 512, 64)]
            original = load_slice(group * 24 + j)[1].public
            if not torch.equal(
                torch.cat([p.macro for p in pieces]), original.macro
            ) or not torch.equal(
                torch.cat([p.legal.sum(1) for p in pieces]), original.legal.sum(1)
            ):
                raise ValueError("Repacked menu mismatch")
            save(key, pieces)
        print("repacked", group, time.ctime(), r.free(), flush=True)
        del forest, blocks, ordered


def parts(training, indices):
    for i in indices:
        b = training[i]
        for j, public in enumerate(load_slice(i, "small")):
            sl = slice(j * 64, (j + 1) * 64)
            yield replace(
                b,
                public=public,
                choices=b.choices[sl],
                aux=b.aux[sl],
                targets=b.targets[sl],
                private=tuple(x[sl] for x in b.private),
            )


def gradient_stats(mat, size):
    # Off-diagonal dot products using running sums, without stacking all gradients.
    n = 0
    signal = variance = cos = 0.0
    for x in mat:
        if not n:
            total = torch.zeros_like(x)
            units = torch.zeros_like(x)
        unit = x / x.norm()
        signal += (x @ total).item()
        cos += (unit @ units).item()
        variance += (x @ x).item()
        total.add_(x)
        units.add_(unit)
        n += 1
    signal /= n * (n - 1) / 2
    variance = variance / n - signal
    return dict(
        n=n,
        signal=signal,
        variance=variance,
        mean_cos=cos / (n * (n - 1) / 2),
        noise_scale=size * variance / signal if signal > 0 else None,
    )


def measure(learner, training, monitor):
    learner.begin_update()
    state = copy.deepcopy(learner.controller)
    split_cache(monitor)
    params = list(learner.model.named_parameters())
    schedule = mix.epochs(len(training), V)
    for j in range(24):
        monitor.check()
        learner.controller = copy.deepcopy(state)
        indices = next(schedule)
        key = f"splitgrad{j}"
        if (ROOT / (key + ".sha256")).exists():
            saved_indices, grad = load(key)
            if indices != saved_indices:
                raise ValueError("Mismatched frozen batch")
        else:
            grad = frozen_grad(learner, list(parts(training, indices)), params, monitor)
            if j == 0 and (ROOT / "grad0.sha256").is_file():
                first, ref = load("grad0")
                if first != indices:
                    raise ValueError("Reference mismatch")
                for name in grad:
                    error = (ref[name] - grad[name]).norm() / ref[name].norm()
                    print("relative gradient error", name, error.item(), flush=True)
                    if not error < 0.01:
                        raise ValueError("Split gradient mismatch")
            save(key, (indices, grad))
        print("gradient", j + 1, time.ctime(), r.free(), flush=True)
    for name in grad:

        def g(j):
            monitor.check()
            return load(f"splitgrad{j}")[1][name]

        report("gradient4096_" + name, gradient_stats((g(j) for j in range(24)), 4096))
        report(
            "paired8192_" + name,
            gradient_stats(((g(j) + g(j + 1)) / 2 for j in range(0, 24, 2)), 8192),
        )


def frozen_grad(learner, batches, params, monitor):
    # Abort this private step at the pre-clip boundary. No optimizer state is advanced.
    class Captured(Exception):
        pass

    out = {}

    def capture(parameters, *args, **kwargs):
        for name, prefix in [("actor", "actor."), ("all", "")]:
            out[name] = torch.cat(
                [
                    p.grad.detach().flatten()
                    if p.grad is not None
                    else torch.zeros_like(p).flatten()
                    for k, p in params
                    if k.startswith(prefix)
                ]
            )
            if not torch.isfinite(out[name]).all():
                raise ValueError("Nonfinite gradient")
        raise Captured

    with patch.object(torch.nn.utils, "clip_grad_norm_", capture):
        try:

            def checked_timer(name):
                monitor.check()
                return r.ExitStack()

            learner.step(batches, timer=checked_timer)
        except Captured:
            return out
    raise RuntimeError("Missed capture")


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with DiagnosticMonitor(mp.get_context("spawn").Event()) as monitor:
        learner, _, _ = restore()
        if not (ROOT / "training.sha256").exists():
            stage(learner, monitor)
            print("staged", time.ctime(), r.free())
        measure(learner, Cached(), monitor)
