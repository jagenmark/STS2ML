"""Measure frozen gradients and replay the scratch optimizer on private CPU copies."""

import copy
import json
import time
import multiprocessing as mp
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


def stream_targets(batch, learner, monitor):
    pool = mix.Transfers("cpu", prefetch=False)
    order, predictions = [], []
    try:
        for i, (ids, micro) in enumerate(mix.training_batches(batch, V, pool, mix.Bounds())):
            monitor.check()
            name = f"slice{i}"
            if (ROOT / (name + ".sha256")).exists():
                saved_ids, _, pred = load(name)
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
        return replace(load(f"slice{i}")[1], targets=target)


def gradient_stats(mat, size):
    # Rows are balanced minibatch gradients at identical weights, before clipping.
    mat = torch.stack(mat)
    n = len(mat)
    gram = (mat @ mat.T).double()
    diag = gram.diag()
    mask = ~torch.eye(n, dtype=torch.bool)
    signal = gram[mask].mean().item()
    variance = diag.mean().item() - signal
    cos = gram / torch.sqrt(diag[:, None] * diag[None, :])
    return dict(
        n=n,
        signal=signal,
        variance=variance,
        mean_cos=cos[mask].mean().item(),
        noise_scale=size * variance / signal if signal > 0 else None,
    )


def measure(learner, training, monitor):
    learner.begin_update()
    state = copy.deepcopy(learner.controller)
    grads = []
    params = list(learner.model.named_parameters())
    schedule = mix.epochs(len(training), V)
    for j in range(24):
        monitor.check()
        learner.controller = copy.deepcopy(state)
        grads.append(frozen_grad(learner, [training[i] for i in next(schedule)], params))
        print("gradient", j + 1, time.ctime(), r.free(), flush=True)
    for name in grads[0]:
        g = [x[name] for x in grads]
        report("gradient4096_" + name, gradient_stats(g, 4096))
        report(
            "paired8192_" + name,
            gradient_stats([(a + b) / 2 for a, b in zip(g[::2], g[1::2])], 8192),
        )


def frozen_grad(learner, batches, params):
    # Abort this private step at the pre-clip boundary. No optimizer state is advanced.
    from unittest.mock import patch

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
            learner.step(batches)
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
