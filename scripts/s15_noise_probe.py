"""Measure frozen gradients and replay the scratch optimizer on private CPU copies."""

import copy
import json
import time
import multiprocessing as mp

import psutil
from s15_noise import ROOT, V, RECEIPT, load, save, restore, r
import torch
from schema15 import mix
from schema15.packed_learner import targets


class Replay(r.Rollout):
    def pop(self, key):
        return self.blocks.pop(key)


def stage(learner, monitor):
    if load("complete") != RECEIPT:
        raise ValueError("Wrong source")
    batch = Replay(V, r.PER_LANE)
    for i in range(8):
        monitor.check()
        lanes, blocks, metrics, counts, keys, samples = load(f"group{i}")
        batch.lanes.update(lanes)
        batch.blocks.update(blocks)
        batch.metrics.update(metrics)
    if (
        sum(v for k, v in batch.metrics.items() if k.startswith("gap_") and k.endswith("_rows"))
        != 6 * r.PER_LANE
    ):
        raise ValueError("Invalid curriculum")
    print("rollout", batch.metrics, time.ctime(), r.free())
    practice = sum(x["practice"] for x in batch.lanes.values())
    replay = sum(x["replay"] for x in batch.lanes.values())
    print("fresh/practice/replay", r.ROWS - practice - replay, practice, replay)
    training, perm, predicted, macro = mix.stage(batch, learner, monitor, "cpu")
    terminal = batch.join("terminal")
    cuts, successor = r.successors(terminal, batch.count)
    labels = targets(
        predicted,
        torch.from_numpy(batch.join("logp")),
        batch.join("reward"),
        terminal,
        cuts,
        macro.numpy(),
        successor,
    )
    return mix.attach(training, labels, perm)


def report(key, data):
    print(key, data, time.ctime(), r.free(), flush=True)
    with (ROOT / "results.jsonl").open("a") as out:
        out.write(json.dumps(dict(key=key, data=data), allow_nan=False) + "\n")


def cached_batches():
    if load("training") != RECEIPT:
        raise ValueError("Unexpected staged data")
    return [batch for i in range(8) for batch in load(f"micro{i}")]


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
    with r.Monitor(mp.get_context("spawn").Event()) as monitor:
        learner, _, _ = restore()
        if not (ROOT / "training.sha256").exists():
            train = stage(learner, monitor)
            print("staged", time.ctime(), r.free())
            for i in range(8):
                monitor.check()
                save(f"micro{i}", train[i * 24 : (i + 1) * 24])
            save("training", RECEIPT)
        else:
            train = cached_batches()
        measure(learner, train, monitor)
