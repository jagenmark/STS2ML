"""Detached critic targets. Only local refresh is available to continuous training."""
from contextlib import nullcontext
import os
from time import perf_counter

import numpy as np


def training_mode(saved=None):
    mode = os.getenv("PUBLIC_CRITIC_REFRESH", "behavior")
    if mode not in ("behavior", "local"):
        raise ValueError("Invalid PUBLIC_CRITIC_REFRESH")
    if saved is not None:
        if any(key in saved for key in ("reg07_factor", "reg08_mode", "reg09_arm")):
            raise ValueError("Private experiment checkpoint")
        if saved.get("critic_refresh", mode) != mode:
            raise ValueError("Critic refresh mode changed on resume")
    return mode


def anchors(data, mode):
    combat, cut = data["combat"], data["cut"]
    if mode == "full":
        return np.arange(len(cut))
    if mode != "local":
        raise ValueError("Unknown refresh mode")
    # Same stride and resets as critic_refresh.refresh_mask. Lane ends are cuts.
    start = np.r_[True, cut[:-1] | (combat[1:] != combat[:-1])]
    i = np.arange(len(cut))
    return np.flatnonzero((i - np.maximum.accumulate(np.where(start, i, 0))) % 32 == 0)


def labels(data, mode, scores, successors, gamma, lam):
    """Return value and combat continuation labels. Never replace policy GAE."""
    from schema10_credit import split_advantages

    cut, done, combat = data["cut"], data["done"], data["combat"]
    if (not len(cut) or not cut[-1] or np.any(done & ~cut)
            or np.any(data["step_limit"] & ~done)
            or np.any(data["next_v"][done]) or np.any(data["next_macro_v"][done])):
        raise ValueError("Invalid terminal or rollout boundary")
    linked = np.flatnonzero(~cut)
    if not np.array_equal(data["next_combat"][linked], combat[linked+1]):
        raise ValueError("Wrong linked combat domain")
    for k in ("lane", "origin", "seed"):
        if not np.array_equal(data[k][linked], data[k][linked+1]):
            raise ValueError(f"Uncut {k} change")
    selected = anchors(data, mode)
    live = cut & ~done
    if (scores.shape != (len(selected), 2) or not np.isfinite(scores).all()
            or successors.shape != (int(live.sum()) if mode == "full" else 0, 2)
            or not np.isfinite(successors).all()):
        raise ValueError("Missing or invalid refresh scores")
    if mode == "local":
        old = np.column_stack((data["value"], data["macro_v"])).astype(float)
        positions = np.searchsorted(selected, np.arange(len(cut)), side="right") - 1
        scores = old + (scores - old[selected])[positions]
    after = np.column_stack((data["next_v"], data["next_macro_v"])).astype(float)
    after[linked] = scores[linked+1]
    if mode == "full":
        after[live] = successors
    # split_advantages resets both clocks before processing each cut.
    residual, continuation = split_advantages(
        data["reward"], scores[:, 0], after[:, 0], done, cut, combat, data["next_combat"],
        scores[:, 1], after[:, 1], gamma=gamma, lam=lam)
    target = scores[:, 0].astype(np.float32) + residual
    if not np.isfinite(target).all() or not np.isfinite(continuation).all():
        raise ValueError("Invalid REG-08 labels")
    return target, continuation


def score(net, batch, ix, size):
    import torch

    if not len(ix):
        return np.empty((0, 2), np.float32)
    groups = [ix[i:i+size] for i in range(0, len(ix), size)]
    context = batch.prefetch(groups) if batch.device.type == "cuda" else nullcontext(map(batch.select, groups))
    with torch.no_grad(), context as staged:
        out = []
        for inputs in staged:
            _, value, macro = net(*inputs, all_values=True, bf16=False)
            out.append(torch.stack((value, macro), dim=1))
        return torch.cat(out).cpu().numpy()


def refresh(mode, data, original, net, batch, size, gamma, lam):
    started = perf_counter()
    if mode == "behavior":
        return original, data["macro_target"], dict(mode=mode, anchors=0, successors=0)
    selected = anchors(data, mode)
    scores = score(net, batch, selected, size)
    rows = data.get("r8_rows", ())
    successors = np.empty((0, 2), np.float32)
    if rows:
        other = type(batch)(rows, batch.device, packed_attention=batch.packed_attention)
        successors = score(net, other, np.arange(len(rows)), size)
    target, continuation = labels(data, mode, scores, successors, gamma, lam)

    def rms(delta):
        return float(np.mean(np.square(delta, dtype=float)) ** .5) if len(delta) else None

    stats = dict(mode=mode, anchors=len(selected), successors=len(rows),
                 value_rms=rms(target - original),
                 continuation_rms=rms((continuation - data["macro_target"])[data["combat"]]),
                 seconds=perf_counter() - started)
    return target, continuation, stats
