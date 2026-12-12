"""Private REG-08 cut observations and detached two-clock critic labels."""

from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np


FIELDS = ("r8_index", "r8_x", "r8_xo", "r8_a", "r8_ao", "r8_offsets", "r8_p")


def private_output(code, folder, mode, *, train=False):
    """Constrain each generated supervisor and worker to its own sibling arm."""
    code = Path(code).resolve().parent
    root = code.parent
    arm = "control" if mode == "behavior" else "candidate"
    expected = root / arm
    if train:
        expected /= "train"
    if (root.parent.name != "combat_practice_runs" or not root.name.startswith("pair-")
            or code.name != "code-" + arm or Path(folder).resolve() != expected):
        raise ValueError("REG-08 requires a matching private output")


def pack_cuts(records):
    """Keep the exact observation seen by actor inference at every live cut."""
    from numeric import pack

    index = [i for i, r in enumerate(records) if r["cut"] and not r["done"]]
    if index != [i for i, r in enumerate(records) if "r8_next" in r]:
        raise ValueError("Missing or unexpected REG-08 successor")
    rows = [records[i]["r8_next"] for i in index]
    x, xo = pack([r[0] for r in rows])
    a, ao = pack([doc for r in rows for doc in r[1]])
    return dict(r8_index=np.asarray(index, np.int64), r8_x=x, r8_xo=xo, r8_a=a, r8_ao=ao,
                r8_offsets=np.cumsum([0, *(len(r[1]) for r in rows)]),
                r8_p=np.concatenate([r[2] for r in rows]) if rows else np.empty(0, np.float32))


def unpack_cuts(data):
    from numeric import unpack

    ix = np.flatnonzero(data["cut"] & ~data["done"])
    if not np.array_equal(ix, data["r8_index"]):
        raise ValueError("Wrong REG-08 cut indices")
    offsets, p = data["r8_offsets"], data["r8_p"]

    def validate(off, count, size):
        if (off.shape != (count + 1,) or off.dtype.kind != "i" or off[0] != 0
                or off[-1] != size or np.any(off[1:] <= off[:-1])):
            raise ValueError("Invalid REG-08 offsets")

    validate(offsets, len(ix), len(p))
    for k, count in (("r8_x", len(ix)), ("r8_a", len(p))):
        validate(data[k+"o"], count, len(data[k]))
    x = unpack(data["r8_x"], data["r8_xo"])
    a = unpack(data["r8_a"], data["r8_ao"])
    if (p.ndim != 1 or not np.isfinite(p).all()
            or any(board[0] != data["next_combat"][i] for i, board in zip(ix, x, strict=True))):
        raise ValueError("Invalid REG-08 successor")
    return [(board, a[l:r], p[l:r]) for board, l, r in zip(x, offsets[:-1], offsets[1:], strict=True)]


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


def snapshot(net, inputs):
    import torch

    with torch.no_grad():
        logits, value, macro = net(*inputs, all_values=True, bf16=False)
        return logits.double().log_softmax(-1), value.double(), macro.double()


def movement(actor, start, end, combat, choices):
    """Keep the REG-07 policy panel and expose the scale of both value gaps."""
    from reg07_group import movement as panel

    result = panel(actor[:2], start[:2], end[:2], combat, choices)
    if "combat" in result:
        x, y, z = [s[2][choices & combat] for s in (actor, start, end)]
        for label, delta in (("gap", x-y), ("step", z-y), ("remaining", x-z)):
            result["combat"][f"continuation_{label}_rms"] = float(delta.square().mean().sqrt())
    return result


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
