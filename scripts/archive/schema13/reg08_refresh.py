"""Private REG-08 cut observations and detached two-clock critic labels."""

from pathlib import Path
from critic_local import anchors, labels, refresh, score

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
