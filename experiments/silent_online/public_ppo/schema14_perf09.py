"""Small CPU-only PERF-09 receipt. Run with the CPU Torch environment."""
from collections import Counter
import hashlib
import json
from statistics import median
from time import perf_counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from test_schema14_aux_integration import _flatten, _rows, _run


class DispatchCount(TorchDispatchMode):
    def __init__(self):
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func)] += 1
        return func(*args, **(kwargs or {}))


def fingerprint(obj):
    """Include nested keys, tensor shapes, dtypes and bytes, including signed zeros."""
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            visit((str(value.dtype), tuple(value.shape)))
            digest.update(value.detach().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            visit(sorted(value.items(), key=lambda item: repr(item[0])))
        elif isinstance(value, (tuple, list)):
            digest.update(str(len(value)).encode() + b"[")
            for part in value:
                visit(part)
            digest.update(b"]")
        else:
            digest.update(repr(value).encode() + b"\0")

    visit(obj)
    return digest.hexdigest()


def measure():
    torch.set_num_threads(1)
    rows, labels = _rows()
    run = _run(micro=1, aux234=True)
    profile = DispatchCount()
    receipts = []
    for _ in range(2):
        batch = _flatten(rows, run.learner.vocab)
        with profile:
            stats = run.update(batch, aux_targets=labels)
        receipts.append(fingerprint((stats, run.checkpoint())))
    timings = []
    for _ in range(13):
        run = _run(micro=3, aux234=True)
        batch = _flatten(rows, run.learner.vocab)
        start = perf_counter()
        run.update(batch, aux_targets=labels)
        timings.append(perf_counter() - start)
    return dict(torch=str(torch.__version__), receipts=receipts,
                dispatches=profile.ops.total(), median_ms=round(1000 * median(timings[2:]), 3))


if __name__ == "__main__":
    print(json.dumps(measure()))
