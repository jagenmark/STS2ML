"""Offline BF16 cast reuse experiment. Never imported by the trainer."""
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from schema14_heads import _Head
from schema14_model import _Block
from schema14_perf09 import fingerprint
from test_schema14_aux_integration import _flatten, _rows, _run


class Casts:
    def __init__(self, reuse):
        self.reuse = reuse
        self.entries = {}
        self.calls = self.elements = 0

    def linear(self, layer, x):
        if self.reuse and layer in self.entries:
            weight, bias = self.entries[layer]
        else:
            weight = layer.weight.to(torch.bfloat16)
            bias = layer.bias.to(torch.bfloat16)
            self.calls += 2
            self.elements += weight.numel() + bias.numel()
            if self.reuse:
                self.entries[layer] = weight, bias
        return F.linear(x.to(torch.bfloat16), weight, bias).float()


def full(reuse):
    torch.manual_seed(141)
    run = _run(micro=1, aux234=True)
    casts = Casts(reuse)
    original = run.optimizer.step
    receipts = []

    def step():
        receipts.append(fingerprint([p.grad for p in run.learner.parameters()]))
        casts.entries.clear()
        return original()

    def head(self, x):
        return self[2](self[1](casts.linear(self[0], x)))

    targets = run.learner.targets

    def target_pass(*args, **kwargs):
        result = targets(*args, **kwargs)
        casts.entries.clear()
        return result

    with (
        patch.object(_Block, '_project', lambda self, layer, x: casts.linear(layer, x)),
        patch.object(_Head, 'forward', head),
        patch.object(run.optimizer, 'step', step),
        patch.object(run.learner, 'targets', target_pass),
    ):
        for _ in range(3):
            rows, labels = _rows(run.behavior_version)
            metrics = run.update(_flatten(rows, run.learner.vocab), aux_targets=labels)
            receipts.append(fingerprint((metrics, run.checkpoint())))
    print('full', reuse, casts.calls, casts.elements, fingerprint(receipts))
    return receipts


def bench(n, width, outputs):
    torch.manual_seed(141)
    layer = torch.nn.Linear(width, outputs)
    x = torch.randn(n, width, requires_grad=True)
    g = torch.randn(n, outputs)
    timings = [[], []]
    check = None
    for i in [0, 1, 1, 0] * 4:
        layer.zero_grad(set_to_none=True)
        x.grad = None
        casts = Casts(i)
        start = perf_counter()
        for _ in range(16):
            y = casts.linear(layer, x)
            y.backward(g)
        timings[i].append(1000 * (perf_counter()-start))
        result = fingerprint((y, x.grad, layer.weight.grad, layer.bias.grad))
        if check is not None:
            assert check == result
        check = result
    print(n, width, outputs, [round(median(t[2:]), 3) for t in timings])


if __name__ == '__main__':
    torch.set_num_threads(1)
    baseline, candidate = full(False), full(True)
    if baseline != candidate:
        raise RuntimeError('BF16 optimizer parity failed')
    for shape in [(512, 1024, 512), (3200, 1024, 512), (33000, 256, 768)]:
        bench(*shape)
