"""ROCm diagnostic for 4x256x512. Run twice, once with --expanded.

Synchronized forward boundaries and per-node backward events include profiling
overhead. Use gpu_benchmark.py without these hooks for clean update rates.
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "schema15"

from . import packed_model
from .gpu_benchmark import Guard, SHAPES, Workload, prepare
from .packed_learner import aux_scale, ppo_loss, target_pass


class Events:
    """Assign each autograd node to the first stage that produced it."""

    def __init__(self):
        self.events = []
        self.edges = []
        self.hooks = []
        self.forward = Counter()

    def mark(self, stage, *outputs):
        # On ROCm several adjacent events can acquire the same timestamp.
        # Synchronize each forward boundary before dispatching the next stage.
        torch.cuda.synchronize()
        now = perf_counter()
        if stage:
            self.forward[stage] += 1000 * (now - self.start)
        if outputs:
            self.edges.append((stage, [t.grad_fn for t in outputs]))
        self.start = perf_counter()

    def event(self, stage):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((stage, event))

    def attach(self):
        seen = set()
        for stage, stack in self.edges:
            while stack:
                node = stack.pop()
                if node is None or node in seen:
                    continue
                seen.add(node)
                stack.extend(k for k, _ in node.next_functions)
                label = stage + "/" + node.name()
                self.hooks.append(node.register_prehook(lambda _: self.event(None)))
                self.hooks.append(node.register_hook(lambda *_, s=label: self.event(s)))

    def totals(self):
        torch.cuda.synchronize()
        out = Counter()
        for (_, start), (stage, end) in zip(self.events, self.events[1:]):
            if stage:
                out[stage] += start.elapsed_time(end)
        return out


def measure(model, batch, training):
    timer = Events()
    previous = packed_model._mark
    packed_model._mark = timer.mark
    try:
        timer.mark(None)
        dense = batch.public.sparse.scatter()
        timer.mark("scatter")
        if training:
            policy, values = model(batch, dense)
            ppo, _ = ppo_loss(
                model.critic,
                policy.logits,
                values,
                batch.public.macro,
                batch.choices,
                batch.targets,
            )
            timer.mark("ppo", ppo)
            tasks = model.auxiliary(policy, batch, aux_scale(batch.aux))
            loss = (ppo + sum(tasks) * (0.01 / 64)).mean()
            timer.mark("aux", loss)
        else:
            target_pass(model, batch, dense)
            timer.mark("bootstrap")
    finally:
        packed_model._mark = previous
    fwd = timer.forward
    if not training:
        return fwd, Counter()
    timer.attach()
    try:
        loss.backward()
    finally:
        for hook in timer.hooks:
            hook.remove()
    return fwd, timer.totals()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclusive-rocm", action="store_true", required=True)
    parser.add_argument("--expanded", action="store_true", help="Profile original unshared records")
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("ROCm required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    device = torch.device("cuda")
    guard = Guard(device)
    torch.manual_seed(515)
    work = Workload.build(False)
    model = packed_model.PackedSchema15Model(SHAPES[0], bf16=True).to(device)
    if not args.expanded:
        from .accelerated import kernels

        kernels()
    torch.cuda.synchronize()
    start = perf_counter()
    prepare_device = torch.device("cpu") if args.expanded else device
    gather = prepare(work, SHAPES[0], prepare_device)
    prepared = perf_counter()

    def pack(indices):
        batch = gather(indices)
        return batch.to(device) if args.expanded else batch

    training = [pack(list(range(i, i + 512))) for i in (0, 512)]
    torch.cuda.synchronize()
    sliced = perf_counter()
    target = pack(list(range(1024)))
    torch.cuda.synchronize()
    packed = perf_counter()
    report = {
        "packing_seconds": packed - start,
        "prepare_seconds": prepared - start,
        "training_slices_seconds": sliced - prepared,
        "target_slice_seconds": packed - sliced,
        "records": [len(b.public.sparse.flags) for b in training],
        "tag_rows": [len(b.public.tags) for b in training],
    }
    training = [replace(b, targets=target_pass(model, b)[:, :1].expand(-1, 4)) for b in training]
    for category, batches in (("train", training), ("target", [target])):
        fwd, bwd = Counter(), Counter()
        for repeat in range(6):
            guard.check()
            for batch in batches:
                a, b = measure(model, batch, category == "train")
                if repeat:
                    fwd.update(a)
                    bwd.update(b)
        for name, sums in (("forward", fwd), ("backward", bwd)):
            if not sums:
                continue
            stages = Counter()
            for key, ms in sums.items():
                stages[key.split("/")[0]] += ms / (5 * len(batches))
            report[category + "_" + name + "_ms"] = dict(stages.most_common())
            if bwd and name == "backward":
                report["backward_ops_ms"] = {k: v / 10 for k, v in sums.most_common(20)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
