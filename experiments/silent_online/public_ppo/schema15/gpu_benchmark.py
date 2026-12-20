"""Isolated learner microbenchmark. Requires --cpu-smoke or an exclusive ROCm window.

The repeated template contains both frozen Phase 1 replay domains, long boards
and a flat 990-choice selection. Additional practice examples, private records,
rewards, trajectories and AUX labels are synthetic. No checkpoints, simulator,
collection workers or supervisor are opened. Numbers exclude native overlap.
"""

import argparse
import ctypes
import gc
import json
import random
import shutil
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import combinations, islice
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "schema15"

from .benchmark_control import ControlModel, Generation, encode_replay
from .coverage_gate import CORPUS, panel
from .model import SHAPES, attention
from .packed_batch import collate
from .packed_learner import FixedPanel, Learner, Reservoir, target_pass, targets, untimed
from .packed_model import PackedSchema15Model, packed_attention
from .projection import Decision, project, record
from .tests.fixtures import selector, view


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Profile:
    def __init__(self, device):
        self.device = device
        self.times = defaultdict(float)

    @contextmanager
    def __call__(self, name):
        sync(self.device)
        start = perf_counter()
        yield
        sync(self.device)
        self.times[name] += perf_counter() - start


class Guard:
    def __init__(self, device):
        self.device = device
        self.minimum = [float("inf")] * 3
        self.private = 0
        self.check()

    def check(self):
        if self.device.type == "cpu":
            return
        import psutil

        status = (ctypes.c_ulonglong * 8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Cannot sample headroom")
        free = [status[2], status[4], shutil.disk_usage(Path(__file__).parent).free]
        self.minimum = [min(a, b / 2**30) for a, b in zip(self.minimum, free, strict=True)]
        self.private = max(self.private, psutil.Process().memory_info().private / 2**30)
        if self.private >= 7 or any(
            x < limit for x, limit in zip(self.minimum, (4, 7.5, 15), strict=True)
        ):
            raise RuntimeError(f"Budget exceeded {self.private=}, {self.minimum=}")

    def result(self):
        if self.device.type == "cpu":
            return {}
        return dict(
            min_ram_commit_disk_gib=self.minimum,
            peak_private_gib=self.private,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )


def storage_bytes(*objects):
    """Count aliased public tensors and views once, including panel references."""
    seen = set()

    def visit(x):
        if isinstance(x, torch.Tensor):
            data = x.untyped_storage()
            if data.data_ptr() not in seen:
                seen.add(data.data_ptr())
                return data.nbytes()
        elif is_dataclass(x):
            return sum(visit(getattr(x, k.name)) for k in fields(x))
        elif isinstance(x, (tuple, list, dict)):
            return sum(map(visit, x.values() if isinstance(x, dict) else x))
        return 0

    return sum(map(visit, objects))


@dataclass
class Workload:
    decisions: list
    control: list
    choices: torch.Tensor
    private: tuple
    aux: torch.Tensor
    n: int

    @classmethod
    def build(cls, smoke):
        rows = panel()
        control = encode_replay(rows)
        decisions = [
            project(r["state"], r["actions"], selection_source=r["source"], calculate=True)
            for r in rows
        ]
        combat = [i for i, d in enumerate(decisions) if not d.macro and len(d.menu) > 1]
        macro = [i for i, d in enumerate(decisions) if d.macro and 1 < len(d.menu) <= 16]
        if smoke:
            indices = [*combat[:3], macro[0], *combat[3:5], macro[1], combat[5]]
            n = 8
        else:
            indices = list(range(len(rows))) * 2
            indices.extend(combat[: 1024 - len(indices)])
            n = 98304
        replay = [
            replace(decisions[i], mode=0) if not decisions[i].macro and j % 4 == 0 else decisions[i]
            for j, i in enumerate(indices)
        ]
        picks = torch.tensor([rows[i]["pick"] for i in indices], dtype=torch.long)
        rng = torch.Generator().manual_seed(1515)
        size = len(indices)
        private = (
            torch.randint(1, 168, (size, 32), generator=rng),
            torch.randint(0, 1152, (size, 32), generator=rng),
        )
        aux = torch.rand(size, 12, generator=rng)
        aux[:, ::2] = (aux[:, ::2] > 0.25).float()
        aux[:, 1] = aux[:, 1].round()
        aux[:, [5, 11]] = (aux[:, [5, 11]] * 3).floor()
        if n % size:
            raise ValueError("Incomplete replay template")
        return cls(replay, [control[i] for i in indices], picks, private, aux, n)


def prepare(work, shape, device):
    if shape is None:
        generation = Generation(work.control, work.decisions, work.choices, work.private, device)

        def pack(indices):
            return generation.slice(indices, work.aux[indices].to(device))
    else:

        def slice_rows(indices, **sidecars):
            return collate([work.decisions[i] for i in indices], **sidecars)

        if device.type == "cuda":
            from .packed_forest import PublicForest

            slice_rows = PublicForest(work.decisions).slice

        def pack(indices):
            return slice_rows(
                indices,
                choices=work.choices[indices],
                private=tuple(x[indices] for x in work.private),
                aux=work.aux[indices],
            ).to(device)

    return pack


@torch.no_grad()
def collect_panel(work, pack, model, version):
    sample = Reservoir(515 + version)
    size = len(work.decisions)
    for i in range(work.n):
        d = work.decisions[i % size]
        sample.offer(i % size, d.macro, len(d.menu))
    ids = sample.indices
    public = pack(ids).public
    commands = tuple(work.decisions[i].bindings for i in ids)
    # This synthetic on-policy collection uses the same weights at both
    # boundaries. Charge separate behavior and learner-start forwards.
    behavior = model.policy(public).logits.log_softmax(1)
    return FixedPanel.freeze(public, commands, (version, version), sample.counts, behavior, model)


def update(work, learner, pack, training, bootstrap, guard, timer):
    model = learner.model
    version = learner.controller.completed
    n = work.n
    size = len(work.decisions)
    copies = n // size
    start = perf_counter()
    learner.begin_update()
    with timer("panel"):
        fixed = collect_panel(work, pack, model, version)
        scores = [fixed.score(model, at_start=True)]
        panel_bytes = storage_bytes(fixed)
    guard.check()
    predictions = []
    for i in range(copies):
        for batch in bootstrap:
            with timer("scatter"):
                dense = batch.public.sparse.scatter() if batch.public.sparse is not None else None
            with timer("targets"):
                predictions.append(target_pass(model, batch, dense))
            del dense
        if i % 8 == 0:
            guard.check()
    with timer("targets"):
        predicted = torch.cat(predictions)
        if len(predicted) != n:
            raise ValueError("Lost target rows")
        rewards = np.random.default_rng(515).normal(0.0, 0.07, n).astype(np.float32)
        terminal = (np.arange(n) + 1) % min(size, 128) == 0
        macro = np.tile([d.macro for d in work.decisions], copies)
        successor = np.arange(1, n + 1)
        successor[terminal] -= 1
        labels = targets(predicted, predicted[:, 0], rewards, terminal, terminal, macro, successor)
    steps = 0
    micro = len(training[0].choices)
    effective = min(8192, n)
    splits = labels.split(micro)
    rng = random.Random(15)
    for _ in range(2):
        order = list(range(len(splits)))
        rng.shuffle(order)
        for k in range(0, len(order), effective // micro):
            guard.check()
            group = order[k : k + effective // micro]
            slices = [replace(training[i % len(training)], targets=splits[i]) for i in group]
            learner.step(slices, timer=timer)
            steps += 1
        with timer("panel"):
            scores.append(fixed.score(model))
    stats = learner.end_update()
    sync(guard.device)
    elapsed = perf_counter() - start
    if steps * effective != 2 * n or stats["aux_microbatches"] * micro != 2 * n:
        raise ValueError("Incomplete update")
    guard.check()
    return dict(
        seconds=elapsed,
        decisions_per_second=n / elapsed,
        steps=steps,
        rows=n,
        epochs=2,
        panel=scores,
        panel_bytes=panel_bytes,
        panel_choice_counts=fixed.counts,
        panel_rows=len(fixed.commands),
        probes=stats["aux_grad_samples"],
    )


def benchmark(work, shape, micro, target, device, warm_updates):
    guard = Guard(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.random.default_generator.manual_seed(515)
    model = (ControlModel() if shape is None else PackedSchema15Model(shape, bf16=True)).to(device)
    learner = Learner(model, seed=9)
    profile = Profile(device)
    size = len(work.decisions)
    with profile("packing"):
        pack = prepare(work, shape, device)

        def slices(width):
            return [pack(list(range(i, i + width))) for i in range(0, size, width)]

        training = slices(micro)
        bootstrap = slices(target)
    guard.check()
    measured = update(work, learner, pack, training, bootstrap, guard, profile)
    clean = [
        update(work, learner, pack, training, bootstrap, guard, untimed)
        for _ in range(warm_updates)
    ]
    if shape is None:
        tokens = sum(b.public.tensors["total_short"] for b in training)
        pairs = sum(
            b.public.tensors["public_ids"].numel() + b.public.tensors["action_ids"].numel()
            for b in training
        )
    else:
        tokens = sum(b.public.board.total for b in training)
        pairs = sum(b.public.sparse.values.numel() for b in training)
    report = dict(
        shape=shape or "schema14",
        micro=micro,
        target=target,
        template_bytes=storage_bytes(training, bootstrap),
        board_tokens_per_decision=tokens / size,
        feature_pairs_per_decision=pairs / size,
        packed_bytes_per_decision=storage_bytes(training) / size,
        timings=dict(profile.times),
        clean=clean,
        **guard.result(),
        **measured,
    )
    if clean:
        report["warm_decisions_per_second"] = work.n * len(clean) / sum(u["seconds"] for u in clean)
    return report


def boundary(m):
    base = view(selector(2))
    board = base.board[:2] + tuple(
        record("selectable", {"upgrades": i}, identity="CARD.DINGY_DAGGER") for i in range(46)
    )
    pairs = tuple(islice(combinations(range(46), 2), m))
    commands = tuple(
        SimpleNamespace(kind="select_cards", args={"indices": f"{a},{b}"}) for a, b in pairs
    )
    row = record("select_cards", categories=[("selection_purpose", "duplicate")])
    return Decision(
        board, (row,) * m, tuple((a + 2, b + 2) for a, b in pairs), commands, True, (0.0,) * m
    )


def stress(device):
    result = []
    torch.random.default_generator.manual_seed(91)
    reference = PackedSchema15Model()
    model = PackedSchema15Model().to(device)
    model.load_state_dict(reference.state_dict())
    for m in (256, 512, 1024):
        row = boundary(m)
        batch = collate([row]).to(device)
        spans = batch.public.menu
        captured = []
        with torch.no_grad():
            with reference.actor.sibling.qkv.register_forward_hook(
                lambda layer, args, out: captured.append(out)
            ):
                expected = reference.actor(row).probabilities
            actual = model.policy(batch.public).probabilities[0].cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=2e-5)
        source = captured[0].requires_grad_()
        attention(*source.chunk(3, -1)).square().mean().backward()
        qkv = source.detach().to(device).requires_grad_()

        def run():
            qkv.grad = None
            packed_attention(qkv, spans, siblings=True).square().mean().backward()

        run()
        torch.testing.assert_close(qkv.grad.cpu(), source.grad, rtol=1e-3, atol=1e-8)
        qkv.grad = None
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t = perf_counter()
        repeats = 10 if device.type == "cuda" else 1
        for _ in range(repeats):
            run()
        sync(device)
        elapsed = (perf_counter() - t) / repeats
        peak = torch.cuda.max_memory_allocated() - base if device.type == "cuda" else None
        if not torch.isfinite(qkv.grad).all():
            raise ValueError("Nonfinite sibling gradients")
        result.append(
            dict(
                menu=m,
                forward_backward_seconds=elapsed,
                peak_extra_vram=peak,
                max_probability_error=(actual - expected).abs().max().item(),
            )
        )
    if device.type == "cuda" and result[-1]["peak_extra_vram"] > 8 * result[0]["peak_extra_vram"]:
        raise RuntimeError(f"Unexpected sibling scratch growth {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-smoke", action="store_true")
    mode.add_argument(
        "--exclusive-rocm", action="store_true", help="Only after exclusive access is confirmed"
    )
    parser.add_argument(
        "--warm-updates", type=int, default=1, help="Updates without timing hooks after profiling"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.warm_updates < 0:
        parser.error("Negative warm intervals")
    if args.exclusive_rocm and not (torch.version.hip and torch.cuda.is_available()):
        parser.error("ROCm PyTorch and an exclusive accelerator are required")
    device = torch.device("cpu" if args.cpu_smoke else "cuda")
    if args.exclusive_rocm:
        # Resolve the optional native extension before timing slice collation.
        from .accelerated import kernels

        kernels()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    guard = Guard(device)
    work = Workload.build(args.cpu_smoke)
    guard.check()
    report = dict(
        device=str(device),
        torch=torch.__version__,
        corpus=CORPUS,
        template_size=len(work.decisions),
        stress=stress(device),
        runs=[],
    )
    configs = ((2, 4), (4, 8)) if args.cpu_smoke else ((256, 512), (512, 1024))
    shapes = (None, *SHAPES)
    for i, (micro, target) in enumerate(configs):
        for shape in shapes[::-1] if i else shapes:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                print(
                    f"Profiling {shape or 'schema14'} {micro}/{target}", file=sys.stderr, flush=True
                )
            result = benchmark(
                work, shape, micro, target, device, 0 if args.cpu_smoke else args.warm_updates
            )
            report["runs"].append(result)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
