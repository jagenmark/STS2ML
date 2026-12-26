"""One disposable native student rollout, identical targets and shuffle for all rates."""

import json
import multiprocessing as mp
import random
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import overlap_runner as runner
from .kickstart import STUDENT, initialize, environment
from .s15_main import exclusive


def calibrate(folder, monitor):
    import torch
    from schema14_curriculum import Bank
    from .packed_model import PackedSchema15Model
    from .packed_learner import Learner, targets, target_pass
    from .normuon import partition
    from .accelerated import kernels

    environment()
    kernels()
    torch.set_num_threads(1)
    torch.manual_seed(515)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if not torch.version.hip:
        raise RuntimeError("ROCm required")
    shape = runner.SHAPES[1]
    model = PackedSchema15Model(shape, bf16=True)
    initialize(model, STUDENT)
    model.cuda()
    print(torch.cuda.get_device_name(), runner.free(), flush=True)
    with runner.Groups(folder, shape, monitor, Bank(None, 0), {}) as groups:
        batch = groups.collect(0, runner.snapshot(model, shape, 0), runner.PER_LANE, 1024)
        print("Collected", batch.seconds, batch.counts, flush=True)
        try:
            fixed = runner.freeze(batch, Learner(model))
            train, predictions, domains = [], [], []
            for boot, slices in runner.student_batches(batch, 1024, 512, "cuda"):
                monitor.check()
                if boot is not None:
                    predictions.append(target_pass(model, boot))
                    domains.append(boot.public.macro)
                else:
                    for sl in slices:
                        predictions.append(target_pass(model, sl))
                        domains.append(sl.public.macro)
                train.extend(slices)
            terminal = batch.join("terminal")
            cuts, successor = runner.successors(terminal, batch.count)
            labels = targets(
                torch.cat(predictions),
                torch.from_numpy(batch.join("logp")).cuda(),
                batch.join("reward"),
                terminal,
                cuts,
                torch.cat(domains).cpu().numpy(),
                successor,
            )
            train = [replace(b, targets=t) for b, t in zip(train, labels.split(512), strict=True)]
        finally:
            batch.close()
    # Group shutdown signals its workers. The memory monitor remains active.
    monitor.cancel.clear()
    initial = {k: t.clone() for k, t in model.state_dict().items()}
    hidden = partition(model)[1]
    original = torch.cat([p.detach().flatten() for p in hidden])
    assert len(train) == 192
    for lr in (0, 0.0002, 0.0005, 0.001, 0.002):
        model.load_state_dict(initial)
        learner = Learner(model, seed=9, optimizer="normuon" if lr else "adam", normuon_lr=lr)
        learner.begin_update()
        for g in learner.optimizer.param_groups:
            g["lr"] = g.get("lr_scale", 1) * 5e-5
        events = []

        def record(opt, args, kwargs):
            torch.cuda.synchronize()
            events.append(perf_counter())

        def finish(opt, args, kwargs):
            torch.cuda.synchronize()
            events[-1] = perf_counter() - events[-1]

        learner.optimizer.register_step_pre_hook(record)
        learner.optimizer.register_step_post_hook(finish)
        batches = train.copy()
        rng = random.Random(15)
        torch.cuda.synchronize()
        start = perf_counter()
        scores = []
        for _ in range(2):
            rng.shuffle(batches)
            for k in range(0, len(batches), 16):
                monitor.check()
                learner.step(batches[k : k + 16])
            scores.append(fixed.score(model)["start"])
        learner.end_update()
        torch.cuda.synchronize()
        wall = perf_counter() - start
        moved = torch.cat([p.detach().flatten() for p in hidden]) - original
        assert len(events) == 24
        print(
            json.dumps(
                dict(
                    lr=lr,
                    scores=scores,
                    relative=(moved.norm() / original.norm()).item(),
                    ms=1000 * sum(events[2:]) / 22,
                    seconds=wall,
                    **learner.metrics(),
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    with exclusive():
        print(runner.restart_gate(), flush=True)
        with (
            TemporaryDirectory(dir=Path(__file__).parent / "__pycache__") as tmp,
            runner.Monitor(mp.get_context("spawn").Event()) as monitor,
        ):
            calibrate(Path(tmp), monitor)
