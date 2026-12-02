"""Profile PPO phases and compare FP32 updates against the same captured decisions."""

import argparse
from collections import defaultdict
from concurrent.futures import Future
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
from unittest.mock import patch

from benchmark import END, OUT, ROOT, SOURCE, START, checkpoint_copy, read, rows, sha, write

os.environ.update(PUBLIC_MODEL_SCHEMA="10", PUBLIC_MODEL_WIDTH="128", PUBLIC_MODEL_HEADS="4",
                  PUBLIC_PATCH_RUNTIME=str(OUT.parent / "public-ppo-schema10-speed-host/runtime-fast"),
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import torch


FIXTURE = OUT.parent / "public-ppo-schema10-speed-step1/profile"


class PhaseClock:
    """Synchronize at phase boundaries and report the resulting wall-clock costs."""

    def __init__(self):
        self.samples = defaultdict(list)
        self.copies = []

    def start(self):
        torch.cuda.current_stream().synchronize()
        return time.perf_counter()

    def stop(self, label, start):
        self.samples[label].append(self.start() - start)

    def finish(self):
        torch.cuda.synchronize()
        phases = {key: sum(values) for key, values in self.samples.items()}
        phases["forward_backward"] = phases.pop("forward_backward_wall") - phases.pop("inline_collate_h2d", 0)
        if self.copies:
            phases["worker_h2d_stream"] = sum(start.elapsed_time(end) for start, end in self.copies) / 1000
        return phases


def install_module(code, clock=None):
    import importlib.util

    path = code / "ppo_learner.py"
    spec = importlib.util.spec_from_file_location("ppo_learner", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    src = path.read_text(encoding="utf-8")
    if clock:
        def bracket(start, end, label, *, nested=False):
            nonlocal src
            lines = src.splitlines(keepends=True)
            a, = (i for i, line in enumerate(lines) if line.lstrip().startswith(start))
            b = next(i for i, line in enumerate(lines) if i > a and line.lstrip().startswith(end))
            indent = lines[a][:-len(lines[a].lstrip())]
            stamp = "phase_" + label
            end_indent = lines[b][:-len(lines[b].lstrip())] if nested else indent
            lines.insert(b, f"{end_indent}phase_clock.stop({label!r}, {stamp})\n")
            lines.insert(a, f"{indent}{stamp} = phase_clock.start()\n")
            src = "".join(lines)

        bracket("rows, a, adv, no_reward = prepare(", "target = adv +", "prepare_gae")
        bracket("target = adv +", "def probe(", "batch_setup")
        collate = "if inputs is None:" if "def prefetch(self, batches)" in src else "inputs = batch.select("
        bracket(collate, "if SCHEMA == 10:", "inline_collate_h2d")
        bracket("if not lagged or diagnostics:", "entropy = []", "pre_diagnostics")
        bracket("result = probe(ix, ix_gpu", "grad = torch.nn.utils.clip_grad_norm_", "forward_backward_wall")
        bracket("grad = torch.nn.utils.clip_grad_norm_", "minibatch_metrics.append", "clip_adam_ema",
                nested=True)
        if "def prefetch(self, batches)" in src:
            src = src.replace("            arrays = self.collate(ix)",
                              "            pack_started = time.perf_counter()\n"
                              "            arrays = self.collate(ix)")
            src = src.replace("            with torch.cuda.stream(transfer):",
                              "            phase_clock.samples['worker_collate_pack'].append(time.perf_counter() - pack_started)\n"
                              "            with torch.cuda.stream(transfer):\n"
                              "                copy_start = torch.cuda.Event(enable_timing=True)\n"
                              "                copy_end = torch.cuda.Event(enable_timing=True)\n"
                              "                copy_start.record()")
            src = src.replace("                ready = transfer.record_event()",
                              "                copy_end.record()\n"
                              "                phase_clock.copies.append((copy_start, copy_end))\n"
                              "                ready = transfer.record_event()")
            src = src.replace("            ready, storage, inputs = job.result()",
                              "            wait_started = time.perf_counter()\n"
                              "            ready, storage, inputs = job.result()")
            src = src.replace("            storage.record_stream(consumer)",
                              "            storage.record_stream(consumer)\n"
                              "            phase_clock.stop('consumer_input_wait', wait_started)")
        module.phase_clock = clock
        module.time = time
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


def run(code, args):
    from pipeline_state import ACTORS, EpisodeSteps, Rollout
    from schema10_torch import EMA
    from service import Net, load

    torch.manual_seed(31129)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.cuda.get_device_name()
    assert torch.version.hip and "9070 XT" in device
    if args.live:
        fixture = OUT / "A-fixture"
        checkpoint = fixture / "train"
        gen = weight_version = 1757
        behavior_version = 1756
    else:
        fixture = FIXTURE
        checkpoint = checkpoint_copy()
        gen, weight_version, behavior_version = START + 1, START, START
    path = checkpoint / f"v{weight_version}.npz"
    with np.load(path) as archive:
        saved = dict(archive)
    behavior_path = checkpoint / f"v{behavior_version}.npz"
    rollout = Rollout(gen, behavior_version, hashlib.sha256(behavior_path.read_bytes()).hexdigest())
    shards = {}
    for actor in range(ACTORS):
        shard_version = gen if args.live else START
        with np.load(fixture / f"shards/g{shard_version}-actor{actor:02d}.npz") as archive:
            shards[actor] = dict(archive) if args.live else dict(archive, **rollout.header(actor), version=gen)

    optimizer_path = checkpoint / f"opt-{weight_version}.pt"
    results = []
    tensors = []
    with tempfile.TemporaryDirectory(prefix="replay-", dir=OUT) as work:
        for repeat in range(args.repeats + 1):
            clock = PhaseClock() if args.profile else None
            module = install_module(code, clock)
            net = Net().cuda()
            load(net, saved)
            if args.compile:
                net.forward = torch.compile(net.forward, dynamic=True)
            ema = EMA(net, saved)
            state = torch.load(optimizer_path, map_location="cpu", weights_only=False)
            opt = torch.optim.Adam(net.parameters(), lr=1e-4, eps=1e-5)
            if args.fused:
                # Set before restoring Adam so that load_state_dict moves step scalars.
                for group in state["adam"]["param_groups"]:
                    group.update(fused=True, foreach=False)
            opt.load_state_dict(state["adam"])
            rng = np.random.default_rng()
            rng.bit_generator.state = state["numpy"]
            futures = {actor: Future() for actor in shards}
            for actor, future in futures.items():
                future.set_result(shards[actor])
            seen = EpisodeSteps.restore(state)
            losses = []
            backward = torch.Tensor.backward

            def trace_loss(loss, *a, **k):
                losses.append(loss.detach())
                return backward(loss, *a, **k)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            profiler = (
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA])
                if args.kernels and repeat == 1 else nullcontext()
            )
            with patch.object(torch.Tensor, "backward", trace_loss), profiler as profile:
                metrics = module.update(futures, gen, net, opt, seen, rng, ema=ema,
                                        diagnostics=False, rollout=rollout)
            finished = time.perf_counter()
            if profile:
                (OUT / f"kernels-{args.label}.txt").write_text(
                    profile.key_averages().table(sort_by="self_device_time_total", row_limit=75),
                    encoding="utf-8",
                )
            module.save(net, Path(work), gen, ema=ema)
            exported = time.perf_counter()
            result = dict(update=finished - started, export=exported - finished, metrics=metrics,
                          vram_allocated=torch.cuda.max_memory_allocated())
            if clock:
                result["phases"] = clock.finish()
                if "consumer_input_wait" not in result["phases"]:
                    result["phases"]["collate_h2d"] = sum(clock.samples["inline_collate_h2d"])
            if repeat:
                results.append(result)
                with np.load(Path(work) / f"v{gen}.npz") as archive:
                    losses_fp32 = torch.stack(losses).cpu().numpy()
                    assert losses_fp32.shape == (24,) and losses_fp32.dtype == np.float32
                    tensors.append(dict(archive, losses=losses_fp32))
            print(repeat, result["update"], result.get("phases", {}), flush=True)

    np.savez(OUT / f"tensors-{args.label}.npz", **{
        name: np.stack([result[name] for result in tensors]) for name in tensors[0]
    })

    summary = dict(device=device, torch=torch.__version__, hip=torch.version.hip,
                   generation=gen, weight_version=weight_version, behavior_version=behavior_version,
                   checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                   optimizer_sha=sha(optimizer_path),
                   behavior_sha=rollout.behavior_sha,
                   shard_sha256={f"actor{i:02d}": hashlib.sha256(
                       (fixture / f"shards/g{shard_version}-actor{i:02d}.npz").read_bytes(),
                   ).hexdigest() for i in shards},
                   repeats=results,
                   median_update=median(r["update"] for r in results))
    if args.reference:
        reference = read(OUT / f"replay-{args.reference}.json")
        for key in ("checkpoint_sha", "behavior_sha", "shard_sha256"):
            assert reference[key] == summary[key], key
        assert {r["metrics"]["minibatch_order_sha256"] for r in results + reference["repeats"]} == {
            results[0]["metrics"]["minibatch_order_sha256"],
        }
        with (
            np.load(OUT / f"tensors-{args.reference}.npz") as ref,
            np.load(OUT / f"tensors-{args.label}.npz") as actual,
        ):
            differences = {}
            for names, label in (([n for n in net.state_dict()], "weights"),
                                 ([f"ema__{n}" for n in net.state_dict()], "ema"),
                                 (["losses"], "losses")):
                per_tensor = {}
                squared_diff = np.zeros((len(ref[names[0]]), len(actual[names[0]])))
                squared_update = np.zeros(len(squared_diff))
                for n in names:
                    before, after = ref[n], actual[n]
                    delta = before[:, None].astype(np.float64) - after[None, :]
                    per_tensor[n] = float(np.max(np.abs(delta)))
                    squared_diff += np.square(delta).reshape(*squared_diff.shape, -1).sum(axis=-1)
                    if label == "weights":
                        squared_update += np.square(before.astype(np.float64) - saved[n]).reshape(len(before), -1).sum(1)
                differences[label] = dict(max_absolute=max(per_tensor.values()), per_tensor=per_tensor)
                if label == "weights":
                    differences[label]["update_relative_l2"] = float(np.sqrt(squared_diff / squared_update[:, None]).max())
            summary["differences"] = differences
    write(OUT / f"replay-{args.label}.json", summary)


def verify_restart():
    from pipeline_state import boundary_weights

    original = OUT / "B7/train"
    restarted = OUT / "B-restart/train"
    end = END + 3
    before = boundary_weights(original, read(original / f"boundary-{END}.json"), END)
    restored = boundary_weights(restarted, read(restarted / f"boundary-{END}.json"), END)
    after = boundary_weights(restarted, read(restarted / f"boundary-{end}.json"), end)
    assert before == restored
    opt_before = original / f"opt-{END}.pt"
    assert sha(opt_before) == sha(restarted / opt_before.name)
    start_state, end_state = [torch.load(path, map_location="cpu", weights_only=False) for path in
                              (opt_before, restarted / f"opt-{end}.pt")]
    (metrics,) = restarted.glob(f"metrics-{END}-*.jsonl")
    records = rows(metrics)
    assert [r["version"] for r in records] == list(range(END, end))
    assert [r["behavior_version"] for r in records] == list(range(END - 1, end - 1))
    assert [r["behavior_sha"] for r in records] == [
        before["previous"]["sha256"], before["current"]["sha256"], records[0]["sha"],
    ]
    assert after["current"]["sha256"] == records[-1]["sha"]
    rng = np.random.default_rng()
    rng.bit_generator.state = start_state["numpy"]
    for r in records:
        assert r["optimizer_steps"] == 24 and r["unique"] == 3072 and r["epochs"] == 2
        order = hashlib.sha256()
        for _ in range(2):
            order.update(rng.permutation(3072).astype("<i4", copy=False).tobytes())
        assert order.hexdigest() == r["minibatch_order_sha256"]
        assert r["ema_steps"] == (r["version"] + 1) * 24
    assert rng.bit_generator.state == end_state["numpy"]
    assert end_state["decisions"] - start_state["decisions"] == 3 * 3072
    starting_adam = start_state["adam"]["state"]
    ending_adam = end_state["adam"]["state"]
    assert starting_adam.keys() == ending_adam.keys()
    assert all(ending_adam[k]["step"] - s["step"] == 72 for k, s in starting_adam.items())
    write(OUT / "restart.json", dict(
        checkpoint_before=before, checkpoint_after=after, optimizer_sha256=sha(opt_before),
        adam_tensors=len(starting_adam), adam_steps_per_tensor=72, new_decisions=3 * 3072,
        behavior_versions=[r["behavior_version"] for r in records], ema_steps=records[-1]["ema_steps"],
        minibatch_order_sha256=[r["minibatch_order_sha256"] for r in records],
        max_behavior_logp_error=max(r.get("behavior_logp_max_error", 0) for r in records),
        metrics=metrics.relative_to(OUT).as_posix(),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--code", type=Path, default=ROOT / SOURCE)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--reference")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--kernels", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    if args.label == "restart":
        verify_restart()
    else:
        run(args.code, args)
