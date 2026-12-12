"""Paired CPU check of one full-size Schema 13 PPO generation with a frozen teacher.

The private rollout starts from fresh games, without replay or generation lag.
Only the number of examples and their identities come from the clock experiment.
Use one process per phase to release the hosts before loading CPU Torch.
"""

import argparse
from concurrent.futures import Future
from contextlib import closing
import os
from pathlib import Path
from statistics import median
import tempfile

from policy_pilot import ART, CODE, MAIN, digest, environment, read, write


SEED = 121221
ACTORS = 6
HORIZON = 1024
MINIBATCH = 1024
STEPS = 2 * ACTORS * 4 * HORIZON // MINIBATCH


def schedule(report):
    """First poll with median nonempty occupancy, without considering any outcomes."""
    polls = [r for r in report["trace"] if r["pairs"]]
    if not polls:
        raise ValueError("No visible answer in this replay")
    middle = median(p["pairs"] for p in polls)
    chosen = min(polls, key=lambda p: (abs(p["pairs"] - middle), p["generation"]))
    keys = chosen["rows"]
    if (len(set(keys)) != chosen["pairs"] or len(keys) != chosen["pairs"]
            or not set(keys) <= report["fixtures"].keys()):
        raise ValueError("Missing or repeated answer")
    return chosen["generation"], keys


def configure(args):
    cfg = dict(first=0, seeds=1, train_seed=SEED, horizon=HORIZON, minibatch=MINIBATCH)
    env = environment("control", cfg)
    for k in list(os.environ):
        if k.startswith(("PUBLIC_", "SILENT_", "STS2_")):
            del os.environ[k]
    os.environ.update(env, PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve()),
                      PUBLIC_SCHEMA13_DLL=str(args.dll.resolve()))
    from pimc_eval import lower_priority
    from pipeline_state import LANES, actor_lanes
    from numeric import SCHEMA
    lower_priority()
    if SCHEMA != 13 or actor_lanes(SCHEMA) != 4 or LANES != 24:
        raise RuntimeError("Need the six-actor Schema 13 layout")
    return dict(**cfg, actors=ACTORS, lanes=LANES, gamma=1., lr=5e-5, replay=0., lag=0,
                version=args.version, checkpoint=digest(args.checkpoints / f"v{args.version}.npz"),
                adam=digest(args.checkpoints / f"opt-{args.version}.pt"),
                runtime=digest(args.runtime / "runtime.json"), actor=digest(args.dll),
                code={k: digest(CODE / k) for k in (
                    "ppo_actor.py", "ppo_learner.py", "ppo_timed.py", "schema13_torch.py",
                    "expert_learning.py", "expert_update.py", "pimc_eval.py")})


def capture(args, cfg):
    from decision_panel import ready
    from encounter_replay import ReplayConfig, SeedReplayConfig
    from pimc_eval import build_clone_host
    from pipeline_state import Rollout
    from ppo_actor import evaluation_weights
    from ppo_timed import TimedActor
    from rollout import host, PATCH_RUNTIME
    from rollout_shard import ShardPublisher, shard_source
    from settings import runtime_host
    from sparse_wire import library

    folder = args.folder
    if library() is None:
        raise RuntimeError("Use the sparse Schema 13 encoder")
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "manifest.json"
    if manifest.exists():
        if read(manifest) != cfg:
            raise ValueError("Changed collection settings")
    elif any(folder.iterdir()):
        raise ValueError("Use an empty output folder")
    else:
        write(manifest, cfg)
    weights = evaluation_weights(args.checkpoints / f"v{args.version}.npz", "raw")
    rollout = Rollout(0, 0, cfg["checkpoint"])
    if PATCH_RUNTIME != args.runtime.resolve() or host.resolve() != runtime_host(PATCH_RUNTIME).resolve():
        raise ValueError("Wrong runtime for the pre-fight labels")
    helper_dir = folder / "helper"
    helper_dir.mkdir(exist_ok=True)
    helper = build_clone_host(helper_dir, host, runtime=PATCH_RUNTIME)
    for i in range(ACTORS):
        info = folder / f"actor-{i}.json"
        shard = folder / f"g000-actor{i:02d}.npz"
        if info.exists():
            if digest(shard) != read(info)["sha"]:
                raise ValueError("Changed rollout")
            continue
        if not ready(folder, 6.):
            return
        with (tempfile.TemporaryDirectory() as work, closing(ShardPublisher()) as publisher,
              closing(TimedActor(i, work, folder, save_replay_host=helper, replay=ReplayConfig(),
                                 seed_replay=SeedReplayConfig())) as actor):
            actor.panel = []
            actor.shard_publisher = publisher
            episodes = actor.collect(0, weights, rollout=rollout)
            if any(r["status"] not in ("step_limit", "terminal") or r.get("replayed") for r in episodes):
                raise ValueError("Unexpected episode in fresh rollout")
            if shared := actor.shard_info["shared"]:
                with shard_source(shard, shared) as src:
                    shard.write_bytes(src)
        write(info, dict(sha=digest(shard), episodes=len(episodes), bytes=shard.stat().st_size))
        print("Collected", i + 1, "of", ACTORS, flush=True)


def fixtures(path, cfg):
    from expert_stream import decode_target, read_slot

    report = read(path / "cadence.json")
    if not report["frozen"] or report["checkpoint"] != cfg["checkpoint"]:
        raise ValueError("Need matched frozen weights")
    generation, active = schedule(report)
    items = {}
    for key, sha in report["fixtures"].items():
        f = path / f"fixture-{key}.z"
        data = read_slot(f)
        if digest(f) != sha or data["teacher_sha"] != cfg["checkpoint"] or data["row_digest"] != key:
            raise ValueError("Changed pair or mismatched teacher")
        items[key] = decode_target(data)
    return generation, active, items


def cpu_classes(chunk):
    """Bound activation RAM. Recompute chunk forwards, then use one global loss."""
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from ppo_learner import GenerationBatch10
    from service import Net

    class Batch(GenerationBatch10):
        def select(self, ix):
            if len(ix) <= chunk:
                return super().select(ix)
            return self, ix

        def part(self, ix):
            return super().select(ix)

    class CPUModel(Net):
        def forward(self, *inputs, **kw):
            if not isinstance(inputs[0], Batch):
                return super().forward(*inputs, **kw)
            data, ix = inputs
            parent = super().forward

            def piece(indices):
                return parent(*data.part(indices), **kw)

            # No random layers. Non-reentrant checkpointing also supports
            # autograd.grad for the normal last-minibatch term diagnostics.
            blocks = []
            for start in range(0, len(ix), chunk):
                indices = ix[start:start + chunk]
                if torch.is_grad_enabled():
                    block = checkpoint(piece, indices, use_reentrant=False, preserve_rng_state=False)
                else:
                    block = piece(indices)
                blocks.append(block)
            width = max(r[0].shape[1] for r in blocks)
            logits = [F.pad(r[0], (0, width - r[0].shape[1]), value=-1e6) for r in blocks]
            return (torch.cat(logits), *(torch.cat(values) for values in
                                        zip(*(r[1:] for r in blocks), strict=True)))

    return CPUModel, Batch


def evaluate(model, items):
    import numpy as np
    import torch
    from ppo_learner import GenerationBatch10
    with torch.no_grad():
        batch = GenerationBatch10([r[0] for r in items.values()], "cpu")
        scores = model(*batch.select(np.arange(len(items))), all_values=True)[0]
        probabilities = scores.softmax(-1)
    return {k: dict(gap=float(scores[i, a] - scores[i, b]), probability=float(probabilities[i, a]),
                    top=int(scores[i].argmax()))
            for i, (k, (_, _, (a, b), _)) in enumerate(items.items())}


def prepare(args, cfg):
    """Load a checked private rollout once, before either CPU experiment."""
    import numpy as np
    import torch
    from decision_panel import ready
    from online_prefight import setup_head
    import ppo_learner as ppo
    from ppo_timed import read_rollout_shard
    from schema10_torch import EMA
    from service import load

    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Run only with the CPU interpreter")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    folder = args.folder
    if read(folder / "manifest.json") != cfg or not ready(folder, 6.):
        raise ValueError("Check rollout manifest and RAM")
    model, batch = cpu_classes(args.chunk)
    net = model()
    with np.load(args.checkpoints / f"v{args.version}.npz") as ck:
        load(net, ck)
        ema = EMA(net, ck)
    saved = torch.load(args.checkpoints / f"opt-{args.version}.pt", map_location="cpu", weights_only=False)
    opt = ppo.adam_optimizer(net.parameters(), saved["adam"], learning_rate=cfg["lr"])
    setup_head(net, opt, saved)
    shards, manifest = {}, []
    for i in range(ACTORS):
        info = read(folder / f"actor-{i}.json")
        shard = folder / f"g000-actor{i:02d}.npz"
        if digest(shard) != info["sha"]:
            raise ValueError("Rollout changed")
        manifest.append(info["sha"])
        future = Future()
        future.set_result(read_rollout_shard(shard, compact=True))
        shards[i] = future
    return net, opt, ema, batch, shards, manifest


def fit(args, cfg, use):
    from unittest.mock import patch
    import numpy as np
    from decision_panel import ready
    import pipeline_state as ps
    import ppo_learner as ppo

    folder = args.folder
    generation, active, items = fixtures(args.cadence, cfg)
    name = "treatment" if use else "control"
    net, opt, ema, batch, shards, manifest = prepare(args, cfg)
    init = evaluate(net, items)
    steps = []
    rng = np.random.default_rng([SEED, 8041])
    treatment = [items[k] for k in active] if use else []

    def observe(*_):
        if not ready(folder, 4.5):
            raise RuntimeError("Paused at private memory guard")
        n = len(steps) + 1
        steps.append(evaluate(net, items))
        if n == 1 or n % 4 == 0:
            print(name, n, "of", STEPS, flush=True)

    # Replace the in-process collator ONLY during this offline CPU call.
    # Gradients, clip, Adam, prefight, EMA and PPO ordering use the real learner.
    with patch.object(ppo, "GenerationBatch10", batch), opt.register_step_post_hook(observe):
        metrics = ppo.update(shards, 0, net, opt, ps.EpisodeSteps(), rng, ema=ema,
                             rollout=ps.Rollout(0, 0, cfg["checkpoint"]), diagnostics=False,
                             expert_pairs=treatment)
    if metrics["optimizer_steps"] != STEPS or len(steps) != STEPS or metrics["unique"] != 24576:
        raise ValueError("Wrong number of decisions or updates")
    write(folder / f"{name}.json", dict(manifest=digest(folder / "manifest.json"), shards=manifest,
          cadence=digest(args.cadence / "cadence.json"), poll=generation, active=active,
          chunk=args.chunk, initial=init, metrics=metrics, steps=steps))


def favorites(items, values):
    """Compare the student's top action with the two teacher candidates."""
    if items.keys() != values.keys():
        raise ValueError("Reference probabilities do not cover the same students")
    counts = dict(original=0, proposed=0, other=0)
    for key, (_, _, (winner, baseline), _) in items.items():
        top = values[key]["top"]
        counts["proposed" if top == winner else "original" if top == baseline else "other"] += 1
    return counts


def compare(folder, cadence=None):
    control, treatment = [read(folder / f"{name}.json") for name in ("control", "treatment")]
    fields = ("manifest", "shards", "cadence", "poll", "active", "chunk", "initial")
    if (any(control[k] != treatment[k] for k in fields)
            or control["manifest"] != digest(folder / "manifest.json")):
        raise ValueError("Conditions changed across PPO runs")
    before, after = control["metrics"], treatment["metrics"]
    keys = ("unique", "epochs", "optimizer_steps", "minibatch_order_sha256", "behavior_sha",
            "reward", "step_limits", "combat_decisions", "prefight_rows", "aux_backfill_rows")
    if any(before[k] != after[k] for k in keys):
        raise ValueError("PPO comparison is not matched")
    active = control["active"]
    if (not active or len(active) != len(set(active)) or not set(active).issubset(control["initial"])
            or before.get("expert_rows", 0) or after["expert_rows"] != len(active)
            or len(control["steps"]) != STEPS or len(treatment["steps"]) != STEPS):
        raise ValueError("Unmatched teacher or missing updates")
    other = sorted(set(control["initial"]) - set(active))
    trace = []
    for i, (a, b) in enumerate(zip(control["steps"], treatment["steps"], strict=True)):
        if a.keys() != b.keys() or a.keys() != control["initial"].keys():
            raise ValueError("Mismatched public reference rows")
        trace.append(dict(step=i + 1, gap=[b[k]["gap"] - a[k]["gap"] for k in active],
                          probability=[b[k]["probability"] - a[k]["probability"] for k in active],
                          top_changes=sum(a[k]["top"] != b[k]["top"] for k in active),
                          other_top_changes=sum(a[k]["top"] != b[k]["top"] for k in other),
                          other_median_abs_gap=median([abs(b[k]["gap"] - a[k]["gap"]) for k in other])
                          if other else None))
    conditions = read(folder / "manifest.json")
    audit = {}
    if cadence is not None:
        generation, selected, items = fixtures(cadence, conditions)
        if (generation != control["poll"] or selected != active
                or digest(cadence / "cadence.json") != control["cadence"]):
            raise ValueError("Mismatched cadence replay")
        audit["favorites"] = {name: favorites(items, subset) for name, subset in
                              (("initial", control["initial"]), ("control", control["steps"][-1]),
                               ("treatment", treatment["steps"][-1]))}
        audit["pairs"] = [list(items[key][2]) for key in active]
    return dict(conditions=conditions, shards=control["shards"], **audit,
                cadence=control["cadence"], poll=control["poll"], chunk=control["chunk"],
                active=active, other=len(other), matched={k: before[k] for k in keys},
                examples=[dict(row=k, initial=control["initial"][k], control=control["steps"][-1][k],
                               treatment=treatment["steps"][-1][k]) for k in active],
                supervision={k: v for k, v in after.items() if k.startswith("expert_")}, trace=trace)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("capture", "control", "treatment", "report"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("--version", type=int, default=18583)
    cli.add_argument("--checkpoints", type=Path, default=MAIN)
    cli.add_argument("--runtime", type=Path, default=ART / "public-ppo-schema13-v114-fast9")
    cli.add_argument("--dll", type=Path, default=ART / "public-ppo-schema13-fp32/schema13_tokens5.dll")
    cli.add_argument("--cadence", type=Path)
    cli.add_argument("--chunk", type=int, default=64)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    args.folder = args.folder.resolve()
    if (args.folder.is_relative_to(MAIN.parent) or args.chunk < 1
            or args.export and args.export.resolve().is_relative_to(MAIN.parent)):
        cli.error("Use private outputs and a positive chunk size")
    if args.phase == "report":
        report = compare(args.folder, args.cadence)
        write(args.export or args.folder / "result.json", report)
        print(report["supervision"])
        print(report["trace"][-1])
    elif args.phase == "capture":
        capture(args, configure(args))
    elif not args.cadence:
        cli.error("Supply the saved cadence panel")
    else:
        fit(args, configure(args), args.phase == "treatment")
