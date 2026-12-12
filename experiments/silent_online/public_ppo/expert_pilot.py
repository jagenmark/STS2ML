"""Small private CPU PPO run with an asynchronous teacher and matched update controls."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

from policy_pilot import ART, CODE, MAIN, ROOT, configure, digest, environment, learner, read, write


def gaps(net, pairs):
    import torch
    from ppo_learner import GenerationBatch10
    import numpy as np

    batch = GenerationBatch10([item[0] for item in pairs], "cpu")
    with torch.no_grad():
        scores = net(*batch.select(np.arange(len(pairs))), all_values=True)[0]
        return [float(scores[i, winner] - scores[i, baseline])
                for i, (_, _, (winner, baseline), _) in enumerate(pairs)]


def equal_state(x, y):
    """Include optimizer counters and moments, with no numerical tolerance."""
    import torch
    if isinstance(x, torch.Tensor):
        return torch.equal(x, y)
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal_state(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(equal_state(a, b) for a, b in zip(x, y, strict=True))
    return x == y


def matched_step(inbox):
    from ppo_learner import update

    def step(prefetched, gen, net, opt, seen, rng, *, ema, **kwargs):
        pairs = inbox.take(gen)
        # Re-run the exact same PPO minibatches from the same raw policy,
        # EMA, optimizer, RNG and episode ledger. No second actor trajectory.
        check = bool(pairs) or gen == 0
        if check:
            other, adam, before, random, shadow = deepcopy((net, opt, seen, rng, ema))
            if hasattr(opt, "prefight"):
                adam.prefight, adam.prefight_adam = deepcopy((opt.prefight, opt.prefight_adam))
            control = update(dict(prefetched), gen, other, adam, before, random, ema=shadow, **kwargs)
        metrics = update(prefetched, gen, net, opt, seen, rng, ema=ema, expert_pairs=pairs, **kwargs)
        metrics["expert_inbox"] = dict(inbox.counts)
        metrics.setdefault("expert_rows", 0)
        if check:
            for field in ("minibatch_order_sha256", "unique", "optimizer_steps", "aux_backfill_rows",
                          "prefight_rows", "prefight_deaths", "terminal", "step_limits"):
                if metrics[field] != control[field]:
                    raise RuntimeError(f"Unmatched PPO control for {field}")
            if pairs:
                parent = gaps(other, pairs)
                trained = gaps(net, pairs)
                metrics["delta_vs_ppo"] = [t - p for p, t in zip(parent, trained, strict=True)]
            if not pairs or metrics["expert_pair_error"] == 0:
                checks = [(net, other), (opt, adam)]
                if hasattr(opt, "prefight"):
                    checks.extend([(opt.prefight, adam.prefight), (opt.prefight_adam, adam.prefight_adam)])
                if not (equal_state(ema.shadow, shadow.shadow) and
                        all(equal_state(a.state_dict(), b.state_dict()) for a, b in checks)):
                    raise ValueError("Inactive feedback changed PPO, EMA, Adam or pre-fight state")
                metrics["zero_feedback_equal" if pairs else "empty_equal"] = True
        return metrics
    return step


def fit(path, feedback):
    # Configure the four-lane experiment before importing any learner code.
    configure()
    from expert_learning import Inbox
    learner(path, "control", experiment=matched_step(Inbox(feedback)))


def play(path):
    ps = configure()
    from decision_panel import ready
    from encounter_replay import ReplayConfig
    from expert_service import Session, protocol
    from expert_stream import Offer
    from pimc_eval import build_clone_host
    from ppo_timed import TimedActor
    from ppo_actor import evaluation_weights
    from rollout import host, PATCH_RUNTIME

    cfg = read(path / "manifest.json")
    out = path / "control"
    out.mkdir()
    replay = ReplayConfig(fraction=.12, save_backed=True)
    spec = protocol(out, "train", schema=13, gamma=1., save_backed=True, act_list="seeded", options={})
    write(out / "protocol.json", dict(**spec, replay=replay.metadata(), training_host=digest(host)))
    if not ready(path, 6):
        return
    helper_dir = path / "helper"
    helper_dir.mkdir()
    helper = build_clone_host(helper_dir, host, runtime=PATCH_RUNTIME)
    current = path / "initial.npz"
    sha = cfg["files"]["initial.npz"]
    history = []
    with (tempfile.TemporaryDirectory() as work, Session(out, spec, 0) as service,
          closing(TimedActor(0, work, out, save_replay_host=helper, replay=replay)) as actor):
        actor.panel = []
        service.advance(0, current, sha)
        cmd = [str(ROOT / ".venv/cpu/Scripts/python.exe"), "-B", "-u", __file__, str(path),
               "--fit", str(service.path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                for gen in range(cfg["generations"]):
                    if not ready(path, 5):
                        break
                    start = monotonic()
                    offer = Offer(service.path, 0, actor.lanes, cfg["horizon"], gen)
                    rollout = ps.Rollout(gen, gen, sha)
                    receipts = actor.collect(gen, evaluation_weights(current, "raw"), rollout=rollout, offer=offer)
                    if any(row["status"] == "host_error" for row in receipts):
                        raise RuntimeError("Training host error")
                    if not service.telemetry()["alive"]:
                        raise RuntimeError("Private PIMC teacher exited")
                    elapsed = monotonic() - start
                    print(gen, file=proc.stdin, flush=True)
                    reply = proc.stdout.readline()
                    if not reply:
                        raise RuntimeError(f"Learner exited in generation {gen}")
                    response = json.loads(reply)
                    metrics, sha = response["metrics"], response["sha256"]
                    previous, current = current, out / f"v{gen + 1:03d}.npz"
                    service.advance(gen + 1, current, sha)
                    history.append(dict(gen=gen, rollout_seconds=elapsed, seconds=monotonic() - start, sha=sha,
                                        offer=offer.status, service=service.telemetry(), metrics=metrics))
                    write(out / "training.json", history)
                    if gen and gen % 16:
                        previous.unlink()
                    print(gen, offer.status, metrics["expert_rows"], service.telemetry().get("confirmed", 0),
                          round(history[-1]["seconds"], 2), flush=True)
            finally:
                if not proc.stdin.closed:
                    if len(history) < cfg["generations"] and proc.poll() is None:
                        print("stop", file=proc.stdin, flush=True)
                    proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("CPU training failed")


def start(path, args):
    from decision_panel import ready
    if (path.is_relative_to(MAIN.parent) or path.exists() or args.generations < 1
            or args.version < 11801 or args.seed < 0):
        raise ValueError("Use a new private pilot directory and a gamma-one checkpoint")
    path.mkdir(parents=True)
    if not ready(path, 6):
        return
    for name, source in [("initial.npz", f"v{args.version}.npz"), ("adam.pt", f"opt-{args.version}.pt")]:
        shutil.copyfile(args.checkpoints / source, path / name)
    cfg = dict(version=args.version, first=0, seeds=1, train_seed=args.seed, generations=args.generations,
               horizon=128, minibatch=128, lr=5e-5, lanes=4, schema=13,
               files={name: digest(path / name) for name in ("initial.npz", "adam.pt")},
               source={name: digest(CODE / name) for name in ("ppo_actor.py", "ppo_learner.py", "policy_pilot.py",
                       "expert_pilot.py", "expert_stream.py", "expert_learning.py", "expert_service.py",
                       "expert_search.py", "pimc_v2.py")})
    env = environment("control", cfg)
    env.update(PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve()), PUBLIC_SCHEMA13_DLL=str(args.dll.resolve()),
               PUBLIC_PIMC_RUNTIME=str(args.search_runtime.resolve()))
    cfg.update(runtime=str(args.runtime.resolve()), actor_sha=digest(args.dll))
    write(path / "manifest.json", cfg)
    subprocess.run([sys.executable, "-B", "-u", __file__, str(path), "--play"], env=env, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                 | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--version", type=int, default=17920)
    cli.add_argument("--checkpoints", type=Path, default=MAIN, help="Retained weights and opt-<version>.pt")
    cli.add_argument("--seed", type=int, default=121220)
    cli.add_argument("--runtime", type=Path, default=ART / "public-ppo-schema13-v114-fast7")
    cli.add_argument("--search-runtime", type=Path, default=ART / "pimc-restore-fast7")
    cli.add_argument("--dll", type=Path, default=ART / "public-ppo-schema13-fp32/schema13_tokens4.dll")
    cli.add_argument("--generations", type=int, default=32)
    cli.add_argument("--fit", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--play", action="store_true", help=argparse.SUPPRESS)
    options = cli.parse_args()
    folder = options.folder.resolve()
    if folder.is_relative_to(MAIN.parent):
        cli.error("Use a private pilot directory")
    if options.fit:
        fit(folder, options.fit)
    elif options.play:
        play(folder)
    else:
        start(folder, options)
