"""CPU-only paired Schema 13 PPO screening runs with a fixed, private snapshot."""

import argparse
from concurrent.futures import Future
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
ART = ROOT / "artifacts"
MAIN = ART / "public-ppo-schema13-v114-main/train"
RUNTIME = ART / "public-ppo-schema13-v114-fast"
POTION = ART / "potion-choices-s13-lab"
DLL = ART / "public-ppo-schema13-policy-lab/schema13_deck8.dll"
ARMS = {
    "control": (),
    "map": ("map_context",),
    "routes": ("map_context", "route_options"),
    "hand": ("hand_damage",),
    "turn": ("end_turn_projection",),
    "cards": ("unordered_rewards",),
    "position": ("no_position_prior",),
    "kind": ("no_type_prior",),
    "potions_control": (),
    "potions": ("potion_choices",),
    "camp": ("direct_smith",),
    "deck": ("extended_deck",),
}
SUPPLEMENT = {"fraction": ("turn_hp_fraction",), "commit": ("commit_smith",)}
ALL_ARMS = {**ARMS, **SUPPLEMENT}
FOLLOWUP = ("control", "kind", "routes")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    # A reader on Windows can briefly deny delete sharing on the old file.
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.025 * 2**attempt)


def read(path):
    return json.loads(path.read_bytes())


def environment(arm, config):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PUBLIC_", "SILENT_", "STS2_"))}
    env.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_MODEL_WIDTH="256", PUBLIC_MODEL_HEADS="8",
               PUBLIC_MODEL_LAYERS="4", PUBLIC_GAMMA="1.0", PUBLIC_PREFIGHT_HEAD="1",
               PUBLIC_EVAL_SEEDS=str(config["first"] + config["seeds"]),
               PUBLIC_TRAIN_SEED=str(config["train_seed"]), PUBLIC_ACT_LIST="seeded",
               PUBLIC_ACTOR_LANES="4", PUBLIC_HORIZON=str(config["horizon"]),
               PUBLIC_MINIBATCH=str(config["minibatch"]), PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_FASTWIRE="1",
               PUBLIC_SCHEMA13_DLL=str(DLL), PUBLIC_PATCH_RUNTIME=str(POTION if arm.startswith("potions") else RUNTIME),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               DOTNET_TieredCompilation="0", PYTHONPATH=str(CODE), PYTHONUTF8="1")
    env.update({"PUBLIC_" + key.upper(): "1" for key in ALL_ARMS[arm]})
    return env


def configure():
    import pipeline_state as ps
    # One native actor in this process only. Set lane count before any consumer imports.
    ps.LANES, ps.ACTORS = 4, 2
    from pimc_eval import lower_priority
    lower_priority()
    return ps


def learner(path, arm, *, experiment=None):
    ps = configure()
    import numpy as np
    import torch
    from ppo_timed import read_rollout_shard
    from ppo_learner import update, save, adam_optimizer
    from service import Net, load
    from schema10_torch import EMA
    from online_prefight import setup_head
    from policy_options import ACTIVE

    cfg = read(path / "manifest.json")
    if set(ACTIVE) != set(ALL_ARMS[arm]) or torch.version.cuda or torch.version.hip:
        raise RuntimeError("Unexpected policy flags or non-CPU interpreter")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["train_seed"])
    torch.use_deterministic_algorithms(True)
    out = path / arm
    out.mkdir(exist_ok=True)
    for name, sha in cfg["files"].items():
        if digest(path / name) != sha:
            raise RuntimeError(f"Pilot input changed: {name}")
    net = Net()
    initial = path / "initial.npz"
    with np.load(initial) as checkpoint:
        load(net, checkpoint)
        ema = EMA(net, checkpoint)
    saved = torch.load(path / "adam.pt", map_location="cpu", weights_only=False)
    opt = adam_optimizer(net.parameters(), saved["adam"], learning_rate=cfg["lr"])
    setup_head(net, opt, saved)
    rng = np.random.default_rng([cfg["train_seed"], 8041])
    seen = ps.EpisodeSteps()
    sha = cfg["files"]["initial.npz"]
    for gen in range(cfg["generations"]):
        request = sys.stdin.readline().strip()
        if experiment is not None and request == "stop":
            return
        if request != str(gen):
            raise RuntimeError("Unexpected rollout")
        shard = out / f"g{gen:03d}-actor00.npz"
        future = Future()
        future.set_result(read_rollout_shard(shard))
        shard.unlink()
        step = experiment if experiment is not None else update
        metrics = step({0: future}, gen, net, opt, seen, rng, ema=ema,
                       rollout=ps.Rollout(gen, gen, sha), diagnostics=False)
        sha = save(net, out, gen + 1, ema=ema)
        print(json.dumps(dict(metrics=metrics, sha256=sha), allow_nan=False), flush=True)


def worker(path, arm, confirm=False):
    ps = configure()
    from ppo_timed import TimedActor
    from ppo_actor import evaluation_weights
    from pimc_eval import build_clone_host
    from rollout import host, PATCH_RUNTIME
    from policy_options import ACTIVE
    import root_signals  # noqa: F401  -- verify the CPython 3.14 kernels before spawning hosts
    cfg = read(path / "manifest.json")
    out = path / arm
    out.mkdir(exist_ok=True)
    training = []
    helper_dir = path / ("helper-" + PATCH_RUNTIME.name)
    helper_dir.mkdir(exist_ok=True)
    helper = helper_dir / "host/PimcClone.dll"
    if not helper.exists():
        helper = build_clone_host(helper_dir, host, runtime=PATCH_RUNTIME)
    if confirm:
        plan = read(path / "confirmation.json")
        current = out / f"v{cfg['generations']:03d}.npz"
        sha = digest(current)
        if sha != plan["checkpoints"][arm] or set(ACTIVE) != set(ARMS[arm]):
            raise RuntimeError("Confirmation arm changed")
        with tempfile.TemporaryDirectory() as tmp, closing(TimedActor(0, tmp, out, save_replay_host=helper)) as actor:
            actor.panel = []
            weights = evaluation_weights(current, "raw")
            for first in range(plan["first"], plan["first"] + plan["seeds"], 12):
                dest = out / f"confirmation-{first}.json"
                if (path / "STOP").exists():
                    return
                if dest.exists():
                    continue
                indices = list(range(first, first + 12))
                rows = actor.evaluate(weights, seed_indices=indices)
                validate(rows, dict(first=first, seeds=12))
                write(dest, dict(checkpoint=sha, rows=rows))
                print(arm, "finished panel", first, flush=True)
        return
    cmd = [str(ROOT / ".venv/cpu/Scripts/python.exe"), "-B", "-u", __file__, str(path), "--learner", arm]
    with (tempfile.TemporaryDirectory() as tmp,
          closing(TimedActor(0, tmp, out, save_replay_host=helper)) as actor,
          subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc):
        actor.panel = []
        current = path / "initial.npz"
        sha = cfg["files"]["initial.npz"]
        for gen in range(cfg["generations"]):
            rollout = ps.Rollout(gen, gen, sha)
            start = time.monotonic()
            receipts = actor.collect(gen, evaluation_weights(current, "raw"), rollout=rollout)
            elapsed = time.monotonic() - start
            if any(row["status"] == "host_error" for row in receipts):
                raise RuntimeError(f"Training host error: {receipts}")
            print(gen, file=proc.stdin, flush=True)
            reply = proc.stdout.readline()
            if not reply:
                raise RuntimeError(f"CPU learner stopped during generation {gen}")
            response = json.loads(reply)
            metrics, sha = response["metrics"], response["sha256"]
            current = out / f"v{gen + 1:03d}.npz"
            training.append(dict(gen=gen, rollout_seconds=elapsed, seconds=time.monotonic() - start,
                                 sha256=sha, metrics=metrics, episodes=receipts))
            write(out / "training.json", training)
            print(arm, gen, metrics["unique"], round(training[-1]["seconds"], 2), flush=True)
        if proc.wait() != 0:
            raise RuntimeError("CPU training failed")
        start = time.monotonic()
        indices = list(range(cfg["first"], cfg["first"] + cfg["seeds"]))
        rows = actor.evaluate(evaluation_weights(current, "raw"), seed_indices=indices)
        validate(rows, cfg)
        write(out / "panel.json", dict(arm=arm, options=ACTIVE, checkpoint=sha,
                                       seconds=time.monotonic() - start, rows=rows))
        print(arm, "wins", sum(r["win"] for r in rows), "of", len(rows), flush=True)


def validate(rows, cfg):
    expected = {f"TIME1129_EVAL_{i:07d}" for i in range(cfg["first"], cfg["first"] + cfg["seeds"])}
    if len(rows) != len(expected) or {r["seed"] for r in rows} != expected:
        raise ValueError("Missing or repeated evaluation seeds")
    for r in rows:
        if r["source"] != r["seed"] or r["start_floor"] != 1 or type(r["win"]) is not bool:
            raise ValueError(f"Expected a fresh evaluation game: {r}")
        if not (r["status"] == "terminal" and 0 < r["steps"] <= 3000 or
                r["status"] == "step_limit" and r["steps"] == 3000 and not r["win"]):
            raise ValueError(f"Invalid evaluation result: {r}")


def paired(before, after):
    a, b = [{r["seed"]: r for r in rows} for rows in (before, after)]
    if not a or a.keys() != b.keys() or len(a) != len(before) or len(b) != len(after):
        raise ValueError("Incomplete pairing")
    if any(a[k]["act1_name"] != b[k]["act1_name"] for k in a):
        raise ValueError("Different opening act")
    better = sum(b[k]["win"] and not a[k]["win"] for k in a)
    worse = sum(a[k]["win"] and not b[k]["win"] for k in a)
    n = better + worse
    if type(better) is int and type(worse) is int and better >= 0 and worse >= 0:
        # Accumulate the lower binomial tail using consecutive exact coefficients.
        term = total = 1
        for i in range(1, min(better, worse) + 1):
            term = term * (n + 1 - i) // i
            total += term
    else:
        # Fixed-width scalars can overflow during multiplication before division.
        total = sum(math.comb(n, i) for i in range(min(better, worse) + 1))
    p = min(1., 2 * total / (1 << n))
    return dict(gained=better, lost=worse, exact_two_sided_p=p,
                floor_delta=sum(b[k]["floor"] - a[k]["floor"] for k in a) / len(a))


def paired_win_summary(before, after):
    """Percentile bootstrap over paired game seeds, conditional on the two trained policies."""
    import numpy as np
    result = paired(before, after)
    n = len(before)
    plus, minus = result["gained"], result["lost"]
    rng = np.random.default_rng(17664)
    counts = rng.multinomial(n, [plus/n, minus/n, (n-plus-minus)/n], size=20_000)
    sample = (counts[:, 0] - counts[:, 1]) / n
    return dict(result, win_delta=(plus-minus)/n, bootstrap95=np.quantile(sample, [.025, .975]).tolist())


def confirmation(path, cfg):
    dest = path / "confirmation.json"
    plan = dict(first=40000, seeds=48, checkpoints={
        arm: read(path / arm / "panel.json")["checkpoint"] for arm in ("control", "kind")
    })
    if cfg["first"] + cfg["seeds"] > plan["first"]:
        raise ValueError("Overlapping pilot and confirmation seeds")
    if dest.exists() and read(dest) != plan:
        raise ValueError("Confirmation plan changed")
    write(dest, plan)
    panels = {}
    for arm, sha in plan["checkpoints"].items():
        cmd = [sys.executable, "-B", "-u", __file__, str(path), "--worker", arm, "--confirm"]
        subprocess.run(cmd, check=True, env=environment(arm, cfg | plan), cwd=ROOT)
        if (path / "STOP").exists():
            return
        rows = []
        for first in range(plan["first"], plan["first"] + plan["seeds"], 12):
            part = read(path / arm / f"confirmation-{first}.json")
            if part["checkpoint"] != sha:
                raise ValueError("Different confirmation checkpoint")
            rows.extend(part["rows"])
        validate(rows, plan)
        panels[arm] = rows
    result = dict(plan=plan, paired=paired(panels["control"], panels["kind"]),
                  wins={arm: sum(r["win"] for r in rows) for arm, rows in panels.items()},
                  clears={arm: {k: sum(r[k] for r in rows) for k in ("a1", "a2")}
                          for arm, rows in panels.items()},
                  outcomes={arm: {r["seed"]: [r["win"], r["floor"], r["steps"]] for r in rows}
                            for arm, rows in panels.items()})
    write(path / "confirmed.json", result)


def report(path):
    cfg = read(path / "manifest.json")
    if "panel_arms" in cfg and cfg["panel_arms"] != list(FOLLOWUP):
        raise ValueError("Unexpected follow-up plan")
    panels = {}
    summary = {}
    orders = {}
    for arm, options in ALL_ARMS.items():
        if "panel_arms" in cfg and arm not in cfg["panel_arms"]:
            continue
        folder = path / arm
        if arm in SUPPLEMENT and not (folder / "panel.json").exists():
            continue
        panel = read(folder / "panel.json")
        rows = panel["rows"]
        validate(rows, cfg)
        if (panel["arm"] != arm or panel["options"] != dict.fromkeys(options, True)
                or (arm in ARMS and cfg["arms"][arm] != list(options))):
            raise ValueError(f"Different policy options in {arm}")
        history = read(folder / "training.json")
        sha = cfg["files"]["initial.npz"]
        if len(history) != cfg["generations"]:
            raise ValueError("Incomplete training")
        for i, record in enumerate(history):
            m = record["metrics"]
            if (m["version"] != i or m["behavior_sha"] != sha or m["unique"] != 4 * cfg["horizon"]
                    or m["epochs"] != 2 or m["optimizer_steps"] * cfg["minibatch"] != 2 * m["unique"]
                    or m["gamma"] != 1 or m["fresh_decision_fraction"] != 1
                    or orders.setdefault(i, m["minibatch_order_sha256"]) != m["minibatch_order_sha256"]):
                raise ValueError(f"Training protocol mismatch in {arm} generation {i}")
            sha = digest(folder / f"v{i+1:03d}.npz")
            if sha != record["sha256"]:
                raise ValueError("Changed weights")
        if panel["checkpoint"] != sha:
            raise ValueError("Wrong evaluation checkpoint")
        panels[arm] = rows
        baseline = "potions_control" if arm == "potions" else "control"
        summary[arm] = dict(
            wins=sum(r["win"] for r in rows), a1=sum(r["a1"] for r in rows), a2=sum(r["a2"] for r in rows),
            floors=sum(r["floor"] for r in rows) / len(rows), caps=sum(r["status"] == "step_limit" for r in rows),
            training_seconds=sum(item["seconds"] for item in history), panel_seconds=panel["seconds"],
            decisions=sum(r["steps"] for r in rows), control=baseline,
            paired=paired_win_summary(panels[baseline], rows) if "panel_arms" in cfg else paired(panels[baseline], rows),
            prefight_rows=sum(item["metrics"]["prefight_rows"] for item in history),
            logp_error=max(item["metrics"]["behavior_logp_max_error"] for item in history),
            outcomes={r["seed"]: [r["win"], r["floor"], r["steps"]] for r in rows}, checkpoint=sha,
        )
    if "map" in panels and "routes" in panels:
        summary["routes"]["vs_map"] = paired(panels["map"], panels["routes"])
    write(path / "report.json", dict(config=cfg, arms=summary,
                                     exploratory={k: v for k, v in SUPPLEMENT.items() if k in summary}))


def initialize(path, version, seeds, generations, followup=False):
    if min(version, seeds, generations) <= 0:
        raise ValueError("Positive version, seeds and generations required")
    path.mkdir(parents=True, exist_ok=False)
    for name, source in [("initial.npz", f"v{version}.npz"), ("adam.pt", f"opt-{version}.pt")]:
        shutil.copyfile(MAIN / source, path / name)
    cfg = dict(version=version, seeds=seeds, first=30000, train_seed=121213, generations=generations,
               horizon=128, minibatch=128, lr=5e-5, arms=ARMS, evaluation="raw_sample",
               files={name: digest(path / name) for name in ("initial.npz", "adam.pt")},
               dll=digest(DLL), hosts=[digest(host / "runtime.json") for host in (RUNTIME, POTION)])
    if followup:
        cfg.update(panel_arms=FOLLOWUP, first=50000, train_seed=121214)
    write(path / "manifest.json", cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--version", type=int)
    parser.add_argument("--followup", action="store_true", help="New control, type and map panel on separate seeds")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--worker", choices=ALL_ARMS)
    parser.add_argument("--learner", choices=ALL_ARMS)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS)
    args = parser.parse_args()
    path = args.path.resolve()
    if not path.is_relative_to(ART / "schema13-pilots"):
        parser.error("Choose an isolated directory under artifacts/schema13-pilots")
    if args.report:
        return report(path)
    if args.learner:
        return learner(path, args.learner)
    if args.worker:
        return worker(path, args.worker, args.confirm)
    if args.followup and not args.version:
        parser.error("--followup is for new runs only")
    if args.version:
        initialize(path, args.version, args.seeds, args.generations, args.followup)
    cfg = read(path / "manifest.json")
    required = cfg.get("panel_arms", list(ARMS))
    if "panel_arms" in cfg and (args.confirm or not set(args.arms or ()) <= set(required)):
        parser.error("Use only the planned follow-up arms and seed panel")
    if cfg["dll"] != digest(DLL) or cfg["hosts"] != [digest(h / "runtime.json") for h in (RUNTIME, POTION)]:
        raise RuntimeError("The pilot requires the original host and DLL")
    if args.confirm:
        return confirmation(path, cfg)
    for arm in args.arms or required:
        if (path / "STOP").exists():
            return
        if (path / arm / "panel.json").exists():
            continue
        cmd = [sys.executable, "-B", "-u", __file__, str(path), "--worker", arm]
        subprocess.run(cmd, check=True, env=environment(arm, cfg), cwd=ROOT)
    if all((path / arm / "panel.json").is_file() for arm in required):
        report(path)


if __name__ == "__main__":
    main()
