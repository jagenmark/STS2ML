"""Shadow the PPO value targets on private fresh rollouts, keeping all actions fixed."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import tempfile

import numpy as np

from pipeline_state import REWARD_WEIGHTS, STEP_LIMIT_PENALTY
from policy_pilot import MAIN, digest, read, write
from schema10_credit import split_advantages, standardize


VERSIONS = (21119, 21160)  # two original development captures
SEED = 21162
HOLDOUT = 21292
TRAIN_SEEDS = {**dict.fromkeys(VERSIONS, SEED), HOLDOUT: 21163, 21503: 21164}
WIDTH = 1024
LANES = 2
BLOCKS = 12
FIELDS = ("value", "macro_v", "reward", "done", "combat", "cut", "next_v", "next_macro_v",
          "next_combat", "step_limit", "episode_step", "seed", "action", "logp")


def score(weights, rows, actions):
    """Expand four stored observations at a time in the unmodified CPU actor."""
    from numeric import infer_np
    from ppo_actor import distribution
    from rollout_shard import expand_row

    predictions = []
    for i in range(0, len(rows), 4):
        block = [expand_row(row) for row in rows[i:i+4]]
        logits, values, macro = infer_np(weights, block, all_values=True)
        for j, row in enumerate(block):
            lp = np.log(distribution(logits[j, :len(row[1])])[actions[i+j]])
            predictions.append((values[j], macro[j], lp))
    return np.array(predictions)


class Shadow:
    """Replace disk publication in the private actor, after all commands were chosen."""

    def __init__(self, models):
        self.models = models
        self.blocks = []
        self.max_error = 0.
        self.max_logp_error = 0.

    def begin(self):
        pass

    def save(self, dest, rows, **data):
        if (len(rows) != WIDTH * LANES or not np.all(data["origin"] == "fresh")
                or not np.array_equal(data["lane"], np.repeat(np.arange(LANES), WIDTH))):
            raise ValueError("Unexpected lane or source")
        reward = data["parts"] @ REWARD_WEIGHTS + STEP_LIMIT_PENALTY * data["step_limit"]
        if not np.allclose(data["reward"], reward, rtol=0., atol=1e-6):
            raise ValueError("Unexpected reward")
        block = {k: data[k] for k in FIELDS}
        block["multi"] = np.diff(data["offsets"]) > 1
        if not np.array_equal(data["cut"], data["done"] | (np.arange(len(rows)) % WIDTH == WIDTH-1)):
            raise ValueError("Unexpected interruption")
        # Score the first successor in the following block for each nonterminal
        # horizon, even though its action will not enter the analysis.
        if len(self.blocks) <= BLOCKS:
            take = np.arange(len(rows)) if len(self.blocks) < BLOCKS else np.arange(0, len(rows), WIDTH)
            subset = [rows[i] for i in take]
            for label, model in self.models.items():
                scores = score(model, subset, data["action"][take])
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite prediction")
                if label == "behavior":
                    ref = np.column_stack([data[k][take] for k in ("value", "macro_v", "logp")])
                    errors = np.abs(scores-ref)
                    self.max_error = max(self.max_error, float(errors[:, :2].max()))
                    self.max_logp_error = max(self.max_logp_error, float(errors[:, 2].max()))
                    if self.max_error > 1e-5 or self.max_logp_error > 1e-4:
                        raise ValueError("Cannot reproduce behavior predictions on the same inputs")
                else:
                    block[label] = scores
        self.blocks.append(block)
        return {}


def flatten(blocks, count=BLOCKS, width=WIDTH, lanes=LANES):
    """Concatenate each lane and recover the actual remaining return past cuts."""
    if len(blocks) <= count:
        raise ValueError("Need the next state for the final cut")
    size = count * width
    data = {}
    for key in (*FIELDS, "multi"):
        data[key] = np.concatenate([b[key].reshape(lanes, width) for b in blocks], axis=1)
    if not data["episode_step"].shape == (lanes, len(blocks)*width) or (data["episode_step"][:, 0] != 1).any():
        raise ValueError("Start each lane at a fresh episode")
    for k in ("current", "ema"):
        main = [b[k].reshape(lanes, width, 3) for b in blocks[:count]]
        data[k] = np.concatenate([*main, blocks[count][k].reshape(lanes, 1, 3)], axis=1)
    live = ~data["done"][:, :size]
    for name, after in (("value", "next_v"), ("macro_v", "next_macro_v"), ("combat", "next_combat")):
        actual = np.where(live, data[name][:, 1:size+1], 0.)
        if not np.allclose(data[after][:, :size], actual, rtol=0., atol=1e-6):
            raise ValueError("Missing or different bootstrap state")
    ends = data["done"]
    same = data["seed"][:, 1:] == data["seed"][:, :-1]
    expected = np.where(same, data["episode_step"][:, :-1] + 1, 1)
    if not np.array_equal(same, ~ends[:, :-1]) or not np.array_equal(expected, data["episode_step"][:, 1:]):
        raise ValueError("Invalid episode sequence")
    last = np.zeros(lanes)
    full = np.zeros_like(data["reward"], dtype=float)
    if not ends[:, size-1:].any(axis=1).all():
        raise ValueError("Missing future outcomes")
    for i in reversed(range(ends.shape[1])):
        last = data["reward"][:, i] + last * ~ends[:, i]
        full[:, i] = last
    data["actual"] = full
    return {k: v[:, :size + int(k in ("current", "ema"))] for k, v in data.items()}


def targets(values, macro, data, width=WIDTH):
    """Apply exactly the two GAE clocks used by the learner to a given critic."""
    lanes, steps = data["reward"].shape
    if steps % width or values.shape != (lanes, steps+1) or values.shape != macro.shape:
        raise ValueError("Incompatible value or horizon shape")
    adv = np.empty((lanes, steps), np.float32)
    continuation = np.empty_like(adv)
    for lane in range(lanes):
        for start in range(0, steps, width):
            here = lane, slice(start, start+width)
            after = lane, slice(start+1, start+width+1)
            live = ~data["done"][here]
            adv[here], continuation[here] = split_advantages(
                data["reward"][here], values[here], values[after]*live, data["done"][here],
                data["cut"][here], data["combat"][here], data["next_combat"][here],
                macro[here], macro[after]*live, gamma=1., lam=.95)
    return dict(adv=adv, value=values[:, :-1], target=values[:, :-1].astype(np.float32) + adv,
                macro=macro[:, :-1], continuation=continuation, standardized=standardize(adv, data["combat"]))


def variants(d, width=WIDTH):
    old = [np.column_stack((d[key], d[nxt][:, -1])) for key, nxt in
           (("value", "next_v"), ("macro_v", "next_macro_v"))]
    current = [d["current"][:, :, i] for i in (0, 1)]
    parts = dict(behavior=old, current=current, midpoint=[(x+y)*.5 for x, y in zip(old, current, strict=True)],
                 ema=[d["ema"][:, :, i] for i in (0, 1)])
    return {name: targets(v, m, d, width) for name, (v, m) in parts.items()}


def projection(x, y):
    """Fraction of the prediction gap reproduced along its original direction."""
    den = float(np.sum(x*x))
    return float(np.sum(x*y)) / den if den else None


def mse(x):
    return float(np.mean(np.square(x.astype(float))))


def paired_errors(labels, reference, candidate, actual):
    """Keep decisions within an episode together when comparing two targets."""
    seeds, inverse = np.unique(labels, return_inverse=True)
    if len(seeds) < 2:
        return dict(seeds=len(seeds), bootstrap95=None)
    groups = len(seeds)
    counts = np.bincount(inverse)
    change = np.square(candidate-actual) - np.square(reference-actual)
    totals = np.bincount(inverse, weights=change)
    draws = np.random.default_rng(SEED).multinomial(groups, np.full(groups, 1/groups), size=10_000)
    limits = np.quantile((draws @ totals) / (draws @ counts), [.025, .975])
    return dict(seeds=groups, delta=float(change.mean()), bootstrap95=limits.tolist())


def summarize(d, width=WIDTH):
    modes = variants(d, width)
    b, c = modes["behavior"], modes["current"]
    combat = d["combat"]
    if not np.isfinite(d["actual"]).all() or not (combat & d["multi"]).any() or not (~combat & d["multi"]).any():
        raise ValueError("Bad return or missing action domain")
    report = dict(steps=combat.size, episodes=len(np.unique(d["seed"])),
                  horizon_cuts=int((d["cut"] & ~d["done"]).sum()), caps=int(d["step_limit"].sum()))
    for name, take in (("combat", combat), ("macro", ~combat), ("continuation", combat)):
        v, target = ("macro", "continuation") if name == "continuation" else ("value", "target")
        gap = (b[v]-c[v])[take]
        delta = (b[target]-c[target])[take].astype(float)
        options = {}
        for key, option in modes.items():
            value, truth = option[target][take], d["actual"][take]
            entry = dict(pre_fit_mse=mse(c[v][take]-value), target_return_mse=mse(value-truth),
                         estimate_return_mse=mse(option[v][take]-truth))
            if key != "behavior":
                entry["target_vs_behavior"] = paired_errors(d["seed"][take], b[target][take], value, truth)
            if name != "continuation":
                multi = take & d["multi"]
                old, new = b["standardized"][multi], option["standardized"][multi]
                entry.update(choices=len(new), sign_changes=int(((old > 0) != (new > 0)).sum()),
                             standardized_rms=mse(new-old)**.5)
                if key in ("current", "ema"):
                    change = d[key][:, :-1, 2][multi]-d["logp"][multi]
                    entry.update(sampled_pre_fit_kl=float(np.mean(np.expm1(change)-change)),
                                 sampled_outside_clip=float(np.mean(np.abs(np.expm1(change)) > .2)))
            options[key] = entry
        report[name] = dict(rows=len(gap), shift=float(gap.mean()), rms=mse(gap)**.5,
                            target_shift=float(delta.mean()), target_rms=mse(delta)**.5,
                            projection=projection(gap, delta), centered=projection(gap-gap.mean(), delta-delta.mean()),
                            alternatives=options)
    return report


def collect(args):
    """Two lanes repeatedly supply 1,024 decisions each. Score the first 12 blocks."""
    from decision_panel import ready
    from encounter_replay import ReplayConfig, SeedReplayConfig
    from frozen_win_audit import verify_weights
    from numeric import SCHEMA
    from pipeline_state import HORIZON
    from policy_options import ACTIVE
    from ppo_actor import evaluation_weights
    from ppo_timed import TimedActor, TRAIN_SEED, verify_runtime
    from schema13_native import library
    from settings import PATCH_RUNTIME

    out = args.folder

    def available():
        if not ready(out, args.min_gib):
            return False
        if args.paused_at is None:
            return not (MAIN.parent / "STOP").exists()
        from boss_switch import paused_at
        return paused_at(args.paused_at)

    if out.exists() or out.resolve().is_relative_to(MAIN.parent) or not available():
        raise ValueError("Require an unused private directory and sufficient headroom")
    if (SCHEMA != 13 or ACTIVE != dict(commit_smith=True) or not library()
            or TRAIN_SEED != TRAIN_SEEDS[args.behavior] or HORIZON != WIDTH or TimedActor.lanes != LANES
            or os.environ.get("PUBLIC_ACT_LIST") != "seeded" or os.environ.get("PUBLIC_POISON_MASK")):
        raise ValueError("Wrong shadow rollout setup")
    runtime = verify_runtime(PATCH_RUNTIME)
    v = args.behavior
    hashes = verify_weights(args.checkpoints, (v, v+1))
    models = dict(behavior=evaluation_weights(args.checkpoints / f"v{v}.npz", "raw"),
                  current=evaluation_weights(args.checkpoints / f"v{v+1}.npz", "raw"),
                  ema=evaluation_weights(args.checkpoints / f"v{v+1}.npz", "ema"))
    out.mkdir(parents=True, exist_ok=False)
    import ppo_actor
    import ppo_timed
    import schema10_credit
    cfg = dict(behavior=v, hashes=hashes, train_seed=TRAIN_SEED, lanes=LANES, width=WIDTH, blocks=BLOCKS,
               source={m.__name__: digest(Path(m.__file__)) for m in (ppo_actor, ppo_timed, schema10_credit)},
               gamma=1., gae_lambda=.95, act_list="seeded", replay=0, elite_bonus=0.,
               policy_options=ACTIVE, runtime=runtime["runtime_sha256"],
               actor=digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])), code=digest(Path(__file__)))
    write(out / "manifest.json", cfg)
    shadow = Shadow(models)
    with tempfile.TemporaryDirectory() as work, closing(TimedActor(
            0, Path(work), Path(work), replay=ReplayConfig(), seed_replay=SeedReplayConfig())) as actor:
        actor.panel = None
        actor.shard_publisher = shadow
        initial = list(actor.generations)
        for i in range(BLOCKS+3):
            if not available():
                raise RuntimeError("Yield to maintenance or memory pressure")
            receipts = actor.collect(i+1, models["behavior"])
            if actor.generations != initial or any(r["status"] not in ("terminal", "step_limit") for r in receipts):
                raise ValueError("Host error or unexpected replay")
            print(v, i+1, len(receipts), shadow.max_error, shadow.max_logp_error, flush=True)
            if i >= BLOCKS:
                # The last sampled action can start a 3,000-step episode.
                future = np.concatenate([b["done"].reshape(LANES, WIDTH) for b in shadow.blocks[BLOCKS-1:]], axis=1)
                if future[:, WIDTH-1:].any(axis=1).all():
                    break
    data = flatten(shadow.blocks)
    file = out / "shadow.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, **data)
    write(out / "capture.json", dict(manifest=digest(out / "manifest.json"),
                                     arrays=digest(file), blocks=len(shadow.blocks),
                                     max_value_error=shadow.max_error, max_logp_error=shadow.max_logp_error))


def report(folder):
    manifest, file = folder / "manifest.json", folder / "shadow.npz"
    cfg, capture = read(manifest), read(folder / "capture.json")
    if (digest(file) != capture["arrays"] or digest(manifest) != capture["manifest"]
            or cfg["behavior"] not in TRAIN_SEEDS or cfg["lanes"] != LANES or cfg["width"] != WIDTH
            or cfg["blocks"] != BLOCKS or cfg["train_seed"] != TRAIN_SEEDS[cfg["behavior"]]
            or cfg["policy_options"] != dict(commit_smith=True) or cfg["gamma"] != 1 or cfg["gae_lambda"] != .95
            or cfg["act_list"] != "seeded" or cfg["replay"] or cfg["elite_bonus"]
            or capture["max_value_error"] > 1e-5 or capture["max_logp_error"] > 1e-4):
        raise ValueError("Unexpected capture")
    with np.load(file, allow_pickle=False) as data:
        if data["value"].shape != (LANES, BLOCKS*WIDTH):
            raise ValueError("Incomplete panel")
        result = summarize(dict(data))
    return dict(config=cfg, capture=capture, **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--behavior", type=int, choices=tuple(TRAIN_SEEDS))
    opt.add_argument("--report", type=Path)
    cli.add_argument("--checkpoints", type=Path)
    cli.add_argument("--min-gib", type=float, default=6.)
    cli.add_argument("--paused-at", type=int, help="Require a verified user pause at this generation")
    args = cli.parse_args()
    if args.report is not None:
        if args.report.exists() or args.report.suffix != ".json" or args.report.resolve().is_relative_to(MAIN.parent):
            cli.error("Use a new report path outside the training folder")
        result = report(args.folder)
        write(args.report, result)
        for name in ("combat", "macro", "continuation"):
            group = result[name]
            print(name, group["projection"], group["centered"],
                  {k: v["pre_fit_mse"] for k, v in group["alternatives"].items()})
    else:
        if args.checkpoints is None or not args.min_gib >= 5:
            cli.error("Pass the private checkpoints and leave at least 5 GiB spare")
        collect(args)
