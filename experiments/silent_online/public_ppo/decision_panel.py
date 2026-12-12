"""Paired CPU evaluation of decision rules with one pinned policy, no search."""

import argparse
from collections import Counter
from contextlib import closing
import ctypes
import os
from pathlib import Path
import shutil
import tempfile
import time

from policy_pilot import ART, CODE, MAIN, digest, read, validate, write


# Temperatures are (combat, outside combat). A zero means first argmax.
MODES = {
    "sample": (1., 1.), "greedy": (0., 0.), "combat": (0., 1.), "macro": (1., 0.),
    "half": (.5, .5), "combat_half": (.5, 1.), "macro_half": (1., .5),
}


def choose(probs, temperature, rng):
    # Keep one RNG draw per step even at T=0. Paired arms then use the same
    # uniform at the same decision index after a forced or greedy action.
    if temperature == 0:
        rng.random()
        return int(probs.argmax())
    if temperature != 1:
        probs = probs ** (1 / temperature)
        probs = probs / probs.sum()
    return int(rng.choice(len(probs), p=probs))


class Trace:
    def __init__(self):
        self.bosses = []
        self.phases = Counter()
        self.choices = Counter()
        self.cooldown = {}
        self.first_repeat = None
        self.last = None

    def observe(self, ep, game, combat, p, a):
        phase = game.phase
        self.phases[phase] += 1
        action = game._pending[1][a].kind
        room = game.progress()[2]
        self.last = phase, room, action
        if phase == "rest_site" and action == "choose_option":
            selected = game._pending[1][a]
            which = game._state["options"][selected.args["option_index"]]["option_id"]
            self.choices[f"rest_{which}"] += 1
        if phase == "card_select" and (game._state.get("card_selection") or {}).get("kind") == "smith":
            self.choices[f"smith_{action}"] += 1
        if len(p) > 1:
            label = "fight" if combat else "macro"
            self.choices[label] += 1
            self.choices[label + "_non_top"] += int(a != p.argmax())
            self.choices[label + "_top_sum"] += float(p.max())
        if action in ("use_potion", "discard_potion", "cancel_selection", "end_turn"):
            self.choices[action] += 1
        if combat and room == "Boss" and phase == "combat_play":
            key = [ep.act, ep.floors[ep.act - 1]]
            if not self.bosses or self.bosses[-1]["key"] != key:
                from ppo_actor import encounter_identity
                player = game._state["player"]
                self.bosses.append(dict(key=key, hp=player["hp"], potions=len(player.get("potions") or []),
                                        enemy=encounter_identity(game._state)))
        # A recurring public decision is diagnostic only. Never change legality,
        # stop early or override an action in response to this counter.
        if not combat and self.first_repeat is None:
            key = (phase, game._game._observation_digest(), game.cursor, tuple(game.selected), a)
            count = self.cooldown[key] = self.cooldown.get(key, 0) + 1
            if count == 5:
                self.first_repeat = dict(phase=phase, action=action, step=ep.steps, act=ep.act,
                                         floor=sum(ep.floors))

    def summary(self):
        return dict(bosses=self.bosses, phases=dict(self.phases), choices=dict(self.choices),
                    last=self.last, first_repeat=self.first_repeat)


def play(actor, weights, mode, ids):
    from ppo_actor import combat_active
    temperatures = MODES[mode]
    traces = {}

    def select(ep, game, p):
        if ep.seed not in traces:
            traces[ep.seed] = Trace()
        combat = combat_active(game)
        a = choose(p, temperatures[0 if combat else 1], ep.rng)
        traces[ep.seed].observe(ep, game, combat, p, a)
        return a

    rows = actor.evaluate(weights, seed_indices=ids, select_action=select)
    validate(rows, dict(first=ids[0], seeds=len(ids)))
    return [dict(row, **traces[row["seed"]].summary()) for row in sorted(rows, key=lambda x: x["seed"])]


def memory_pressure(min_gib):
    """Return the tighter limit without importing the PPO runtime or starting a host."""
    if os.name == "nt":
        # MEMORYSTATUSEX starts with two DWORDs and seven DWORDLONGs.
        status = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        # ullAvailPageFile measures remaining commit capacity for this process.
        available, commit = status[2], status[4]
        if commit < available and commit < min_gib * 2**30:
            return "commit"
    else:
        import psutil
        available = psutil.virtual_memory().available
    return "ram" if available < min_gib * 2**30 else None


def ready(folder, min_gib):
    if (folder / "STOP").exists():
        return False
    if reason := memory_pressure(min_gib):
        print(f"Stopping before the next block due to low {reason} headroom", flush=True)
        return False
    return True


def setup(args):
    # Configure the one-process evaluator before importing actor globals.
    from policy_options import ACTIVE
    if os.getenv("PUBLIC_POISON_MASK") or any(k.startswith("SILENT_") for k in os.environ):
        raise ValueError("Unexpected rollout overrides")
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_ACT_LIST="seeded", PUBLIC_SCHEMA13_FASTWIRE="1",
                      PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_DLL=str(args.dll.resolve()),
                      PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve()), PUBLIC_ACTOR_LANES=str(args.lanes),
                      PUBLIC_EVAL_SEEDS=str(args.first + args.seeds), DOTNET_TieredCompilation="0")
    import pipeline_state as ps
    ps.LANES = args.lanes
    from pimc_eval import lower_priority
    lower_priority()
    from ppo_timed import verify_runtime
    from ppo_actor import MAX_EPISODE
    from evaluation_protocol import describe
    from schema13_native import library
    if library() is None:
        raise RuntimeError("The panel requires native CPU inference")
    runtime = verify_runtime(args.runtime)
    manifest = describe(args.checkpoint, 13, args.weights, "seeded", args.seeds, MAX_EPISODE,
                        runtime=args.runtime, dll=args.dll, seed_start=args.first)
    assert manifest["policy_options"] == ACTIVE
    manifest.update(runtime_sha256=runtime["runtime_sha256"], lanes=args.lanes, block=args.block,
                    action_selection={k: list(MODES[k]) for k in args.modes},
                    source={name: digest(CODE / name) for name in
                            ("decision_panel.py", "ppo_actor.py", "rollout.py", "schema13_features.py",
                             "schema13_native.py", "policy_options.py")})
    return manifest


def pin_policy(folder, source):
    """Keep transient main checkpoints usable across restarts and EMA pruning."""
    origin = source.resolve()
    if origin.parent != MAIN.resolve():
        return source
    if folder.resolve().is_relative_to(MAIN.parent):
        raise ValueError("A policy panel needs a private directory")
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / origin.name
    cfg = folder / "manifest.json"
    if dest.exists():
        if not cfg.is_file() and not origin.is_file():
            raise ValueError("A private snapshot needs a source or a matching manifest")
        sha = digest(dest)
        if (dest.is_symlink() or (cfg.is_file() and read(cfg)["checkpoint_sha256"] != sha)
                or (origin.is_file() and digest(origin) != sha)):
            raise ValueError("Panel checkpoint changed")
    else:
        if any(folder.iterdir()):
            raise ValueError("Choose an empty panel directory for a new snapshot")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            copy = Path(temp) / origin.name
            shutil.copyfile(origin, copy)
            if digest(copy) != digest(origin):
                raise ValueError("Source changed during copy")
            copy.rename(dest)
    return dest


def run(args):
    folder = args.folder.resolve()
    if folder.is_relative_to(MAIN.parent) or folder == ART or args.seeds < 1 or args.first < 0 or args.block < 1:
        raise ValueError("Use a separate output directory and a nonempty seed panel")
    if len(set(args.modes)) != len(args.modes):
        raise ValueError("Repeated mode")
    source = args.checkpoint
    args.checkpoint = pin_policy(folder, source)
    config = setup(args)
    if args.checkpoint != source:
        config["snapshot_of"] = str(source.resolve())
    from ppo_actor import evaluation_weights
    from ppo_timed import TimedActor
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    if path.exists():
        if read(path) != config:
            raise ValueError("Panel protocol changed. Use a new directory.")
    elif any(f != args.checkpoint or "snapshot_of" not in config for f in folder.iterdir()):
        raise ValueError("Unrecognized output directory")
    else:
        write(path, config)
    weights = evaluation_weights(args.checkpoint, args.weights)
    if digest(args.checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed while loading")
    if not ready(folder, args.min_gib):
        return
    stop = args.first + args.seeds
    with tempfile.TemporaryDirectory() as work, closing(TimedActor(0, work, folder)) as actor:
        actor.panel = []
        for n, first in enumerate(range(args.first, stop, args.block)):
            ids = list(range(first, min(first + args.block, stop)))
            offset = n % len(args.modes)
            for mode in args.modes[offset:] + args.modes[:offset]:
                dest = folder / f"{mode}-{first:07d}.json"
                if dest.exists():
                    continue
                if not ready(folder, args.min_gib):
                    return
                start = time.monotonic()
                rows = play(actor, weights, mode, ids)
                seconds = time.monotonic() - start
                write(dest, dict(mode=mode, manifest=digest(path), rows=rows, seconds=seconds))
                print(first, mode, sum(row["win"] for row in rows), "wins /", len(rows),
                      "caps", sum(row["status"] == "step_limit" for row in rows),
                      "s", round(seconds, 2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--weights", choices=("raw", "ema"), default="ema")
    cli.add_argument("--runtime", type=Path, default=ART / "public-ppo-schema13-v114-fast5")
    cli.add_argument("--dll", type=Path, default=ART / "public-ppo-schema13-fp32/schema13_tokens2.dll")
    cli.add_argument("--lanes", type=int, choices=(2, 3, 4), default=2)
    cli.add_argument("--first", type=int, default=60000)
    cli.add_argument("--seeds", type=int, default=192)
    cli.add_argument("--block", type=int, default=8)
    cli.add_argument("--min-gib", type=float, default=6.)
    cli.add_argument("--modes", choices=list(MODES), nargs="+", default=["sample", "greedy", "combat", "macro"])
    run(cli.parse_args())


if __name__ == "__main__":
    main()
