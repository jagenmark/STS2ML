"""Private CPU trial. Swap the policy only at complete card-reward menus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import tempfile
import time

from decision_panel import MAIN, Trace, choose, digest, read, ready, setup, validate, write


class RewardView:
    """Retain the actual actor input, never request another observation or token."""

    def __init__(self, game):
        self.base = game
        self.offer = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def features(self, *, include_teacher):
        inputs = self.base.features(include_teacher=include_teacher)
        self.offer = inputs if self.phase == "card_reward" else None
        return inputs

    def reward_row(self):
        if self.phase != "card_reward" or self.offer is None or self.offer[0] is not self._pending[0]:
            raise ValueError("Unbound card reward")
        row = self.offer[1]
        if len(row[1]) != len(self._pending[1]):
            raise ValueError("Mismatched reward options")
        return row


def scores(weights, row):
    from numeric import infer_np
    from ppo_actor import distribution

    logits = infer_np(weights, [row])
    return distribution(logits[0, :len(row[1])])


def decide(game, rng, original, donor, trace):
    if game.phase != "card_reward":
        return choose(original, 1., rng), original
    row = game.reward_row()
    probs = original if donor is None else donor(row)
    if len(original) != len(probs) or len(probs) != len(row[1]):
        raise ValueError("Card policy changed the menu")
    choice = choose(probs, 1., rng)
    stats = trace.choices
    stats["reward_menus"] += 1
    stats["reward_top_changed"] += int(original.argmax() != probs.argmax())
    stats["reward_skip"] += int(game._pending[1][choice].kind == "skip_card_reward")
    for i, action in enumerate(game._pending[1]):
        if action.kind == "skip_card_reward":
            stats["reward_skip_base_mass"] += float(original[i])
            stats["reward_skip_mass"] += float(probs[i])
    return choice, probs


def play(actor, weights, ids, donor):
    from ppo_actor import combat_active

    traces = {}

    def select(ep, game, p):
        if ep.seed not in traces:
            traces[ep.seed] = Trace()
        trace = traces[ep.seed]
        index, used = decide(game, ep.rng, p, donor, trace)
        trace.observe(ep, game, combat_active(game), used, index)
        return index

    rows = actor.evaluate(weights, seed_indices=ids, select_action=select)
    validate(rows, dict(first=ids[0], seeds=len(ids)))
    return [dict(row, **traces[row["seed"]].summary()) for row in sorted(rows, key=lambda x: x["seed"])]


def run(args):
    folder = args.folder.resolve()
    if (folder.is_relative_to(MAIN.parent) or args.first < 0 or args.seeds < 1 or args.block < 1
            or any(p.resolve().is_relative_to(MAIN.parent) for p in (args.checkpoint, args.donor))):
        raise ValueError("Use private frozen checkpoints and private results")
    args.modes = ["sample"]
    cfg = setup(args)
    from ppo_actor import evaluation_weights
    from ppo_timed import TimedActor

    cfg["action_selection"] = dict(control=[1., 1.], draft=[1., 1.])
    cfg["swap"] = dict(phase="card_reward", donor=str(args.donor.resolve()), sha256=digest(args.donor))
    cfg["source"]["draft_trial.py"] = digest(Path(__file__))
    if cfg["policy_options"] != dict(commit_smith=True):
        raise ValueError("Require the current campfire rule alone")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "manifest.json"
    if path.exists():
        if read(path) != cfg:
            raise ValueError("Trial conditions changed")
    elif any(folder.iterdir()):
        raise ValueError("Use a fresh trial directory")
    else:
        write(path, cfg)
    identity = digest(path)
    base, alternate = [evaluation_weights(p, args.weights) for p in (args.checkpoint, args.donor)]
    if digest(args.checkpoint) != cfg["checkpoint_sha256"] or digest(args.donor) != cfg["swap"]["sha256"]:
        raise ValueError("Checkpoint changed during load")

    def available():
        return not (MAIN.parent / "STOP").exists() and ready(folder, args.min_gib)

    if not available():
        return
    stop = args.first + args.seeds
    with (tempfile.TemporaryDirectory() as work, closing(TimedActor(0, work, folder)) as actor,
          ThreadPoolExecutor(max_workers=1) as pool):
        # The NativeForward workspace binds to one model per thread. Keep the two
        # policies separate and finish scoring before any action is dispatched.
        actor.panel = []
        actor.games[:] = [RewardView(game) for game in actor.games]

        def draft(row):
            return pool.submit(scores, alternate, row).result()

        modes = [("control", None), ("draft", draft)]
        for n, first in enumerate(range(args.first, stop, args.block)):
            ids = list(range(first, min(first + args.block, stop)))
            for name, donor in (modes if n % 2 == 0 else reversed(modes)):
                dest = folder / f"{name}-{first:07d}.json"
                if dest.exists():
                    continue
                if not available():
                    return
                start = time.monotonic()
                rows = play(actor, base, ids, donor)
                write(dest, dict(mode=name, manifest=identity, rows=rows, seconds=time.monotonic() - start))
                print(name, first, len(rows), sum(e["win"] for e in rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("donor", type=Path)
    cli.add_argument("--weights", choices=["raw", "ema"], default="ema")
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--dll", type=Path, required=True)
    cli.add_argument("--lanes", type=int, choices=[2, 3, 4], default=2)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--seeds", type=int, default=192)
    cli.add_argument("--block", type=int, default=8)
    cli.add_argument("--min-gib", type=float, default=6.)
    run(cli.parse_args())
