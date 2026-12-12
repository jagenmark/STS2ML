"""Replay a stationary SMITH/cancel cycle without changing the sampled game.

Offline frozen-policy evaluation only. Keep the 3,000-decision clock and the
original random draws. No PPO record is skipped, relabelled or fabricated.
"""

import argparse
from contextlib import closing
from pathlib import Path
import tempfile

from decision_panel import ready, setup
from decision_report import load_panel
from expert_stream import canonical, row_digest
from policy_pilot import MAIN, digest, read, write


def jump(rng, rest, cards, smith, cancel, remaining):
    """Stop at a real exit or dispatch the last original action at the step cap."""
    if remaining < 1:
        raise ValueError("The episode has already stopped")
    virtual = 0
    while True:
        action = int(rng.choice(len(rest), p=rest))
        if action != smith or remaining == virtual + 1:
            return action, None, virtual
        pick = int(rng.choice(len(cards), p=cards))
        if pick != cancel or remaining == virtual + 2:
            return action, pick, virtual
        virtual += 2


class FrozenCycle:
    """Track only uninterrupted visits to the exact same pair of public menus."""

    def __init__(self, limit, history_size):
        self.limit = limit
        self.minimum = (history_size + 1) // 2 + 2
        self.skip = 0
        self.calls = 0
        self.events = []
        self.pending = None
        self.reset()

    def reset(self):
        self.count = 0
        self.last = self.current = self.known = None

    def choose(self, ep, game, p):
        self.calls += 1
        menu = game._pending[1]
        rest = game.phase == "rest_site"
        card = (game.phase == "card_select"
                and (game._state.get("context") or {}).get("room_type") == "RestSite"
                and (game._state.get("card_selection") or {}).get("kind") == "smith")
        if not (rest or card):
            if self.pending is not None:
                raise ValueError("Predicted card menu did not open")
            self.reset()
            return int(ep.rng.choice(len(p), p=p))
        # The digest covers policy bytes including history and priors. Check
        # host observation, legal order and full precision probabilities too.
        key = (game.cycle_digest, game._game._observation_digest(),
               canonical([(a.kind, a.args) for a in menu]), p.tobytes())
        if self.pending is not None:
            expected, pick = self.pending
            self.pending = None
            if not card or key != expected:
                raise ValueError("Card selection or probabilities changed during fast-forward")
            self.reset()
            return pick
        if rest:
            smiths = [i for i, a in enumerate(menu) if a.kind == "choose_option" and
                      game._state["options"][a.args["option_index"]]["option_id"] == "SMITH"]
            if len(smiths) == 1 and self.current is None:
                smith, = smiths
                if self.count >= self.minimum and self.known is not None and key == self.known[0]:
                    _, second, probs, cancel = self.known
                    action, pick, virtual = jump(ep.rng, p, probs, smith, cancel, self.limit - ep.steps)
                    if virtual:
                        self.events.append([ep.steps, virtual])
                        self.skip += virtual
                        ep.steps += virtual
                    if pick is not None:
                        self.pending = second, pick
                    self.reset()
                    return action
                action = int(ep.rng.choice(len(p), p=p))
                if action == smith:
                    self.current = key
                else:
                    self.reset()
                return action
        choice = int(ep.rng.choice(len(p), p=p))
        if card and self.current is not None and menu[choice].kind == "skip_select":
            pair = self.current, key
            self.known = (*pair, p.copy(), choice) if pair == self.last else None
            self.last, self.current = pair, None
            self.count += 1
        else:
            self.reset()
        return choice


def run(args):
    folder = args.folder.resolve()
    if folder.is_relative_to(MAIN.parent) or folder == args.control.resolve():
        raise ValueError("Use a separate evaluation folder")
    cfg, panel = load_panel(args.control)
    args.first, args.seeds = cfg["seed_start"], cfg["seeds"]
    args.lanes, args.block = cfg["lanes"], cfg["block"]
    args.weights, args.modes = cfg["weights"], ["sample"]
    if cfg["policy_options"] or setup(args) != cfg:
        raise ValueError("Use the unmodified sampled policy and its exact control panel")
    from ppo_actor import evaluation_weights, MAX_EPISODE
    from ppo_timed import TimedActor
    from rollout import Rollout
    from schema10_features import HISTORY_LIMIT
    from unittest.mock import patch

    reference = {r["seed"]: r for r in panel["sample"]}
    manifest = dict(control=digest(args.control / "manifest.json"), history=HISTORY_LIMIT,
                    code=digest(Path(__file__)), virtual_limit=MAX_EPISODE)
    folder.mkdir(exist_ok=True, parents=True)
    metadata = folder / "manifest.json"
    if metadata.exists():
        if read(metadata) != manifest:
            raise ValueError("Changed experiment")
    elif any(folder.iterdir()):
        raise ValueError("Need an empty test directory")
    else:
        write(metadata, manifest)
    weights = evaluation_weights(args.checkpoint, args.weights)
    original = Rollout.features

    def instrument(game, *a, **kw):
        ticket, row = original(game, *a, **kw)
        if game.phase in ("rest_site", "card_select"):
            game.cycle_digest = row_digest(row)
        return ticket, row

    rows = []
    samplers = {}

    def sample(ep, game, p):
        if ep.seed not in samplers:
            samplers[ep.seed] = FrozenCycle(MAX_EPISODE, HISTORY_LIMIT)
        return samplers[ep.seed].choose(ep, game, p)

    stop = args.first + args.seeds
    if not ready(folder, args.min_gib):
        return
    with (tempfile.TemporaryDirectory() as work, patch.object(Rollout, "features", instrument),
          closing(TimedActor(0, work, folder)) as actor):
        actor.panel = []
        for first in range(args.first, stop, args.block):
            dest = folder / f"block-{first:07d}.json"
            if dest.exists():
                block = read(dest)
            else:
                if not ready(folder, args.min_gib):
                    return
                seeds = list(range(first, min(first + args.block, stop)))
                games = actor.evaluate(weights, seed_indices=seeds, select_action=sample)
                block = []
                for r in games:
                    s = samplers.pop(r["seed"])
                    if s.pending is not None or s.calls + s.skip != r["steps"]:
                        raise ValueError("Incomplete virtual action accounting")
                    block.append(dict(**r, engine_actions=s.calls, skipped=s.skip, events=s.events))
                write(dest, block)
                print(first, "virtual steps", sum(r["skipped"] for r in block), flush=True)
            rows.extend(block)
    if {r["seed"] for r in rows} != reference.keys() or len(rows) != len(reference):
        raise ValueError("Incomplete comparison")
    fields = ("steps", "floor", "floors", "act1_name", "win", "a1", "a2", "status", "reached_a1_boss")
    changed = [r["seed"] for r in rows if any(r[k] != reference[r["seed"]][k] for k in fields)]
    result = dict(**manifest, fields=fields, games=len(rows), changed=changed,
                  wins=sum(r["win"] for r in rows), caps=sum(r["status"] == "step_limit" for r in rows),
                  steps=sum(r["steps"] for r in rows), engine_actions=sum(r["engine_actions"] for r in rows),
                  skipped=sum(r["skipped"] for r in rows),
                  shortcuts={r["seed"]: r["events"] for r in rows if r["skipped"]})
    write(folder / "report.json", result)
    print({k: v for k, v in result.items() if k != "shortcuts"})
    if changed:
        raise ValueError("Different outcome under the same game and sampling stream")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("control", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--dll", type=Path, required=True)
    cli.add_argument("--min-gib", type=float, default=6.)
    run(cli.parse_args())
