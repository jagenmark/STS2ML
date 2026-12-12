"""Audit The Trial by changing only the cosmetic number seen by a frozen CPU policy."""

import argparse
from collections import Counter
from contextlib import closing
from copy import copy, deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from decision_panel import ready, setup
from expert_stream import canonical, row_digest
from policy_pilot import MAIN, digest, read, write


def entrant(state):
    options = state.get("options") if state.get("decision") == "event_choice" else None
    if options and (options[0].get("text_key") or "").startswith("TRIAL."):
        return options[0]["vars"]["EntrantNumber"]
    return None


def view(game, number):
    # Shared session is read only. The real game retains its observation and
    # fingerprint. The ticket is for the original public action order.
    other = copy(game)
    other._state = deepcopy(game._state)
    for option in other._state["options"]:
        option["vars"]["EntrantNumber"] = number
    return other


def sweep(game, weights, ep, p, original):
    from ppo_actor import distribution, infer_np

    actions, digests, probs = Counter(), set(), []
    transitions = []
    observed = entrant(game._state)
    previous = None
    for value in range(101, 999):
        other = view(game, value)
        _, row = original(other, include_teacher=False)
        if other._pending[1] != game._pending[1]:
            raise ValueError("The legal actions changed")
        q = distribution(infer_np(weights, [row])[0, :len(row[1])])
        fingerprint = row_digest(row)
        if value == observed and (list(q) != list(p) or fingerprint != game.cycle_digest):
            raise ValueError("Re-encoding the unmodified number changed the observation")
        a = int(deepcopy(ep.rng).choice(len(q), p=q))
        if a != previous:
            transitions.append([value, a])
        previous = a
        actions[a] += 1
        digests.add(fingerprint)
        probs.append(float(q[0]))
    return dict(step=ep.steps, observed=observed, distinct_inputs=len(digests),
                uniform=float(deepcopy(ep.rng).random()), first_probability=[min(probs), max(probs)],
                counts=actions, changes=transitions)


def run(args):
    cfg = setup(SimpleNamespace(checkpoint=args.checkpoint, runtime=args.runtime, dll=args.dll, weights="ema",
                                first=args.index, seeds=1, lanes=2, block=1, modes=["sample"]))
    if cfg["policy_options"] or read(args.runtime / "runtime.json").get("seeded_trial") != 1:
        raise ValueError("Use the plain policy and a Training -SeedTrial build")
    from campfire_cycle import FrozenCycle
    from ppo_actor import evaluation_weights, MAX_EPISODE
    from ppo_timed import TimedActor
    from rollout import Rollout
    from schema10_features import HISTORY_LIMIT

    weights = evaluation_weights(args.checkpoint, "ema")
    original = Rollout.features
    grids, runs = [], []
    for value, fast in [(None, False), (None, True), (None, True), (None, False),
                        *((x, y) for x in args.numbers for y in (False, True))]:
        cycle = FrozenCycle(MAX_EPISODE, HISTORY_LIMIT)
        trace = hashlib.sha256()
        picks = []

        def features(game, *a, **kw):
            number = entrant(game._state)
            if value is not None and number is not None:
                other = view(game, value)
                ticket, row = original(other, *a, **kw)
                game._public_input, game._pending = other._public_input, other._pending
            else:
                ticket, row = original(game, *a, **kw)
            game.cycle_digest = row_digest(row)
            return ticket, row

        def sample(ep, game, p):
            if entrant(game._state) is not None:
                if not runs:
                    grids.append(sweep(game, weights, ep, p, original))
                step = ep.steps
            else:
                step = None
            a = cycle.choose(ep, game, p) if fast else int(ep.rng.choice(len(p), p=p))
            move = game._pending[1][a]
            trace.update(canonical([ep.steps, game._game._observation_digest(), game.cycle_digest,
                                    list(p), move.kind, move.args]))
            if step is not None:
                option = game._state["options"][move.args["option_index"]]
                picks.append([step, option["text_key"], float(p[a])])
            return a

        if not ready(args.out.parent, args.min_gib):
            raise RuntimeError("Not enough memory to start the next game")
        with (tempfile.TemporaryDirectory() as work, patch.object(Rollout, "features", features),
              closing(TimedActor(0, work, Path(work))) as actor):
            actor.panel = []
            row, = actor.evaluate(weights, seed_indices=[args.index], select_action=sample)
        if row["status"] == "host_error" or not picks:
            raise ValueError("Expected a complete game including The Trial")
        runs.append(dict(override=value, cycle=fast, skipped=cycle.skip, decisions=picks, win=row["win"],
                         steps=row["steps"], status=row["status"], trace=trace.hexdigest()))
        print(value, fast, row["win"], row["steps"], flush=True)
    stats = dict(seed=row["seed"], grids=grids, games=runs, script=digest(Path(__file__)),
                 hashes={k: v for k, v in cfg.items() if k.endswith("_sha256") or k == "source"})
    write(args.out, stats)
    for x in (None, *args.numbers):
        group = [r for r in runs if r["override"] == x]
        if len({(r["win"], r["steps"], r["status"]) for r in group}) != 1:
            raise ValueError("Mismatch under the same observation")
        if not any(r["skipped"] for r in group) and len({r["trace"] for r in group}) != 1:
            raise ValueError("Different decisions without a shortcut")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--index", type=int, default=70)
    parser.add_argument("--numbers", type=int, nargs="*", default=[152, 153])
    parser.add_argument("--min-gib", type=float, default=6.)
    args = parser.parse_args()
    if args.index < 0 or args.out.resolve().is_relative_to(MAIN.parent) or any(
            x not in range(101, 999) for x in args.numbers):
        parser.error("Use a private report, a nonnegative seed index and numbers in 101..998")
    run(args)
