"""Replay live, saved SMITH/skip loops under the same sampled behavior policy on one private CPU host."""

import argparse
from contextlib import closing
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from policy_pilot import MAIN, digest, read, write


def repetitions(history):
    """Count adjacent repeats of the same (option, cancel) pair at the end of the history."""
    actions = list(history)
    if actions and actions[-1]["action"] == "choose_option":
        actions.pop()
    count = 0
    pair = actions[-2:]
    while (len(actions) >= 2 and actions[-2]["action"] == "choose_option"
           and actions[-1]["action"] == "skip_select" and actions[-2:] == pair):
        count += 1
        del actions[-2:]
    return count


def follow(game, saved, weights, commit, cap):
    import numpy as np
    from ppo_actor import distribution, infer_np
    from rollout import restore_game

    restore_game(game, deepcopy(saved))
    start = game.phase
    if start not in ("rest_site", "card_select"):
        raise ValueError(f"Unexpected phase after a cancel sequence: {start}")
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["ep"]["rng"]
    history, smith, cancel = [], None, None
    for _ in range(cap):
        if game.phase not in ("rest_site", "card_select"):
            break
        ticket, row = game.features(include_teacher=False, native_menu=not commit)
        legal = game._pending[1]
        p = distribution(infer_np(weights, [row])[0, :len(legal)])
        if game.phase == "rest_site":
            for j, action in enumerate(legal):
                if (action.kind == "choose_option"
                        and game._state["options"][action.args["option_index"]]["option_id"] == "SMITH"
                        and smith is None):
                    smith = float(p[j])
        elif (game._state.get("card_selection") or {}).get("kind") == "smith" and cancel is None:
            cancel = sum(float(p[j]) for j, action in enumerate(legal) if action.kind == "skip_select")
            if commit and cancel:
                raise ValueError("Cancel still available in the SMITH prompt")
        action = int(rng.choice(len(p), p=p))
        history.append(legal[action].kind)
        game.step(ticket, action)
        if history[-1] not in ("choose_option", "skip_select"):
            break  # Stop after the actual choice, even if a tent leaves more options.
    return dict(start=start, steps=len(history), cancels=history.count("skip_select"), first_smith=smith,
                first_cancel=cancel, final=history[-1], next_phase=game.phase)


def run(versions, output, cap):
    from pimc_eval import lower_priority
    from policy_options import ACTIVE
    from ppo_actor import evaluation_weights
    from rollout import PATCH_RUNTIME, Rollout

    if ACTIVE != {"commit_smith": True} or output.resolve().is_relative_to(MAIN.parent):
        raise ValueError("Enable PUBLIC_COMMIT_SMITH=1 alone and use a private report path")
    lower_priority()
    reports = {}
    with TemporaryDirectory() as work, closing(Rollout(Path(work)/"game", act_list="seeded")) as game:
        for v in versions:
            path = MAIN / f"boundary-{v}.json"
            saved = read(path)
            previous = saved["weights"]["previous"]
            checkpoint = MAIN / f"v{v - 1}.npz"
            if previous["version"] != v - 1 or previous["sha256"] != digest(checkpoint):
                raise ValueError("Missing or different lagged behavior checkpoint")
            weights = evaluation_weights(checkpoint, "raw")
            checks = []
            for slot in (lane for actor in saved["actors"] for lane in actor["lanes"]):
                if not slot or not slot.get("fork") or slot["ep"].get("replayed"):
                    continue
                count = repetitions(slot["fork"]["history"])
                if count < 5 or not any(info["phase"] == "rest_site" for _, info in slot["history"]):
                    continue
                tries = min(3000 - slot["ep"]["steps"], cap)
                pair = [follow(game, slot, weights, option, tries) for option in (False, True)]
                if pair[0]["start"] != pair[1]["start"]:
                    raise ValueError("Restore mismatch")
                # When the snapshot is mid-prompt only the original arm can return to
                # the parent menu. In that case there is no shared SMITH probability.
                if pair[0]["start"] == "rest_site" and pair[0]["first_smith"] != pair[1]["first_smith"]:
                    raise ValueError("Initial rest-site policy changed")
                item = dict(seed=slot["ep"]["seed"], steps=slot["ep"]["steps"], prior_repetitions=count,
                            original=pair[0], commit=pair[1])
                checks.append(item)
                print(v, item, flush=True)
            reports[v] = dict(boundary=digest(path), behavior=digest(checkpoint), checks=checks)
    write(output, dict(horizon=cap, actor=digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])),
                       runtime=digest(PATCH_RUNTIME / "runtime.json"), snapshots=reports))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("versions", nargs="+", type=int)
    cli.add_argument("--limit", default=128, type=int)
    args = cli.parse_args()
    if not 1 <= args.limit <= 1024:
        cli.error("Limit to one rollout horizon")
    run(args.versions, args.out, args.limit)
