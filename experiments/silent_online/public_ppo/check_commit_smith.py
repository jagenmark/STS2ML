"""Revisit historical campfire loops under the opt-in two-step menu on one CPU host."""

from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from policy_pilot import ART, DLL, MAIN, RUNTIME, configure, digest, environment, paired, read, validate, write


def panel(folder):
    """Only change the upgrade menu at inference on the trained control."""
    import os
    import subprocess
    import sys
    cfg = read(folder / "manifest.json")
    if "PUBLIC_COMMIT_SMITH" not in os.environ:
        subprocess.run([sys.executable, "-B", __file__, str(folder)], check=True,
                       env=environment("commit", cfg))
        return
    configure()
    from policy_options import ACTIVE
    from ppo_timed import TimedActor
    from ppo_actor import evaluation_weights
    from rollout import PATCH_RUNTIME
    control = read(folder / "control/panel.json")
    path = folder / "control" / f"v{cfg['generations']:03d}.npz"
    if (set(ACTIVE) != {"commit_smith"} or PATCH_RUNTIME != RUNTIME or control["options"]
            or cfg["hosts"][0] != digest(RUNTIME / "runtime.json") or cfg["dll"] != digest(DLL)
            or os.environ.get("PUBLIC_SCHEMA13_DLL") != str(DLL) or digest(path) != control["checkpoint"]):
        raise ValueError("Unexpected control or host")
    validate(control["rows"], cfg)
    helper = folder / ("helper-" + RUNTIME.name) / "host/PimcClone.dll"
    with TemporaryDirectory() as work, closing(TimedActor(0, work, folder, save_replay_host=helper)) as actor:
        actor.panel = []
        rows = actor.evaluate(evaluation_weights(path, "raw"),
                              seed_indices=range(cfg["first"], cfg["first"] + cfg["seeds"]))
    validate(rows, cfg)
    result = dict(checkpoint=control["checkpoint"], paired=paired(control["rows"], rows),
                  wins=sum(r["win"] for r in rows), rows=rows)
    write(folder / "commit-eval.json", result)
    print(result["wins"], result["paired"])


def run(game, version, index):
    import numpy as np
    from numeric import infer_np
    from ppo_actor import distribution, evaluation_weights
    from rollout import restore_game, snapshot_game
    checkpoint = MAIN / f"v{version}.npz"
    weights = evaluation_weights(checkpoint, "ema")
    rng = np.random.default_rng(np.random.SeedSequence([21129, 2, index]))
    seed = f"TIME1129_EVAL_{index:07d}"
    game.reset(seed)
    visits, upgrades = 0, []
    for step in range(1, 3001):
        native = None
        if game.phase in ("rest_site", "card_select"):
            _, reference = game.features(include_teacher=False, native_menu=True)
            native = game._pending[1]
        ticket, row = game.features(include_teacher=False)
        legal = game._pending[1]
        if game.phase == "rest_site":
            visits += 1
            if row[:2] != reference[:2] or not np.array_equal(row[2], reference[2]):
                raise ValueError("First menu changed")
        committed = native is not None and len(native) != len(legal)
        if committed:
            if not all(a.kind == "select_cards" for a in legal):
                raise ValueError("Unexpected upgrade prompt")
            p = distribution(infer_np(weights, [reference])[0, :len(native)])
            original = native[deepcopy(rng).choice(len(native), p=p)]
            upgrades.append(dict(step=step, choices=len(legal), hp=game._state["player"]["hp"],
                                 cancel_probability=sum(float(v) for a, v in zip(native, p, strict=True)
                                                        if a.kind == "skip_select"),
                                 would_cancel=original.kind == "skip_select"))
            if len(upgrades) == 1:
                # Resume at the selection itself, where previous_choice matters.
                restore_game(game, snapshot_game(game))
                ticket, resumed = game.features(include_teacher=False)
                if row[:2] != resumed[:2] or not np.array_equal(row[2], resumed[2]):
                    raise ValueError("Restored prompt differs from original")
        p = distribution(infer_np(weights, [row])[0, :len(legal)])
        game.step(ticket, int(rng.choice(len(legal), p=p)))
        if game.phase == "game_over":
            return dict(version=version, seed=seed, checkpoint=digest(checkpoint), steps=step,
                        victory=game._state["victory"], menus=visits, upgrades=upgrades)
    raise ValueError("Step limit reached")


def main():
    from pimc_eval import lower_priority
    from policy_options import ACTIVE
    from rollout import Rollout, PATCH_RUNTIME
    if set(ACTIVE) != {"commit_smith"}:
        raise ValueError("Enable PUBLIC_COMMIT_SMITH=1 alone")
    lower_priority()
    with TemporaryDirectory() as work, closing(Rollout(Path(work) / "game", act_list="seeded")) as game:
        cases = [run(game, v, i) for v, i in ((16265, 174), (16916, 160))]
    path = MAIN.parents[1] / "schema13-pilots/commit-smith.json"
    path.parent.mkdir(exist_ok=True)
    write(path, dict(host=digest(PATCH_RUNTIME / "runtime.json"), cases=cases))
    for case in cases:
        print(case["version"], case["steps"], case["menus"], len(case["upgrades"]),
              sum(r["would_cancel"] for r in case["upgrades"]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    if args.folder:
        folder = args.folder.resolve()
        if not folder.is_relative_to(ART / "schema13-pilots"):
            parser.error("Choose a pilot folder")
        panel(folder)
    else:
        main()
