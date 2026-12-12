"""Follow the held-out fights from expert_budget to A10 victory, death or cap.

Diagnostic only. Paired worlds start from one particular saved game. A world
reseeds the PIMC streams but need not resample every pre-generated map or room.
Neither wins nor private state may enter a policy target through this program.
"""

import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_search import bind, budget, setup
from expert_stream import canonical, read_slot
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


SALT = "S13-feedback-after-fight-1"


def check_fight(game, archived):
    from ppo_actor import combat_active

    commands = game._game.history
    dead = game.phase == "game_over" and not game._state["victory"]
    current = dict(hp=0 if dead else game._state["player"]["hp"], dead=dead, decisions=len(commands),
                   used=sum(c.get("action") == "use_potion" for c in commands), censored=False)
    if (game.phase != "game_over" and combat_active(game)) or current != archived:
        raise ValueError(f"Original fight did not reproduce. {current} vs {archived}")


def continue_world(lane, action, seed, root, horizon, policy_seed, archived):
    """Match the original greedy fight, then sample from the frozen policy."""
    import numpy as np
    from ppo_actor import combat_active, distribution, MAX_EPISODE

    trace = []
    yield from lane.rollout(root, action, seed, horizon, trace=trace)
    game = lane.game
    check_fight(game, archived)
    ep = deepcopy(root.episode)
    # Subset selections can take multiple decisions per host command.
    ep.steps += len(trace)
    ep.observe(game, was_in_combat=True)
    after = ep.steps
    rng = np.random.default_rng(policy_seed)
    used = []
    while game.phase != "game_over" and ep.steps < MAX_EPISODE:
        was = combat_active(game)
        ticket, row = lane.features()
        logits, _, _ = yield row
        p = distribution(logits)
        a = int(rng.choice(len(p), p=p))
        move = game._pending[1][a]
        if move.kind == "use_potion":
            slot = move.args["potion_index"]
            potions = game._state["player"]["potions"]
            item, = (x for x in potions if x["index"] == slot)
            used.append([sum(ep.floors), item["id"]])
        game.step(ticket, a)
        ep.steps += 1
        ep.observe(game, was_in_combat=was)
    return dict(win=ep.won, steps=ep.steps, fight_end=after, after_used=used,
                floor=sum(ep.floors), bosses=sorted(ep.bosses), capped=game.phase != "game_over")


def summarize(rows, original):
    if not rows or any(set(row) != set(rows[0]) for row in rows) or original not in rows[0]:
        raise ValueError("Incomplete paired worlds")
    summary = {}
    for action in rows[0]:
        wins = sum(r[action]["win"] for r in rows)
        gained = sum(r[action]["win"] and not r[original]["win"] for r in rows)
        lost = sum(not r[action]["win"] and r[original]["win"] for r in rows)
        summary[action] = dict(wins=wins, gained=gained, lost=lost, caps=sum(r[action]["capped"] for r in rows),
                               floors=sum(r[action]["floor"] for r in rows),
                               remaining=sum(r[action]["steps"] - r[action]["fight_end"] for r in rows))
    return summary


def run(args):
    folder, study = args.folder.resolve(), args.study.resolve()
    if folder.is_relative_to(MAIN.parent) or folder == study or folder == args.inputs.resolve():
        raise ValueError("Use a separate private folder")
    src = study / f"result-{args.index:04d}.json"
    manifest, row = read(study / "manifest.json"), read(src)
    inputs = args.inputs / row["file"]
    job = read_slot(inputs)
    checkpoint, runtime = args.checkpoint.resolve(), args.runtime.resolve()
    worlds = manifest["worlds"]
    if (digest(checkpoint) != manifest["sha"] or row["digest"] != job["digest"]
            or digest(inputs) != manifest["files"][inputs.name] or not row["outcomes"]
            or str(row["top"]) not in row["outcomes"]
            or any(len(r) != worlds or any(x["censored"] for x in r) for r in row["outcomes"].values())
            or read(runtime / "runtime.json").get("settled_map_entry") != 1):
        raise ValueError("Need the original frozen questions, weights, uncensored fights and a settled PIMC host")
    cfg = setup(checkpoint, runtime)
    if canonical(cfg["budget"]) != canonical(manifest["budget"]):
        raise ValueError("Different rollout budget")
    cfg.update(study=digest(study / "manifest.json"), original=digest(src), weights=digest(checkpoint),
               previous_host=manifest["runtime"], code=digest(Path(__file__)), index=args.index,
               holdout=manifest["holdout"], policy_salt=SALT, worlds=worlds)
    for name in ("ppo_actor.py", "rollout.py", "schema13_features.py"):
        cfg["source"][name] = digest(Path(__file__).with_name(name))
    folder.mkdir(exist_ok=True, parents=True)
    fp = folder / "manifest.json"
    if fp.is_file():
        if canonical(read(fp)) != canonical(cfg):
            raise ValueError("Resume requires identical inputs")
    elif any(folder.iterdir()):
        raise ValueError("Expected an empty directory")
    else:
        write(fp, cfg)
    if not ready(folder, args.min_gib):
        return
    horizon = replace(budget(), rollout_turns=100, max_rollout_decisions=512)
    rows = []
    with TemporaryDirectory() as work, closing(v.Worker(checkpoint, budget(), Path(work), "below_normal")) as worker:
        root = bind(worker, job)
        actions = sorted(row["outcomes"])
        for i in range(worlds):
            out = folder / f"world-{i:03d}.json"
            if not out.exists():
                if not ready(folder, args.min_gib):
                    return
                seed = v.world_seed(manifest["holdout"], root.digest, i)
                rng = v.world_seed(SALT, root.digest, i)
                jobs = [(int(a), seed, root, horizon, rng, row["outcomes"][a][i]) for a in actions]
                results = v.drive(worker.search_lanes(), jobs, worker.inference, worker.executor, continue_world)
                worker.profile.samples.clear()
                write(out, dict(zip(actions, results, strict=True)))
            rows.append(read(out))
            if set(rows[-1]) != set(actions):
                raise ValueError("Incomplete arms")
            print(i + 1, "of", worlds, [r["win"] for r in rows[-1].values()], flush=True)
    report = dict(settings=cfg, top=row["top"], policy={k: r["action"] for k, r in row["choices"].items()},
                  actions={a: job["actions"][int(a)] for a in actions},
                  summary=summarize(rows, str(row["top"])), outcomes=rows)
    write(folder / "report.json", report)
    print(report["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--min-gib", type=float, default=6.)
    run(cli.parse_args())
