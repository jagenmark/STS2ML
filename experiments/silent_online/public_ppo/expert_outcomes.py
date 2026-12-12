"""Check the first action by finishing the fight on previously unused worlds."""

import argparse
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_search import bind, budget, setup
from expert_stream import canonical, checkpoint_body, decode_target, read_slot
import pimc_v2 as pimc
from policy_pilot import MAIN, digest, read, write


def finish(lane, action, seed, root, horizon):
    from ppo_actor import combat_active

    # Discard the leaf value entirely. Only host state and executed actions count.
    yield from lane.rollout(root, action, seed, horizon)
    game = lane.game
    state = game._state
    dead = game.phase == "game_over" and not state["victory"]
    player = state["player"]
    commands = game._game.history
    return dict(complete=not combat_active(game), phase=game.phase,
                dead=dead, win=bool(state.get("victory")), hp=0 if dead else player["hp"],
                potions=len(player.get("potions") or ()),
                used=sum(c.get("action") == "use_potion" for c in commands),
                decisions=len(commands))


def compare_actions(pair, current, seeds, simulate):
    """Choose arms before seeing returns. Share a trajectory for identical actions."""
    arms = dict(proposed=pair[0], original=pair[1])
    if current is not None:
        arms["current"] = current
    actions = list(dict.fromkeys(arms.values()))
    jobs = [(a, seed) for seed in seeds for a in actions]
    outcomes = simulate(jobs)
    if len(outcomes) != len(jobs) or not all(o["complete"] for o in outcomes):
        raise ValueError("An incomplete action comparison cannot be scored")
    return [{name: outcomes[offset + actions.index(a)] for name, a in arms.items()}
            for offset in range(0, len(outcomes), len(actions))]


def run(args):
    folder = args.folder.resolve()
    if folder.is_relative_to(MAIN.parent) or args.worlds < 1:
        raise ValueError("Choose a private directory and a positive number of world pairs")
    manifest = read(args.search / "manifest.json")
    path = args.checkpoint.resolve(strict=True)
    identity = setup(path, args.runtime)
    teacher_sha = digest(path)
    if not manifest["verify"] or canonical(identity["budget"]) != canonical(manifest["budget"]):
        raise ValueError("Engine, budget or checkpoint mismatch")
    first = 10
    if args.reassess:
        # A separate panel for evaluating the SAME recorded action pair
        # with a different continuation policy and a common newer host.
        original = read(args.reassess / "manifest.json")
        if (original["manifest"] != digest(args.search / "manifest.json")
                or original.get("reassessment") or original["first"] < 10):
            raise ValueError("Provide the original out-of-sample combat panel")
        first = original["first"] + original["worlds"]
        identity["reassessment"] = dict(original=digest(args.reassess / "manifest.json"),
                                        continuation_sha=teacher_sha, policy="ema", compare_current=True)
    elif teacher_sha != manifest["sha"] or any(identity[k] != manifest[k] for k in ("runtime", "actor")):
        raise ValueError("Engine or checkpoint mismatch")
    sources = {}
    for i in range(len(manifest["inputs"])):
        source = args.search / f"result-{i:04d}.json"
        data = read(source)
        if data["reason"] == "confirmed":
            label = args.search / f"target-{i:04d}.z"
            sources[i] = (source, label)
    if not sources:
        raise ValueError("No complete confirmed pairs")
    identity.update(sources={str(i): [digest(s), digest(t)] for i, (s, t) in sources.items()},
                    manifest=digest(args.search / "manifest.json"), worlds=args.worlds,
                    first=first, code=digest(Path(__file__)))
    if args.reassess and original["sources"] != identity["sources"]:
        raise ValueError("Reassessment changed the original actions")
    folder.mkdir(exist_ok=True, parents=True)
    config = folder / "manifest.json"
    if config.exists():
        if canonical(read(config)) != canonical(identity):
            raise ValueError("Different outcome study")
    elif any(folder.iterdir()):
        raise ValueError("Unrecognized output directory")
    else:
        write(config, identity)
    horizon = replace(budget(), rollout_turns=100, max_rollout_decisions=512)
    if not ready(folder, 6):
        return
    with TemporaryDirectory() as work, closing(pimc.Worker(path, budget(), Path(work), "below_normal")) as worker:
        for i, (source, label) in sources.items():
            dest = folder / source.name
            if dest.exists():
                continue
            if not ready(folder, 6):
                return
            record = read(source)
            target = read_slot(label)
            _, _, pair, _ = decode_target(target)
            file = args.inputs / record["source"]
            if (digest(file) != manifest["inputs"][file.name] or target["teacher_sha"] != manifest["sha"]
                    or pair != (record["winner"], record["baseline"])):
                raise ValueError("Unpaired action or changed input")
            job = read_slot(file)
            root = bind(worker, job)
            if (target["digest"] != job["digest"] or root.digest != record["search_digest"]
                    or target["row_digest"] != job["row_digest"]):
                raise ValueError("Changed public decision")
            current = None
            if args.reassess:
                (logits, _, _), = worker.inference.run([root.row])
                current = int(logits.argmax())
            seeds = [pimc.world_seed(horizon.experiment_salt, root.digest, w)
                     for w in range(first, first + args.worlds)]

            def simulate(jobs):
                return pimc.drive(worker.search_lanes(), jobs, worker.inference, worker.executor,
                                  lambda lane, a, seed: finish(lane, a, seed, root, horizon))

            games = compare_actions(pair, current, seeds, simulate)
            worker.profile.samples.clear()
            # Keep seed ownership out of model inputs. Cluster both roots from
            # one run together in the statistical analysis.
            seed = json.loads(checkpoint_body(job)["Save"])["rng"]["seed"]
            owner = hashlib.sha256(seed.encode()).hexdigest()
            entry = dict(owner=owner, digest=job["digest"], pairs=games)
            if args.reassess:
                entry.update(current=current)
            write(dest, entry)
            print(i, record["room"], sum(p["original"]["dead"] for p in games),
                  sum(p["proposed"]["dead"] for p in games), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("search", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, default=pimc.RUNTIME)
    cli.add_argument("--worlds", type=int, default=16)
    cli.add_argument("--reassess", type=Path, help="Original combat panel. Reuse its actions on new worlds")
    run(cli.parse_args())
