"""Rehearse the actor side of feedback on archived training boundaries, CPU only."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from expert_stream import FORMAT, package, publish, room_prefix
from policy_pilot import MAIN, digest, read, write


def snapshots(boundary):
    """Keep the live episode counters when replaying a mid-fight decision."""
    for actor in boundary["actors"]:
        for lane in actor["lanes"]:
            state = (lane or {}).get("ep", {})
            if state.get("replayed") or state.get("source", state.get("seed")) != state.get("seed"):
                continue
            snapshot = state.get("replay_candidate") or {}
            save = snapshot.get("game", {})
            fork = (lane or {}).get("fork")
            if not fork or "continue_save" not in save or fork["specification"] != save["specification"]:
                continue
            try:
                prefix = room_prefix(save, fork["history"])
            except ValueError:
                continue
            # Only the public root and the commands since the preceding map
            # are needed. Do not retain the 24-lane checkpoint in the queue.
            keys = ("history", "macro", "previous", "selected", "cursor")
            later = dict(save, commands=prefix, expected_digest=fork["expected_digest"],
                         **{key: lane[key] for key in keys})
            yield "current", state, later
            if len(prefix) > len(save["commands"]):
                entry = dict(state, steps=state["steps"] - len(prefix) + len(save["commands"]),
                             act=snapshot["act"], floors=snapshot["floors"], bosses=snapshot["bosses"],
                             act3_boss1_paid=snapshot["act3_boss1_paid"], act3_boss1_pending=False)
                yield "entry", entry, save


def build(folder, versions, *, boundaries=MAIN):
    from pimc_eval import build_clone_host, lower_priority
    from ppo_actor import Episode
    from rollout import Rollout, PATCH_RUNTIME, host, native, restore_game
    lower_priority()
    folder.mkdir(parents=True, exist_ok=False)
    stats, sources, seen, errors = Counter(), {}, set(), []
    with TemporaryDirectory() as work:
        helper = build_clone_host(Path(work), host, runtime=PATCH_RUNTIME)
        with ExitStack() as stack:
            game = None
            for v in versions:
                source = boundaries / f"boundary-{v}.json"
                sources[v] = digest(source)
                for kind, state, saved in snapshots(read(source)):
                    if (folder / "STOP").exists():
                        return
                    if saved["expected_digest"] in seen:
                        stats["duplicate"] += 1
                        continue
                    seen.add(saved["expected_digest"])
                    ep = Episode(state["seed"], None)
                    for key in ("steps", "act", "floors", "act1_name", "act3_boss1_paid", "act3_boss1_pending"):
                        setattr(ep, key, state[key])
                    ep.bosses = set(map(tuple, state["bosses"]))
                    for attempt in range(2):
                        if game is None:
                            host_dir = Path(work) / f"game-{stats['hosts']}"
                            game = stack.enter_context(closing(Rollout(host_dir, act_list="seeded",
                                                                       process_host=helper)))
                            stats["hosts"] += 1
                        try:
                            restore_game(game, deepcopy(saved))
                            if attempt:
                                stats["recovered"] += 1
                            break
                        except (native.NativeError, TimeoutError) as error:
                            # A timed-out process is closed by the native bridge.
                            # Give the same input one clean host. Never accept a
                            # divergent observation, or count a failure as a loss.
                            errors.append(dict(version=v, kind=kind, digest=saved["expected_digest"],
                                               attempt=attempt, error=str(error)[:240]))
                            stack.close()
                            game = None
                    else:
                        stats["restore_error"] += 1
                        # Keep a private local reproducer even if the original
                        # boundary is later pruned by checkpoint retention.
                        publish(folder / f"rejected-{v}-{saved['expected_digest']}.z",
                                dict(format=FORMAT, snapshot=saved))
                        continue
                    if game.phase != "combat_play":
                        stats["outside"] += 1
                        continue
                    _, row = game.features(include_teacher=False)
                    job = package(game, row, ep, saved, saved["commands"], v)
                    if job is None:
                        stats["ineligible"] += 1
                        continue
                    publish(folder / f"root-{v}-{kind}-{job['digest']}.z", job)
                    stats[kind] += 1
                print(v, stats, flush=True)
    write(folder / "sources.json", dict(sources=sources, stats=stats, errors=errors,
                                        runtime=digest(PATCH_RUNTIME / "runtime.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("versions", nargs="+", type=int)
    cli.add_argument("--boundaries", type=Path, default=MAIN, help="Directory holding the saved actor checkpoints")
    args = cli.parse_args()
    if args.folder.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private pilot directory")
    build(args.folder, args.versions, boundaries=args.boundaries)
