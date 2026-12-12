"""Use the existing PIMC worker to propose and independently confirm policy corrections."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

from decision_panel import ready
from expert_stream import canonical, checkpoint_body, encode_target, publish, read_slot, row_digest
import pimc_v2 as pimc
from policy_pilot import MAIN, digest, read, write


DEFAULT_PROPOSAL = "4x2"
WIDER_PROPOSAL = "6x1"
WIDER_SCHEDULE = ((6, 1),)
PROPOSALS = (DEFAULT_PROPOSAL, WIDER_PROPOSAL)


def budget():
    # Keep the second round on exactly the same horizon. Use the inference
    # path selected by the PIMC implementation for a single streaming worker.
    return pimc.Budget(acts=(1, 2, 3), rooms=("Monster", "Elite", "Boss"), lanes=1,
                       batch_size=pimc.inference_batch_size(13, 1, True), close_gap=0.,
                       halving_schedule=((4, 2), (2, 4)), min_switch_gain=.005,
                       extra_worlds=0, boss_extra_turns=0, greedy=True, rollout_turns=2,
                       experiment_salt="S13-feedback-1", gamma=1.)


def deltas(stage, indices, baseline):
    if stage["extra_turns"] != 0 or stage["world_indices"] != list(indices):
        raise ValueError("Overlapping search stages or mismatched horizons")
    values = {int(k): d for k, d in stage["paired_deltas"].items()}
    actions = stage["candidates"]
    if (len(set(actions)) != len(actions) or baseline not in actions
            or not values or set(actions) - {baseline} != values.keys()
            or any(len(d) != len(indices) or not all(map(math.isfinite, d)) for d in values.values())):
        raise ValueError("Incomplete paired returns")
    return values


def proposal_budget(base, stage, proposal):
    """Keep the original screen at Boss 2 and the same independent verification everywhere."""
    first = replace(base, halving_schedule=base.halving_schedule[:1])
    if proposal == DEFAULT_PROPOSAL:
        return first
    if proposal != WIDER_PROPOSAL:
        raise ValueError("Unknown proposal budget")
    return pimc.StageBudget(**asdict(first), nonfinal_schedule=WIDER_SCHEDULE).at_stage(stage)


def challenger_from(first, baseline, worlds=2):
    if worlds not in (1, 2):
        raise ValueError("Proposal must not consume confirmation worlds 2 through 5")
    pilot = deltas(first, range(worlds), baseline)
    challenger = max((i for i in first["candidates"] if i != baseline), key=lambda k: fmean(pilot[k]))
    return challenger, fmean(pilot[challenger])


def confirm(rounds, baseline, threshold, *, worlds=2):
    """Freeze the challenger before examining the four confirmation worlds."""
    first, second = rounds
    challenger, screen = challenger_from(first, baseline, worlds)
    matched = deltas(second, range(2, 6), baseline)[challenger]
    return confirmation(challenger, baseline, screen, matched, threshold)


def confirmation(challenger, baseline, screen, matched, threshold):
    if len(matched) != 4 or baseline == challenger or not all(map(math.isfinite, [screen, *matched])):
        raise ValueError("Confirm one locked pair on four fresh worlds")
    gain = fmean(matched)
    se = stdev(matched) / len(matched)**.5
    margin = gain - se  # conservative shrinkage heuristic, not a significance test
    reason = ("screen" if screen < threshold else "reversed" if gain <= 0 else
              "weak" if margin < threshold else "confirmed")
    return dict(reason=reason, winner=challenger, baseline=baseline, screen=screen,
                gain=gain, se=se, margin=margin, worlds=matched)


def search_observation(state):
    # TrainingSupport.cs suppresses exactly these auxiliary labels when
    # STS2_PIMC_V2=1. Keep all other fields. Verify the policy bytes again
    # after removing the labels, before using an engine or accepting a target.
    player = state["player"].copy()
    player.pop("schema12_enemy_hp_loss", None)
    player.pop("schema12_end_combat_hp", None)
    return dict(state, player=player)


def bind(worker, job):
    """Re-encode the public state and check the actor's menu and every input byte."""
    from ppo_actor import Episode
    from numeric import public_board
    from rollout import MELTED_TURN_RELICS, PATCH_RUNTIME

    checkpoint = checkpoint_body(job, runtime=PATCH_RUNTIME, counter_ids=MELTED_TURN_RELICS)
    lane = worker.search_lanes()[0]
    game = lane.game
    board = public_board(job["observation"])
    if hashlib.sha256(canonical([board, job["actions"], job["memory"]])).hexdigest() != job["digest"]:
        raise ValueError("Public root digest changed")
    pimc.install(game, search_observation(job["observation"]), job["memory"])
    _, row = game.features(include_teacher=False)
    pimc.public_draw_count(game._public_input)
    if (game.phase != "combat_play" or not row[0][0]
            or (game._state.get("act1_search_support") or {}).get("draw_knowledge_risks")
            or row_digest(row) != job["row_digest"]
            or canonical(pimc.actions_signature(game._pending[1])) != canonical(job["actions"])):
        raise ValueError("Public decision or legal action order changed")
    ep = Episode("FEEDBACK", None)
    ep.__dict__.update(job["episode"])
    ep.bosses = set(map(tuple, ep.bosses))
    path = worker.directory / "map.json"
    root = pimc.Root.capture(game, row, ep, path, job["prefix"])
    if (canonical(root.public) != canonical(search_observation(board))
            or not pimc.same_memory(root.memory, job["memory"])):
        raise ValueError("Public memory changed during re-encoding")
    path.write_bytes(canonical(checkpoint))
    return root


def paired_worlds(worker, root, winner, baseline, indices):
    actions = winner, baseline
    jobs = [(a, pimc.world_seed(worker.budget.experiment_salt, root.digest, i))
            for i in indices for a in actions]
    prefixes = {}
    scores = pimc.drive(worker.search_lanes(), jobs, worker.inference, worker.executor,
                        lambda lane, a, seed: lane.rollout(root, a, seed, worker.budget, prefixes=prefixes))
    return [s - b for s, b in zip(scores[::2], scores[1::2], strict=True)]


def teach(worker, job, teacher, teacher_sha, *, verify=False, prune=False, proposal=DEFAULT_PROPOSAL):
    from ppo_actor import distribution

    if proposal not in PROPOSALS or (not prune and proposal != DEFAULT_PROPOSAL):
        raise ValueError("Alternative proposals require a pruned teacher")
    root = bind(worker, job)
    (logits, value, _), = worker.inference.run([root.row])
    probs = distribution(logits)
    baseline = int(logits.argmax())
    context = root.observation["context"]
    stats = dict(digest=job["digest"], search_digest=root.digest, generation=job["generation"], teacher=teacher,
                 act=context["act"], room=context["room_type"], stage=root.stage,
                 p1=float(probs[baseline]), choices=len(probs))
    if not pimc.eligible(worker.lanes[0].game, probs, worker.budget):
        return dict(stats, reason="ineligible"), None
    settings = worker.budget
    if prune:
        settings = proposal_budget(settings, root.stage, proposal)
    worlds = settings.halving_schedule[0][1]
    _, _, rounds, _ = pimc.search(root, probs, value, settings, worker.search_lanes(),
                                   worker.inference, worker.executor, worker.profile, baseline=baseline)
    if prune:
        # A teacher that freezes a single challenger can only use that pair.
        # Leave ordinary PIMC and its full set of finalists untouched.
        first, = rounds
        winner, screen = challenger_from(first, baseline, worlds)
        if screen < settings.min_switch_gain:
            return dict(stats, reason="screen", winner=winner, baseline=baseline, screen=screen,
                        trees=worlds * len(first["candidates"])), None
        indices = list(range(2, 6))
        scores = paired_worlds(worker, root, winner, baseline, indices)
        rounds.append(dict(candidates=[winner, baseline], world_indices=indices, extra_turns=0,
                           paired_deltas={winner: scores}))
    pair = confirm(rounds, baseline, worker.budget.min_switch_gain, worlds=worlds)
    stats.update(pair)
    stats["trees"] = sum(len(r["candidates"]) * len(r["world_indices"]) for r in rounds)
    if pair["reason"] != "confirmed":
        return stats, None
    if probs[pair["winner"]] <= 0 or root.row[2][pair["winner"]] <= -1e6:
        return dict(stats, reason="unsupported"), None
    target = encode_target(job, root.row, probs, pair, teacher, teacher_sha)
    if verify:
        # Third set for diagnostics only. It never affects target selection.
        stats["unseen"] = paired_worlds(worker, root, pair["winner"], baseline, range(6, 10))
    return stats, target


def compatible_options(options):
    # A combat question ends before the next campfire. No other change to
    # model inputs or legal actions has been verified against archived roots.
    return not options or options == {"commit_smith": True}


def setup(checkpoint, runtime):
    from policy_options import ACTIVE
    if not compatible_options(ACTIVE):
        raise ValueError("Feedback requires standard inputs with only the optional commit_smith menu")
    schema, dll = pimc.configure_runtime(checkpoint, runtime)
    if schema != 13 or pimc.checkpoint_gamma(checkpoint, schema) != 1.:
        raise ValueError("Feedback requires a Schema 13 policy with gamma 1")
    identity = dict(runtime=digest(runtime / "runtime.json"), actor=digest(dll), budget=asdict(budget()),
                    source={f: digest(Path(__file__).with_name(f))
                            for f in ("expert_search.py", "expert_stream.py", "pimc_v2.py")})
    # Beyond combat, expert_continuation must also pin which menu it plays.
    # Preserve the shape of the original manifests for archived controls.
    if ACTIVE:
        identity["policy_options"] = dict(ACTIVE)
    return identity


def rehearsal(args):
    folder = args.folder.resolve()
    if folder.is_relative_to(MAIN.parent):
        raise ValueError("Choose a private directory")
    path = args.checkpoint.resolve(strict=True)
    manifest = setup(path, args.runtime)
    files = sorted(args.inputs.glob("root-*.z"), key=lambda f: hashlib.sha256(f.name.encode()).digest())
    files = files[:args.limit]
    if not files:
        raise ValueError("No frozen inputs")
    teacher = int(path.stem.removeprefix("v"))
    sha = digest(path)
    manifest.update(teacher=teacher, sha=sha, verify=args.verify, restore_only=args.restore_only, prune=args.prune,
                    inputs={f.name: digest(f) for f in files})
    if args.proposal != DEFAULT_PROPOSAL:
        if not args.prune or args.restore_only:
            raise ValueError("Use --prune with the alternative proposal")
        manifest.update(proposal=args.proposal)
    folder.mkdir(exist_ok=True, parents=True)
    cfg = folder / "manifest.json"
    if cfg.exists():
        if canonical(read(cfg)) != canonical(manifest):
            raise ValueError("Use a new folder for a different protocol")
    elif any(folder.iterdir()):
        raise ValueError("Unrecognized output directory")
    else:
        write(cfg, manifest)
    if not ready(folder, 6):
        return
    counts = Counter()
    from rollout import native
    with TemporaryDirectory() as work, closing(pimc.Worker(path, budget(), Path(work), "below_normal")) as worker:
        for i, file in enumerate(files):
            if not ready(folder, 6):
                return
            dest = folder / f"result-{i:04d}.json"
            if dest.exists():
                counts[read(dest)["reason"]] += 1
                continue
            job = read_slot(file)
            start = perf_counter()
            try:
                if args.restore_only:
                    root = bind(worker, job)
                    lane = worker.search_lanes()[0]
                    # Check both the full root definition and the compact
                    # acknowledgement on a second independent world.
                    for world in range(2):
                        lane.restore(root, seed=pimc.world_seed(worker.budget.experiment_salt, root.digest, world))
                    stats = dict(digest=job["digest"], reason="restored")
                    target = None
                else:
                    stats, target = teach(worker, job, teacher, sha, verify=args.verify, prune=args.prune,
                                          proposal=args.proposal)
            except (native.NativeError, TimeoutError, json.JSONDecodeError) as error:
                stats = dict(digest=job["digest"], reason="clone_error", error=str(error)[:350])
                target = None
                if worker.lanes and worker.lanes[0].game._game.closed:
                    worker.close_lanes()
            if target:
                publish(folder / f"target-{i:04d}.z", target)
            stats.update(seconds=perf_counter() - start, source=file.name)
            write(dest, stats)
            counts[stats["reason"]] += 1
            if not args.restore_only or stats["reason"] != "restored" or (i + 1) % 50 == 0:
                print(i, stats["reason"], round(stats["seconds"], 2), counts, flush=True)
    write(folder / "counts.json", counts)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, default=pimc.RUNTIME)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--prune", action="store_true", help="Confirm just the selected pair after a positive screen")
    cli.add_argument("--proposal", choices=PROPOSALS, default=DEFAULT_PROPOSAL)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--restore-only", action="store_true")
    rehearsal(cli.parse_args())
