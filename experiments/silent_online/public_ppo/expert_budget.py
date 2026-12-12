"""Compare PIMC proposal budgets for the teacher without training or choosing live moves."""

import argparse
from contextlib import closing
from copy import copy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from math import fsum
from statistics import fmean
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_outcomes import finish
from expert_search import WIDER_SCHEDULE, bind, budget, confirmation, setup
from expert_stream import canonical, checkpoint_body, read_slot
from pimc_budget_probe import Panel
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


# No general gameplay setting changes. The extra rounds here are only for
# selecting a challenger. Every proposal gets the same independent verification.
SCHEDULES = {"standard": ((4, 2),), "short": ((4, 1),), "wide": ((8, 1),),
             "halving": ((8, 1), (4, 1), (2, 2))}
VARIANTS = {"standard": ((4, 2),), "short": ((4, 1),), "six": WIDER_SCHEDULE, "wide": ((8, 1),),
            "variants4": ((4, 1),), "variants6": ((6, 1),), "variants8": ((8, 1),)}
DEPTHS = {"standard": ((4, 2),), "six": WIDER_SCHEDULE, "deep": WIDER_SCHEDULE, "both": WIDER_SCHEDULE}
CONFIRM = (4, 5, 6, 7)
TEACHER_CONFIRM = (2, 3, 4, 5)
DEEP_TURNS = 4
HOLDOUT = "S13-feedback-budget-outcome-1"


def variant_order(root, probabilities, ranked):
    """Spend the first slots on different cards before trying other targets.

    Rank public variants by total policy mass. Preserve the actual top action,
    and all individual targets and copies. This ordering is for proposing a
    challenger only. It never asserts two host transitions are equivalent.
    """
    hand = {c["index"]: c for c in root.public["hand"]}
    potions = {c["index"]: c for c in root.public["player"].get("potions") or ()}
    groups = {}
    for i in ranked:
        action = root.actions[i]
        if action.kind == "play_card":
            group = action.kind, canonical(v.card_variant(hand[action.args["card_index"]]))
        elif action.kind == "use_potion":
            group = action.kind, canonical(v.card_variant(potions[action.args["potion_index"]]))
        else:
            group = action.kind, i
        groups.setdefault(group, []).append(i)
    representatives = sorted(groups.values(), key=lambda ids: -fsum(probabilities[i] for i in ids))
    # A target omitted in the first pass may still be tactically different.
    return list(dict.fromkeys([ranked[0], *(ids[0] for ids in representatives), *ranked]))


def proposals(panel, probs, top, *, variants=False, depths=False):
    if variants and depths:
        raise ValueError("Choose only one experiment")
    ranked = sorted(range(len(probs)), key=lambda a: -probs[a])
    diverse = variant_order(panel.root, probs, ranked) if variants and panel.root.stage != "act3_boss2" else ranked
    base = replace(panel.worker.budget, halving_schedule=SCHEDULES["standard"])
    if not base.greedy or not base.stream_lanes or base.beam_depth or base.close_gap:
        raise ValueError("Use direct greedy proposals with disjoint fixed horizons")
    screens = {}
    schedules = DEPTHS if depths else VARIANTS if variants else SCHEDULES
    for name, schedule in schedules.items():
        if depths and name in ("deep", "both"):
            screens[name] = screens["six"].copy()
            continue
        settings = v.StageBudget(**asdict(base), nonfinal_schedule=schedule).at_stage(panel.root.stage)
        worlds = sum(n for _, n in settings.halving_schedule)
        if worlds > min(TEACHER_CONFIRM if depths else CONFIRM):
            raise ValueError("Proposal touched the confirmation worlds")
        order = diverse if name.startswith("variants") else ranked
        row = panel.select(order, top, settings)
        if variants or depths:
            row["proposed"] = order[:settings.halving_schedule[0][0]]
        candidate = row["action"]
        row.update(candidate=candidate, action=top)
        if candidate != top:
            if probs[candidate] <= 0 or panel.root.row[2][candidate] <= -1e6:
                row["reason"] = "unsupported"
            else:
                def score(a, i):
                    seed = v.world_seed(base.experiment_salt, panel.root.digest, i)
                    return panel.table[a, seed, base.rollout_turns, base.max_rollout_decisions]["score"]
                row["screen"] = fmean(score(candidate, i) - score(top, i) for i in range(worlds))
                if row["screen"] < base.min_switch_gain:
                    raise ValueError("Mismatched paired proposal")
        screens[name] = row
    return screens


def verify(panel, screens, top, *, indices=CONFIRM, turns=None):
    challengers = sorted({row["candidate"] for row in screens.values() if "screen" in row})
    if not challengers:
        return
    cfg, root = panel.worker.budget, panel.root
    if turns is not None:
        cfg = replace(cfg, rollout_turns=turns)
    seeds = [v.world_seed(cfg.experiment_salt, root.digest, i) for i in indices]
    if not {s for _, s, *_ in panel.table}.isdisjoint(seeds) or len(set(seeds)) != 4:
        raise ValueError("Need independent confirmation worlds")
    panel.prefixes = {}
    jobs = [(a, s) for s in seeds for a in (top, *challengers)]
    data = dict(zip(jobs, panel.simulate(jobs, cfg), strict=True))
    for row in screens.values():
        if "screen" not in row:
            continue
        a = row["candidate"]
        delta = [data[a, s]["score"] - data[top, s]["score"] for s in seeds]
        result = confirmation(a, top, row["screen"], delta, cfg.min_switch_gain)
        row.update(reason=result["reason"], margin=result["margin"])
        row["jobs"] += 2 * len(seeds)
        row["steps"] += sum(data[k, s]["steps"] for s in seeds for k in (a, top))
        if result["reason"] == "confirmed":
            row["action"] = a


def verify_depths(panel, screens, top):
    """Keep the same four worlds across horizons, independent of proposal and fight outcomes."""
    short, deep = screens["six"], screens["deep"]
    if short != deep or short != screens["both"] or panel.worker.budget.rollout_turns != 2:
        raise ValueError("Require one frozen proposal and a two-turn baseline")
    if panel.root.stage == "act3_boss2":
        verify(panel, screens, top, indices=TEACHER_CONFIRM)
        return
    first = {k: screens[k] for k in ("standard", "six")}
    verify(panel, first, top, indices=TEACHER_CONFIRM)
    if "screen" not in deep:
        return
    # Measure long confirmation even if the two-turn check rejected the pair.
    # An agreement-only teacher pays the second cost only if the first passed.
    before = deep.copy()
    verify(panel, {"deep": deep}, top, indices=TEACHER_CONFIRM, turns=DEEP_TURNS)
    both = screens["both"]
    both.update(short)
    if short["reason"] == "confirmed":
        both.update(deep)
        for key in ("jobs", "steps"):
            both[key] += short[key] - before[key]


def complete_fight(lane, action, seed, root, horizon):
    """Keep the original run cap. If censored, also measure a combat-only continuation."""
    from ppo_actor import MAX_EPISODE
    result = yield from finish(lane, action, seed, root, horizon)
    if result["complete"]:
        return dict(result, censored=False)
    if MAX_EPISODE - root.episode.steps > horizon.max_rollout_decisions:
        raise ValueError("Unresolved fight before the episode cap")
    # The exact same world and move, with a fresh step counter ONLY in the
    # held-out check. Never credit this result as an in-budget clear.
    ep = copy(root.episode)
    ep.steps = 0
    continued = yield from finish(lane, action, seed, replace(root, episode=ep), horizon)
    if not continued["complete"]:
        raise ValueError("Unresolved fight on a fresh combat counter")
    return dict(continued, censored=True)


def evaluate(worker, root, screens, top, worlds):
    """Charge each schedule its own search work. Play each distinct decision only once."""
    actions = sorted({top} | {r["action"] for r in screens.values()})
    if len(actions) == 1:
        return {}
    seeds = [v.world_seed(HOLDOUT, root.digest, i) for i in range(worlds)]
    discovery = {v.world_seed(worker.budget.experiment_salt, root.digest, i) for i in range(max(CONFIRM)+1)}
    if len(set(seeds)) != worlds or not discovery.isdisjoint(seeds):
        raise ValueError("Holdout world collision")
    horizon = replace(worker.budget, rollout_turns=100, max_rollout_decisions=512)
    jobs = [(a, s) for s in seeds for a in actions]
    rows = v.drive(worker.search_lanes(), jobs, worker.inference, worker.executor,
                   lambda lane, a, seed: complete_fight(lane, a, seed, root, horizon))
    outcomes = {str(a): [] for a in actions}
    for (a, _), row in zip(jobs, rows, strict=True):
        if not row["complete"]:
            raise ValueError("Cannot score unresolved combat")
        outcomes[str(a)].append({k: row[k] for k in ("dead", "hp", "used", "decisions", "censored")})
    return outcomes


def compare(worker, job, worlds, *, variants=False, depths=False):
    from ppo_actor import distribution
    root = bind(worker, job)
    (logits, _, _), = worker.inference.run([root.row])
    probs = distribution(logits)
    top = int(logits.argmax())
    seed = json.loads(checkpoint_body(job)["Save"])["rng"]["seed"]
    row = dict(digest=job["digest"], owner=hashlib.sha256(seed.encode()).hexdigest(),
               stage=root.stage, top=top, room=root.observation["context"]["room_type"],
               steps=root.episode.steps, moves=len(probs),
               eligible=bool(v.eligible(worker.lanes[0].game, probs, worker.budget)))
    if row["eligible"]:
        panel = Panel(worker, root)
        choices = proposals(panel, probs, top, variants=variants, depths=depths)
        if variants or depths:
            row["probabilities"] = probs.tolist()
        if depths:
            verify_depths(panel, choices, top)
        else:
            verify(panel, choices, top)
        row.update(choices=choices, outcomes=evaluate(worker, root, choices, top, worlds))
    return row


def run(args):
    folder, source = args.folder.resolve(), args.inputs.resolve()
    if folder.is_relative_to(MAIN.parent) or folder == source or args.worlds < 1:
        raise ValueError("Choose a private destination and a positive number of world pairs")
    ck = args.checkpoint.resolve(strict=True)
    identity = setup(ck, args.runtime)
    files = sorted(source.glob("root-*.z"), key=lambda f: hashlib.sha256(f.name.encode()).digest())
    if not files:
        raise ValueError("Missing frozen inputs")
    if read(args.runtime / "runtime.json").get("settled_combat") != 1:
        raise ValueError("Use a PIMC host with verified revival handling")
    schedules = DEPTHS if args.depths else VARIANTS if args.variants else SCHEDULES
    identity.update(schedules=schedules, sha=digest(ck), worlds=args.worlds, holdout=HOLDOUT,
                    confirm=TEACHER_CONFIRM if args.depths else CONFIRM,
                    files={f.name: digest(f) for f in files}, sources=digest(source / "sources.json"))
    if args.depths:
        identity["deep_turns"] = DEEP_TURNS
    for name in ("expert_outcomes.py", "expert_budget.py", "pimc_budget_probe.py"):
        identity["source"][name] = digest(Path(__file__).with_name(name))
    folder.mkdir(exist_ok=True, parents=True)
    cfg = folder / "manifest.json"
    if cfg.is_file():
        if canonical(read(cfg)) != canonical(identity):
            raise ValueError("Interrupted run had different settings or inputs")
    elif any(folder.iterdir()):
        raise ValueError("Use an empty directory")
    else:
        write(cfg, identity)
    if not ready(folder, args.min_gib):
        return
    from rollout import native
    with TemporaryDirectory() as work, closing(v.Worker(ck, budget(), Path(work), "below_normal")) as worker:
        for i, f in enumerate(files):
            result = folder / f"result-{i:04d}.json"
            if result.is_file():
                continue
            if not ready(folder, args.min_gib):
                return
            job = read_slot(f)
            if identity["files"][f.name] != digest(f):
                raise ValueError("Changed source after launch")
            for attempt in range(2):
                try:
                    row = compare(worker, job, args.worlds, variants=args.variants, depths=args.depths)
                    break
                except (native.NativeError, TimeoutError) as error:
                    worker.close_lanes()
                    print("Host error", i, attempt, str(error)[:160], flush=True)
                    if attempt:
                        row = dict(digest=job["digest"], error=str(error)[:180])
            worker.profile.samples.clear()
            write(result, dict(row, file=f.name, retries=attempt))
            if i % 10 == 0:
                print(i, "of", len(files), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, default=v.RUNTIME)
    cli.add_argument("--worlds", type=int, default=16)
    experiment = cli.add_mutually_exclusive_group()
    experiment.add_argument("--variants", action="store_true", help="Compare candidate ordering at widths 4, 6 and 8")
    experiment.add_argument("--depths", action="store_true", help="Compare two and four turns on the teacher's worlds")
    cli.add_argument("--min-gib", type=float, default=6.)
    run(cli.parse_args())
