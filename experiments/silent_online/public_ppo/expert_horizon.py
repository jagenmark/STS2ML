"""Audit one frozen teacher correction against fresh worlds and a longer decision horizon.

Selection happens in expert_budget, never on this set of worlds. The unit here
is a *world conditional on this root*. Do not pool these as independent runs.
"""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_outcomes import finish
from expert_report import effect
from expert_search import PROPOSALS, bind, budget, setup, teach
from expert_stream import canonical, read_slot
from pimc_budget_probe import Panel
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


SALT = "S13-feedback-horizon-1"
REPEAT_SALT = "S13-feedback-robustness-1"


def audit(worker, root, actions, seeds, turns):
    """Use a separate search prefix cache at each depth. Always replay the entire fight."""
    jobs = [(a, seed) for seed in seeds for a in actions]
    rows = [dict() for _ in jobs]
    for depth in turns:
        cfg = replace(worker.budget, rollout_turns=depth)
        estimates = Panel(worker, root).simulate(jobs, cfg)
        for row, estimate in zip(rows, estimates, strict=True):
            row[str(depth)] = {k: estimate[k] for k in ("score", "steps", "resolved")}
    final = replace(worker.budget, rollout_turns=100, max_rollout_decisions=512)
    games = v.drive(worker.search_lanes(), jobs, worker.inference, worker.executor,
                    lambda lane, a, seed: finish(lane, a, seed, root, final))
    for row, game in zip(rows, games, strict=True):
        if not game["complete"]:
            raise ValueError("Incomplete continuation, do not count as a loss")
        row["fight"] = {k: game[k] for k in ("dead", "hp", "used", "decisions")}
    return [{str(a): rows[offset + i] for i, a in enumerate(actions)}
            for offset in range(0, len(rows), len(actions))]


def summary(rows, actions, winner, turns):
    if (not rows or len(set(actions)) != len(actions) or winner not in actions
            or any(set(row) != set(map(str, actions)) for row in rows)):
        raise ValueError("Require one complete paired outcome per action and world")
    totals, contrasts = {}, {}
    for a in map(str, actions):
        group = [r[a]["fight"] for r in rows]
        totals[a] = dict(alive=sum(not r["dead"] for r in group),
                         **{k: sum(r[k] for r in group) for k in ("hp", "used", "decisions")})
        if a == str(winner):
            continue
        paired = [(r[str(winner)], r[a]) for r in rows]
        delta = {str(t): effect([x[str(t)]["score"] - y[str(t)]["score"] for x, y in paired])
                 for t in turns}
        fights = [(x["fight"], y["fight"]) for x, y in paired]
        contrasts[a] = dict(score=delta, survival=effect([int(y["dead"]) - int(x["dead"]) for x, y in fights]),
                            hp=effect([x["hp"] - y["hp"] for x, y in fights]),
                            potions=effect([x["used"] - y["used"] for x, y in fights]))
    return dict(totals=totals, winner_vs=contrasts)


def world_ids(manifest, cfg, root):
    seeds = [v.world_seed(SALT, root.digest, i) for i in range(cfg["worlds"])]
    old = {v.world_seed(manifest["holdout"], root.digest, i) for i in range(manifest["worlds"])}
    count = max(max(manifest["confirm"]) + 1, 6 if cfg.get("repeat_search") else 0)
    old.update(v.world_seed(manifest["budget"]["experiment_salt"], root.digest, i) for i in range(count))
    if len(set(seeds)) != len(seeds) or not old.isdisjoint(seeds):
        raise ValueError("World IDs must be disjoint")
    if repeats := cfg.get("repeat_search", 0):
        used = old | set(seeds)
        for trial in range(repeats):
            # Use disjoint worlds to screen and confirm. Both methods see the
            # same worlds in a trial and neither sees a holdout outcome.
            salt = f"{REPEAT_SALT}/{trial}"
            extra = {v.world_seed(salt, root.digest, i) for i in range(6)}
            if len(extra) != 6 or not used.isdisjoint(extra):
                raise ValueError("Search repetitions overlap an earlier world")
            used.update(extra)
    return seeds


def repeat_teacher(worker, job, root, cfg, folder, min_gib):
    """Re-run the actual teacher. Keep the original salt outside the fresh estimates."""
    base = worker.budget
    identity = hashlib.sha256(canonical(cfg)).hexdigest()
    trace = folder / "teacher.json"
    traces = {proposal: [] for proposal in PROPOSALS}
    if trace.is_file():
        saved = read(trace)
        if saved["settings"] != identity or saved["trials"].keys() != traces.keys():
            raise ValueError("Search repetitions belong to another experiment")
        traces = saved["trials"]
    lengths = {len(rows) for rows in traces.values()}
    if len(lengths) != 1 or max(lengths) > cfg["repeat_search"] + 1:
        raise ValueError("Unpaired search repetitions")
    top = cfg["policies"]["continuation"]["top"]
    try:
        for i in range(lengths.pop() - 1, cfg["repeat_search"]):
            if not ready(folder, min_gib):
                return None
            salt = base.experiment_salt if i < 0 else f"{REPEAT_SALT}/{i}"
            worker.budget = replace(base, experiment_salt=salt)
            for proposal in PROPOSALS:
                # Never publish these answers to a learner. They are conditional
                # on an archived decision selected for a diagnostic comparison.
                result, target = teach(worker, job, cfg["version"], cfg["continuation"],
                                       prune=True, proposal=proposal)
                if (result["search_digest"] != root.digest or result.get("baseline", top) != top
                        or (target is not None) != (result["reason"] == "confirmed")):
                    raise ValueError("Teacher did not reproduce the public root and baseline")
                traces[proposal].append({k: result[k] for k in ("reason", "winner", "screen", "margin")
                                         if k in result})
                worker.profile.samples.clear()
            write(trace, dict(settings=identity, trials=traces))
    finally:
        worker.budget = base
    return traces


def search_summary(traces, count, actions, choices):
    """Lock all distinct recommendations before inspecting any fight outcomes."""
    report = {}
    for mode in PROPOSALS:
        reference, *fresh = traces[mode]
        if len(fresh) != count:
            raise ValueError("Incomplete teacher repetitions")
        for row in traces[mode]:
            if row["reason"] not in {"confirmed", "reversed", "weak", "screen", "ineligible", "unsupported"}:
                raise ValueError("Invalid teacher reason")
            if row["reason"] != "ineligible" and (
                    type(row.get("winner")) is not int or not 0 <= row["winner"] < choices):
                raise ValueError("Invalid teacher action")
            if row["reason"] == "confirmed" and row["winner"] not in actions:
                actions.append(row["winner"])
        report[mode] = dict(reference=reference,
                            reasons=dict(Counter(r["reason"] for r in fresh)),
                            challengers=dict(Counter(str(r["winner"]) for r in fresh if "winner" in r)),
                            confirmed=dict(Counter(str(r["winner"]) for r in fresh if r["reason"] == "confirmed")))
    return report


def advice_effect(confirmed, totals, baseline, count, worlds):
    """Conditional mean if we followed every confirmed recommendation once.

    All abstentions retain the current EMA action. The same holdouts are
    reused across search draws, so count * worlds is not a sample size.
    """
    top = totals[str(baseline)]
    if sum(confirmed.values()) > count or str(baseline) in confirmed:
        raise ValueError("Invalid recommendation counts")
    return {k: sum(n * (totals[a][k] - top[k]) for a, n in confirmed.items()) / count / worlds
            for k in ("alive", "hp", "used")}


def compare_policies(winner, top, original, current, student):
    """Keep the original pair even if both newer policies prefer another action."""
    import numpy as np

    n = len(original)
    if (not 0 <= top < n or not 0 <= winner < n or winner == top
            or any(p.shape != (n,) or not np.isfinite(p).all() or p.min() < 0 or not np.isclose(p.sum(), 1.)
                   for p in (original, current, student))):
        raise ValueError("Incompatible probability vectors")
    if int(original.argmax()) != top:
        raise ValueError("The frozen teacher no longer reproduces its original action")
    actions = [winner, top]
    stats = {}
    for label, p in (("original", original), ("continuation", current), ("raw", student)):
        rank = sorted(range(n), key=lambda a: -p[a])
        stats[label] = dict(top=rank[0], advice_rank=rank.index(winner) + 1,
                            advice_probability=float(p[winner]), original_probability=float(p[top]))
        if rank[0] not in actions:
            actions.append(rank[0])
    return actions, stats


def run(args):
    folder, source = args.folder.resolve(), args.study.resolve()
    if folder.is_relative_to(MAIN.parent) or folder == source or folder == args.inputs.resolve():
        raise ValueError("Use a private report folder")
    src = source / f"result-{args.index:04d}.json"
    manifest, result = read(source / "manifest.json"), read(src)
    choice = result["choices"][args.arm]
    top, winner = result["top"], choice["action"]
    path = args.inputs / result["file"]
    job = read_slot(path)
    ck = args.checkpoint.resolve()
    if (digest(ck) != manifest["sha"] or choice["reason"] != "confirmed" or winner == top
            or job["digest"] != result["digest"] or manifest["files"][path.name] != digest(path)
            or read(args.runtime / "runtime.json").get("settled_map_entry") != 1):
        raise ValueError("Use a checked source pair, frozen weights and a settled PIMC host")
    follow = args.continuation.resolve() if args.continuation else ck
    cfg = setup(follow, args.runtime)
    if canonical(cfg["budget"]) != canonical(manifest["budget"]):
        raise ValueError("Incompatible teacher settings")
    cfg.update(source_study=digest(source / "manifest.json"), original=digest(src),
               checkpoint=manifest["sha"], continuation=digest(follow), code=digest(Path(__file__)), index=args.index,
               arm=args.arm, salt=SALT, turns=args.turns, worlds=args.worlds)
    for name in ("expert_outcomes.py", "pimc_budget_probe.py", "ppo_actor.py", "rollout.py", "schema13_features.py"):
        cfg["source"][name] = digest(Path(__file__).with_name(name))
    from ppo_actor import distribution, evaluation_weights, infer_np

    if not ready(folder, args.min_gib):
        return
    with TemporaryDirectory() as work, closing(v.Worker(follow, budget(), Path(work), "below_normal")) as worker:
        root = bind(worker, job)
        n = len(job["actions"])
        student = distribution(infer_np(evaluation_weights(follow, "raw"), [root.row])[0, :n])
        original = distribution(infer_np(evaluation_weights(ck, "ema"), [root.row])[0, :n])
        (logits, _, _), = worker.inference.run([root.row])
        current = distribution(logits)
        if follow == ck and not (current == original).all():
            raise ValueError("EMA actor disagrees with the search worker")
        actions, policies = compare_policies(winner, top, original, current, student)
        if args.repeat_search:
            if not follow.stem.startswith("v") or not follow.stem[1:].isdigit():
                raise ValueError("Use a versioned teacher checkpoint for search repetitions")
            cfg.update(repeat_search=args.repeat_search, version=int(follow.stem[1:]), repeat_salt=REPEAT_SALT)
        cfg.update(top=top, winner=winner, student=policies["raw"]["top"], policies=policies,
                   root=root.digest, actions={str(i): job["actions"][i] for i in actions})
        folder.mkdir(parents=True, exist_ok=True)
        fp = folder / "manifest.json"
        if fp.is_file():
            if canonical(read(fp)) != canonical(cfg):
                raise ValueError("Resume requires identical sources")
        elif any(folder.iterdir()):
            raise ValueError("Use a new report directory")
        else:
            write(fp, cfg)
        seeds = world_ids(manifest, cfg, root)
        extra = {}
        if args.repeat_search:
            data = repeat_teacher(worker, job, root, cfg, folder, args.min_gib)
            if data is None:
                return
            extra["teacher"] = search_summary(data, args.repeat_search, actions, n)
            extra["trace"] = digest(folder / "teacher.json")
            extra["audited_actions"] = {str(i): job["actions"][i] for i in actions}
        rows = []
        for offset in range(0, len(seeds), 8):
            f = folder / f"batch-{offset:04d}.json"
            chunk = seeds[offset:offset+8]
            if not f.exists():
                if not ready(folder, args.min_gib):
                    return
                batch = audit(worker, root, actions, chunk, args.turns)
                worker.profile.samples.clear()
                write(f, batch)
                print(offset + len(chunk), "of", args.worlds, flush=True)
            data = read(f)
            if len(data) != len(chunk):
                raise ValueError("Missing world in saved batch")
            rows.extend(data)
    aggregate = summary(rows, actions, winner, args.turns)
    for stats in extra.get("teacher", {}).values():
        stats["mean_vs_current"] = advice_effect(stats["confirmed"], aggregate["totals"],
                                                 policies["continuation"]["top"], args.repeat_search, len(rows))
    write(folder / "report.json", dict(settings=cfg, **extra, **aggregate))
    print(aggregate["totals"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--arm", default="standard")
    cli.add_argument("--continuation", type=Path,
                     help="Follow the locked pair and newer first choices with this EMA on the same worlds")
    cli.add_argument("--turns", type=int, nargs="+", default=[2, 4])
    cli.add_argument("--worlds", type=int, default=128)
    cli.add_argument("--repeat-search", type=int, default=0,
                     help="Recheck both teacher schedules on N fresh sets of worlds before auditing all advice")
    cli.add_argument("--min-gib", type=float, default=6.)
    args = cli.parse_args()
    if not 0 <= args.repeat_search <= 512:
        cli.error("Use 0..512 repetitions")
    if not 1 <= args.worlds <= 512 or min(args.turns) < 1 or len(args.turns) != len(set(args.turns)):
        cli.error("Use 1..512 worlds and distinct positive horizons")
    run(args)
