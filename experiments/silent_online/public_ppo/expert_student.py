"""Audit confirmed EMA search pairs against the actual raw policy, offline.

Freeze the advice before reading the raw action. At a third choice the independent
confirmation panel is shared with the teacher. The extra cost is four additional
rollouts, not a second candidate search. No held-out fight can affect the decision.
"""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_budget import CONFIRM, HOLDOUT, SCHEDULES, VARIANTS, evaluate
from expert_budget_report import clustered, contrast, verify
from expert_freshness import measure as policy_drift
from expert_learning import LOG_ODDS_STEP
from expert_search import bind, budget, confirmation, setup
from expert_stream import canonical, read_slot
from pimc_budget_probe import Panel
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


def compare_third(panel, top, suggestion, student, threshold):
    winner = suggestion["action"]
    if student in (top, winner) or top == winner or suggestion["reason"] != "confirmed":
        raise ValueError("Require a confirmed pair and a distinct raw action")
    base = panel.worker.budget
    seeds = [v.world_seed(base.experiment_salt, panel.root.digest, i) for i in CONFIRM]
    jobs = [(a, seed) for seed in seeds for a in (winner, top, student)]
    results = dict(zip(jobs, panel.simulate(jobs, base), strict=True))

    def vs(a):
        diff = [results[winner, s]["score"] - results[a, s]["score"] for s in seeds]
        return confirmation(winner, a, suggestion["screen"], diff, threshold)

    # Reuse the same screen against EMA. Only the four paired differences
    # are new. This is not a second independent confirmation of the winner.
    if vs(top)["margin"] != suggestion["margin"]:
        raise ValueError("Changed original confirmation")
    extra = vs(student)
    return dict(margin=extra["margin"], reason=extra["reason"], deltas=extra["worlds"],
                extra_steps=sum(results[student, s]["steps"] for s in seeds))


def heldout(row, student, worlds, replay=None):
    original = row["top"]
    advice = row["choices"]["standard"]["action"]
    if student not in (original, advice):
        # Before using a new continuation, reproduce the saved trajectories
        # of both reference actions on exactly the original held-out worlds.
        for move in {original, advice, student}:
            old = row["outcomes"].get(str(move))
            if replay is None or str(move) not in replay or (old is not None and old != replay[str(move)]):
                raise ValueError("Changed or missing paired continuation")
        row = dict(row, outcomes=replay)
    for move in {original, advice, student}:
        games = row["outcomes"][str(move)]
        if len(games) != worlds or any(g["censored"] for g in games):
            raise ValueError("Incomplete held-out combat")
    return dict(vs_teacher=contrast(row, original, advice, worlds),
                vs_student=contrast(row, student, advice, worlds))


def pair_goal(logits, probabilities, winner, original):
    """Audit the zero-gradient point of PairBatch. It is not a bound on PPO."""
    state = policy_drift(logits, probabilities, (winner, original))
    initial = log(float(probabilities[winner])) - log(float(probabilities[original]))
    goal = initial + LOG_ODDS_STEP
    return dict(teacher_gap=initial, target_gap=goal, target_ahead=goal > 0,
                raw_gap=float(logits[winner]) - float(logits[original]), **state)


def measure(worker, raw, row, job, worlds):
    from ppo_actor import distribution, infer_np

    root = bind(worker, job)
    logits = infer_np(raw, [root.row])[0, :len(job["actions"])]
    student = int(logits.argmax())
    (teacher, _, _), = worker.inference.run([root.row])
    top, suggestion = row["top"], row["choices"]["standard"]
    winner = suggestion["action"]
    if int(teacher.argmax()) != top or job["digest"] != row["digest"] or root.row[2][student] <= -1e6:
        raise ValueError("Mismatched policy or root")
    role = "original" if student == top else "advice" if student == winner else "other"
    extra = replay = None
    if role == "other":
        extra = compare_third(Panel(worker, root), top, suggestion, student, worker.budget.min_switch_gain)
        replay = evaluate(worker, root, {"standard": suggestion, "raw": {"action": student}}, top, worlds)
    return dict(owner=row["owner"], role=role, original=top, advice=winner, raw=student,
                actions={str(i): job["actions"][i] for i in sorted({top, winner, student})},
                pair_goal=pair_goal(logits, distribution(teacher), winner, top),
                check=extra, **heldout(row, student, worlds, replay))


def summary(rows, worlds):
    """Report per original confirmed root, also when a rule makes no change."""
    results = dict(roles=dict(Counter(r["role"] for r in rows)),
                   checks=dict(Counter(r["check"]["reason"] for r in rows if r["check"])),
                   extra_steps=sum(r["check"]["extra_steps"] for r in rows if r["check"]))
    results["objective"] = {k: sum(r["pair_goal"][k] for r in rows)
                            for k in ("target_ahead", "drift", "satisfied", "actionable")}
    for label in ("vs_teacher", "vs_student", "checked_vs_student"):
        contrasts = []
        for r in rows:
            values = r["vs_student"] if label == "checked_vs_student" else r[label]
            if label == "checked_vs_student" and r["check"] and r["check"]["reason"] != "confirmed":
                values = dict.fromkeys(values, 0)
            contrasts.append(dict(owner=r["owner"], **values))
        results[label] = clustered(contrasts, worlds)
    return results


def run(args):
    folder, source = args.folder.resolve(), args.study.resolve()
    if folder.is_relative_to(MAIN.parent) or folder in (source, args.inputs.resolve()):
        raise ValueError("Use a private report folder")
    cfg = setup(args.checkpoint, args.runtime)
    src = read(source / "manifest.json")
    schedules = VARIANTS if canonical(src["schedules"]) == canonical(VARIANTS) else SCHEDULES
    if (canonical(src["schedules"]) != canonical(schedules) or src["confirm"] != list(CONFIRM)
            or src["holdout"] != HOLDOUT or src["worlds"] < 1 or src["sha"] != digest(args.checkpoint)
            or src["sources"] != digest(args.inputs / "sources.json")
            or canonical(src["budget"]) != canonical(asdict(budget()))
            or read(args.runtime / "runtime.json").get("settled_map_entry") != 1):
        raise ValueError("Use the original search protocol and frozen weights with a settled host")
    for name in ("expert_student.py", "expert_freshness.py", "expert_learning.py",
                 "expert_budget.py", "expert_budget_report.py", "expert_outcomes.py",
                 "pimc_budget_probe.py", "ppo_actor.py", "rollout.py", "schema13_features.py"):
        cfg["source"][name] = digest(Path(__file__).with_name(name))
    files = [source / f"result-{i:04d}.json" for i in range(len(src["files"]))]
    cfg.update(study=digest(source / "manifest.json"), checkpoint=src["sha"], worlds=src["worlds"],
               results={path.name: digest(path) for path in files})
    if not ready(folder, args.min_gib):
        return
    folder.mkdir(exist_ok=True, parents=True)
    identity = folder / "manifest.json"
    if identity.is_file():
        if canonical(read(identity)) != canonical(cfg):
            raise ValueError("Changed inputs or settings")
    elif any(folder.iterdir()):
        raise ValueError("Use an empty output folder")
    else:
        write(identity, cfg)

    from ppo_actor import evaluation_weights
    raw = evaluation_weights(args.checkpoint, "raw")
    seen, rows = set(), []
    with TemporaryDirectory() as work, closing(v.Worker(args.checkpoint, budget(), Path(work), "below_normal")) as worker:
        for i, file in enumerate(files):
            row = read(file)
            if "error" in row or row["file"] not in src["files"] or row["file"] in seen:
                raise ValueError("Missing or repeated source question")
            seen.add(row["file"])
            if not row["eligible"]:
                continue
            verify(row, src["worlds"], schedules)
            if row["choices"]["standard"]["reason"] != "confirmed":
                continue
            saved = folder / file.name
            if not saved.exists():
                if not ready(folder, args.min_gib):
                    return
                path = args.inputs / row["file"]
                if digest(path) != src["files"][path.name]:
                    raise ValueError("Different input")
                result = measure(worker, raw, row, read_slot(path), src["worlds"])
                worker.profile.samples.clear()
                write(saved, dict(index=i, **result))
                print(i, result["role"], flush=True)
            rows.append(read(saved))
    out = summary(rows, src["worlds"])
    write(folder / "report.json", dict(settings=cfg, summary=out, roots=rows))
    print(out["roles"], out["checks"], out["vs_student"]["totals"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--min-gib", type=float, default=6.)
    run(cli.parse_args())
