"""Check how many frozen PIMC corrections are still relevant as the PPO agent changes."""

import argparse
import math
from pathlib import Path
from statistics import median

import numpy as np

from expert_learning import DRIFT_LIMIT, LOG_ODDS_STEP, MAX_LABEL_AGE
from expert_report import effect, results
from expert_stream import decode_target, read_slot
from policy_pilot import MAIN, digest, read, write


def measure(logits, teacher, pair):
    """Report the pre-age-gate test. Use logits directly to avoid probability underflow."""
    from ppo_actor import distribution
    winner, baseline = pair
    delta = float(logits[winner]) - float(logits[baseline])
    goal = math.log(float(teacher[winner])) - math.log(float(teacher[baseline])) + LOG_ODDS_STEP
    dist = .5 * float(np.abs(distribution(logits) - teacher).sum())
    return dict(tv=dist, satisfied=delta >= goal, drift=dist >= DRIFT_LIMIT,
                actionable=delta < goal and dist < DRIFT_LIMIT, top=int(logits.argmax()) == winner)


def summary(rows):
    return dict(median_tv=median(r["tv"] for r in rows), max_tv=max(r["tv"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in ("actionable", "drift", "satisfied", "top")})


def contrasts(index, games, reference):
    r = results([dict(proposed=p["proposed"], original=p[reference]) for p in games])
    a, b = r["proposed"], r["original"]
    return dict(index=index, saved=a["saves"], lost=b["saves"], hp=a["hp"] - b["hp"],
                survived=b["dead"] - a["dead"], used=a["used"] - b["used"])


def combat_summary(rows, worlds):
    return dict(games=len(rows), pairs=len(rows)*worlds, totals={
        k: sum(r[k] for r in rows) for k in ("survived", "hp", "used", "saved", "lost")},
        hp=effect([r["hp"] / worlds for r in rows]),
        survival=effect([r["survived"] / worlds for r in rows]), roots=rows)


def reassess(folder, comparison, original, targets, sha, current):
    cfg = read(folder / "manifest.json")
    props = cfg["reassessment"]
    previous = read(original / "manifest.json")
    if (props != dict(original=digest(original / "manifest.json"), continuation_sha=sha,
                      policy="ema", compare_current=True)
            or cfg["first"] < previous["first"] + previous["worlds"]
            or cfg["worlds"] < 1 or cfg["sources"] != previous["sources"]):
        raise ValueError("Reassessment changed its source or continuation policy")
    conditions = {k: cfg[k] for k in ("worlds", "first", "runtime", "actor", "budget", "code", "source")}
    if comparison and comparison != conditions:
        raise ValueError("Reassessment panels must use the same host, worlds and search settings")
    comparison.update(conditions)
    rows, actual, owners = [], [], set()
    for i, t in targets.items():
        name = f"result-{i:04d}.json"
        data = read(folder / name)
        owner = data["owner"]
        if (len(data["pairs"]) != cfg["worlds"] or data["digest"] != t["digest"]
                or owner != read(original / name)["owner"] or owner in owners):
            raise ValueError("Expected distinct, matched games")
        owners.add(owner)
        if data["current"] != current[i]["index"]:
            raise ValueError("Current EMA first choice does not match the saved decision")
        previous_arm = current[i]["arm"]
        if previous_arm != "third" and any(p["current"] != p[previous_arm] for p in data["pairs"]):
            raise ValueError("Different outcomes for identical actions")
        rows.append(contrasts(i, data["pairs"], "original"))
        actual.append(dict(contrasts(i, data["pairs"], "current"), current=previous_arm,
                           actionable=current[i]["actionable"]))
    data = combat_summary(rows, cfg["worlds"])
    data["vs_current"] = combat_summary(actual, cfg["worlds"])
    return data


def report(base, versions, outcomes, checkpoints=MAIN):
    import os
    from pimc_eval import lower_priority
    lower_priority()
    from ppo_actor import evaluation_weights, infer_np
    from schema13_native import library
    if library() is None:
        raise ValueError("Use the Schema 13 native FP32 actor")
    original, search = base / "outcomes16", base / "tested-map"
    cfg, study = read(search / "manifest.json"), read(original / "manifest.json")
    if study["manifest"] != digest(search / "manifest.json") or not cfg["verify"]:
        raise ValueError("Missing validation panel")
    targets = {}
    for key, (src, label) in study["sources"].items():
        i = int(key)
        path = search / f"target-{i:04d}.z"
        target = read_slot(path)
        if (digest(search / f"result-{i:04d}.json") != src or digest(path) != label
                or target["teacher_sha"] != cfg["sha"]):
            raise ValueError("Changed source panel")
        targets[i] = target
    items = {i: decode_target(t) for i, t in targets.items()}
    if not items or versions[0] != cfg["teacher"] or versions != sorted(set(versions)):
        raise ValueError("Start with the teacher, followed by later checkpoints")
    comparison, rows = {}, {}
    for v in versions:
        path = checkpoints / f"v{v}.npz"
        sha = digest(path)
        if v == cfg["teacher"] and sha != cfg["sha"]:
            raise ValueError("Not the original teacher checkpoint")
        age = v - cfg["teacher"]
        entry = dict(sha=sha, age=age, age_allowed=age <= MAX_LABEL_AGE)
        current = {}
        for mode in ("ema", "raw"):
            weights = evaluation_weights(path, mode)
            measures = []
            for i, (row, t, p, _) in items.items():
                logits = infer_np(weights, [row])[0, :len(t)]
                measured = measure(logits, t, p)
                measures.append(measured)
                if mode == "ema":
                    a = int(logits.argmax())
                    current[i] = dict(index=a, arm={p[0]: "proposed", p[1]: "original"}.get(a, "third"),
                                      actionable=measured["actionable"])
            entry[mode] = summary(measures)
            if mode == "ema" and age == 0 and entry[mode]["max_tv"] > 1e-4:
                raise ValueError("Teacher could not reproduce its probabilities")
        if v in outcomes:
            entry["combat"] = reassess(base / f"current-{v}", comparison, original, targets, sha, current)
        rows[v] = entry
    if set(outcomes) - rows.keys():
        raise ValueError("Missing checkpoint for outcome panel")
    return dict(teacher=cfg["teacher"], search=digest(search / "manifest.json"),
                actor=digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])), count=len(items),
                max_tv=DRIFT_LIMIT, max_age=MAX_LABEL_AGE, log_odds_step=LOG_ODDS_STEP,
                comparison=comparison, versions=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("versions", nargs="+", type=int)
    cli.add_argument("--outcomes", nargs="+", type=int, default=[])
    cli.add_argument("--checkpoints", type=Path, default=MAIN, help="Directory of saved v<version>.npz files")
    args = cli.parse_args()
    if args.output.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private report path")
    data = report(args.base, args.versions, args.outcomes, args.checkpoints)
    write(args.output, data)
    for v, r in data["versions"].items():
        print(v, r["raw"]["actionable"], r["ema"]["actionable"],
              r.get("combat", {}).get("vs_current", {}).get("totals"))
