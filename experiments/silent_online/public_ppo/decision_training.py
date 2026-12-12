"""Audit fresh episode length and completed games at consecutive PPO boundaries."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from policy_pilot import MAIN, digest, read, write
from ppo_throughput import progress


def segment(path, start, stop):
    """Fingerprint exactly the prefix used, including original line endings."""
    h, rows = hashlib.sha256(), []
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["version"] >= stop:
                break
            if row["version"] < (rows[-1]["version"] if rows else start):
                raise ValueError(f"Unordered receipts in {path}")
            h.update(line)
            rows.append(row)
    return rows, h.hexdigest()


def summarize(metrics, episodes):
    start, end = metrics[0], metrics[-1]
    wall = end["learner_end"] - start["dispatch"]
    if wall <= 0 or any(m["combat_decisions"] + m["macro_decisions"] != m["unique"] for m in metrics):
        raise ValueError("Invalid clock or decision accounting")
    fresh = [e for e in episodes if not e.get("replayed") and e["status"] in ("step_limit", "terminal")]
    if not fresh or any(e["source"] != e["seed"] or e.get("replay_kind") or e["start_floor"] != 1
                        for e in fresh):
        raise ValueError("Unexpected fresh episode classification")
    long = [e for e in fresh if e["steps"] > 1500]
    return dict(start=start["version"], end_exclusive=end["version"] + 1,
                games=len(fresh), win=sum(e["win"] for e in fresh),
                caps=sum(e["status"] == "step_limit" for e in fresh), above_1500=len(long),
                steps=sum(e["steps"] for e in fresh), steps_above_1500_games=sum(e["steps"] for e in long),
                median_steps=median(e["steps"] for e in fresh),
                wall_decisions_per_second=sum(m["unique"] for m in metrics) / wall,
                **progress(metrics, wall, episodes))


def audit(folder, bounds, snapshots=None, tail=32):
    if len(bounds) < 2 or sorted(set(bounds)) != bounds or tail < 1:
        raise ValueError("Provide increasing boundary versions and a positive tail length")
    games, summaries = {}, []
    for start, stop in zip(bounds, bounds[1:]):
        log, = folder.glob(f"metrics-{start}-*.jsonl")
        metrics, mh = segment(log, start, stop)
        episodes, eh = segment(log.with_name(log.name.replace("metrics-", "episodes-")), start, stop)
        if ([m["version"] for m in metrics] != list(range(start, stop))
                or not episodes or episodes[-1]["version"] != stop - 1):
            raise ValueError("Incomplete PPO segment")
        for e in episodes:
            if not e.get("replayed") and e["status"] in ("step_limit", "terminal"):
                if e["seed"] in games:
                    raise ValueError("Repeated fresh seed")
                games[e["seed"]] = e
        summary = summarize(metrics, episodes)
        # Keep replay diagnostics available without adding replays to the
        # count of fresh runs. Older logs do not have a command trail.
        contexts = [dict(version=e["version"], seed=e["seed"], floor=e["floor"],
                         origin=(e.get("replay_kind") or "replay") if e.get("replayed") else "fresh",
                         context=e["step_limit_context"])
                    for e in episodes if e["status"] == "step_limit" and e.get("step_limit_context")]
        if contexts:
            summary["diagnosed_caps"] = contexts
        recent = metrics[-tail:]
        summary.update(episode_sha256=eh, metric_sha256=mh,
                       tail=summarize(recent, [e for e in episodes if e["version"] >= recent[0]["version"]]))
        summaries.append(summary)
    report = dict(segments=summaries, tail_generations=tail)
    if snapshots is not None:
        checks = read(snapshots)
        pairs = [r for s in checks["snapshots"].values() for r in s["checks"]]
        counts = Counter(r["seed"] for r in pairs)
        outcomes = {}
        for seed in sorted(counts):
            e = games[seed]
            outcomes[seed] = {k: e[k] for k in ("version", "steps", "floor", "status", "win")}
        report["replays"] = dict(sha=digest(snapshots), cases=len(pairs), live_endings=outcomes,
                                 at_horizon=sum(r["original"]["steps"] == checks["horizon"] for r in pairs),
                                 original_steps=sum(r["original"]["steps"] for r in pairs),
                                 commit_steps=sum(r["commit"]["steps"] for r in pairs))
    return report


def menu_visits(steps, menus):
    """Count only literal SMITH, cancel, SMITH in a single visit."""
    events = Counter()
    sequence = []
    for step in steps:
        if "menu" not in step:
            sequence.append("other")
            continue
        menu = menus[step["menu"]]
        action = menu["options"][step["pick"]]
        if menu["phase"] == "rest_site" and action.get("id") == "SMITH":
            key = "smith"
        elif action.get("kind") == "skip_select" and menu.get("purpose") == "smith":
            key = "cancel"
        elif action.get("kind") == "skip_select" and menu.get("purpose") == "remove":
            key = "cancel_removal"
        else:
            key = "other"
        events[key] += 1
        sequence.append(key)
    for i, key in enumerate(sequence):
        if key == "cancel" and i and sequence[i-1] == "smith":
            events["paired"] += 1
            if i+1 == len(sequence):
                events["ended"] += 1
            else:
                events["reopened" if sequence[i+1] == "smith" else "changed"] += 1
                if sequence[i+1] != "smith" and "menu" in steps[i+1]:
                    following = steps[i+1]
                    menu = menus[following["menu"]]
                    if menu["phase"] == "rest_site":
                        choice = menu["options"][following["pick"]]
                        events["after_cancel_" + (choice.get("id") or choice["kind"])] += 1
    if events["paired"]:
        events["visits_with_cancel"] = 1
    return events


def ema_audit(root):
    receipts = read(root / "receipts.json")
    if not receipts or len({e["seed"] for e in receipts}) != len(receipts):
        raise ValueError("Missing or repeated EMA episode")
    routes = hashlib.sha256()
    totals, cases = Counter(), []
    for e in sorted(receipts, key=lambda x: x["seed"]):
        path = root / "routes" / (e["seed"] + ".json")
        raw = path.read_bytes()
        routes.update(hashlib.sha256(raw).digest())
        route = json.loads(raw)
        if route["seed"] != e["seed"] or any(
                route["receipt"][k] != e[k] for k in ("steps", "floor", "status", "win")):
            raise ValueError("Mismatched route and episode receipt")
        events = Counter()
        for act in route["acts"].values():
            for visit in act["visits"]:
                events.update(menu_visits(visit.get("steps", []), route["menus"]))
        if events["cancel"]:
            cases.append(dict(seed=e["seed"], steps=e["steps"], win=e["win"],
                              status=e["status"], cancel=events["cancel"], reopened=events["reopened"]))
        totals.update(events)
    info = root / "eval-protocol.json"
    steps = sum(e["steps"] for e in receipts)
    return dict(receipts=digest(root / "receipts.json"), routes=routes.hexdigest(),
                protocol=digest(info) if info.is_file() else None, games=len(receipts),
                wins=sum(e["win"] for e in receipts), steps=steps,
                caps=sum(e["status"] == "step_limit" for e in receipts),
                impacted=len(cases), reopen_step_fraction=2 * totals["reopened"] / steps,
                totals=dict(totals), cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("bounds", nargs="+", type=int)
    cli.add_argument("--snapshots", type=Path)
    cli.add_argument("--tail", type=int, default=32)
    cli.add_argument("--ema", type=int, nargs="+", help="Audit saved EMA map routes as a separate sample")
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private report path")
    data = audit(MAIN, args.bounds, args.snapshots, args.tail)
    if args.ema:
        data["ema"] = {v: ema_audit(MAIN.parent / "ema-eval" / f"v{v}") for v in args.ema}
        for v, r in data["ema"].items():
            print(v, r["impacted"], r["totals"], r["reopen_step_fraction"])
    write(args.out, data)
    for s in data["segments"]:
        print(s["start"], s["games"], s["caps"], s["above_1500"], round(s["macro_fraction"], 4),
              s["tail"]["games"], s["tail"]["caps"], round(s["tail"]["macro_fraction"], 4))
