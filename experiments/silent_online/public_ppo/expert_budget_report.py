"""Paired teacher comparisons, with the original game as the resampling unit."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from expert_budget import SCHEDULES, CONFIRM, HOLDOUT
from expert_stream import canonical
from policy_pilot import MAIN, digest, read, write


def contrast(row, old, new, n):
    if old == new:
        return dict(saved=0, lost=0, hp=0, potions=0)
    controls, trials = [row["outcomes"][str(k)] for k in (old, new)]
    if not len(controls) == len(trials) == n:
        raise ValueError("Both actions must have every holdout result")
    delta = Counter()
    for a, b in zip(controls, trials, strict=True):
        delta["saved"] += int(a["dead"] and not b["dead"])
        delta["lost"] += int(b["dead"] and not a["dead"])
        delta["hp"] += b["hp"] - a["hp"]
        delta["potions"] += b["used"] - a["used"]
    return dict(delta)


def clustered(rows, worlds, *, samples=20000):
    """Estimate per eligible position, including unchanged moves. Resample whole runs."""
    owners = sorted({r["owner"] for r in rows})
    groups = {name: i for i, name in enumerate(owners)}
    group = np.zeros((len(groups), 4))
    total = Counter()
    for r in rows:
        group[groups[r["owner"]]] += (worlds, r["saved"] - r["lost"], r["hp"], r["potions"])
        total.update({k: r[k] for k in ("saved", "lost", "hp", "potions")})
    if not owners:
        raise ValueError("No complete eligible roots")
    rng = np.random.default_rng(18583)
    boot = np.empty((samples, 3))
    for i in range(0, samples, 500):
        n = min(samples - i, 500)
        batch = group[rng.integers(len(group), size=(n, len(group)))].sum(1)
        boot[i:i+n] = batch[:, 1:] / batch[:, :1]
    result = dict(owners=len(owners), roots=len(rows), totals=dict(total))
    for i, key in enumerate(("survival", "hp", "potions")):
        result[key] = dict(mean=float(group[:, i+1].sum() / group[:, 0].sum()),
                           bootstrap95=np.quantile(boot[:, i], [.025, .975]).tolist())
    return result


def compare(rows, name, reference, n):
    diffs = []
    for r in rows:
        left = r["top"] if not reference else r["choices"][reference]["action"]
        right = r["choices"][name]["action"]
        diffs.append(dict(owner=r["owner"], changed=left != right, **contrast(r, left, right, n)))
    return dict(changed=sum(r["changed"] for r in diffs), **clustered(diffs, n))


def verify(row, worlds):
    choices, top = row["choices"], row["top"]
    if set(choices) != set(SCHEDULES):
        raise ValueError("Incomplete budget comparison")
    arms = {top}
    for opt in choices.values():
        a = opt["action"]
        if (not 0 <= a < row["moves"] or (a != top) != (opt["reason"] == "confirmed")
                or (a != top and (opt["margin"] < .005 or opt["screen"] < .005 or opt["candidate"] != a))
                or opt["steps"] < opt["jobs"] or opt["jobs"] < 2):
            raise ValueError("Inconsistent action or search cost")
        if row["stage"] == "act3_boss2" and opt != choices["standard"]:
            raise ValueError("Final boss budget changed")
        arms.add(a)
    for k in arms:
        if len(arms) == 1:
            break
        scores = row["outcomes"][str(k)]
        if (len(scores) != worlds or any(type(r["dead"]) is not bool or type(r["censored"]) is not bool
                                        or min(r["hp"], r["used"]) < 0
                                        or (r["dead"] and r["hp"] != 0) for r in scores)):
            raise ValueError("Invalid holdout outcomes")


def report(folder):
    cfg = read(folder / "manifest.json")
    if (canonical(cfg["schedules"]) != canonical(SCHEDULES) or cfg["confirm"] != list(CONFIRM)
            or cfg["holdout"] != HOLDOUT or cfg["worlds"] < 1):
        raise ValueError("Different confirmation or holdout procedure")
    worlds = cfg["worlds"]
    seen, rows, audit, owners = set(), [], [], {}
    censored = []
    skipped, failures, retries = 0, [], 0
    for i in range(len(cfg["files"])):
        path = folder / f"result-{i:04d}.json"
        r = read(path)
        if r["file"] not in cfg["files"] or r["file"] in seen or not r["file"].endswith(r["digest"] + ".z"):
            raise ValueError("Unknown or duplicate root")
        seen.add(r["file"])
        retries += r["retries"]
        if "error" in r:
            failures.append(dict(index=i, error=r["error"]))
        elif not r["eligible"]:
            skipped += 1
        else:
            verify(r, worlds)
            rows.append(r)
            affected = {a: sum(g["censored"] for g in games) for a, games in r["outcomes"].items()}
            if any(affected.values()):
                censored.append(dict(index=i, steps=r["steps"], counts=affected))
            r["censored"] = any(affected.values())
            choices = r["choices"]
            audit.append(dict(index=i, owner=owners.setdefault(r["owner"], len(owners)), room=r["room"],
                              stage=r["stage"], top=r["top"], censored=r["censored"], plans={k: [
                                  v["action"], v["jobs"], v["steps"],
                                  *contrast(r, r["top"], v["action"], worlds).values()]
                                  for k, v in choices.items()}))
    studies = {}
    base = sum(r["choices"]["standard"]["steps"] for r in rows)
    for key in SCHEDULES:
        choices = [r["choices"][key] for r in rows]
        steps = sum(x["steps"] for x in choices)
        studies[key] = dict(jobs=sum(x["jobs"] for x in choices), steps=steps, relative_steps=steps / base,
                            decisions=dict(Counter(x["reason"] for x in choices)),
                            same_confirmed=sum(r["choices"][key]["action"] == r["choices"]["standard"]["action"]
                                               != r["top"] for r in rows),
                            vs_policy=compare(rows, key, None, worlds),
                            vs_standard=compare(rows, key, "standard", worlds))
        if censored:
            within = [r for r in rows if not r["censored"]]
            studies[key]["excluding_censored_roots"] = dict(
                vs_policy=compare(within, key, None, worlds), vs_standard=compare(within, key, "standard", worlds))
    return dict(manifest=digest(folder / "manifest.json"), checkpoint=cfg["sha"], runtime=cfg["runtime"],
                actor=cfg["actor"], schedules=SCHEDULES, confirm=CONFIRM, holdout=HOLDOUT,
                search_code=cfg["source"], attempted=len(seen), ineligible=skipped, retries=retries,
                failures=failures, censored=censored, eligible=len(rows), games=len(owners), worlds=worlds,
                rooms=dict(Counter(r["room"] for r in rows)),
                final_boss=sum(r["stage"] == "act3_boss2" for r in rows), studies=studies,
                plan_columns=["action", "jobs", "steps", "saved", "lost", "hp", "potions"], roots=audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private report path")
    data = report(args.folder)
    write(args.out, data)
    print(json.dumps({k: v for k, v in data.items() if k in (
        "eligible", "games", "worlds", "rooms", "final_boss", "failures", "retries")}))
    for k, r in data["studies"].items():
        print(k, r["steps"], r["decisions"].get("confirmed", 0), r["same_confirmed"],
              r["vs_policy"]["totals"], r["vs_standard"]["totals"])
