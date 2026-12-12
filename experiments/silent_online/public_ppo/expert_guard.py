"""Estimate a public, pre-search budget rule from two already paired PIMC arms."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from expert_budget_report import compare, report
from expert_stream import checkpoint_body, read_slot
from policy_pilot import MAIN, digest, read, write


def protect(stage, first_kind):
    # The action type is known before any rollout or held-out result.
    return stage == "act3_boss2" or first_kind == "use_potion"


def owners(folder, inputs):
    manifest = read(folder / "manifest.json")
    if manifest["sources"] != digest(inputs / "sources.json"):
        raise ValueError("Mismatched inputs")
    result = {}
    for name, sha in manifest["files"].items():
        path = inputs / name
        if digest(path) != sha:
            raise ValueError("Changed public question")
        job = read_slot(path)
        # Exclude overlapping original games from validation. The seed is
        # never a model input and never used to allocate a search budget.
        seed = json.loads(checkpoint_body(job)["Save"])["rng"]["seed"]
        result[name] = hashlib.sha256(seed.encode()).hexdigest()
    return result


def estimate(rows, worlds):
    out = {}
    for arm in ("standard", "short", "guard"):
        plans = [row["choices"][arm] for row in rows]
        out[arm] = dict(confirmed=sum(p["reason"] == "confirmed" for p in plans),
                        steps=sum(p["steps"] for p in plans), jobs=sum(p["jobs"] for p in plans),
                        vs_standard=compare(rows, arm, "standard", worlds),
                        vs_policy=compare(rows, arm, None, worlds))
    return out


def evaluate(folder, inputs, excluded=()):
    stats = report(folder)
    games = owners(folder, inputs)
    included, skipped, audit = [], [], []
    kinds = Counter()
    for pos in stats["roots"]:
        i = pos["index"]
        row = read(folder / f"result-{i:04d}.json")
        if games[row["file"]] != row["owner"]:
            raise ValueError("Original game changed")
        if row["owner"] in excluded:
            skipped.append(i)
            continue
        job = read_slot(inputs / row["file"])
        if job["digest"] != row["digest"] or len(job["actions"]) != row["moves"]:
            raise ValueError("Wrong decision for this saved root")
        kind = job["actions"][row["top"]][0]
        kinds[kind] += 1
        plan = "standard" if protect(row["stage"], kind) else "short"
        row["choices"]["guard"] = row["choices"][plan]
        row["censored"] = pos["censored"]
        included.append(row)
        if plan == "standard":
            audit.append(i)
    within = [r for r in included if not r["censored"]]
    result = dict(manifest=stats["manifest"], eligible=stats["eligible"], excluded_indices=skipped,
                  included=len(included), games=len({r["owner"] for r in included}), top_kinds=dict(kinds),
                  protected_indices=audit, studies=estimate(included, stats["worlds"]))
    if len(within) < len(included):
        result["excluding_censored_roots"] = estimate(within, stats["worlds"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--exclude", nargs=2, type=Path, metavar=("OLD_STUDY", "OLD_INPUTS"))
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private report path")
    data = evaluate(args.study, args.inputs, set(owners(*args.exclude).values()) if args.exclude else set())
    if args.exclude:
        data["excluded_study"] = digest(args.exclude[0] / "manifest.json")
    write(args.out, data)
    print(data["included"], data["games"], data["top_kinds"])
    for name, s in data["studies"].items():
        r = s["vs_standard"]
        print(name, s["steps"], s["confirmed"], r["changed"], r["totals"])
