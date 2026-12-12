"""Reconcile the frozen initial EMA with both REG-02 endpoints. Reads receipts only."""
import argparse
import json
from pathlib import Path

from clip_strength_report import (SOURCE_ID, START, compare, digest, double_check,
                                  evaluation, read, require)


def check_design(design, original, plan):
    for key in ("plan", "evaluator", "host", "dll", "first", "n", "block", "group",
                "workers", "lanes", "weights"):
        require(design[key] == original[key], f"Different {key}")
    expected = dict(version=START, current=plan["source"][f"v{START}.npz"])
    require(design["endpoints"] == {"start": expected}, "Wrong initial weights")


def report(base, published):
    base = base.resolve()
    original = read(published)
    manifest = base.parent / "manifest.json"
    require(digest(manifest) == SOURCE_ID, "Different sources")
    source = read(manifest)
    design = read(base / "start-eval/design.json")
    require(digest(base / "plan.json") == original["evaluation"]["plan"], "Different plan")
    check_design(design, original["evaluation"], original["plan"])
    panels, games = {}, {}
    for arm in ("start", "A", "B"):
        cfg = design if arm == "start" else original["evaluation"]
        endpoint = cfg["endpoints"][arm]
        path = base / ("selected-" + arm) / f"v{endpoint['version']}.npz"
        require(digest(path) == endpoint["current"], "Changed model")
        summary = panels[arm] = dict(endpoint=endpoint)
        games[arm] = evaluation(base, arm, summary, cfg, source,
                                directory="start-eval" if arm == "start" else "eval")
        if arm != "start":
            require(all(original[arm][k] == v for k, v in summary.items()), "Changed receipts")
        summary["cap_seeds"] = [r["seed"] for r in games[arm] if r["status"] == "step_limit"]
    pairs = {}
    for left, right in (("start", "A"), ("start", "B"), ("A", "B")):
        result = compare(games[left], games[right])
        double_check(games[left], games[right], result)
        if left == "A":
            require(result == original["primary"], "Published comparison changed")
        # No replication decision was preregistered for contrasts with the start.
        result.pop("decision")
        pairs[f"{right}_minus_{left}"] = result
    return dict(design=design, original_sha256=digest(published), panels=panels, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("published", type=Path)
    parser.add_argument("--with-caps", action="store_true", help="Include verified private replay traces")
    args = parser.parse_args()
    result = report(args.base, args.published)
    if args.with_caps:
        from clip_cap_report import caps
        result["caps"] = caps(args.base, result["panels"])
    print(json.dumps(result, indent=2, allow_nan=False))
