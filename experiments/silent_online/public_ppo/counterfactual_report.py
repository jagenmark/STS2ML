"""RL-05. Export only complete paired targets, with the seed as the sampling unit."""

from collections import Counter
import math
from random import Random
from statistics import fmean

from counterfactual import ARMS, digest, require


def group(seed):
    token = digest(["RL-05-split-v1", seed])
    return token, "test" if int(token, 16) % 5 == 0 else "train"


def estimate(values):
    """95% Hoeffding bound for an average of independent [-1, 1] differences."""
    if not values:
        return dict(n=0, smith_minus_heal=None, bounded95=None)
    mean = fmean(values)
    radius = math.sqrt(2 * math.log(40) / len(values))
    return dict(n=len(values), smith_minus_heal=mean,
                bounded95=[max(-1., mean - radius), min(1., mean + radius)])


def clustered(values):
    result = estimate(values)
    result["bootstrap95"] = None
    if len(values) > 1:
        rng = Random(501)
        samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(2000))
        result["bootstrap95"] = [samples[49], samples[1950]]
    return result


def target(pairs, repeats):
    require([p["repeat"] for p in pairs] == list(range(repeats)), "Missing or duplicated repeat")
    counts = Counter()
    diffs = []
    for pair in pairs:
        outcomes = []
        for arm in ARMS:
            row = pair[arm]
            require(row["arm"] == arm and row["status"] in ("terminal", "cap"), "Invalid arm")
            if row["status"] == "cap":
                require("win" not in row, "Cap with fabricated terminal")
                counts[arm + "_caps"] += 1
                outcomes.append(0)
            else:
                require(type(row["win"]) is bool and (arm != "SMITH" or "upgrade" in row),
                        "Unverified terminal")
                outcomes.append(int(row["win"]))
        heal, smith = outcomes
        counts[("neither", "smith_only", "heal_only", "both")[2 * heal + smith]] += 1
        diffs.append(smith - heal)
    return dict(estimate(diffs), counts=dict(counts))


def summarize(receipts, repeats):
    """Inputs come from one checked protocol. Refuse partial or duplicate pairs."""
    require(repeats >= 2 and receipts, "Need at least two repeats and one seed")
    labels = {"train": [], "test": []}
    by_split = {name: [] for name in labels}
    pairs = {name: Counter() for name in labels}
    counts = Counter()
    seen = set()
    for receipt in receipts:
        token, split = group(receipt["seed"])
        require(token not in seen and receipt["status"] in ("no_site", "cap", "captured"),
                "Duplicate or failed seed")
        seen.add(token)
        counts[receipt["status"]] += 1
        sites = receipt["sites"]
        require((receipt["status"] == "captured") == bool(sites), "Incomplete seed")
        if not sites:
            continue
        targets = {}
        for site in sites:
            name = site["site"]
            require(name == digest([receipt["seed"], site["step"]]) and name not in targets,
                    "Duplicate or misplaced site")
            targets[name] = target(site["pairs"], repeats)
            pairs[split].update(targets[name]["counts"])
        capped = any(t["counts"].get(a + "_caps") for t in targets.values() for a in ARMS)
        counts["sites"] += len(sites)
        counts["capped_seeds"] += int(capped)
        mean = fmean(t["smith_minus_heal"] for t in targets.values())
        by_split[split].append((token, mean, capped))
        if not capped:
            for site, t in targets.items():
                lo, hi = t["bounded95"]
                labels[split].append(dict(site=site, group=token, **t,
                                          preference="SMITH" if lo > 0 else "HEAL" if hi < 0 else None))

    summary = dict(seeds=dict(counts), repeats=repeats, splits={})
    for split, rows in by_split.items():
        rows.sort()
        summary["splits"][split] = dict(
            pair_counts_including_caps=dict(pairs[split]),
            caps_as_losses=clustered([v for _, v, _ in rows]),
            complete_only=clustered([v for _, v, capped in rows if not capped]),
            examples=len(labels[split]))
    return summary, labels
