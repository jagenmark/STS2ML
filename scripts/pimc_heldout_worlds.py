"""Replay the first two matched PIMC stages offline, without importing a policy or host."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean

import numpy as np


PILOT = Path(__file__).resolve().parents[1] / "artifacts/pimc-exit13-v8727-pilot"
BOOTSTRAPS = 4000
RNG_SEED = 8727


@dataclass(frozen=True)
class Trial:
    seed: str
    challenger: int
    screen: float
    heldout: float
    stable: bool
    worlds: tuple = ()


def paired(stage, indices):
    if stage["extra_turns"] != 0 or stage["world_indices"] != list(indices):
        raise ValueError("Expected distinct screening and held-out worlds at the original horizon")
    deltas = {int(k): values for k, values in stage["paired_deltas"].items()}
    if any(len(d) != len(indices) or not all(map(math.isfinite, d)) for d in deltas.values()):
        raise ValueError("Missing or nonfinite paired return")
    return deltas


def screen(first, baseline):
    deltas = paired(first, range(2))
    order = first["candidates"]
    if (len(set(order)) != len(order) or baseline not in order
            or not deltas or set(order) - {baseline} != set(deltas) or baseline in deltas):
        raise ValueError("Invalid screening slate")
    # Match the pilot's stable sort on ties. Do not rank using the later choice or scores.
    winner = max((i for i in order if i != baseline), key=lambda i: fmean(deltas[i]))
    # Leaving either world out must still give the same unique winner over all actions.
    stable = all(value > 0 and all(value > d[j] for i, d in deltas.items() if i != winner)
                 for j, value in enumerate(deltas[winner]))
    return winner, fmean(deltas[winner]), stable


def trial(seed, evidence):
    first, second = evidence["rounds"][:2]
    winner, gain, stable = screen(first, evidence["baseline"])
    heldout = paired(second, range(2, 6))
    if winner not in heldout:
        raise ValueError("Missing confirmation for the selected challenger")
    return Trial(seed, winner, gain, fmean(heldout[winner]), stable, tuple(heldout[winner]))


def extra_check(t, threshold):
    """Mean improvement over the initial switch across disjoint two/two folds."""
    if len(t.worlds) != 4:
        raise ValueError("Expected four new worlds")
    gains = []
    for pair in combinations(range(4), 2):
        pooled = (2 * t.screen + sum(t.worlds[i] for i in pair)) / 4
        # A veto reverts to baseline. Score it only on the two untouched worlds.
        score = fmean(x for i, x in enumerate(t.worlds) if i not in pair)
        gains.append(-score if pooled < threshold else 0.)
    return fmean(gains)


def adaptive(trials, threshold):
    """Estimate the value of rechecking unstable winners vs equal random spend."""
    seeds = {s: i for i, s in enumerate(sorted({t.seed for t in trials}))}
    chunks = np.zeros((len(seeds), 5))
    for t in trials:
        group = chunks[seeds[t.seed]]
        group[0] += 1
        if t.screen >= threshold:
            change = extra_check(t, threshold)
            group[1:] += [1, not t.stable, change, change if not t.stable else 0.]
    def measures(rows):
        n, eligible, unstable, all_change, targeted = rows.T
        random = all_change * np.divide(unstable, eligible, out=np.zeros_like(eligible), where=eligible > 0)
        return np.stack((targeted / n, random / n, (targeted - random) / n, all_change / n), axis=-1)

    total = chunks.sum(axis=0)
    counts = np.random.default_rng(RNG_SEED).multinomial(
        len(seeds), np.full(len(seeds), 1 / len(seeds)), size=BOOTSTRAPS)
    intervals = np.quantile(measures(counts @ chunks), [.025, .975], axis=0)
    result = dict(roots=int(total[0]), eligible=int(total[1]), rechecked=int(total[2]))
    for name, avg, ci in zip(("unstable", "matched_random", "difference", "all_eligible"),
                             measures(total), intervals.T, strict=True):
        result[name] = dict(mean=float(avg), ci95=ci.tolist())
    return result


def load(folder, split, manifest_sha):
    path = (folder / f"{split}.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT * FROM metadata").fetchall() != [(manifest_sha, split)]:
            raise ValueError("Pilot shard identity mismatch")
        # Every search decision enters the diagnostic, including teacher abstentions.
        return [trial(seed, json.loads(evidence)) for seed, evidence in
                db.execute("SELECT run, evidence FROM decisions ORDER BY id")]


def summarize(trials, threshold):
    clusters = Counter(t.seed for t in trials)
    if not clusters:
        raise ValueError("Empty split")
    owner = {seed: i for i, seed in enumerate(clusters)}
    # One row per seed. Resample whole runs, preserving paired differences and
    # the number of roots per run. Estimands are root-weighted within each split.
    rng = np.random.default_rng(RNG_SEED)
    counts = rng.multinomial(len(owner), np.full(len(owner), 1 / len(owner)), size=BOOTSTRAPS)
    result = dict(roots=len(trials), seeds=len(owner), rules={})
    for name, accept in (
        ("all", lambda t: True),
        ("positive", lambda t: t.screen > 0),
        ("margin", lambda t: t.screen >= threshold),
        ("stable_margin", lambda t: t.screen >= threshold and t.stable),
    ):
        chunks = np.zeros((len(owner), 7))
        for t in trials:
            group = chunks[owner[t.seed]]
            group[0] += 1
            if accept(t):
                group[1:] += [1, t.screen, t.heldout, t.screen * t.heldout < 0,
                              t.screen != 0, t.heldout == 0]
        total = chunks.sum(axis=0)
        draws = counts @ chunks

        def metric(values, j=1):
            valid = draws[:, j] > 0
            if not total[j]:
                return None
            estimate = values(total) / total[j]
            samples = values(draws[valid].T) / draws[valid, j]
            return dict(mean=float(estimate), ci95=np.quantile(samples, [.025, .975]).tolist())

        result["rules"][name] = dict(
            accepted=int(total[1]), seeds=int((chunks[:, 1] > 0).sum()),
            screen=metric(lambda c: c[2]), heldout=metric(lambda c: c[3]),
            optimism=metric(lambda c: c[2] - c[3]),
            reversals=int(total[4]), nonzero_screen=int(total[5]), heldout_ties=int(total[6]),
            reversal_rate=metric(lambda c: c[4], 5),
            heldout_per_root=metric(lambda c: c[3], 0),
        )
    return result


def report(folder):
    manifest = (folder / "manifest.json").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    budget = json.loads(manifest)["budget"]
    threshold = budget["min_switch_gain"]
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected a positive archived switch threshold")
    splits = {key: load(folder, key, digest) for key in ("train", "validation")}
    if {t.seed for t in splits["train"]} & {t.seed for t in splits["validation"]}:
        raise ValueError("Overlapping train and validation seeds")
    return dict(manifest_sha256=digest, threshold=threshold, bootstrap_draws=BOOTSTRAPS,
                bootstrap_seed=RNG_SEED, rollout_turns=budget["rollout_turns"],
                max_rollout_decisions=budget["max_rollout_decisions"],
                splits={key: summarize(rows, threshold) for key, rows in splits.items()},
                adaptive={key: adaptive(rows, threshold) for key, rows in splits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=PILOT)
    print(json.dumps(report(parser.parse_args().folder), indent=2, allow_nan=False))
