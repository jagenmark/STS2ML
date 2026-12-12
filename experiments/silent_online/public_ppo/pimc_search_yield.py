"""Offline, paired search-yield audit for one frozen pimc_fight_probe directory."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import comb, isfinite
from pathlib import Path


# The legacy receipts omit act/room/stage on the opening. The original
# probe selected the first such fight and still recorded search counts by stage.
LEGACY = {"elite": dict(act=1, room="Elite", stage="other"),
          "boss": dict(act=3, room="Boss", stage="act3_boss1")}


def _lower(k, n, tail):
    """Exact one-sided Clopper-Pearson lower bound. Panels have at most 192 seeds."""
    if not k:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        if sum(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(k, n + 1)) < tail:
            lo = p
        else:
            hi = p
    return lo


def paired_effect(deltas, comparisons=1):
    """Conservative simultaneous bounds for P(win gained) minus P(win lost)."""
    n = len(deltas)
    if not n:
        return None
    plus, minus = deltas.count(1), deltas.count(-1)
    # Two tails for each of two marginal probabilities, Bonferroni over tables.
    # No independence between targets, or between gains and losses, is assumed.
    tail = .05 / (4 * comparisons)
    lower = _lower(plus, n, tail) - (1 - _lower(n - minus, n, tail))
    upper = (1 - _lower(n - plus, n, tail)) - _lower(minus, n, tail)
    return dict(n=n, gained=plus, lost=minus, net=plus - minus, delta_pp=100 * (plus - minus) / n,
                simultaneous_95_pp=[100 * lower, 100 * upper])


def validate(row, target, legacy):
    first, second = row["baseline"], row["pimc"]
    a, b = first["probe"], second["probe"]
    count, switches = row["searches"], row["switches"]
    if not (type(count) is int and type(switches) is int and 0 <= switches <= count):
        raise ValueError("Invalid search/switch counts")
    for arm in (first, second):
        if arm["seed"] != f'TIME1129_EVAL_{row["index"]:07d}':
            raise ValueError("Unpaired seed")
        if (type(arm["win"]) is not bool or arm["status"] not in ("terminal", "step_limit")
                or arm["status"] == "step_limit" and arm["win"]):
            raise ValueError("Missing or invalid paired outcome")
        if arm["probe"] is not None and type(arm["probe"]["survived"]) is not bool and not (
                arm["status"] == "step_limit" and arm["probe"]["survived"] is None):
            raise ValueError("Missing or invalid fight outcome")
    if not switches and (first["win"], first["status"], a) != (second["win"], second["status"], b):
        raise ValueError("Outcome changed without a switch")
    if not isfinite(row["seconds"]) or row["seconds"] < 0:
        raise ValueError("Invalid paired duration")
    stages = row["boss_stages"]
    if sum(s["searched"] for s in stages.values()) != count or stages[target["stage"]]["searched"] != count:
        raise ValueError("Wrong search stage")
    if not legacy:
        roots = row["roots"]
        if len(roots) != count or sum(r["choice"] != r["baseline"] for r in roots) != switches:
            raise ValueError("Inconsistent root receipts")
    if a is None and b is None and not count:
        return
    if not a or not b or not a["digest"] or not a["encounter"] or any(
        a[k] != b[k] for k in ("floor", "encounter", "digest", "hp_in")
    ):
        raise ValueError("Opening mismatch")
    if not legacy:
        if any(arm[k] != target[k] for arm in (a, b) for k in ("act", "room", "stage")) or (
                target.get("encounter") and target["encounter"] != a["encounter"]):
            raise ValueError("Wrong probe target")
        if any(r["fight"] != [a["act"], a["floor"], a["room"]] or r["boss_stage"] != a["stage"]
               for r in roots):
            raise ValueError("Search outside the target fight")


def _search_ms(row):
    # search_ms measures successful searches on the final attempt only.
    if not row["searches"]:
        return 0.0
    timing = row.get("profile", {}).get("search_ms")
    if not timing:
        return None
    if timing["count"] != row["searches"] or not isfinite(timing["mean"]) or timing["mean"] <= 0:
        raise ValueError("Invalid per-pair search timer")
    return timing["count"] * timing["mean"]


def summarize(rows, comparisons):
    effect = paired_effect([r["pimc"]["win"] - r["baseline"]["win"] for r in rows], comparisons)
    if not effect:
        return None
    roots = sum(r["searches"] for r in rows)
    timings = [_search_ms(r) for r in rows]
    duration = sum(timings) / 1000 if None not in timings and roots else None
    completed = [(r["baseline"]["probe"], r["pimc"]["probe"]) for r in rows
                 if all(r[a]["probe"]["survived"] is not None for a in ("baseline", "pimc"))]
    hp = [b["hp_out"] - a["hp_out"] for a, b in completed if a["survived"] and b["survived"]]
    return dict(
        reached=len(rows), searched=sum(r["searches"] > 0 for r in rows),
        switched=sum(r["switches"] > 0 for r in rows), successful_roots=roots,
        wins={arm: sum(r[arm]["win"] for r in rows) for arm in ("baseline", "pimc")},
        win_effect=effect, extra_wins_per_100_roots=100 * effect["net"] / roots if roots else None,
        # Express effect uncertainty at this panel's observed cost. This is
        # not a confidence interval for the future cost of running search.
        win_bounds_at_observed_100_root_cost=[x * len(rows) / roots for x in effect["simultaneous_95_pp"]]
        if roots else None,
        successful_search_seconds=duration,
        extra_wins_per_search_minute=60 * effect["net"] / duration if duration else None,
        completed=len(completed), survived_gains=sum(b["survived"] and not a["survived"] for a, b in completed),
        survived_losses=sum(a["survived"] and not b["survived"] for a, b in completed),
        both_survived=len(hp), conditional_hp_delta=sum(hp) / len(hp) if hp else None,
    )


def report(folder, *, before_index=None):
    """Never merge checkpoints. Restrict the input by seed index before reading outcomes."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    legacy = "protocol" not in manifest
    protocol = manifest.get("protocol", {})
    digest = manifest["sha256"] if legacy else protocol["checkpoint_sha256"]
    with (folder / "ema-source.npz").open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Frozen weights do not match manifest")
    targets = LEGACY if legacy else manifest["targets"]
    start = protocol.get("seed_start", 0)
    end = start + protocol.get("seeds", 192)
    stop = end if before_index is None else before_index
    if not 0 <= start < stop <= end <= 192:
        raise ValueError("Seed range outside the probe panel")
    seen = set()
    panels, failed = defaultdict(list), defaultdict(list)
    for category in ("pairs", "unmatched"):
        for path in sorted((folder / category).glob("*.json")):
            group, suffix = path.stem.rsplit("-", 1)
            index = int(suffix)
            if group not in targets or not start <= index < end or suffix != f"{index:04d}":
                raise ValueError(f"Unexpected receipt {path}")
            if index >= stop:
                continue
            row = json.loads(path.read_bytes())
            if (group, index) in seen or (row["group"], row["index"]) != (group, index):
                raise ValueError(f"Duplicate or mismatched receipt {path}")
            seen.add((group, index))
            if category == "unmatched":
                failed[group].append(index)
            else:
                validate(row, targets[group], legacy)
                shared = row.get("shared_episode", False)
                if type(shared) is not bool or shared != (manifest.get("share_unchanged", False)
                                                           and row["switches"] == 0):
                    raise ValueError("Shared receipt does not match probe settings and actions")
                if shared and row["baseline"] != row["pimc"]:
                    raise ValueError("Shared receipt has two different outcomes")
                panels[group].append(row)

    buckets = {g: defaultdict(list) for g in targets}
    for group, rows in panels.items():
        for r in rows:
            if opening := r["baseline"]["probe"]:
                buckets[group][opening["encounter"]].append(r)
    comparisons = len(targets) + sum(len(b) for b in buckets.values())
    groups = {}
    for group, target in targets.items():
        paired = panels[group]
        reached = [r for r in paired if r["baseline"]["probe"]]
        missing = failed[group]
        attempts = len(paired) + len(missing)
        net = sum(r["pimc"]["win"] - r["baseline"]["win"] for r in paired)
        skips = Counter()
        for r in paired:
            skips.update(r["skipped"])
        groups[group] = dict(
            target=target, budget=manifest.get("budgets", {}).get(group),
            matched=len(paired), not_reached=len(paired) - len(reached), unmatched_indices=missing,
            shared_episodes=sum(r.get("shared_episode", False) for r in paired),
            indices_without_receipt=stop - start - attempts, requested_reached=manifest["pairs"],
            retries=sum(r["retries"] for r in paired), skips=dict(skips),
            caps={arm: sum(r[arm]["status"] == "step_limit" for r in paired) for arm in ("baseline", "pimc")},
            matched_pair_seconds=sum(r["seconds"] for r in paired),
            attempted_win_delta_pp_range=[100 * (net + n) / attempts for n in (-len(missing), len(missing))]
            if attempts else None,
            reached_effect=summarize(reached, comparisons),
            encounters={k: summarize(v, comparisons) for k, v in sorted(buckets[group].items())},
        )
    return dict(checkpoint_sha256=digest, legacy=legacy, protocol=protocol or None,
                lane_processes=manifest.get("lane_processes", 1),
                share_unchanged=manifest.get("share_unchanged", False),
                seed_range_half_open=[start, stop], comparisons=comparisons, groups=groups)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--before-index", type=int, help="Exclude this and all later seed indices")
    options = cli.parse_args()
    print(json.dumps(report(options.folder, before_index=options.before_index), indent=2, allow_nan=False))
