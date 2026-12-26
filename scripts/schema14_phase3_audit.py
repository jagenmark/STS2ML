"""Read published Phase 3 training windows and matched EMA panels without loading a model."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

if __package__:
    from .schema14_audit_draws import fixed_draws
else:
    from schema14_audit_draws import fixed_draws

SWITCH = 28832
BUCKETS = ("target", "elite", "seed", "human", "explore")
MANIFEST = "bd10589fa1d1b9d00bf8831a387a9a3e7c08ca030865e094fec177e8abd69770"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def window(root, segment, start, stop, mix):
    # Only use a single known contiguous, published segment per side of the switch.
    first, token = segment["generation"], segment["segment"]
    if not first <= start < stop:
        raise ValueError("Invalid segment span")
    train = root / "train"
    suffix = f"{first}-{token}.jsonl"
    seen = {}
    counts = Counter()
    fresh = defaultdict(Counter)
    for r in rows(train / ("metrics-" + suffix)):
        v = r["version"]
        if v >= stop:
            break
        if v < start:
            continue
        if v != start + len(seen) or r["solver_mix"] != mix or r["stage"] != 2:
            raise ValueError("Unexpected update order or training stage")
        if (r["mode"], r["native_precision"], r["rows"], r["practice_lanes"], r["horizon"]) != (
                "full", "bf16", 98304, 6, 4096):
            raise ValueError("Training topology changed")
        if r["effective_rows"] != (8192 if v >= SWITCH else 4096):
            raise ValueError("Unexpected batch size")
        s = r["practice_selection"]
        if sum(s.get(f"gap_{k}_rows", 0) for k in BUCKETS) != r["practice_lanes"] * r["horizon"]:
            raise ValueError("Missing or repeated gap rows")
        if sum(n for k, n in s.items() if k.startswith("gap_opening_")) != (
                s.get("gap_target_rows", 0) + s.get("gap_elite_rows", 0)):
            raise ValueError("Opening counts do not reconcile")
        if r["mode_full_rows"] + r["mode_practice_rows"] != r["rows"]:
            raise ValueError("Incomplete mode counts")
        counts.update({k: n for k, n in s.items() if k.startswith(
            ("gap_", "human_chain_", "rows_a3_boss", "seed_starts"))})
        seen[v] = r
        if v == stop - 1:
            break
    if len(seen) != stop - start:
        raise ValueError("Incomplete window")
    for e in rows(train / ("episodes-" + suffix)):
        v = e["version"]
        if v >= stop:
            break
        if v < start:
            continue
        if e.get("practice") or e.get("seed_replay") or type(e["win"]) is not bool:
            raise ValueError("Unexpected non-fresh episode")
        fresh[v].update(n=1, **{k: int(e[k]) for k in ("win", "a1", "a2", "act3_boss1_clear", "step_limit")})
        if v == stop - 1 and fresh[v]["n"] == (
                seen[v]["terminal"] - seen[v]["practice_episodes"] - seen[v]["seed_replay_episodes"]):
            break
    for v, r in seen.items():
        if fresh[v]["n"] != r["terminal"] - r["practice_episodes"] - r["seed_replay_episodes"]:
            raise ValueError("Terminal count mismatch")
    totals = sum(fresh.values(), Counter())
    blocks = [sum((fresh[v] for v in range(i, i + 16)), Counter()) for i in range(start, stop, 16)]
    return dict(start=start, stop_exclusive=stop, mix=mix, fresh=totals,
                fresh_pct=100 * totals["win"] / totals["n"],
                fresh_pct_16=[round(100 * b["win"] / b["n"], 3) for b in blocks],
                combat_start_kl_16=[round(median(seen[v]["combat_start_kl"] for v in range(i, i + 16)), 6)
                                    for i in range(start, stop, 16)],
                modes=Counter(r["memory_mode"] for r in seen.values()), exposure=counts,
                medians={k: median(r[k] for r in seen.values())
                         for k in ("combat_start_kl", "macro_start_kl", "ema_decay", "combat_behavior_kl",
                                   "combat_clip", "full_combat_start_kl", "practice_combat_start_kl")},
                sums={k: sum(r[k] for r in seen.values()) for k in (
                    "practice_episodes", "practice_wins", "seed_replay_episodes", "seed_replay_wins",
                    "clipped_steps", "value_outside_rows", "continuation_outside_rows")})


def bootstrap_sums(diff):
    # Avoid NumPy startup for standalone audits. Import to wait for initialization
    # if another thread has already started loading it.
    if sys.modules.get("numpy") is not None:
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            indices = fixed_draws(np)
            if indices is not None:
                totals = np.asarray(diff, dtype=np.int8)[indices].sum(axis=1, dtype=np.int16)
                totals.sort()
                return totals.tolist()
    rng = random.Random(28832)
    return sorted(sum(rng.choices(diff, k=192)) for _ in range(10000))


def compare(old, new):
    indexed = [{r["seed"]: r for r in panel} for panel in (old, new)]
    expected = {f"S14_EVAL_{i:07d}" for i in range(192)}
    if any(len(p) != 192 for p in (old, new)) or any(set(x) != expected for x in indexed):
        raise ValueError("Unpaired evaluation")
    if any(r["status"] not in ("terminal", "step_limit") or type(r["win"]) is not bool
           or (r["step_limit"] and r["win"]) for r in old + new):
        raise ValueError("Incomplete panel")
    result = {}
    for key in ("a1", "a2", "reached_a3_boss", "act3_boss1_clear", "win"):
        a, b = [{s for s, r in x.items() if r[key]} for x in indexed]
        result[key] = dict(before=len(a), after=len(b), gained=len(b-a), lost=len(a-b))
    # Resample matched game seeds, including both concordant outcomes.
    w = result["win"]
    diff = [int(indexed[1][s]["win"]) - int(indexed[0][s]["win"]) for s in sorted(expected)]
    if w["gained"] + w["lost"] >= 10:
        boot = bootstrap_sums(diff)
        w["paired_bootstrap_95_pp"] = [round(100 * boot[i]/192, 3) for i in (249, 9749)]
    w["delta_pp"] = 100 * sum(diff) / 192
    return result


def audit(root, size, baseline, endpoint):
    if not (16 <= size <= 160 and size % 16 == 0 and baseline < SWITCH < endpoint):
        raise ValueError("Expected a multiple of 16 and panels around v28832")
    latest = read(root / "train/latest.json")
    if latest["manifest"] != MANIFEST or latest["version"] < SWITCH + size:
        raise ValueError("Incomplete publication")
    events = list(rows(root / "segments.jsonl"))
    indices = [i for i, e in enumerate(events) if e.get("generation") == SWITCH]
    if len(indices) != 1 or indices[0] < 2:
        raise ValueError("Missing or repeated switch")
    idx = indices[0]
    before, end, after = events[idx-2:idx+1]
    if (before["event"] != "start" or end["event"] != "end" or end["segment"] != before["segment"]
            or end["end_generation"] != SWITCH or after["event"] != "start"):
        raise ValueError("Ambiguous segment history")
    for e in events[idx+1:]:
        if e.get("generation", e.get("end_generation", -1)) < SWITCH + size:
            raise ValueError("Window crosses another segment")
    result = dict(before=window(root, before, SWITCH-size, SWITCH, "gap-v3"),
                  after=window(root, after, SWITCH, SWITCH+size, "gap-v4"))
    panels = []
    for v in (baseline, endpoint):
        d = read(root / f"paired-evals/v{v}-192.json")
        if (d["checkpoint"], d["games"], d["weights"], d["manifest"], d["menu_rules"],
                d["act_list"], d["half_life"]) != (f"v{v}", 192, "ema", MANIFEST,
                "s14-fast18b-seeded-a10-v2", "seeded", 40000000 if v > SWITCH else 10000000):
            raise ValueError("Incompatible panel")
        panels.append(d)
    result["versions"] = [baseline, endpoint]
    result["pre_switch_ema_mass"] = 2 ** (-(endpoint-SWITCH) * 98304 / 40000000)
    for mode in ("sampled", "greedy"):
        suffix = "-greedy" if mode == "greedy" else ""
        report = read(root / f"ema-eval-v{endpoint}{suffix}.json")
        paired = compare(panels[0][mode], panels[1][mode])
        if (report["checkpoint"] != f"v{endpoint}" or report["policy"] != mode
                or report["host_errors"] or report["strength"]["wins"]["count"] != paired["win"]["after"]):
            raise ValueError("Mismatched report")
        points = report["value_calibration"]
        for point in points.values():
            if (not math.isclose(2*point["win_auc"]-1, point["win_rank_biserial"])
                    or sum(b["runs"] for b in point["buckets"]) != point["runs"]):
                raise ValueError("Invalid calibration")
        result[mode] = dict(paired=paired, calibration=points)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("artifacts/public-ppo-schema14-v114-main"))
    cli.add_argument("--size", type=int, default=64)
    cli.add_argument("--baseline", type=int, default=28288)
    cli.add_argument("--endpoint", type=int, default=28836)
    args = cli.parse_args()
    print(json.dumps(audit(args.root, args.size, args.baseline, args.endpoint),
                     indent=2, allow_nan=False, sort_keys=True))
