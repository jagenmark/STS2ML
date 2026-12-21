"""Steady-state Phase 4 throughput from consecutive run.json records."""

from math import isfinite
from statistics import fmean, median, quantiles

ROWS = 24 * 4096
RESERVED = 6 * 4096
GAP = ("target", "elite", "seed", "human", "explore")


def predict(intervals, collection_factor=1.0, learner_saved_s=0.0):
    """Keep measured overhead fixed and take the slower branch separately each update."""
    if not intervals or not isfinite(collection_factor) or collection_factor <= 0:
        raise ValueError("Expected intervals and a positive collection speed factor")
    if not isfinite(learner_saved_s) or learner_saved_s < 0:
        raise ValueError("Invalid learner savings")
    times = []
    limited = 0
    for row in intervals:
        d, c, learner = row["d"], row["c"], row["l"]
        if not (isfinite(d) and 0 < c <= d and learner_saved_s < learner <= d):
            raise ValueError("Invalid branch time or learner savings")
        new_c, new_l = c / collection_factor, learner - learner_saved_s
        times.append(d - max(c, learner) + max(new_c, new_l))
        limited += new_l >= new_c
    old, new = fmean(r["d"] for r in intervals), fmean(times)
    return dict(
        collection_factor=collection_factor,
        learner_saved_s=learner_saved_s,
        interval_s=new,
        decisions_s=ROWS / new,
        speedup=old / new,
        saved_s=old - new,
        learner_limited_count=limited,
    )


def _validate(row, version):
    gap = [row["gap"].get(f"gap_{name}_rows", 0) for name in GAP]
    practice, replay, fresh = row["practice"], row["seed_replay"], row["fresh"]
    if (
        row["version"] != version
        or (row["rows"], row["steps"], row["micro"], row["target"], row["epochs"])
        != (ROWS, 24, 512, 1024, 2)
        or row["nonfinite"] != 0
        or not isfinite(row["loss"])
        or min(*gap, practice, replay, fresh) < 0
        or sum(gap) != RESERVED
        or replay != row["gap"].get("gap_seed_rows", 0)
        or practice + replay > RESERVED
        or practice + replay + fresh != ROWS
        or row["lag"] != int(version >= 4)
        or row["critic_only"] != (version <= 2)
    ):
        raise ValueError(f"Unmatched Phase 4 workload at v{version}")


def baseline(run):
    """Exclude the two critic warmups, first policy update and unpaired final update."""
    rows = run["updates"]
    if "error" in run or run["shape"] != [4, 256, 768] or len(rows) < 5:
        raise ValueError("Expected a healthy Phase 4 run with a warm interval")
    for version, row in enumerate(rows, 1):
        _validate(row, version)

    intervals = []
    warm = rows[3:-1]
    for row, following in zip(warm, rows[4:], strict=True):
        version = row["version"]
        if not row["overlap"] or row.get("next_collect_s") != following["collect_s"]:
            raise ValueError(f"Unmatched concurrent collection at v{version}")
        # collect_s belongs to the input batch. Only next_collect_s overlaps this learner.
        d = following["start_time"] - row["start_time"]
        c, learner = row["next_collect_s"], row["learner_s"]
        if not (isfinite(d) and 0 < c <= d and 0 < row["stage_and_target_s"] <= learner <= d):
            raise ValueError(f"Invalid clocks at v{version}")
        intervals.append(dict(version=version, d=d, c=c, l=learner, fixed_s=d - max(c, learner)))

    times = [r["d"] for r in intervals]
    fixed = fmean(r["fixed_s"] for r in intervals)
    learner = fmean(r["l"] for r in intervals)
    return dict(
        intervals=intervals,
        warm_intervals=len(warm),
        decisions=len(warm) * ROWS,
        wall_seconds=sum(times),
        interval_s=fmean(times),
        p50_s=median(times),
        p95_s=quantiles(times, n=20, method="inclusive")[-1] if len(times) > 1 else times[0],
        decisions_s=ROWS / fmean(times),
        next_collect_s=fmean(r["c"] for r in intervals),
        learner_s=learner,
        stage_and_target_s=fmean(r["stage_and_target_s"] for r in warm),
        shard_bytes=fmean(r["shard_bytes"] for r in warm),
        fixed_s=fixed,
        exposed_collect_s=fmean(max(0, r["c"] - r["l"]) for r in intervals),
        learner_last_count=sum(r["learner_last"] for r in warm),
        learner_only_decisions_s=ROWS / learner,
        ceiling_decisions_s=ROWS / (learner + fixed),
        scenarios=[predict(intervals, factor) for factor in (1.25, 1.5, 2.0, 3.0)],
    )
