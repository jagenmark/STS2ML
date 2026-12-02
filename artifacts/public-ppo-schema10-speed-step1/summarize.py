"""Reproduce the benchmark tables from the generation and process logs."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys


HERE = Path(__file__).resolve().parent
GIB = 1024**3
MIB = 1024**2


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def warm_run(tag):
    run = HERE / tag
    cold, *warm = jsonl(run / "train/metrics-1755.jsonl")
    assert len(warm) >= 8 and all(row["unique"] == 3072 for row in warm)
    last = warm[-1]
    saved = last["version"] + 1
    checkpoint = json.loads((run / f"train/checkpoint-time-{saved}.json").read_text())["seconds"]
    seconds = last["seconds"] - cold["seconds"] + checkpoint
    ram = [row for row in jsonl(run / "ram.jsonl")
           if warm[0]["dispatch"] <= row["perf_counter"] <= last["learner_end"] + checkpoint]
    return dict(
        generations=len(warm), decisions=sum(row["unique"] for row in warm),
        seconds=seconds, decisions_per_second=sum(row["unique"] for row in warm) / seconds,
        actor_s=mean(row["barrier"] - row["dispatch"] for row in warm),
        learner_s=mean(row["learner_end"] - row["learner_start"] for row in warm),
        learner_update_s=mean(row["update_seconds"] for row in warm),
        checkpoint_s=checkpoint,
        vram_allocated_peak_mib=max(row["vram_peak_allocated"] for row in warm) / MIB,
        vram_reserved_peak_mib=max(row["vram_peak_reserved"] for row in warm) / MIB,
        ram_private_median_gib=median(row["private_bytes"] for row in ram) / GIB,
        ram_private_peak_gib=max(row["private_bytes"] for row in ram) / GIB,
        ram_rss_peak_gib=max(row["rss_bytes"] for row in ram) / GIB,
        available_ram_min_gib=min(row["system_available_bytes"] for row in ram) / GIB,
        full_diagnostics_boundaries=[row["version"] + 1 for row in warm
                                     if "value_mse_after" in row],
    )


def actor_profile():
    profile = HERE / "profile"
    records = [row for path in sorted(profile.glob("profile-actor*.jsonl"))
               for row in jsonl(path) if row["version"] > 1755]
    generations = {row["version"] for row in records}
    assert len(records) == 12 * len(generations)
    lane_seconds = sum((Counter(row["lane_seconds"]) for row in records), Counter())
    calls = sum((Counter(row["calls"]) for row in records), Counter())
    measured = lane_seconds.total()
    decisions = 3072 * len(generations)
    return dict(
        generations=len(generations), decisions=decisions, lane_seconds=lane_seconds,
        calls=calls, fraction_of_measured={k: v / measured for k, v in lane_seconds.items()},
        lane_ms_per_decision={k: 1000 * v / decisions for k, v in lane_seconds.items()},
        actor_barrier_seconds=mean(
            row["barrier"] - row["dispatch"]
            for row in jsonl(profile / "train/metrics-1755.jsonl")[1:]
        ),
    )


if __name__ == "__main__":
    runs = {tag: warm_run(tag) for tag in sys.argv[1:]}
    print(json.dumps(dict(runs=runs, actor_profile=actor_profile()), indent=2))
