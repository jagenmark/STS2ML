"""Read one PERF-05 segment without importing the training stack."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(rows):
    if len(rows) < 3:
        raise ValueError("Need two startup updates and at least one complete interval")
    for previous, row in zip(rows, rows[1:]):
        if (row["version"] != previous["version"] + 1 or row["seconds"] <= previous["seconds"]
                or row["unique"] != 24576 or row["behavior_version"] != previous["version"]
                or row["target_unique_per_second"] != 2500):
            raise ValueError("Unexpected interval or protocol")
    # The second collection can run entirely inside the first (cold) update.
    warm = rows[2:]
    elapsed = rows[-1]["seconds"] - rows[1]["seconds"]
    wait = sum(r["pacing_wait_seconds"] for r in warm)
    decisions = sum(r["unique"] for r in warm)
    return dict(first=rows[1]["version"], last=rows[-1]["version"], intervals=len(warm),
                elapsed_s=elapsed, actual_dps=decisions / elapsed,
                estimated_without_pacing_dps=decisions / (elapsed - wait), wait_s=wait,
                collection_s=mean(r["barrier"] - r["dispatch"] for r in warm),
                slowest_unqueued_s=mean(max(t - q for t, q in zip(
                    r["actor_seconds"], r["actor_queue_seconds"], strict=True)) for r in warm),
                update_s=mean(r["update_seconds"] for r in warm),
                learner_wall_s=mean(r["learner_end"] - r["learner_start"] for r in warm),
                deferred=sum(r["memory_deferred_rollout"] for r in warm),
                six=sum(r["actor_concurrency"] == 6 for r in warm),
                # Row v publishes W[v+1]. Row v+2 must collect with that exact policy.
                lag_errors=sum(a["sha"] != b["behavior_sha"] for a, b in zip(rows, warm)),
                resource_mismatches=sum(r["shared_shards"] != 6 or r["idle_trim_hosts"] != 24 for r in rows),
                replay_errors=sum(r["replay_save_capture_failures"] + r["replay_save_restore_failures"]
                                  for r in rows),
                resets=sum(r["segment_restore_resets"] for r in rows),
                invalid_updates=sum(not (r["optimizer_steps"] == 48 and r["critic_refresh"]["mode"] == "local"
                                         and r["critic_refresh"]["anchors"] > 0
                                         and r["critic_refresh"]["successors"] == 0) for r in rows))


def report(root, segment, last=None, through=None):
    if not segment.isalnum():
        raise ValueError("Expected a segment ID")
    path, = (root / "train").glob(f"metrics-*-{segment}*.jsonl")
    ident = path.stem.split("-")[-1]
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    result = summarize([r for r in rows if last is None or r["version"] <= last])
    if last is not None and result["last"] != last:
        raise ValueError("Requested version unavailable")
    with (root / "ram.jsonl").open("rb") as stream:
        key = ident.encode()
        ram = [json.loads(line) for line in stream if key in line and line.endswith(b"\n")]
    if through is not None:
        ram = [r for r in ram if r["seconds"] <= through]
    with (root / "segments.jsonl").open() as stream:
        journal = [json.loads(line) for line in stream if line.endswith("\n")]
    events = [r for r in journal if r.get("segment") == ident]
    start = journal.index(events[0])
    prior = list(reversed(journal[:start]))
    supervisor = next(i for i, r in enumerate(prior) if r["event"] == "supervisor")
    return dict(**result, segment=ident, samples=len(ram), sampled_through_s=ram[-1]["seconds"],
                min_available_gib=min(r["available"] for r in ram) / 2**30,
                min_commit_gib=min(r["commit_free"] for r in ram) / 2**30,
                max_private_gib=max(r["private"] for r in ram) / 2**30,
                prior_restarts=sum(r["event"] == "start" for r in prior[:supervisor]),
                events=[[r["event"], r.get("reason"), r.get("returncode"), r.get("emergency")] for r in events])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("segment")
    parser.add_argument("--last", type=int)
    parser.add_argument("--through", type=float, help="Last RAM sample in supervisor seconds")
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.segment, args.last, args.through), indent=2))
