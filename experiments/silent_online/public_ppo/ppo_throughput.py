"""Measure consecutive overlapping PPO updates on one machine since its last boot."""

import argparse
import json
from pathlib import Path
from statistics import median


def progress(rows, elapsed, episodes):
    """Measure useful work alongside raw decisions. A menu loop can make raw speed rise."""
    result = {}
    if all("combat_decisions" in r and "macro_decisions" in r for r in rows):
        combat = sum(r["combat_decisions"] for r in rows)
        macro = sum(r["macro_decisions"] for r in rows)
        result.update(combat_per_second=combat / elapsed, macro_per_second=macro / elapsed,
                      macro_fraction=macro / (macro + combat) if macro + combat else None)
    if episodes is not None:
        # Episode receipts are written at the actor barrier. Credit the ending
        # version, even if an episode began before the measured interval.
        versions = {r["version"] for r in rows}
        fresh = [e for e in episodes if e["version"] in versions and not e.get("replayed")]
        complete = [e for e in fresh if e["status"] == "terminal"]
        limited = sum(e["status"] == "step_limit" for e in fresh)
        floors = sum(e["floor"] for e in complete)
        result.update(fresh_terminals=len(complete), fresh_step_limits=limited,
                      fresh_other=len(fresh) - len(complete) - limited,
                      fresh_terminals_per_hour=len(complete) * 3600 / elapsed,
                      fresh_terminal_floors_per_hour=floors * 3600 / elapsed,
                      fresh_steps_per_floor=sum(e["steps"] for e in complete) / floors if floors else None)
    return result


def summarize(segments, intervals=None, *, episodes=None):
    """Include cold starts and stops in wall time. Match actor n+1 with learner n."""
    if not segments or (intervals is not None and len(segments) != 1):
        raise ValueError("Supply consecutive segments or limit one segment to a fixed window")
    completed = []
    windows = []
    for rows in segments:
        if intervals is not None:
            if intervals < 1 or len(rows) < intervals + 2:
                raise ValueError("Need one cold update and two endpoints for each window")
            rows = rows[:intervals + 2]
        if len(rows) < 3:
            raise ValueError("Need at least three logged updates per segment")
        for r in rows:
            if completed and (r["version"] != completed[-1]["version"] + 1
                              or r["learner_start"] < completed[-1]["learner_end"]):
                raise ValueError("Nonconsecutive versions or clock reset")
            if not r["dispatch"] <= r["barrier"] <= r["learner_start"] < r["learner_end"]:
                raise ValueError("Invalid pipeline timestamps")
            completed.append(r)
        pairs = list(zip(rows[1:-1], rows[2:], strict=True))
        if any(abs(a["learner_start"] - b["dispatch"]) > 0.2 or "pacing_wait_seconds" in b
               for a, b in pairs):
            raise ValueError("Expected full-speed overlapping rollouts")
        elapsed = rows[-1]["learner_start"] - rows[1]["learner_start"]
        waits = [b["barrier"] - a["learner_end"] for a, b in pairs]
        # A long diagnostic can outweigh many short actor tails. Count the
        # seconds on the critical path as well as which side finished last.
        diagnostic = ["behavior_logp_max_error" in a for a, _ in pairs]
        actor_wait = [max(0, -w) for w in waits]
        learner_wait = [max(0, w) for w in waits]
        windows.append(dict(
            segment_start=rows[0]["version"], through=rows[-1]["version"], intervals=len(pairs),
            # While a trains, b collects and produces the receipts for this interval.
            decisions_per_second=sum(b["unique"] for _, b in pairs) / elapsed,
            **progress(rows[2:], elapsed, episodes),
            diagnostics=sum(diagnostic),
            actors_last=sum(w > 0 for w in waits), learner_last=sum(w < 0 for w in waits),
            overlap_intervals_s=elapsed,
            learner_wait_s=sum(learner_wait), actor_wait_s=sum(actor_wait),
            actor_wait_diagnostics_s=sum(w for w, diag in zip(actor_wait, diagnostic) if diag),
            median_actor_s=median(b["barrier"] - b["dispatch"] for _, b in pairs),
            median_learner_s=median(a["learner_end"] - a["learner_start"] for a, _ in pairs),
            median_learner_wait_s=median(learner_wait),
            median_actor_wait_s=median(actor_wait),
        ))
    # Perf-counter timestamps continue across supervisor restarts on Windows.
    # Never concatenate disjoint windows or double-count an abandoned version.
    wall_s = completed[-1]["learner_end"] - completed[0]["dispatch"]
    decisions = sum(r["unique"] for r in completed)
    return dict(windows=windows, wall_seconds=wall_s, decisions=decisions,
                wall_decisions_per_second=decisions / wall_s, wall_progress=progress(completed, wall_s, episodes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path, help="Consecutive metrics JSONL files in time order")
    parser.add_argument("--intervals", type=int, help="Limit a single segment to N warm intervals")
    parser.add_argument("--episodes", action="store_true",
                        help="Read sibling episodes-*.jsonl files for fresh terminals, floors and step limits")
    args = parser.parse_args()
    if args.intervals is not None and len(args.metrics) != 1:
        parser.error("--intervals requires one segment")
    segments, receipts = [], [] if args.episodes else None
    for path in args.metrics:
        with path.open(encoding="utf-8") as stream:
            segments.append([json.loads(line) for line in stream if line.endswith("\n")])
        if args.episodes:
            if not path.name.startswith("metrics-"):
                parser.error("--episodes requires filenames beginning with metrics-")
            with path.with_name("episodes-" + path.name[8:]).open(encoding="utf-8") as stream:
                receipts.extend(json.loads(line) for line in stream if line.endswith("\n"))
    print(json.dumps(summarize(segments, args.intervals, episodes=receipts), indent=2))
