"""Reproduce the six historical allocation audits and five paired transitions."""

import argparse
import json
from pathlib import Path

from .historical_validation import compare, losses
from .report import HISTORY
from .solver_budget import simulate
from .solver_cost import analyze


def replay(report, evaluator):
    panels, costs = {}, {}
    for job, row in report["solver"].items():
        version = row["version"]
        if version not in HISTORY:
            continue
        if (
            len(job) != 64
            or any(c not in "0123456789abcdef" for c in job)
            or row["source"] not in ("inbox", "quarantine")
            or version in panels
        ):
            raise ValueError("Invalid or ambiguous historical job")
        path = evaluator / row["source"] / (job + ".json")
        obj = json.loads(path.read_bytes())
        if obj["job_id"] != job or obj["version"] != version or obj["status"] != row["status"]:
            raise ValueError("Review changed since snapshot")
        panels[version] = losses(obj)
        costs[version] = analyze(obj)
    if set(panels) != set(HISTORY):
        raise ValueError("Expected complete v512 through v6656 review history")
    transitions = []
    versions = sorted(panels)
    for a, b in zip(versions, versions[1:]):
        transitions.append(
            dict(
                previous=a,
                current=b,
                actor_change=a < 5632 <= b,
                comparison=compare(panels[a], panels[b]),
                budget=simulate(panels[a], panels[b]),
            )
        )
    return dict(
        decision="abstain",
        scope="Retrospective verified losses only",
        worker_costs=costs,
        transitions=transitions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--evaluator", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            replay(json.loads(args.snapshot.read_bytes()), args.evaluator),
            indent=2,
            allow_nan=False,
        )
    )
