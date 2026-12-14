"""Reconstruct published Schema 14 phase 2 intervals. Read only, no simulator or GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "artifacts/public-ppo-schema14-v114-main"
ROWS = 49152
REQUIRED = dict(stage=1, unique=ROWS, rows=ROWS, horizon=2048, rate=0.0001,
                policy_lag=1, epochs=2, optimizer_steps=24, micro_rows=512,
                target_rows=1024, effective_rows=4096, gamma=1, combat_lambda=.95,
                macro_lambda=.95, learner_bf16=True, head_bf16=True, cpu_packer=True,
                singleton_bypass=True, save_backed=True, practice_openings="first-choice-v1",
                practice_selector="uncertainty-hp-v1", practice_rule="ad-silent-51b6ccba-single-v1")


def published(main, start, end):
    """Include the right timestamp only after its own update has been published."""
    train = main / "train"
    latest = json.loads((train / "latest.json").read_bytes())
    if not 0 <= start < end < latest["version"]:
        raise ValueError(f"Need published inputs {start} through {end}, latest is {latest['version']}")
    if json.loads((train / "protocol.json").read_bytes()) != dict(schema=14, manifest=latest["manifest"]):
        raise ValueError("Inconsistent latest and protocol")
    segments = []
    for line in (main / "segments.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        if event["event"] == "start":
            # A resumed generation invalidates the entire earlier uncommitted tail.
            while segments and segments[-1][0] >= event["generation"]:
                segments.pop()
            segments.append((event["generation"], event["segment"]))
    data = {}
    for index, (first, sid) in enumerate(segments):
        stop = segments[index + 1][0] if index + 1 < len(segments) else latest["version"]
        if stop <= start or first > end:
            continue
        path = train / f"metrics-{first}-{sid}.jsonl"
        with path.open("rb") as stream:
            for version, raw in enumerate(stream, first):
                if version >= stop or version > end:
                    break
                if version < start:
                    continue
                row = json.loads(raw)
                if (row["version"] != version or row["behavior_version"] != version-1
                        or row["manifest"] != latest["manifest"]
                        or any(row.get(k) != v for k, v in REQUIRED.items())):
                    raise ValueError(f"Inconsistent schedule or contract at input v{version}")
                if (not all(math.isfinite(x) for x in row.values() if isinstance(x, float))
                        or row["practice_rows"] <= 0 or row["practice_selection"]["draws"] <= 0
                        or row["update_seconds"] <= 0
                        or not all(row["free"][k] >= bound for k, bound in
                                   (("ram", 4), ("commit", 7.5), ("disk", 15)))):
                    raise ValueError(f"Invalid health receipt at input v{version}")
                data[version] = (sid, row, raw)
    if list(data) != list(range(start, end + 1)):
        raise ValueError("Incomplete published interval")
    return list(data.values())


def report(data):
    rows = [r for _, r, _ in data]
    samples = rows[:-1]
    deltas = [b["learner_start"] - a["learner_start"] for a, b in zip(rows, rows[1:])]
    if min(deltas) <= 0 or any(b["decisions"] - a["decisions"] != ROWS for a, b in zip(rows, rows[1:])):
        raise ValueError("Discontinuous clock or decision counter")
    seconds = sum(deltas)
    return dict(first=rows[0]["version"], end_exclusive=rows[-1]["version"],
                segments=list(dict.fromkeys(s for s, _, _ in data)),
                sha256=hashlib.sha256(b"".join(raw for _, _, raw in data)).hexdigest(),
                intervals=len(deltas), decisions=ROWS * len(deltas), seconds=round(seconds, 6),
                decisions_per_second=round(ROWS * len(deltas) / seconds, 2),
                mean_interval_seconds=round(statistics.mean(deltas), 6),
                mean_learner_seconds=round(statistics.mean(r["update_seconds"] for r in samples), 6),
                practice_rows=sum(r["practice_rows"] for r in samples),
                practice_rejected=sum(r["practice_rejected"] for r in samples),
                selection_draws=sum(r["practice_selection"]["draws"] for r in samples),
                min_free_gib={k: round(min(r["free"][k] for r in rows), 3)
                              for k in ("ram", "commit", "disk")},
                intervals_seconds=[round(d, 6) for d in deltas])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    print(json.dumps(report(published(MAIN, args.start, args.end)), indent=2, allow_nan=False))
