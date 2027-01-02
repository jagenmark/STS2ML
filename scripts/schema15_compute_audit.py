"""Read-only S15 handoff snapshot. Never a launch or recovery authorization."""

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import psutil


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                raise ValueError(f"Incomplete journal write in {path}, retry after flush")
            yield json.loads(line)


def discarded(run):
    """Count only closed error tails superseded by an observed next start."""
    previous = None
    for event in records(run / "segments.jsonl"):
        if event["event"] == "start" and previous and previous["event"] == "end":
            end = previous["end_generation"]
            resume = event["start_generation"]
            if previous["reason"] == "error" and resume < end:
                metrics = previous["metrics"]
                if Path(metrics).name != metrics or not metrics.startswith("metrics-"):
                    raise ValueError("Unexpected metrics path")
                counts = dict(fresh=0, practice=0, seed_replay=0)
                learner = 0.0
                start = previous["start_generation"]
                if resume < start:
                    raise ValueError("Rollback spans multiple segments, review manually")
                rows = records(run / "train" / metrics)
                for v, row in zip(range(start, end), rows, strict=True):
                    if row["version"] != v or row["budget_update"] != v + 1:
                        raise ValueError(f"Noncontiguous update in {metrics}")
                    if v < resume:
                        continue
                    if sum(row[k] for k in counts) != row["unique"]:
                        raise ValueError(f"Inconsistent decision counts in {metrics}")
                    for key in counts:
                        counts[key] += row[key]
                    learner += row["learner_s"]
                yield dict(segment=previous["segment"], end=end, resume=resume,
                           updates=end-resume, learner_s=round(learner, 2), **counts)
        previous = event


def sample():
    jobs = {}
    for p in psutil.process_iter(["name", "ppid", "cpu_times", "create_time"]):
        info = p.info
        name = (info["name"] or "").lower()
        if p.pid == os.getpid() or not name.startswith(("python", "dotnet", "sts2headless", "pwsh")):
            continue
        cpu = info["cpu_times"]
        seconds = cpu.user + cpu.system if cpu else None
        jobs[p.pid, info["create_time"]] = (name, info["ppid"], seconds)
    return jobs


def activity():
    before = sample()
    start = time.monotonic()
    time.sleep(1)
    after = sample()
    elapsed = time.monotonic() - start
    for key, (name, parent, cpu) in after.items():
        prior = before.get(key, (None, None, None))[2]
        cores = None
        if key[1] is not None and prior is not None and cpu is not None:
            cores = round((cpu - prior) / elapsed, 2)
        yield dict(pid=key[0], parent=parent, name=name, cpu_cores=cores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    jobs = list(activity())
    latest = json.loads((run / "train/latest.json").read_bytes())
    tails = list(discarded(run))
    print(json.dumps(dict(
        observed_version=latest["version"], stop=(run / "STOP").exists(),
        available_ram_gib=round(psutil.virtual_memory().available / 2**30, 2),
        free_disk_gib=round(shutil.disk_usage(run).free / 2**30, 2),
        processes=jobs, superseded_updates=sum(t["updates"] for t in tails),
        error_tails=tails,
    ), indent=2))


if __name__ == "__main__":
    main()
