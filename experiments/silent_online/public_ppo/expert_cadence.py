"""Replay a recorded PPO event timeline against one real teacher on isolated files.

Only the clock comes from the live run. Questions are archived public combat roots,
not the decisions made in those generations. Freeze the teacher's weights on purpose.
No rollout host, optimizer, GPU, or feedback queue belongs to the live run.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory
import time

from expert_learning import Inbox
from expert_search import DEFAULT_PROPOSAL, PROPOSALS
from expert_service import Session, protocol
from expert_stream import Offer, decode_target, publish, read_slot, row_digest
from pimc_eval import lower_priority
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


def timeline(rows, directory):
    """Offer one question per actor at its chosen fractional rollout position."""
    if not rows:
        raise ValueError("Missing complete generations")
    start = rows[0]["dispatch"]
    events = []
    for i, r in enumerate(rows):
        gen = r["version"]
        if (gen != rows[0]["version"] + i or r["unique"] != 24576 or r["horizon"] != 1024
                or r["shared_shards"] != 6 or r["behavior_version"] != gen-1
                or not start <= r["dispatch"] < r["barrier"] <= r["learner_start"] < r["learner_end"]
                or (i and rows[i-1]["learner_end"] > r["learner_start"])):
            raise ValueError("Need contiguous 6 by 4 lagged PPO logs with a consistent clock")
        for actor in range(6):
            offer = Offer(directory, actor, 4, r["horizon"], gen)
            at = r["dispatch"] + (r["barrier"] - r["dispatch"]) * offer.start / r["horizon"]
            events.append((at-start, "question", gen, actor))
        events.append((r["learner_start"]-start, "read", gen, 0))
        events.append((r["learner_end"]-start, "advance", gen+1, 0))
    return sorted(events)


def counts(records):
    return dict(polls=len(records), accepted=sum(r.get("accepted", 0) for r in records),
                uses=sum(r["pairs"] for r in records), nonempty=sum(bool(r["pairs"]) for r in records),
                max_age=max((r["max_age"] for r in records), default=0),
                rejected={k: sum(r.get(k, 0) for r in records) for k in ("invalid", "stale", "foreign", "duplicate")})


def save_fixtures(folder, slots, trace, sha):
    """Keep only public pairs polled by this private replay, after timing ends."""
    wanted = {key for poll in trace for key in poll["rows"]}
    hashes = {}
    for path in slots.glob("target-*.z"):
        data = read_slot(path)
        key = data["row_digest"]
        if key not in wanted:
            continue
        if data["teacher_sha"] != sha or key in hashes:
            raise ValueError("Ambiguous label or different teacher")
        decode_target(data)
        # A separate name prevents these synthetic clock values ever entering
        # an ordinary Inbox, even if a test directory is passed as the queue.
        dest = folder / f"fixture-{key}.z"
        publish(dest, data)
        hashes[key] = digest(dest)
    if wanted != hashes.keys():
        raise ValueError("Replay exceeded the fixed answer ring")
    return hashes


def measure(folder, rows, files, cfg, checkpoint, *, fixtures=False):
    logs, delays, services = [], [], []
    offered = 0
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        frozen = path / "frozen.npz"
        shutil.copyfile(checkpoint, frozen)
        sha = digest(frozen)
        if sha != digest(checkpoint):
            raise ValueError("Changed weights while copying")
        first = rows[0]["version"]
        with Session(path, cfg, first) as service:
            events = timeline(rows, service.path)
            inbox = Inbox(service.path)
            service.advance(first, frozen, sha)
            start = time.monotonic()
            for at, kind, gen, actor in events:
                if (folder / "STOP").is_file():
                    raise RuntimeError("Cadence replay stopped")
                # Test driver only. Match wall-clock pressure even when a
                # search is slow. Never wait for an individual search result.
                remaining = start + at - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                delays.append(time.monotonic() - start - at)
                if kind == "question":
                    query = read_slot(files[6 * (gen-first) + actor])
                    # The archived origin stays in the manifest. The test
                    # queue clock measures handoff delay, not source age.
                    t = time.perf_counter()
                    publish(service.path / f"offer-{actor:02d}.z", dict(query, generation=gen))
                    services.append((time.perf_counter()-t) * 1000)
                    offered += 1
                elif kind == "read":
                    pairs = inbox.take(gen)
                    logs.append(dict(generation=gen, pairs=len(pairs), **inbox.counts))
                    if fixtures:
                        logs[-1]["rows"] = [row_digest(pair[0]) for pair in pairs]
                    del pairs
                    write(folder / "progress.json", dict(**counts(logs), offered=offered, worker=service.telemetry()))
                else:
                    service.advance(gen, frozen, sha)
                    if not service.telemetry()["alive"]:
                        raise RuntimeError("Teacher exited during the cadence test")
            elapsed = time.monotonic() - start
            hashes = save_fixtures(folder, service.path, logs, sha) if fixtures else {}
        worker = read(path / f"feedback-{first}.json")
        if worker["alive"] or worker["io_errors"]:
            raise ValueError("Incomplete teacher shutdown or failed handoff")
    return dict(**counts(logs), worker=worker, offered=offered, elapsed=elapsed, fixtures=hashes,
                schedule_seconds=events[-1][0], max_lateness=max(delays), median_lateness=median(delays),
                median_publish_ms=median(services), max_publish_ms=max(services), trace=logs)


def run(args):
    from policy_options import ACTIVE

    lower_priority()
    folder = args.folder.resolve()
    if args.generations < 1 or folder.is_relative_to(MAIN.parent) or folder.exists():
        raise ValueError("Use a new private directory and a positive generation count")
    with args.metrics.open("rb") as clock:
        lines = [clock.readline() for _ in range(args.generations)]
    if not lines[-1]:
        raise ValueError("Insufficient logged generations")
    rows = [json.loads(line) for line in lines]
    inputs = sorted(args.inputs.glob("root-*.z"), key=lambda f: hashlib.sha256(("cadence"+f.name).encode()).digest())
    files = inputs[:args.generations*6]
    if len(files) != args.generations*6 or len(rows) != args.generations:
        raise ValueError("Insufficient independent questions or logged generations")
    timeline(rows, folder)
    cfg = protocol(folder, "shadow", schema=13, gamma=1., save_backed=True, act_list="seeded",
                   options=ACTIVE, runtime=args.runtime.resolve(), proposal=args.proposal)
    manifest = dict(checkpoint=digest(args.checkpoint), metrics=hashlib.sha256(b"".join(lines)).hexdigest(), frozen=True,
                    runtime=cfg["pins"], schedule=cfg["budget"], proposal=args.proposal,
                    inputs=digest(args.inputs / "sources.json"),
                    source_versions=dict(Counter(f.name.split("-")[1] for f in files)),
                    questions={f.name: digest(f) for f in files}, start=rows[0]["version"], stop=rows[-1]["version"]+1)
    if ACTIVE:
        manifest["policy_options"] = dict(ACTIVE)
    folder.mkdir(parents=True)
    write(folder / "manifest.json", manifest)
    result = measure(folder, rows, files, cfg, args.checkpoint, fixtures=args.save_fixtures)
    result.update({k: v for k, v in manifest.items() if k != "questions"})
    result.update(manifest=digest(folder / "manifest.json"))
    write(folder / "cadence.json", result)
    print({k: result[k] for k in ("offered", "accepted", "uses", "max_age", "elapsed", "worker")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("metrics", type=Path)
    cli.add_argument("--generations", type=int, default=43)
    cli.add_argument("--save-fixtures", action="store_true", help="Save public pairs for a matched CPU update")
    cli.add_argument("--runtime", type=Path, default=v.RUNTIME)
    cli.add_argument("--proposal", choices=PROPOSALS, default=DEFAULT_PROPOSAL)
    run(cli.parse_args())
