"""Offline CKPT-01 restart review. Never write a marker, start a job or authorize cleanup."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import json
import msvcrt
import os
from pathlib import Path
import shutil
import stat
import subprocess
from typing import NamedTuple
from uuid import uuid4

import psutil

import checkpoint_inventory as audit
from checkpoint_files import boundary_files, linked
from pipeline_state import sha


MIN_CHECKPOINTS = 24


class Stamp(NamedTuple):
    device: int
    inode: int
    size: int
    mtime_ns: int


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def identity(path):
    """Include replacement of a file by another of the same size."""
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and not linked(path), f"Unsafe file {path.name}")
    return Stamp(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def check_controls(run, tag=None):
    stop = run / "STOP"
    try:
        stamp = identity(stop)
    except FileNotFoundError:
        require(tag is None, "Missing EMA STOP")
        stamp = None
    else:
        require(stamp.size <= 4096, "Unexpected STOP size")
        content = stop.read_bytes()
        text = content.decode("utf-8-sig").casefold()
        require("manual pause requested" not in text and "paused at user request" not in text, "Manual pause")
        require(tag is not None and content == tag, "Unowned or changed STOP")
    reservation = run.parent / "batch-walltime-ab" / "gpu-reserved.json"
    require(not linked(reservation.parent), "Unsafe reservation directory")
    try:
        reservation.lstat()
    except FileNotFoundError:
        return stamp
    raise ValueError("GPU reservation")


@contextmanager
def locked(path, offset):
    """The supervisor uses byte zero of this existing, empty file. Never create it."""
    stamp = identity(path)
    require(stamp.size == 0, "Unexpected supervisor lock format")
    with path.open("rb") as stream:
        stream.seek(offset)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            owner = "monitor" if offset else "supervisor"
            raise ValueError(f"Busy or unavailable {owner} lock") from exc
        require(os.path.samestat(os.fstat(stream.fileno()), path.lstat()) and identity(path) == stamp,
                "Changed supervisor lock")
        yield stream  # Closing this read-only handle releases just its byte lock.


def events(run, count):
    journal = run / "segments.jsonl"
    audit.regular(journal)
    with journal.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 65536))
        tail = stream.read()
    require(tail.endswith(b"\n"), "Unfinished journal")
    lines = tail.splitlines()[-count:]
    require(len(lines) == count, "Missing journal entries")
    rows = [json.loads(line, object_pairs_hook=audit.unique_fields) for line in lines]
    require(all(isinstance(row, dict) and isinstance(row.get("segment"), str) and row["segment"]
                and row["segment"] == rows[0]["segment"] for row in rows), "Uncertain segment")
    return rows


def process_name(proc):
    if name := proc.info["name"]:
        return name.casefold()
    # Windows can expose an empty executable path for Secure System. Verify
    # the PID independently instead of skipping an unidentified process.
    tasklist = Path(os.environ["SystemRoot"]) / "System32/tasklist.exe"
    output = subprocess.check_output([tasklist, "/FI", f"PID eq {proc.pid}", "/FO", "CSV", "/NH"],
                                     timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
    rows = list(csv.reader(output.decode("oem").splitlines()))
    require(len(rows) == 1 and len(rows[0]) >= 2 and rows[0][1] == str(proc.pid) and rows[0][0],
            f"Unknown process {proc.pid}")
    return rows[0][0].casefold()


def known_workers_idle():
    """Check known workers. The caller must separately account for other GPU users and schedules."""
    scripts = {"ppo_long.py", "ppo_timed.py", "ppo_actor.py", "ppo_learner.py", "evaluate.py", "cli.py"}
    for proc in psutil.process_iter(["name"]):
        name = process_name(proc)
        if proc.pid == os.getpid() or not name.startswith(("python", "py.exe", "dotnet", "sts2headless")):
            continue
        args = proc.cmdline()
        require(args, f"Unknown worker {proc.pid}")
        if (any(Path(arg).name.casefold() in scripts for arg in args)
                or any(flag == "-m" and module.rsplit(".", 1)[-1].casefold() + ".py" in scripts
                       for flag, module in zip(args, args[1:]))
                or any("sts2headless" in arg.casefold() or "multiprocessing.spawn" in arg for arg in args)):
            return False
    return True


def check_evaluation(run, latest, current_sha256):
    """Require the ordinary EMA panel and both publications for this exact current policy."""
    version = f"v{latest:03d}"
    report = audit.read(run / f"ema-eval-{version}.json")
    folder = run / "ema-eval" / version
    require(not linked(folder.parent) and not linked(folder), "Unsafe evaluation path")
    protocol = audit.read(folder / "eval-protocol.json")
    require(report == audit.read(run / "ema-eval-latest.json") and report["evaluation_protocol"] == protocol,
            "Inconsistent EMA publication")
    for record in (report, protocol):
        require(record["schema"] == 13 and record["act_list"] == "seeded" and record["weights"] == "ema"
                and record["panel"] == "TIME1129_EVAL" and record["seeds"] == 192, "Wrong EMA panel")
    require(report["checkpoint"] == version and type(report["host_errors"]) is int and report["host_errors"] == 0
            and all(type(report[k]) is int and report[k] >= 0 for k in ("terminal_runs", "step_limits"))
            and report["terminal_runs"] + report["step_limits"] == 192, "Incomplete EMA results")
    audit.regular(folder / "receipts.json")
    receipts = json.loads((folder / "receipts.json").read_bytes(), object_pairs_hook=audit.unique_fields)
    require(isinstance(receipts, list) and len(receipts) == 192
            and {r["seed"] for r in receipts} == {f"TIME1129_EVAL_{i:07d}" for i in range(192)}
            and Counter(r["status"] for r in receipts) == Counter(terminal=report["terminal_runs"],
                                                                 step_limit=report["step_limits"]),
            "Incomplete EMA receipts")
    train = run / "train"
    require(protocol["checkpoint_sha256"] == current_sha256
            and protocol["host_sha256"] == audit.read(train / "protocol.json")["host"]
            and protocol["seed_start"] == 0 and protocol["max_episode"] == 3000
            and protocol["action_selection"] == "sample" and protocol["long_diagnostic"] is False
            and protocol["policy_options"].get("commit_smith") is True
            and set(protocol["policy_options"]) == {"commit_smith"}, "Wrong EMA identity or options")


def check_end(run, latest, start):
    rows = events(run, 2 if start is None else 3)
    first, end = rows[0], rows[-1]
    require(first["event"] == "start" and type(first["generation"]) is int
            and type(end["start_generation"]) is int and 0 <= first["generation"] == end["start_generation"] <= latest
            and end["event"] == "end" and end["emergency"] is False
            and type(end["returncode"]) is int and type(end["end_generation"]) is int
            and end["end_generation"] == latest, "No matching segment end")
    if start is None:
        require(end["reason"] is None and end["returncode"] != 0, "No confirmed unexpected exit")
    else:
        require(first == start and rows[1]["event"] == "boundary_requested"
                and rows[1]["reason"] == end["reason"] == "user" and end["returncode"] == 0
                and start["generation"] < latest, "No clean EMA handoff")
        check_evaluation(run, latest, sha(run / "train" / f"v{latest:03d}.npz"))


def snapshot(run, latest, tag):
    """Detect publication or control changes during the comparatively expensive hash checks."""
    stop = check_controls(run, tag)
    require(known_workers_idle() is True, "Active or unknown training, evaluation or host")
    train = run / "train"
    require(not linked(train), "Unsafe train directory")
    paths = [run / ".train.lock", run / "segments.jsonl", train / "protocol.json",
             *boundary_files(train, latest), train / f"v{latest - 1:03d}.npz"]
    if tag is not None:
        version = f"v{latest:03d}"
        folder = run / "ema-eval" / version
        require(not linked(folder.parent) and not linked(folder), "Unsafe evaluation path")
        reports = [run / f"ema-eval-{version}.json", run / "ema-eval-latest.json",
                   folder / "eval-protocol.json", folder / "receipts.json"]
        require(all(identity(p).mtime_ns >= stop.mtime_ns for p in reports), "Stale EMA publication")
        paths.extend(reports)
    prefixes = ("v", "boundary-", "opt-", "checkpoint-", "protocol.")
    names = {p.name for p in train.iterdir() if p.name.lower().startswith(prefixes)}
    require(not any(n.lower().endswith((".tmp", ".tmp.npz")) for n in names), "Pending publication")
    return stop, names, [identity(p) for p in paths]


@contextmanager
def monitor(run, role):
    """One uninterrupted attempt. A later invocation cannot adopt an existing STOP."""
    run = Path(run).absolute()
    require(role in ("watchdog", "ema"), "Unknown monitor")
    for path in (*reversed(run.parents), run):
        require(not linked(path), "Unsafe run directory")
    check_controls(run)
    lock = run / ".train.lock"
    with locked(lock, 1) as owner:
        check_controls(run)
        start = tag = None
        if role == "ema":
            start, = events(run, 1)
            require(start["event"] == "start", "EMA requires a running segment")
            tag = f"scheduled EMA {uuid4().hex}".encode("ascii")
        used = False

        def review(*, latest, other_bytes, ema_coverage, protocol_sha256, checkpoints=MIN_CHECKPOINTS):
            nonlocal used
            require(not owner.closed and not used, "Expired monitor attempt")
            used = True  # Never retry a failed EMA handoff after space recovers.
            require(ema_coverage is True, "Inactive or uncertain EMA coverage")
            require(type(latest) is int and latest > 0 and audit.digest(protocol_sha256), "Unpinned input")
            require(type(other_bytes) is int and other_bytes > 0
                    and type(checkpoints) is int and checkpoints >= MIN_CHECKPOINTS, "Incomplete storage budget")
            with locked(lock, 0):
                before = snapshot(run, latest, tag)
                check_end(run, latest, start)
                result = audit.inventory(run / "train", latest=latest, lagged=True, budget_checkpoints=checkpoints)
                row, = result["rows"]
                require(audit.ready(result), f"Inventory failed: {row.get('error', row['status'])}, "
                        f"{result['issues']}, {result['free_bytes']} bytes free")
                require(result["protocol_sha256"] == protocol_sha256, "Unapproved training protocol")
                require(row["optimizer_pinned"] and row["snapshot_match"] is True, "Legacy publication needs review")
                require(audit.read(run / "train/protocol.json").get("commit_smith") is True,
                        "Training protocol lacks committed Smith")
                require(snapshot(run, latest, tag) == before, "Changed inputs during preflight")
                free = min(result["free_bytes"], shutil.disk_usage(run / "train").free)
                required = audit.RESERVE + result["budget_bytes"] + other_bytes
                require(free >= required, f"Insufficient space: {free} free, {required} required")
                require(check_controls(run, tag) == before[0], "Changed STOP")
                return dict(status="candidate", monitor=role, latest=latest, behavior=latest - 1,
                            free_bytes=free, required_bytes=required, protect=row["protect"])

        yield tag, review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--latest", type=int, required=True)
    parser.add_argument("--protocol-sha256", required=True, help="Independently reviewed training protocol digest")
    parser.add_argument("--other-bytes", type=int, required=True, help="Additional peak usage through the next check")
    parser.add_argument("--checkpoints", type=int, default=MIN_CHECKPOINTS)
    parser.add_argument("--ema-coverage", action="store_true", help="Next EMA storage check independently confirmed")
    args = parser.parse_args(argv)
    try:
        with monitor(args.run, "watchdog") as (_, review):
            result = review(latest=args.latest, other_bytes=args.other_bytes, ema_coverage=args.ema_coverage,
                            protocol_sha256=args.protocol_sha256, checkpoints=args.checkpoints)
    except (*audit.ERRORS, psutil.Error, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status="hold", reason=str(exc))))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
