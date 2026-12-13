"""CKPT-01. Recompute lagged retention. Only --execute can remove files on a locked, stopped run."""
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

import psutil

from checkpoint_retention_preview import ema_versions, preview, regular

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "artifacts/public-ppo-schema13-v114-main/train"
LEDGER = ROOT / "docs/checkpoint-pins.json"
sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))
import checkpoint_inventory as audit
import monitor_preflight as gate
from monitor_preflight import require


def ledger():
    data = audit.read(LEDGER)
    pins = data["pins"]
    require(set(data) == {"schema_version", "pins"}
            and type(data["schema_version"]) is int and data["schema_version"] == 1
            and isinstance(pins, dict) and {"0", "21618"} <= pins.keys(),
            "Invalid pin register")
    for key, reason in pins.items():
        require(re.fullmatch(r"0|[1-9][0-9]*", key) and isinstance(reason, str) and reason.strip(),
                "Invalid pin or missing reason")
    return set(map(int, pins))


def stamp(path):
    info = regular(path)
    require(info.st_ino, f"No file identity for {path.name}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink


def physical_size(path):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    size = kernel.GetCompressedFileSizeW
    size.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    size.restype = ctypes.c_uint32
    high = ctypes.c_uint32()
    ctypes.set_last_error(0)
    low = size(str(path), ctypes.byref(high))
    if low == 0xffffffff and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) | low


def snapshot(train):
    """Cover every checkpoint input across both inventories, including shared retained weights."""
    files = {}
    for path in train.iterdir():
        if path.name.lower().startswith(("boundary-", "opt-", "checkpoint-", "timing-", "v", "protocol.")):
            require(".tmp" not in path.name.lower(), "Pending checkpoint publication")
            files[path.name] = stamp(path)
    require({"protocol.json", "v000.npz"} <= files.keys(), "Missing protocol or initial weights")
    return files


def timings(train, versions):
    """Only ppo_timed's exact receipt is disposable. Retain ambiguous sets together."""
    keep, receipts = set(), {}
    for path in train.iterdir():
        if not path.name.lower().startswith(("checkpoint-", "timing-")):
            continue
        match = re.fullmatch(r"(?:checkpoint-(?:time-)?|timing-)([0-9]+)\.json", path.name)
        require(match and int(match[1]) in versions, f"Unknown timing receipt: {path.name}")
        version = int(match[1])
        if path.name != f"checkpoint-time-{version}.json" or regular(path).st_nlink != 1:
            keep.add(version)
            continue
        data = audit.read(path)
        seconds = data.get("seconds")
        if (set(data) != {"seconds"} or type(seconds) not in (int, float)
                or not math.isfinite(seconds) or seconds < 0):
            keep.add(version)
        else:
            receipts[version] = path.name
    return keep, receipts


def private_workers_idle(train):
    # A private copy may be checked while unrelated main workers are running.
    scripts = {"ppo_long", "ppo_timed", "ppo_actor", "ppo_learner"}
    for proc in psutil.process_iter(["name"]):
        if proc.pid == os.getpid() or not gate.process_name(proc).startswith(("python", "py.exe")):
            continue
        args = proc.cmdline()
        require(args, f"Unknown process {proc.pid}")
        for i, arg in enumerate(args):
            name = Path(arg).name.casefold().removesuffix(".py").rsplit(".", 1)[-1]
            if name not in scripts:
                continue
            targets = args[i + 1:]
            require(targets, f"Unknown worker {proc.pid}")
            for target in targets:
                path = Path(target.partition("=")[2] if "=" in target else target)
                if not path.is_absolute():
                    path = Path(proc.cwd()) / path
                if path.resolve() in (train, train.parent):
                    return False
    return True


def controls(run, live, stop_sha):
    tag = None
    if live:
        handoff = ROOT / "perf04-runs/main01.lock"
        require(not audit.linked(handoff.parent), "Unsafe main handoff directory")
        try:
            handoff.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError("Main handoff reserved")
    if stop_sha is not None:
        stop = run / "STOP"
        info = regular(stop)
        require(info.st_size <= 4096 and info.st_nlink == 1, "Unsafe STOP")
        tag = stop.read_bytes()
        require(re.fullmatch(rb"scheduled EMA [0-9a-f]{32}", tag)
                and hashlib.sha256(tag).hexdigest() == stop_sha.lower(), "Unowned or changed EMA STOP")
    return tag, gate.check_controls(run, tag)


def offline_state(train, live, latest, tag):
    if live:
        # Reuse the monitor's worker, journal and fresh EMA publication checks.
        stop, _, stamps = gate.snapshot(train.parent, latest, tag)
        return stop, stamps
    require(private_workers_idle(train) is True, "Active worker")
    return gate.identity(train.parent / ".train.lock")


def plan(train, history, pins, live, execute):
    versions = {row["version"] for row in history["rows"]}
    registered = ledger()
    if not live:
        registered &= versions
    keep, receipts = timings(train, versions)
    # Advisory only. Keep the warning in the JSON report and reject it on every execution.
    if not execute and history["issues"] == ["Unpublished files newer than the latest boundary"]:
        history = dict(history, issues=[])
    result = preview(train, history, registered | set(pins) | keep, time.time())
    names = set(result["review_files"])
    names.update(receipts[v] for v in result["review_versions"] if v in receipts)
    files = []
    for version in result["review_versions"]:
        # Withdraw the marker before its dependencies, never the other way round.
        for name in (f"boundary-{version}.json", receipts.get(version), f"opt-{version}.pt",
                     f"v{version:03d}.npz", f"v{version-1:03d}.npz"):
            if name not in names:
                continue
            names.remove(name)
            path = train / name
            identity = stamp(path)
            require(identity[-1] == 1, f"Shared candidate: {name}")
            files.append(dict(name=name, identity=identity, logical_bytes=identity[2],
                              physical_bytes=physical_size(path)))
    require(not names, "Unrecognized preview candidate")
    return result, files


def check_latest(train, before):
    latest = audit.inventory(train, latest=before["latest"])
    require(audit.ready(latest) and latest["rows"] == before["rows"][-1:], "Latest check failed")


def verify(train, before, removed, report):
    after = audit.inventory(train)
    report["after"] = after["counts"]
    check_latest(train, before)
    require(not after["issues"] and after["protocol_sha256"] == before["protocol_sha256"]
            and after["rows"] == [r for r in before["rows"] if r["version"] not in removed],
            f"Retained inventory changed: {after['issues']}")


def prune(args, report):
    train = args.train.absolute()
    for path in (*reversed(train.parents), train):
        require(not audit.linked(path), f"Unsafe directory: {path}")
    train = train.resolve(strict=True)
    require(train.name == "train", "Expected a train directory")
    run = train.parent
    live = run.name.casefold() == MAIN.parent.name.casefold() or (MAIN.exists() and train.samefile(MAIN))
    execute = args.execute
    with ExitStack() as stack:
        if execute:
            require(not live or (args.stop_sha and args.expect_latest), "Main requires EMA ownership and latest")
            lock = run / ".train.lock"
            require(os.stat(lock, follow_symlinks=False).st_nlink == 1, "Shared training lock")
            for offset in (1, 0):
                stack.enter_context(gate.locked(lock, offset))
            owner = controls(run, live, args.stop_sha)
            state = offline_state(train, live, args.expect_latest, owner[0])
            if live:
                gate.check_end(run, args.expect_latest, gate.events(run, 3)[0])
            original = snapshot(train)
        elif args.stop_sha is not None:
            controls(run, live, args.stop_sha)
        evidence = stamp(LEDGER), ema_versions(run)
        before = audit.inventory(train)
        latest = before["latest"]
        report.update(latest=latest, before=before["counts"], issues=before["issues"],
                      protocol_sha256=before["protocol_sha256"])
        require(args.expect_latest in (None, latest), f"Unexpected latest v{latest}")
        result, files = plan(train, before, args.pin, live, execute)
        versions = result["review_versions"]
        report.update(retained=result["retained"], review_versions=versions, candidates=files,
                      logical_bytes=sum(f["logical_bytes"] for f in files),
                      physical_bytes=sum(f["physical_bytes"] for f in files))
        require((stamp(LEDGER), ema_versions(run)) == evidence, "Changed pins or EMA evidence")
        if not execute:
            return

        def stable():
            require(offline_state(train, live, latest, owner[0]) == state, "Changed offline handoff")
            require(controls(run, live, args.stop_sha) == owner, "Changed STOP identity")
            require((stamp(LEDGER), ema_versions(run)) == evidence, "Changed pins or EMA evidence")
            require(snapshot(train) == original, "Changed checkpoint inputs")

        check_latest(train, before)
        stable()
        report["free_before"] = shutil.disk_usage(train).free
        try:
            for file in files:
                name = file["name"]
                if name.startswith("boundary-"):
                    require((stamp(LEDGER), ema_versions(run)) == evidence, "Changed pins or EMA evidence")
                    require(snapshot(train) == original, "Changed checkpoint inputs")
                require(controls(run, live, args.stop_sha) == owner, "Changed STOP identity")
                path = train / name
                require(stamp(path) == file["identity"] == original[name], f"Changed candidate: {name}")
                os.unlink(path)
                report["deleted"].append(name)
                del original[name]
        except Exception as error:
            report["unlink_error"] = str(error)
            raise
        finally:
            deleted = files[:len(report["deleted"])]
            report["deleted_logical_bytes"] = sum(f["logical_bytes"] for f in deleted)
            report["deleted_physical_bytes"] = sum(f["physical_bytes"] for f in deleted)
            report["free_after"] = shutil.disk_usage(train).free
            report["free_delta_bytes"] = report["free_after"] - report["free_before"]
            removed = {v for v in versions if f"boundary-{v}.json" in report["deleted"]}
            verify(train, before, removed, report)
        stable()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("train", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--pin", type=int, action="append", default=[])
    parser.add_argument("--expect-latest", type=int)
    parser.add_argument("--stop-sha")
    args = parser.parse_args(argv)
    report = dict(dry_run=not args.execute, deleted=[])
    try:
        prune(args, report)
        report["status"] = "ok"
    except Exception as error:
        report.update(status="hold", reason=str(error))
    print(json.dumps(report, allow_nan=False))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
