"""Read-only experiment inventory, peak budget and PPO shard audit. JSON to stdout."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import time


GIB = 1 << 30
RESERVE = 10 * GIB
POOLS = ("output", "fallback", "temp", "engine")
TEMP_PATTERNS = {
    "actor_logs": (r"tmp[a-z0-9_]{8}", r"game-\d+-\d+", r"engine\.log"),
    "clone_helpers": (r"sts2-encounter-host-[a-z0-9_]{8}", None),
}


@dataclass(frozen=True)
class File:
    identity: tuple
    logical: int
    allocated: int
    links: int
    compressed: bool


if os.name == "nt":
    import ctypes as ct
    from ctypes import wintypes as wt

    class StandardInfo(ct.Structure):
        _fields_ = [("allocation", ct.c_int64), ("size", ct.c_int64), ("links", wt.DWORD),
                    ("pending_delete", ct.c_ubyte), ("directory", ct.c_ubyte)]

    class FileId(ct.Structure):
        _fields_ = [("volume", ct.c_uint64), ("index", ct.c_ubyte * 16)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
    create.restype = wt.HANDLE
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD]
    close = kernel.CloseHandle
    close.argtypes = [wt.HANDLE]

    def metadata(path):
        # FILE_READ_ATTRIBUTES, share read/write/delete, OPEN_EXISTING, OPEN_REPARSE_POINT.
        handle = create(str(path), 0x80, 7, None, 3, 0x200000, None)
        if handle == wt.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            standard, key, tag = StandardInfo(), FileId(), (wt.DWORD * 2)()
            # FileStandardInfo, FileIdInfo and FileAttributeTagInfo on the same handle.
            for kind, value in ((1, standard), (18, key), (9, tag)):
                if not query(handle, kind, ct.byref(value), ct.sizeof(value)):
                    raise ct.WinError(ct.get_last_error())
            if (tag[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT or standard.directory
                    or standard.pending_delete or not standard.links or not any(key.index)
                    or min(standard.size, standard.allocation) < 0):
                raise ValueError(f"Unstable file or reparse point: {path}")
            return File((key.volume, bytes(key.index)), standard.size, standard.allocation,
                        standard.links, bool(tag[0] & stat.FILE_ATTRIBUTE_COMPRESSED))
        finally:
            close(handle)
else:
    def metadata(path):
        item = os.lstat(path)
        if not stat.S_ISREG(item.st_mode) or not item.st_ino or not item.st_nlink:
            raise ValueError(f"Expected stable regular file: {path}")
        return File((item.st_dev, item.st_ino), item.st_size, item.st_blocks * 512,
                    item.st_nlink, False)


def linked(item):
    return (stat.S_ISLNK(item.st_mode)
            or bool(getattr(item, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def checked_path(path, *, planned=False, allow_file=False):
    """Reject linked ancestors and find the existing prefix of a planned location."""
    for part in [*reversed(path.parents), path]:
        try:
            item = os.lstat(part)
        except FileNotFoundError:
            if planned and part != part.parent:
                return part.parent
            raise
        file_ok = allow_file and part == path and stat.S_ISREG(item.st_mode)
        if linked(item) or not (stat.S_ISDIR(item.st_mode) or file_ok):
            raise ValueError(f"Expected a direct path without reparse points: {part}")
    return path


def category(name):
    name = name.lower()
    if name == "engine.log":
        return "engine"
    if re.fullmatch(r"g\d+-actor\d+(?:\.tmp)?\.npz", name):
        return "fallback"
    if re.fullmatch(r"v\d+(?:\.tmp)?\.npz", name):
        return "weights"
    if name.startswith(("opt-", "boundary-")):
        return "checkpoint"
    if name.endswith((".jsonl", ".log", ".stderr")):
        return "logs"
    return "other"


def walk(root, counts, exclude=None, pattern=()):
    # A final None selects the entire matched subtree, otherwise match a file.
    if pattern == (None,):
        pattern = ()
    parent = os.lstat(root)
    if linked(parent):
        raise ValueError(f"Unexpected reparse point: {root}")
    with os.scandir(root) as entries:
        for entry in entries:
            if pattern and not re.fullmatch(pattern[0], entry.name):
                continue
            path = Path(entry.path)
            if path == exclude:
                continue
            item = entry.stat(follow_symlinks=False)
            if linked(item):
                counts["skipped_reparse"] += 1
            elif stat.S_ISDIR(item.st_mode):
                if len(pattern) == 1:
                    continue
                # Windows DirEntry.stat can omit the device and file ID.
                child = os.lstat(path)
                if linked(child) or child.st_dev != parent.st_dev:
                    raise ValueError(f"Nested volume: {path}")
                yield from walk(path, counts, exclude, pattern[1:])
            elif stat.S_ISREG(item.st_mode):
                if len(pattern) <= 1:
                    yield path
            else:
                raise ValueError(f"Unsupported file: {path}")


def inventory(roots, *, planned=False, patterns=None):
    """Count names per path and allocation per volume/file ID in argument order."""
    seen = {}
    totals, kinds, scopes = Counter(), {}, {}
    volumes = {}
    for label, root in roots.items():
        existing = checked_path(root, planned=planned, allow_file=not planned and not patterns)
        source = os.lstat(existing)
        volumes[label] = (source.st_dev, existing)
        counts = Counter(paths=0, logical=0, files=0, unique_logical=0, allocated=0,
                         compressed=0, linked_paths=0, skipped_reparse=0)
        scopes[label] = counts
        exclude = roots.get("temp") if planned and label == "output" else None
        pattern = patterns[label] if patterns else ()
        if root != existing:
            paths = ()
        elif stat.S_ISREG(source.st_mode):
            paths = (root,)
        else:
            paths = walk(root, counts, exclude, pattern)
        for path in paths:
            item = metadata(path)
            counts["paths"] += 1
            counts["logical"] += item.logical
            if item.links > 1:
                counts["linked_paths"] += 1
            if item.identity in seen:
                previous, n = seen[item.identity]
                if previous != item or n >= item.links:
                    raise ValueError(f"Changed link or duplicate path: {path}")
                seen[item.identity] = item, n + 1
                continue
            seen[item.identity] = item, 1
            kind = category(path.name)
            bucket = kinds.setdefault(kind, Counter())
            for group in (counts, bucket):
                group["files"] += 1
                group["unique_logical"] += item.logical
                group["allocated"] += item.allocated
                group["compressed"] += int(item.compressed)
            if planned:
                if kind in ("engine", "fallback"):
                    if (kind == "engine") != (label == "temp"):
                        raise ValueError(f"Unexpected {kind} location: {path}")
                    counts[kind] += item.allocated
        totals.update(counts)
    totals["outside_link_bytes"] = sum(f.allocated for f, n in seen.values() if n < f.links)
    totals["within_scope_bytes"] = totals["allocated"] - totals["outside_link_bytes"]
    return dict(total=totals, roots=scopes, kinds=kinds), volumes


def budget(snapshot, volumes, limits, margin):
    """Check remaining peak commitments on each volume. Never credit unused space twice."""
    amounts = {}
    drives = {}
    warnings = []
    for root, special in (("output", "fallback"), ("temp", "engine")):
        counts = snapshot["roots"][root]
        amounts[special] = counts[special]
        amounts[root] = counts["allocated"] - counts[special]
        volume, path = volumes[root]
        free = shutil.disk_usage(path).free
        drive = drives.setdefault(volume, dict(roots=[], free=free, remaining=0))
        drive["free"] = min(free, drive["free"])
        drive["roots"].append(root)
        for key in (root, special):
            used, cap = amounts[key], limits[key]
            drive["remaining"] += max(0, cap - used)
            if used > cap:
                warnings.append(f"{key} over budget")
            elif cap and 5 * used >= 4 * cap:
                warnings.append(f"{key} at or above 80%")
    for drive in drives.values():
        drive["required_free"] = RESERVE + margin + drive["remaining"]
        drive["headroom"] = drive["free"] - drive["required_free"]
        if drive["headroom"] < 0:
            warnings.append(f"Insufficient space for {','.join(drive['roots'])}")
    if snapshot["total"]["skipped_reparse"]:
        warnings.append("Reparse points excluded from budget")
    if snapshot["total"]["outside_link_bytes"]:
        warnings.append("Allocation shared with files outside the job")
    return dict(used=amounts, limits=limits, reserve=RESERVE, margin=margin,
                volumes=list(drives.values()), warnings=warnings)


def audit_shards(rows):
    """Completed generations can reveal short-lived disk shards missed between scans."""
    updates = actors = disk = lower = upper = peak = raw_peak = 0
    for row in rows:
        shared, size, raw = row["shared_shards"], row["shard_bytes"], row["shard_raw_bytes"]
        timings = row["actor_seconds"]
        if (not isinstance(timings, list) or not timings
                or any(type(n) is not int for n in (shared, size, raw))
                or not 0 <= shared <= len(timings) or min(size, raw) <= 0):
            raise ValueError("Invalid actor or shard counters")
        updates += 1
        actors += len(timings)
        disk += len(timings) - shared
        if shared == 0:
            lower += size
        if shared < len(timings):
            upper += size
        peak = max(peak, size)
        raw_peak = max(raw_peak, raw)
    if not updates:
        raise ValueError("No complete metrics")
    return dict(updates=updates, shards=actors, disk_shards=disk,
                disk_payload_lower=lower, disk_payload_upper=upper,
                max_batch=peak, max_raw_batch=raw_peak,
                two_payload_batches=2 * peak, two_raw_batches=2 * raw_peak)


def read_metrics(paths):
    seen = set()
    for path in paths:
        checked_path(path, allow_file=True)
        if not path.match("metrics-*.jsonl") or not stat.S_ISREG(os.lstat(path).st_mode):
            raise ValueError(f"Expected a regular metrics-*.jsonl file: {path}")
        key = metadata(path).identity
        if key in seen:
            raise ValueError(f"Duplicate metrics file: {path}")
        seen.add(key)
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)


def gib(value):
    n = float(value)
    if not math.isfinite(n * GIB) or n < 0:
        raise argparse.ArgumentTypeError("Expected finite nonnegative GiB")
    return math.ceil(n * GIB)


def absolute(value):
    if ".." in Path(value).parts:
        raise argparse.ArgumentTypeError("Use direct paths without '..'")
    return Path(os.path.abspath(value))


def sample(roots, limits, margin, samples, interval):
    baseline, peak, high = None, 0, Counter()
    for number in range(1, samples + 1):
        if number > 1:
            time.sleep(interval)
        try:
            snapshot, volumes = inventory(roots, planned=True)
        except FileNotFoundError:
            # A shard can be renamed or consumed between enumeration and stat.
            # Retry a whole snapshot, never reuse a partial total.
            snapshot, volumes = inventory(roots, planned=True)
        report = budget(snapshot, volumes, limits, margin)
        current = snapshot["total"]["allocated"]
        if baseline is None:
            baseline = current
        peak = max(peak, current)
        for key, value in report["used"].items():
            high[key] = max(high[key], value)
        yield dict(sample=number, utc=datetime.now(timezone.utc).isoformat(),
                   allocated=current, delta=current - baseline, sampled_peak=peak,
                   pool_peaks=dict(high), **report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    scan = subs.add_parser("inventory", help="Count disjoint files and trees from metadata only")
    scan.add_argument("roots", nargs="+", type=absolute)
    actor = subs.add_parser("actor-temp", help="Inspect matching actor logs and helper trees only")
    actor.add_argument("path", type=absolute)
    shards = subs.add_parser("shards", help="Read completed metrics-*.jsonl files only")
    shards.add_argument("paths", nargs="+", type=absolute)
    plan = subs.add_parser("budget", help="Check dedicated output and temp trees, including planned paths")
    plan.add_argument("output", type=absolute)
    plan.add_argument("--temp", type=absolute, required=True)
    for key in (*POOLS, "margin"):
        plan.add_argument(f"--{key}-gib", type=gib, required=True)
    plan.add_argument("--samples", type=int, default=1)
    plan.add_argument("--interval", type=float, default=10, help="Seconds between samples")
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            roots = {}
            for path in args.roots:
                if any(path.is_relative_to(p) or p.is_relative_to(path) for p in roots.values()):
                    parser.error("Use disjoint roots")
                roots[str(path)] = path
            report, _ = inventory(roots)
        elif args.command == "actor-temp":
            report, _ = inventory(dict.fromkeys(TEMP_PATTERNS, args.path), patterns=TEMP_PATTERNS)
        elif args.command == "shards":
            report = audit_shards(read_metrics(args.paths))
        else:
            if (args.output.is_relative_to(args.temp) or args.samples < 1
                    or not math.isfinite(args.interval) or args.interval < 1 or args.margin_gib <= 0):
                parser.error("Use a separate or nested temp root, positive margin and samples, interval >= 1")
            limits = {key: getattr(args, key + "_gib") for key in POOLS}
            status = 0
            for report in sample(dict(output=args.output, temp=args.temp), limits, args.margin_gib,
                                 args.samples, args.interval):
                print(json.dumps(report), flush=True)
                if report["warnings"]:
                    status = 1
            return status
        print(json.dumps(report))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
