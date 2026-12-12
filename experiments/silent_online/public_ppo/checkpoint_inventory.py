"""Read-only Schema 13 storage preflight. Never unpickle, repair, move or delete files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import stat
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from checkpoint_files import boundary_files, check_boundary, check_publication, dependencies, linked
from pipeline_state import ACTORS, sha


RESERVE = 10 * 1024**3
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, BadZipFile, RuntimeError, ZlibError)


def regular(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or not info.st_size
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Empty or unsafe file: {path.name}")
    return info.st_size


def unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return data


def read(path):
    regular(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_container(path):
    """SHA pins cover lagged NPZ bytes. CRC-check unpinned legacy optimizer storage."""
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        if len(names) != len(archive.infolist()):
            raise ValueError(f"Duplicate ZIP members in {path.name}")
        if path.suffix == ".pt":
            roots = [n[:-8] for n in names if n.endswith("/data.pkl")]
            if (len(roots) != 1 or roots[0] + "version" not in names
                    or roots[0] + "data/0" not in names or archive.testzip() is not None):
                raise ValueError(f"Invalid optimizer container: {path.name}")
        elif not {"schema.npy", "ema_steps.npy"} <= names or not any(
                n.startswith("ema__") and n[5:] in names for n in names):
            raise ValueError(f"Missing raw/EMA pair in {path.name}")


def inspect(folder, version, protocol, *, lagged=True):
    marker, _, optimizer = boundary_files(folder, version)
    row = dict(version=version, status="invalid")
    try:
        data = read(marker)
        check_publication(data, version)
        if ("weights" in data) != lagged:
            raise ValueError("Weight pins disagree with the expected rollout mode")
        paths = dependencies(folder, version, data)
        row["protect"] = [p.name for p in paths]
        if lagged:
            pins = data["weights"]
            if set(pins) != {"current", "previous"}:
                raise ValueError("Invalid weight pin roles")
            for key, v in (("current", version), ("previous", version - 1)):
                pin = pins[key]
                if type(pin["version"]) is not int or pin["version"] != v or not digest(pin["sha256"]):
                    raise ValueError(f"Invalid {key} weight identity")
        replay = data.get("seed_replay_state") or {}
        runtime = replay.get("runtime")
        if runtime is not None and (not isinstance(runtime, list) or len(runtime) != 2
                                    or not all(map(digest, runtime)) or replay.get("version") != 1
                                    or not isinstance(replay.get("entries"), list)):
            raise ValueError("Malformed replay runtime identity")
        row["runtime_match"] = None if runtime is None else runtime == [protocol["host"], protocol["runtime_sha256"]]
        row["replay_match"] = all(data.get(k) == protocol.get(k) for k in ("encounter_replay", "seed_replay"))
        row["snapshot_match"] = data["protocol_snapshot"] == protocol if "protocol_snapshot" in data else None
        row["optimizer_pinned"] = "optimizer_sha256" in data
        missing = []
        size = 0
        for path in paths:
            try:
                size += regular(path)
            except FileNotFoundError:
                missing.append(path.name)
        if missing:
            row["missing"] = missing
        actors = data["actors"]
        if (len(actors) != ACTORS or any(len(a["lanes"]) != 2 or len(a["ordinal"]) != 2
                                         or any(type(n) is not int or n < 0 for n in a["ordinal"]) for a in actors)):
            raise ValueError("Expected 12 pairs of actor lanes")
        if optimizer.name not in missing:
            check_container(optimizer)
        for path in paths:
            if path.suffix == ".npz" and path.name not in missing:
                check_container(path)
        if missing:
            # Report surviving pins independently. Never substitute another policy.
            if lagged:
                for key, pin in pins.items():
                    path = folder / f"v{pin['version']:03d}.npz"
                    if path.name in missing:
                        row.setdefault("missing_sha256", {})[path.name] = pin["sha256"]
                    elif sha(path) != pin["sha256"]:
                        raise ValueError(f"Invalid checkpoint {key} weight SHA")
            if "optimizer_sha256" in data and optimizer.name not in missing and sha(optimizer) != data["optimizer_sha256"]:
                raise ValueError("Invalid checkpoint optimizer SHA")
            row["status"] = "missing"
            return row
        check_boundary(folder, version, data=data)
        row["bytes"] = size
        if row["runtime_match"] is False or row["snapshot_match"] is False or not row["replay_match"]:
            row["status"] = "migration"
        elif runtime is None or not lagged:
            row["status"] = "review"
        else:
            row["status"] = "intact"
    except ERRORS as error:
        row["error"] = str(error)
    return row


def read_protocol(folder):
    for path in (folder.absolute(), *folder.absolute().parents):
        if linked(path):
            raise ValueError(f"Refusing a linked directory: {path}")
    protocol = read(folder / "protocol.json")
    if protocol["schema"] != 13 or not all(digest(protocol[k]) for k in ("host", "runtime_sha256")):
        raise ValueError("Expected a Schema 13 runtime identity")
    return protocol


def compare_archive(folder, rows, archive):
    """Compare explicit backup locations without upgrading an incomplete main boundary."""
    protocol = read_protocol(archive)
    for row in rows:
        version = row["version"]
        name = f"v{version - 1:03d}.npz"
        pin = row.get("missing_sha256", {}).get(name)
        if not pin:
            continue
        try:
            regular(archive / name)
        except FileNotFoundError:
            continue
        candidate = dict(folder=archive.as_posix(), previous_matches=sha(archive / name) == pin)
        row.setdefault("archives", []).append(candidate)
        if not candidate["previous_matches"]:
            continue
        archived = inspect(archive, version, protocol)
        candidate.update(storage=archived["status"], protocol_sha256=sha(archive / "protocol.json"))
        if archived["status"] == "intact" and row["missing"] == [name]:
            candidate["same_boundary_files"] = all(
                sha(path) == sha(archive / path.name) for path in boundary_files(folder, version)
            )


def inventory(folder, *, latest=None, lagged=True, budget_checkpoints=0, archives=()):
    """Inspect all published points or only the expected newest point for EMA handoff."""
    if budget_checkpoints < 0:
        raise ValueError("Invalid checkpoint budget")
    protocol = read_protocol(folder)
    versions, weights, evidence = set(), set(), set()
    for file in folder.iterdir():
        name = file.name
        if m := re.fullmatch(r"boundary-([1-9][0-9]*)\.json", name):
            versions.add(int(m[1]))
        elif m := re.fullmatch(r"v([0-9]+)\.npz", name):
            if name != f"v{int(m[1]):03d}.npz":
                raise ValueError(f"Ambiguous weight file: {name}")
            weights.add(int(m[1]))
        elif m := re.fullmatch(r"(?:opt-([0-9]+)\.pt|checkpoint-(?:time-)?([0-9]+)\.json)", name):
            evidence.add(int(m[1] or m[2]))
        elif name.lower().startswith(("boundary-", "opt-", "checkpoint-")) or re.match(r"(?i)v\d.*\.npz$", name):
            raise ValueError(f"Unexpected checkpoint file: {name}")
    if not versions:
        raise ValueError("No published boundary")
    newest = max(versions)
    if latest is not None and latest != newest:
        raise ValueError(f"Expected latest v{latest}, found v{newest}")
    scope = sorted(versions) if latest is None else [latest]
    rows = [inspect(folder, v, protocol, lagged=lagged) for v in scope]
    for archive in archives:
        compare_archive(folder, rows, archive)
    issues = []
    if latest is None:
        for path in folder.parent.iterdir():
            if not path.name.lower().startswith("ema-eval-v") or path.suffix.lower() != ".json":
                continue
            m = re.fullmatch(r"ema-eval-v([0-9]+)(?:-[^.]+)?\.json", path.name)
            if not m:
                raise ValueError(f"Unexpected evaluation name: {path.name}")
            evidence.add(int(m[1]))
        if orphan := sorted(evidence - versions - {0}):
            issues.append(f"No boundary for saved optimizer, timing or evaluation: {orphan}")
    if max(weights | evidence | versions) > newest:
        issues.append("Unpublished files newer than the latest boundary")
    free = shutil.disk_usage(folder).free
    cost = rows[-1].get("bytes")
    budget = budget_checkpoints * cost if cost else None
    if free < RESERVE + (budget or 0):
        issues.append("Insufficient space for reserve and checkpoint budget")
    return dict(scope="history" if latest is None else "latest", protocol_sha256=sha(folder / "protocol.json"),
                latest=newest, counts=dict(Counter(r["status"] for r in rows)), issues=issues,
                free_bytes=free, reserve_bytes=RESERVE, budget_checkpoints=budget_checkpoints,
                budget_bytes=budget, rows=rows)


def ready(result):
    return not result["issues"] and set(result["counts"]) == {"intact"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--latest", type=int, help="Require this version to be newest and inspect only it")
    parser.add_argument("--archive", type=Path, action="append", default=[],
                        help="Also compare missing predecessors in this explicit backup folder (repeatable)")
    parser.add_argument("--sync", action="store_true", help="Expect unpinned synchronous saves (review required)")
    parser.add_argument("--budget-checkpoints", type=int, default=0,
                        help="Also reserve N times the newest full dependency size")
    args = parser.parse_args()
    try:
        result = inventory(args.train, latest=args.latest, lagged=not args.sync,
                           budget_checkpoints=args.budget_checkpoints, archives=args.archive)
    except ERRORS as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not ready(result))


if __name__ == "__main__":
    raise SystemExit(main())
