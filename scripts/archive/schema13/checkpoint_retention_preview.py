"""Model retention from a read-only CKPT-01 history. Never modify the run."""
import argparse
import json
import os
from pathlib import Path
import re
import stat
import time


def regular(path):
    info = os.stat(path, follow_symlinks=False)
    if (not stat.S_ISREG(info.st_mode) or not info.st_size
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Unsafe input: {path.name}")
    return info


def ema_versions(run):
    """Include evaluation folders even before a summary is published."""
    versions = set()
    for path in run.iterdir():
        if path.name.lower().startswith("ema-eval-v") and path.suffix.lower() == ".json":
            match = re.fullmatch(r"ema-eval-v([0-9]+)(?:-[^.]+)?\.json", path.name)
            if not match:
                raise ValueError(f"Unknown EMA filename: {path.name}")
            regular(path)
            versions.add(int(match[1]))
    folder = run / "ema-eval"
    try:
        info = os.stat(folder, follow_symlinks=False)
    except FileNotFoundError:
        return versions
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("Unsafe EMA directory")
    for path in folder.iterdir():
        if not path.name.lower().startswith("v"):
            continue
        info = os.stat(path, follow_symlinks=False)
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Unsafe EMA entry: {path.name}")
        if stat.S_ISREG(info.st_mode) and ".log" in path.name:
            continue
        match = re.fullmatch(r"v([0-9]+)", path.name)
        if not match or not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Unsafe EMA directory: {path.name}")
        versions.add(int(match[1]))
    return versions


def preview(train, history, pins, now):
    if history["scope"] != "history" or history["issues"]:
        raise ValueError("Require a full inventory without global issues")
    rows = {r["version"]: r for r in history["rows"]}
    if not rows or len(rows) != len(history["rows"]) or max(rows) != history["latest"]:
        raise ValueError("Inconsistent history")
    if {f"boundary-{v}.json" for v in rows} != {p.name for p in train.glob("boundary-*.json")}:
        raise ValueError("Boundary set changed, repeat inventory")
    complete = sorted(v for v, r in rows.items() if r["status"] == "intact")
    if len(complete) < 2 or max(rows) != complete[-1]:
        raise ValueError("Need two intact checkpoints including latest")
    keep = set(pins) | set(complete[-2:]) | ({0, 21618} & rows.keys()) | ema_versions(train.parent)
    if keep - rows.keys() - {0}:
        raise ValueError("Unknown pinned boundary")
    protected = {"protocol.json", "v000.npz"}
    possible = set()
    for v, row in rows.items():
        names = {f"boundary-{v}.json", f"opt-{v}.pt", f"v{v:03d}.npz", f"v{v-1:03d}.npz"}
        if set(row.get("protect", [])) != names | {"protocol.json"}:
            raise ValueError(f"Unexpected dependencies at v{v}")
        if row["status"] not in ("intact", "migration", "review", "missing"):
            raise ValueError(f"Invalid boundary at v{v}")
        # Cover archived policy studies and all off-cadence handoffs by default.
        if (v <= 24704 or v % 128 or row["status"] != "intact" or row.get("optimizer_pinned") is not True
                or regular(train / f"boundary-{v}.json").st_mtime >= now - 8 * 3600):
            keep.add(v)
        if v not in keep and any(regular(train / name).st_nlink != 1 for name in names):
            keep.add(v)
        (protected if v in keep else possible).update(names)
    review = sorted(possible - protected)
    return dict(dry_run=True, latest=max(rows), retained=len(rows.keys() & keep),
                review_versions=sorted(rows.keys() - keep), review_files=review,
                logical_bytes=sum(regular(train / name).st_size for name in review),
                historical_exceptions=[v for v in sorted(rows) if rows[v]["status"] != "intact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("--pin", type=int, action="append", default=[],
                        help="Additional manual or research boundary to preserve, repeatable")
    args = parser.parse_args()
    report = preview(args.train, json.loads(args.history.read_text(encoding="utf-8-sig")),
                     args.pin, time.time())
    print(json.dumps(report, indent=2))
