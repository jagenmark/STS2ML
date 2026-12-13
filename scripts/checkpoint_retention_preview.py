"""Model retention from a read-only CKPT-01 history. Never modify the run."""
import argparse
import json
from pathlib import Path
import re
import stat
import time


def regular(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or not info.st_size
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Unsafe input: {path.name}")
    return info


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
    keep = set(pins) | set(complete[-2:]) | {0, 21618}
    for path in train.parent.glob("ema-eval-v*.json"):
        match = re.fullmatch(r"ema-eval-v([0-9]+)(?:-[^.]+)?\.json", path.name)
        if not match:
            raise ValueError("Unknown EMA filename")
        keep.add(int(match[1]))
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
        if (v <= 24704 or v % 128 or row["status"] != "intact" or not row.get("optimizer_pinned")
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
