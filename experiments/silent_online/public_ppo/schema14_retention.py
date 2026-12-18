"""Bound full resume checkpoints after publication. Never traverse archives."""
import json
import os
import re
import stat
import zipfile
from pathlib import Path

PROTECTED = {0, 4, 3920, 4032, 4096, 4512, 4516, 9728, 9824}


def _regular(path, directory=False):
    s = path.lstat()
    if (getattr(s, "st_file_attributes", 0) & 1024 or
            not (stat.S_ISDIR if directory else stat.S_ISREG)(s.st_mode)):
        raise ValueError(f"Unsafe checkpoint path {path}")
    return s


def _identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink


def _pinned(path):
    return any(os.path.lexists(p) for p in (path.with_suffix(".pin"), Path(str(path) + ".pin")))


def prune(train, version, manifest, *, execute=False):
    train = Path(train).absolute()
    for parent in (*reversed(train.parents), train):
        _regular(parent, True)
    if train.name != "train" or train.parent.name != "public-ppo-schema14-v114-main":
        raise ValueError("Unexpected checkpoint root")

    def verify():
        for name, expected in (("latest", dict(version=version, manifest=manifest)),
                               ("protocol", dict(schema=14, manifest=manifest))):
            path = train / (name + ".json")
            _regular(path)
            if json.loads(path.read_bytes()) != expected:
                raise ValueError("Publication changed")

    verify()
    files = {}
    for path in train.iterdir():
        if path.name.startswith("tmp") or path.name == "latest.tmp":
            raise ValueError("Pending publication")
        if path.name.startswith("v") and path.suffix == ".pt":
            if not re.fullmatch(r"v(0|[1-9][0-9]*)\.pt", path.name):
                raise ValueError("Unexpected checkpoint name")
            files[int(path.stem[1:])] = path, _regular(path)
    if not files or max(files) != version:
        raise ValueError("Unpublished or missing checkpoint")
    newest = sorted(files, reverse=True)
    receipts = train.parent / "engine-recoveries"
    rollback = []
    if receipts.exists():
        _regular(receipts, True)
        rollback = [v for v in newest if (receipts / f"v{v}.json").exists()][:2]
    for v in newest[:3]:
        with zipfile.ZipFile(files[v][0]) as z:
            if not z.getinfo("archive/data.pkl").file_size or "archive/data/0" not in z.NameToInfo:
                raise ValueError("Incomplete checkpoint")
    now = files[version][1].st_mtime
    buckets = set()
    candidates = []
    for v in newest:
        path, s = files[v]
        age = now - s.st_mtime
        bucket = (int(s.st_mtime // 14400) if age <= 86400 else None,
                  int(s.st_mtime // 86400))
        if age <= 7 * 86400 and bucket not in buckets:
            buckets.add(bucket)
            continue
        if (v in newest[:3] or v in rollback or v in PROTECTED or age < 0 or s.st_nlink != 1
                or _pinned(path)):
            continue
        candidates.append(v)
    if execute:
        for v in reversed(candidates):
            verify()
            path, s = files[v]
            if _identity(_regular(path)) != _identity(s) or _pinned(path):
                raise ValueError("Checkpoint changed or pinned")
            path.unlink()
    return sorted(candidates)
