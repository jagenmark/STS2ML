"""Compact, CPU-readable paired EMA snapshots. Never used to resume training."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

FORMAT = "schema14-ema-v1"
KEEP_SECONDS = 48 * 3600


def _check_path(path, directory=False):
    st = path.lstat()
    if (getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR if directory else stat.S_ISREG)(st.st_mode)
            or (not directory and st.st_nlink != 1)):
        raise ValueError(f"Unexpected archive path {path.name}")


def _digest(path):
    _check_path(path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _metadata(path):
    side = path.with_suffix(".json")
    _check_path(side)
    meta = json.loads(side.read_bytes())
    if (meta["format"] != FORMAT or meta["checkpoint"] != path.stem
            or not 0 < meta["timestamp"] <= time.time() + 60):
        raise ValueError("Invalid archive metadata")
    return meta


def _verify(path, meta):
    if _digest(path) != meta["sha256"]:
        raise ValueError(f"Invalid EMA checksum for {path.name}")


def load_ema(path):
    import torch
    _check_path(path.parent, directory=True)
    meta = _metadata(path)
    _verify(path, meta)
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if data["format"] != FORMAT or f"v{data['training']['version']}" != path.stem:
        raise ValueError("Wrong EMA version")
    return data


def _install(path, write):
    # The paired evaluator owns the single writer lock. Link publishes without overwrite.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.link(tmp, path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def save_ema(folder, contract, training, report):
    """Use only the original EMA and inference metadata, never learner or lane state."""
    import torch
    name = f"v{training['version']}"
    if (report["checkpoint"] != name or report["weights"] != "ema" or report["games"] != 192
            or report["schema"] != 14 or report["decisions"] != training["decisions"]
            or report["half_life"] != training["plan"]["half_life"]
            or report["manifest"] != training["manifest"]
            or hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest() != training["manifest"]
            or contract["vocab"] != training["vocab"]):
        raise ValueError("EMA source differs from paired report")
    ema = training["ema"]
    if "aux234" in training:
        # Keep the existing inference archive independent of the training-only heads.
        ema = {k: v for k, v in ema.items() if not k.startswith("aux_heads.")}
    if ({key.partition(".")[0] for key in ema} != {"actor", "critic"}
            or any(t.device.type != "cpu" for t in ema.values())):
        raise ValueError("Expected complete CPU EMA")
    folder.mkdir(exist_ok=True)
    _check_path(folder, directory=True)
    path = folder / (name + ".pt")
    side = path.with_suffix(".json")
    if not path.exists():
        if side.exists():
            raise ValueError("Archive metadata without weights")
        slim = dict(version=training["version"], decisions=training["decisions"],
                    manifest=training["manifest"], vocab=contract["vocab"],
                    plan=dict(half_life=report["half_life"]), ema=ema)
        if "value_head" in training:
            slim["value_head"] = training["value_head"]
        _install(path, lambda f: torch.save(dict(format=FORMAT, contract=contract, training=slim), f))
    # Also recover a completed snapshot after interruption before metadata publication.
    _check_path(path)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    t = saved["training"]
    if (saved["format"] != FORMAT or saved["contract"] != contract
            or t["version"] != training["version"] or t["decisions"] != training["decisions"]
            or t["manifest"] != training["manifest"] or t["vocab"] != contract["vocab"]
            or t.get("value_head") != training.get("value_head")
            or t["plan"]["half_life"] != report["half_life"] or t["ema"].keys() != ema.keys()
            or any(t["ema"][k].dtype != v.dtype or not torch.equal(t["ema"][k], v)
                   for k, v in ema.items())):
        raise ValueError("EMA readback mismatch")
    if side.exists():
        _verify(path, _metadata(path))
    else:
        meta = dict(format=FORMAT, checkpoint=name, timestamp=report["timestamp"], sha256=_digest(path))
        _install(side, lambda f: f.write(json.dumps(meta, allow_nan=False).encode()))
    return path


def prune(folder, *, execute=False, now=None):
    """Keep the latest evaluation per UTC day, recent snapshots and explicit pins."""
    now = time.time() if now is None else now
    _check_path(folder, directory=True)
    daily = {}
    records = []
    for path in folder.glob("v*.pt"):
        if not re.fullmatch(r"v[1-9][0-9]*\.pt", path.name):
            continue
        _check_path(path)
        meta = _metadata(path)
        stamp = meta["timestamp"]
        day = datetime.fromtimestamp(stamp, timezone.utc).date()
        key = (stamp, int(path.stem[1:]))
        daily[day] = max(daily.get(day, key), key)
        records.append((day, key, path, meta))
    candidates = [(day, path, meta) for day, key, path, meta in records
                  if key != daily[day] and now - key[0] > KEEP_SECONDS
                  and not os.path.lexists(path.with_suffix(".pin"))]
    affected = {d for d, _, _ in candidates}
    for day, key, path, meta in records:
        if day in affected and key == daily[day]:
            _verify(path, meta)
    for _, path, meta in candidates:
        _verify(path, meta)
    selected = []
    for _, path, _ in candidates:
        if os.path.lexists(path.with_suffix(".pin")):
            continue
        if execute:
            _check_path(path)
            path.unlink()
            path.with_suffix(".json").unlink()
        selected.append(path.name)
    return sorted(selected)
