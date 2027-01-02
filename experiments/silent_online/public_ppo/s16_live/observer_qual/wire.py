"""Small, canonical, externally pinned records (Collection15 wire12). Standard library only."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import stat

ROWS, LANES, LIMIT = 4096, 24, 3000
PRED = (6, 7, 8, 9, 10, 11, 12, 13, 22)
HOLD = (14, 15, 16, 17, 18, 19, 20, 21, 23)
FP, HP, CP = 128 << 10, 64 << 10, 2 << 10
META = 32 << 10
REPORT = 512 << 10
ZERO = "0" * 64


def need(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


def integer(x, lo: int = 0, hi: int = 2**53 - 1) -> bool:
    return type(x) is int and lo <= x <= hi


def number(x) -> bool:
    return type(x) in (float, int) and math.isfinite(x)


def pin(x) -> bool:
    return (
        type(x) is str
        and len(x) == 64
        and x != ZERO
        and all(c in "0123456789abcdef" for c in x)
    )


def keys(d, fields: str) -> None:
    need(type(d) is dict and set(d) == set(fields.split()), "schema mismatch")


def encode(value) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def fingerprint(value) -> str:
    return digest(encode(value))


def unique(pairs):
    d = dict(pairs)
    need(len(pairs) == len(d), "duplicate key")
    return d


def invalid(_token):
    raise ValueError("nonfinite JSON")


def decode(raw: bytes):
    value = json.loads(raw.decode("ascii"), object_pairs_hook=unique, parse_constant=invalid)
    need(encode(value) == raw, "noncanonical JSON")
    return value


def directory(root) -> Path:
    root = Path(root)
    need(
        root.is_absolute()
        and root.is_dir()
        and root.resolve(strict=True) == root
        and not (getattr(root.lstat(), "st_file_attributes", 0) & 1024),
        "private root",
    )
    return root


def read(path, expected: str, limit: int = META):
    path = Path(path)
    need(
        pin(expected) and path.is_absolute() and path.resolve(strict=True) == path,
        "untrusted path or digest",
    )
    s = path.lstat()
    need(
        stat.S_ISREG(s.st_mode)
        and not (getattr(s, "st_file_attributes", 0) & 1024)
        and 0 < s.st_size <= limit,
        "file type or size",
    )
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    need(len(raw) == s.st_size and digest(raw) == expected, "file digest")
    return decode(raw)


def put(path, obj, limit: int = META) -> str:
    path = Path(path)
    directory(path.parent)
    raw = encode(obj)
    need(0 < len(raw) <= limit, "record cap")
    with path.open("xb") as f:
        need(f.write(raw) == len(raw), "short write")
    return digest(raw)


def cursor(v) -> bool:
    return type(v) is list and len(v) == 2 and integer(v[0]) and integer(v[1], 0, LIMIT - 1)


def plan_ok(plan: dict) -> dict:
    keys(plan, "format identity protocol actor version count origin phase schedule")
    need(
        plan["format"] == "s16.gradient.12"
        and plan["phase"] in ("pilot", "confirmation")
        and all(pin(plan[k]) for k in ("identity", "protocol", "actor"))
        and integer(plan["version"], 1, 2**31 - 1)
        and integer(plan["count"], 6, 64),
        "plan or segment length",
    )
    design = plan["schedule"]
    keys(design, "start lengths")
    lengths = design["lengths"]
    need(
        integer(design["start"], 1, 2**31 - 1)
        and type(lengths) is list
        and 1 <= len(lengths) <= 128
        and all(integer(n, 6, 64) for n in lengths)
        and any(
            (design["start"] + sum(lengths[:i]), n) == (plan["version"], plan["count"])
            for i, n in enumerate(lengths)
        ),
        "prospective schedule",
    )
    starts = plan["origin"]
    need(type(starts) is list and len(starts) == 18 and all(map(cursor, starts)), "origin")
    return plan


def name(g: int, kind: str) -> str:
    need(integer(g) and kind in ("p", "h", "c"), "filename")
    return f"{kind}{g}.json"


def version_ok(plan: dict, g: int, behavior: int, actor: str) -> None:
    i = g - plan["version"]
    need(
        integer(g)
        and integer(behavior)
        and 0 <= i < plan["count"]
        and behavior == g - int(i != 0)
        and pin(actor)
        and (i >= 2 or actor == plan["actor"]),
        "behavior or lag",
    )


def ages(plan: dict) -> range:
    return range(plan["version"], plan["version"] + plan["count"])


def exposure(a) -> list[int]:
    need(
        type(a) is list
        and len(a) == 3
        and all(integer(x) for x in a)
        and sum(a) == ROWS * LANES
        and a[1] + a[2] <= 6 * ROWS,
        "source mass",
    )
    return a
