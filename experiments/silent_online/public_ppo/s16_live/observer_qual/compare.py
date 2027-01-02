"""Independent control/observer trace verifier and comparator (Collection15 compare14).

Standard library only — zero torch or training imports.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys

# Signed v11520 A/A compare.log SHA256 112848d10aeb5af8f8ee9af447f75d438f79ae052ec487087e954f8895030b53.
# Round two already includes a different policy. Only round one is a pre-update check.
REFERENCE = (
    (0.010144486472040522, 0.043446481227874756, 0.28997325897216797),
    (0.001166388034978603, 0.004486560821533203, 0.01865410804748535),
    (0.0011959834994441434, 0.004605770111083984, 0.021619558334350586),
)


def read(root: Path, name: str, cap: int = 2 << 20) -> bytes:
    f = root / name
    if not f.is_file() or f.stat().st_size > cap or f.resolve() != f:
        raise ValueError(name)
    return f.read_bytes()


def diff(a: dict, b: dict) -> list[str]:
    if set(a) != set(b):
        raise ValueError("incompatible keys")
    return sorted(k for k in a if a[k] != b[k])


def bank(a: dict, b: dict) -> dict:
    tickets = {}
    for i, plan in a["plans"].items():
        other = b["plans"][i]
        fields: dict[int, int] = {}
        for left, right in zip(plan, other):
            if len(left) != len(right):
                raise ValueError("ticket schema change")
            for j, (s, t) in enumerate(zip(left, right)):
                if s != t:
                    fields[j] = fields.get(j, 0) + 1
        tickets[i] = [len(plan), len(other), fields]
    return dict(
        arrivals=[a["arrival"], b["arrival"]],
        prior=diff(a["prior"], b["prior"]),
        reports={i: diff(x, b["reports"][i]) for i, x in a["reports"].items()},
        suffix_equal=a["suffix"] == b["suffix"],
        suffix_members_equal=sorted(a["suffix"]) == sorted(b["suffix"]),
        components=diff(a["post"]["components"], b["post"]["components"]),
        post=diff(a["post"], b["post"]),
        tickets=tickets,
    )


def numeric(a: bytes, b: bytes) -> list[dict]:
    columns = []
    for j in range(3):
        values = [
            x[j] - y[j]
            for x, y in zip(struct.iter_unpack("<fff", a), struct.iter_unpack("<fff", b), strict=True)
        ]
        mag = sorted(map(abs, values))
        columns.append(
            dict(
                changed=sum(v != 0 for v in values),
                rms=math.sqrt(math.fsum(v * v for v in values) / len(values)),
                p99=mag[math.ceil(0.99 * len(values)) - 1],
                maximum=mag[-1],
            )
        )
    return columns


def historical(summary: dict, g: int, start: int) -> dict:
    out: dict = dict(reference=11520, independent_pairs_per_condition=1, equivalence="unresolved")
    if g == start:
        if "delta" not in summary:
            raise ValueError("unmatched first inputs")
        out["relative_to_AA"] = [
            {k: row[k] / v for k, v in zip(("rms", "p99", "maximum"), ref)}
            for row, ref in zip(summary["delta"], REFERENCE, strict=True)
        ]
    return out


def prior(root: Path, g: int, k: str, start: int) -> str:
    return (
        "0" * 64
        if g == start
        else hashlib.sha256(read(root, f"{k}{g - 1}.json", 128 << 10)).hexdigest()
    )


def audit(roots: list[Path], g: int, docs: list[dict], start: int) -> dict:
    out = []
    for enabled, (root, doc) in enumerate(zip(roots, docs, strict=True)):
        a = json.loads(read(root, f"audit{g}.json", 16384))
        if (
            a["enabled"] is not bool(enabled)
            or a["g"] != g
            or a["before"] != a["after"]
            or not a["before"]
            or a["selected"] != doc["labels"][4]
            or a["selected"] != a["before"]["selected"]
        ):
            raise ValueError("state mutation or wrong label")
        if enabled:
            names = ["plan.json", f"p{g}.json", f"h{g}.json", f"c{g}.json"]
            if set(a["records"]) != set(names):
                raise ValueError("missing observer output")
            data = []
            for fname in names:
                raw = read(root, fname, 128 << 10)
                if hashlib.sha256(raw).hexdigest() != a["records"][fname]:
                    raise ValueError("changed observer record")
                data.append(json.loads(raw))
            plan, p, h, c = data
            if (
                plan["version"] != start
                or p["prev"] != prior(root, g, "p", start)
                or h["prev"] != prior(root, g, "h", start)
                or c["p"] != h["prediction"]
                or c["p"] != a["records"][names[1]]
                or c["h"] != a["records"][names[2]]
                or any(
                    x["g"] != g
                    or x["actor"] != a["actor"]
                    or x["plan"] != a["records"]["plan.json"]
                    or x["behavior"] != g - int(g != start)
                    for x in (p, h, c)
                )
            ):
                raise ValueError("observer chain mismatch")
        elif a["records"]:
            raise ValueError("unexpected control output")
        out.append(a)
    return dict(
        unchanged=True,
        elapsed_ns=[x["elapsed_ns"] for x in out],
        cross_arm_before=diff(out[0]["before"], out[1]["before"]),
    )


def compare(roots: list[Path], g: int, start: int) -> dict:
    ba, tg, data = [], [], []
    for root in roots:
        ba.append(json.loads(read(root, f"bank{g}.json")))
        doc = json.loads(read(root, f"target{g}.json", 256 << 10))
        raw = read(root, f"target{g}.bin")
        if (
            len(raw) != 1179648
            or hashlib.sha256(raw).hexdigest() != doc["raw"]
            or doc["g"] != g
            or ba[-1]["g"] != g
            or len(doc["ids"]) != 192
            or len(doc["transfers"]) != 192
            or len(doc["micro"]) not in (192, 193)
        ):
            raise ValueError("invalid numeric trace")
        tg.append(doc)
        data.append(raw)
    summary: dict = {}
    for k in ("transfers", "ids", "micro", "scatter", "labels"):
        a, b = tg[0][k], tg[1][k]
        changes = [i for i in range(max(len(a), len(b))) if i >= min(len(a), len(b)) or a[i] != b[i]]
        summary[k] = dict(count=len(changes), first=changes[:4])
    if not (summary["ids"]["count"] or summary["transfers"]["count"]):
        summary["delta"] = numeric(*data)
    wa, wb = [json.loads(read(root, f"win{g}.json", 16384)) for root in roots]
    for doc in (wa, wb):
        if (
            doc["g"] != g
            or doc["before"]["version"] != g
            or doc["after"]["version"] != g + 1
            or len(doc["schedule"]) != 24
        ):
            raise ValueError("win trace")
    win = dict(
        before=diff(wa["before"], wb["before"]),
        after=diff(wa["after"], wb["after"]),
        steps=[i for i in range(24) if wa["schedule"][i] != wb["schedule"][i]],
    )
    return dict(
        g=g,
        bank=bank(*ba),
        targets=summary,
        win=win,
        audit=audit(roots, g, tg, start),
        historical=historical(summary, g, start),
    )


def compare_pair(left: Path, right: Path, start: int, steps: int = 3) -> list[dict]:
    roots = [Path(left).resolve(strict=True), Path(right).resolve(strict=True)]
    if roots[0].samefile(roots[1]):
        raise ValueError("same arm")
    return [compare(roots, start + j, start) for j in range(steps)]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        raise SystemExit("Usage: python -m s16_live.observer_qual.compare <first_trace> <second_trace> <start_version>")
    left, right, start = args
    result = compare_pair(Path(left), Path(right), int(start))
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
