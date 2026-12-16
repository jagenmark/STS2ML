"""Summarize frozen input lengths and six-generation throughput without Torch."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import zlib


def lengths(folder):
    """Count public records before CLS, excluding the bootstrap-only successor."""
    groups = defaultdict(list)
    identities = set()
    hashes = []
    for lane in range(24):
        meta = json.loads((folder / f"{lane}.json").read_bytes())
        payload = (folder / f"{lane}.z").read_bytes()
        hashes.append(hashlib.sha256(payload).hexdigest())
        identities.add(meta["manifest"])
        if hashes[-1] != meta["digest"]:
            raise ValueError(f"Bad lane digest {lane}")
        raw = zlib.decompress(payload)
        lines = raw.splitlines()
        if len(raw) != meta["raw"] or len(lines) != 1024:
            raise ValueError(f"Incomplete lane {lane}")
        for line in lines:
            row = json.loads(line)
            obs = row[0]
            if obs["identity"][0] != lane or row[2] != 0:
                raise ValueError("Mixed lane or version")
            public = obs["public"]
            n = len(public["records"])
            roles = Counter(x["role"] for x in public["records"])
            h, e = roles["history"], roles["past_enemy"]
            counts = n, h, e, n - h - e + bool(h) + bool(e)
            groups["all"].append(counts)
            groups["macro" if public["macro"] else "combat"].append(counts)
    if len(identities) != 1:
        raise ValueError("Mixed input contracts")
    result = dict(manifest=identities.pop(), payload_sequence_sha256=hashlib.sha256(
        "".join(hashes).encode()).hexdigest())
    for name, rows in groups.items():
        result[name] = dict(decisions=len(rows))
        for field, column in zip(("original", "history", "past_enemy", "one_per_nonempty_role"),
                                 zip(*rows), strict=True):
            result[name][field] = dict(mean=statistics.mean(column),
                                       p95=sorted(column)[math.ceil(.95 * len(rows))-1],
                                       maximum=max(column))
    return result


def verified_save(folder):
    """Use original files or the recorded final ZIP check for retired timing runs."""
    if (folder / "v6.pt").is_file():
        return True
    root = Path(__file__).resolve().parents[1]
    if folder.resolve().parent != root / "artifacts/s14-check-dec13":
        return False
    receipts = root / "docs/evidence/arch11-retired-timings.json"
    receipt = json.loads(receipts.read_bytes()).get(folder.name)
    return bool(receipt and receipt["bytes"] > 0 and len(receipt["sha256"]) == 64
                and hashlib.sha256((folder / "metrics.jsonl").read_bytes()).hexdigest() == receipt["metrics"]
                and hashlib.sha256(folder.with_suffix(".log").read_bytes()).hexdigest() == receipt["log"])


def benchmark(folder):
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_bytes().splitlines()]
    if len(rows) != 6 or len({r["manifest"] for r in rows}) != 1:
        raise ValueError("Expected one six-update benchmark")
    micro = rows[0]["micro_rows"]
    if micro not in (256, 512):
        raise ValueError("Expected 256 or 512 rows per microbatch")
    for i, row in enumerate(rows, 1):
        if (row["version"], row["behavior_version"], row["decisions"], row["rows"],
            row["groups"], row["micro_rows"], row["effective_rows"], row["optimizer_steps"]) != (
                i, max(0, i-2), i*24576, 24576, 8, micro, 4096, 12):
            raise ValueError(f"Unexpected protocol at update {i}")
        if not (0 < row["update_seconds"] <= row["elapsed"] < math.inf):
            raise ValueError(f"Invalid learner time at update {i}")
        if i > 1 and row["elapsed"] <= rows[i-2]["elapsed"]:
            raise ValueError("Non-increasing update timestamps")
    lanes = rows[-1]["lane_times"]
    if len(lanes) != 6 or not all(a < b for a, b in zip(lanes, lanes[1:])):
        raise ValueError("Bad collection timestamps")
    log = folder.with_suffix(".log").read_text(encoding="utf-8-sig")
    saved = float(re.findall(r"^saved 6 ([0-9.]+)", log, re.M)[-1])
    if not rows[-1]["elapsed"] <= saved < math.inf or not verified_save(folder):
        raise ValueError("Missing or inconsistent final checkpoint")
    return dict(name=folder.name, manifest=rows[0]["manifest"],
                micro_rows=micro, effective_rows=4096,
                warm_learner_dps=73728/sum(r["update_seconds"] for r in rows[3:]),
                wire=rows[0].get("wire", "baseline"),
                canonical=rows[0].get("canonical", False),
                warm_training_dps=73728/(rows[-1]["elapsed"]-rows[2]["elapsed"]),
                warm_collection_dps=73728/(lanes[-1]-lanes[2]),
                block_dps_through_save=147456/saved, save_elapsed=saved,
                learner_seconds=[r["update_seconds"] for r in rows],
                macro_behavior_kl=[r["macro_behavior_kl"] for r in rows],
                macro_clip=[r["macro_clip"] for r in rows],
                elapsed=[r["elapsed"] for r in rows], collection_elapsed=lanes,
                transport_bytes=[r["transport_bytes"] for r in rows],
                peak_torch_bytes=max(r["peak"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/s14-check-dec13"))
    parser.add_argument("--timings-only", action="store_true",
                        help="Skip the frozen input census and include learner and batching details.")
    parser.add_argument("runs", nargs="*", default=["speed7"])
    args = parser.parse_args()
    runs = [benchmark(args.root / run) for run in args.runs]
    if args.timings_only:
        for run in runs:
            # The last learner update can finish after the actors have drained.
            run["interior_training_dps"] = 49152 / (run["elapsed"][4] - run["elapsed"][2])
        report = dict(runs=runs)
    else:
        # Preserve the original speed7-9 report format.
        for run in runs:
            if run["micro_rows"] != 256:
                parser.error("Use --timings-only for a changed microbatch size")
            for key in ("micro_rows", "effective_rows", "warm_learner_dps"):
                del run[key]
        report = dict(frozen=lengths(args.root / "pre5"), runs=runs)
    print(json.dumps(report, indent=2))
