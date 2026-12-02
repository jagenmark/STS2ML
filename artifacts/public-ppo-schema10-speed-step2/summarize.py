"""Reduce the switched Helmer runs and the same-shard precision comparison."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys


OUT = Path(__file__).resolve().parent
PAIRS = (("A1-py314", "B1-final", "C1"), ("C2", "B2", "A2"))
MODES = {"A": "sync_fp32", "B": "overlap_fp32", "C": "overlap_bf16"}
WARMUP = 2
MIB = 1024**2
GIB = 1024**3


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def drifts(warm):
    fields = ("approximate_kl", "clip_fraction")
    return {
        domain: {
            field: mean(values) if (values := [
                row[f"{domain}_{field}"] for row in warm if row.get(f"{domain}_{field}") is not None
            ]) else None
            for field in fields
        }
        for domain in ("macro", "combat")
    }


def summarize_run(name):
    run = OUT / name
    train = run / "train"
    records = jsonl(train / "metrics-1755.jsonl")
    mode = MODES[name[0]]
    behavior_versions = [row["behavior_version"] for row in records] if name[0] != "A" else []
    pins = None
    if behavior_versions:
        assert behavior_versions == [1755, *(row["version"] - 1 for row in records[1:])]
        marker = json.loads((train / "boundary-1767.json").read_text())
        pins = marker["weights"]
        for role, version in (("current", 1767), ("previous", 1766)):
            path = train / f"v{version:03d}.npz"
            assert pins[role]["version"] == version
            assert hashlib.sha256(path.read_bytes()).hexdigest() == pins[role]["sha256"]
    warm = records[WARMUP:]
    assert len(warm) >= 10 and all(row["unique"] == 3072 for row in warm)
    elapsed = json.loads((train / "times.json").read_text())["training"] - records[WARMUP - 1]["seconds"]
    start = records[WARMUP - 1]["learner_end"]
    ram = [row for row in jsonl(run / "ram.jsonl") if start <= row["perf_counter"] <= start + elapsed]
    return dict(
        mode=mode, warm_generations=len(warm), warm_seconds=elapsed, decisions=len(warm) * 3072,
        decisions_per_second=len(warm) * 3072 / elapsed,
        actor_seconds=mean(row["barrier"] - row["dispatch"] for row in warm),
        learner_seconds=mean(row["learner_end"] - row["learner_start"] for row in warm),
        update_seconds=mean(row["update_seconds"] for row in warm),
        overlap_seconds=mean(
            max(0, min(left["learner_end"], right["barrier"]) - max(left["learner_start"], right["dispatch"]))
            for left, right in zip(records[WARMUP - 1:], warm)
        ),
        vram_allocated_mib=max(row["vram_peak_allocated"] for row in warm) / MIB,
        vram_reserved_mib=max(row["vram_peak_reserved"] for row in warm) / MIB,
        ram_private_gib=max(row["private_bytes"] for row in ram) / GIB,
        ram_rss_gib=max(row["rss_bytes"] for row in ram) / GIB,
        diagnostic_versions=[row["version"] for row in warm if "approximate_kl" in row],
        kl_clip=drifts(warm),
        behavior_versions=behavior_versions, boundary_pins=pins,
    )


def summarize():
    runs = {run: summarize_run(run) for pair in PAIRS for run in pair}
    out = {}
    for mode in MODES.values():
        group = [run for run in runs.values() if run["mode"] == mode]
        out[mode] = dict(
            decisions_per_second=sum(run["decisions"] for run in group) / sum(run["warm_seconds"] for run in group),
            decisions_per_second_range=sorted(run["decisions_per_second"] for run in group),
            **{field: mean(run[field] for run in group)
               for field in ("actor_seconds", "learner_seconds", "update_seconds", "overlap_seconds")},
            **{field: max(run[field] for run in group)
               for field in ("vram_allocated_mib", "vram_reserved_mib", "ram_private_gib", "ram_rss_gib")},
        )
        if mode == "sync_fp32":
            telemetry = jsonl(OUT / "A-KL/train/metrics-1755.jsonl")[WARMUP:]
            out[mode]["kl_clip"] = drifts(telemetry)
            out[mode]["kl_clip_versions"] = [row["version"] for row in telemetry if "approximate_kl" in row]
        else:
            out[mode]["kl_clip"] = {
                domain: {field: mean(run["kl_clip"][domain][field] for run in group)
                         for field in ("approximate_kl", "clip_fraction")}
                for domain in ("macro", "combat")
            }
    precision = json.loads((OUT / "precision.json").read_text())
    medians = {mode: median(row["seconds"] for row in group) for mode, group in precision["timings"].items()}
    original = OUT.parent / "public-ppo-schema10-v114-10h/train"
    integrity = json.loads((OUT.parent / "public-ppo-schema10-speed-step1/original-integrity.json").read_text())
    for record in integrity:
        digest = hashlib.sha256((original / record["file"]).read_bytes()).hexdigest()
        assert digest == record["sha256"]
    result = dict(
        topology=[12, 2], horizon=128, warmup=WARMUP, switched_run_order=PAIRS, runs=runs, summary=out,
        isolated_learner_median_seconds=medians, original_integrity=integrity,
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


def add_baseline_telemetry(file):
    """Instrument a disposable baseline checkout solely for domain KL and clipping."""
    source = file.read_text()
    before = "    result = dict(\n        version=gen,"
    assert source.count(before) == 1
    telemetry = """    if diagnostics and SCHEMA == 10:
        change = (after_lp - a["logp"]).astype(np.float32)
        for domain, mask in (("combat", a["combat"]), ("macro", ~a["combat"])):
            part = change[mask]
            extra[f"{domain}_approximate_kl"] = float(np.mean(np.expm1(part) - part)) if len(part) else None
            extra[f"{domain}_clip_fraction"] = float(np.mean(abs(np.expm1(part)) > 0.2)) if len(part) else None
"""
    file.write_text(source.replace(before, telemetry + before), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        add_baseline_telemetry(Path(sys.argv[1]))
    else:
        summarize()
