"""Reproduce the PERF-13 evidence from two closed Phase 4 journals and worker profiles."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pstats
from statistics import fmean, median, quantiles

from .collection_model import ROWS, baseline, predict


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def read(path):
    return json.loads(path.read_bytes())


def describe(x):
    return dict(
        n=len(x),
        mean=fmean(x),
        p50=median(x),
        p95=quantiles(x, n=20, method="inclusive")[-1] if len(x) > 1 else x[0],
        low=min(x),
        high=max(x),
    )


def samples(folder, key, generations):
    paths = [folder / f"profile-{i}.{g}.{key}.prof" for i in range(8) for g in generations]
    stats = pstats.Stats(*map(str, paths)).strip_dirs().stats
    items = sorted(
        ((s, calls, name, file, line) for (file, line, name), (_, calls, s, _, _) in stats.items()),
        reverse=True,
    )
    total = sum(s for s, *_ in items)
    count = sum(
        n
        for _, n, name, file, _ in items
        if (file, name)
        == (("calc.py", "calculate") if key == "calc" else ("projection.py", "project"))
    )
    require(count > 0, "No sampled projections")
    native = [(t, n, k) for t, n, k, *_ in items if "_s15." in k]
    # Cumulative times within a single call tree are nested. Compare the Python
    # route fallback only with its enclosing non-combat calculator.
    routes = {}
    if key == "calc":
        for (file, _, name), (outer, n, _, cumulative, _) in stats.items():
            if (file, name) in {
                ("calc_macro.py", "calculate"),
                ("accelerated.py", "summaries"),
                ("routes.py", "summaries"),
                ("routes.py", "expected"),
                ("routes.py", "advance"),
            }:
                routes[f"{file}.{name}"] = dict(outer=outer, calls=n, cumulative_s=cumulative)
    return dict(
        samples=count,
        routes=routes,
        extension_calls=sum(n for _, n, _ in native),
        json_calls=sum(n for _, n, k, *_ in items if "json_encode" in k),
        extension_fraction=sum(s for s, _, _ in native) / total,
        extension={name: n for _, n, name in native},
        top=[
            dict(location=f"{file}:{line} {name}", calls=n, self_fraction=t / total)
            for t, n, name, file, line in items[:18]
        ],
    )


def allocations(workers):
    parts = defaultdict(list)
    for worker in workers:
        for name, rows in worker["allocations"].items():
            parts[name].extend(rows)
    return {
        k: dict(
            n=len(v),
            net_bytes=fmean(a for a, _, _ in v),
            peak_bytes=fmean(b for _, b, _ in v),
            p95_peak_bytes=describe([b for _, b, _ in v])["p95"],
            retained_blocks=fmean(c for _, _, c in v),
        )
        for k, v in parts.items()
    }


def duration(x):
    return x["end_ns"] - x["start_ns"]


def total(row, keys, field="self_ns"):
    return sum(row[field].get(k, 0) for k in keys)


# These are scenarios to test. No native implementation is benchmarked here.
# Exclude existing native solve, packing, forest traversal and CRC from Python work.
CANDIDATES = {
    "combat_projection": ("combat_projection", 0.50),
    "calc": (
        "snapshot snapshot_full variant variant_build group_search combat_loop annotate",
        0.50,
    ),
    "fallback": ("fallback", 0.50),
    "direct_resolution": ("play end_projection outcome additive", 0.50),
    "solve_native": ("solve_native", 0.50),
    "forecast": ("forecast", 0.50),
    "other_post": ("other_post", 0.50),
    "forest_owners": ("history owner_loop owner_arrays", 0.67),
    "forest_public": ("public_forest public_arrays", 0.50),
    "sample": ("sample", 0.50),
    "aux": ("aux_before aux_raw aux_after aux_finish aux_pack aux_take", 0.50),
    "trajectory": ("trajectory observe transition private_tail summary", 0.33),
    "serialization": ("mapping dumps shard_copy_rest", 0.50),
    "scheduling": ("score_wait poll_sleep", 0.15),
    "pipe_wait": ("pipe_*", 0.10),
    "other_projection": ("other_projection", 0.33),
    "frame": ("frame", 0.33),
    "receive": ("receive decode", 0.33),
    "native_pack": ("pack_native", 0.20),
    "pack_glue": ("pack", 0.50),
    "loop": ("loop_other ready submit", 0.33),
}


def saving(group, keys, fraction, *, sensitivity=False, waits=False, extra=()):
    """Discount work before a blocking score wait. Recompute the worker maximum."""

    def available(w, labels):
        wall = total(w, labels)
        cpu = min(wall, total(w, labels, "self_cpu_ns"))
        if sensitivity:
            return wall
        if waits:
            return wall - cpu
        hidden = total(w, labels, "before_stall_ns")
        return cpu * (1 - hidden / wall) if wall else 0

    return max(w["arrival_ns"] for w in group) - max(
        w["arrival_ns"]
        - fraction * available(w, keys)
        - sum(f * available(w, other) for other, f in extra)
        for w in group
    )


def candidates(base, groups, collect_ns, learner, stages):
    out = {}
    for name, (labels, fraction) in CANDIDATES.items():
        keys = (
            labels.split() if labels != "pipe_*" else [k for k in stages if k.startswith("pipe_")]
        )
        waits = name in ("scheduling", "pipe_wait")
        by_window = [saving(group, keys, fraction, waits=waits) / 1e9 for group in groups]
        saved = sum(by_window) * 1e9
        cap = sum(saving(group, keys, 1, sensitivity=True) for group in groups)
        saved_l = (
            fraction * fmean(total(r, ["copy", "loads"]) for r in learner) / 1e9
            if name == "serialization"
            else 0
        )
        estimate = predict(base["intervals"], collect_ns / (collect_ns - saved), saved_l)
        exposed = sum(saving(group, keys, fraction, sensitivity=True) for group in groups)
        optimistic = predict(base["intervals"], collect_ns / (collect_ns - exposed), saved_l)
        ceiling = predict(base["intervals"], collect_ns / (collect_ns - cap))
        out[name] = dict(
            keys=keys,
            local_removed=fraction,
            timed_savings_s=by_window,
            **estimate,
            all_wall_saved_s=optimistic["saved_s"],
            full_removal_s=ceiling["saved_s"],
            full_removal_factor=ceiling["collection_factor"],
        )
    return out


def combined(base, groups, collect_ns):
    """Recompute the gate per worker for disjoint candidate sets, including half the gain."""
    out = {}
    chosen = []
    for name in ("other_post", "combat_projection", "forest_owners", "calc"):
        keys, fraction = CANDIDATES[name]
        chosen.append((keys.split(), fraction))
        if len(chosen) == 1:
            continue
        keys_seen = [key for labels, _ in chosen for key in labels]
        require(len(set(keys_seen)) == len(keys_seen), "Overlapping scenarios")
        out[name] = {}
        for tag, scale in (("central", 1.0), ("half", 0.5)):
            parts = [(labels, f * scale) for labels, f in chosen]
            saved = sum(saving(group, *parts[0], extra=parts[1:]) for group in groups)
            out[name][tag] = predict(base["intervals"], collect_ns / (collect_ns - saved))
    return out


def worker_stats(groups, coordinator, learner, base):
    flat = [w for group in groups for w in group]
    last = [max(group, key=lambda w: w["arrival_ns"]) for group in groups]
    keys = sorted({key for w in flat for key in w["self_ns"]})
    groups_by_id = list(zip(*groups, strict=True))

    def us(rows, keys, field="self_ns"):
        return fmean(total(w, keys, field) / w["rows"] for w in rows) / 1000

    stages = {}
    for key in keys:
        per_group = [us(group, [key]) for group in groups_by_id]
        stages[key] = dict(
            cpu_us=us(flat, [key], "self_cpu_ns"),
            wall_us=us(flat, [key]),
            before_stall_us=us(flat, [key], "before_stall_ns"),
            last_us=us(last, [key]),
            group_min_us=min(per_group),
            group_max_us=max(per_group),
            # Direct clock switches (e.g. post-projection) have no callable.
            calls=sum(total(w, [key], "calls") for w in flat) or None,
        )
    ledger = []
    for group, c in zip(groups, coordinator, strict=True):
        arrivals = [w["arrival_ns"] for w in group]
        ledger.append(
            dict(
                generation=c["generation"],
                collection_s=duration(c) / 1e9,
                start_delay_s=(min(w["start_ns"] for w in group) - c["start_ns"]) / 1e9,
                worker_start_s=[(w["start_ns"] - c["start_ns"]) / 1e9 for w in group],
                previous_cleanup_s=[
                    max(0, w["previous_finish_ns"] - c["start_ns"]) / 1e9 for w in group
                ],
                arrival_s=[(a - c["start_ns"]) / 1e9 for a in arrivals],
                last_group=arrivals.index(max(arrivals)),
                max_minus_median_s=(max(arrivals) - median(arrivals)) / 1e9,
                open_s=sum(v["open_ns"] for v in c["receipts"].values()) / 1e9,
                after_last_s=(c["end_ns"] - max(arrivals)) / 1e9,
            )
        )
    by_group = []
    for i, group in enumerate(groups_by_id):
        by_group.append(
            dict(
                group=i,
                last=sum(w["group"] == i for w in last),
                primary_s=fmean(map(duration, group)) / 1e9,
                barrier_s=fmean(w["barrier_ns"] for w in group) / 1e9,
                worker_cpu_s=fmean(w["cpu_ns"] for w in group) / 1e9,
                host_cpu_s=fmean(w["host_cpu_s"] for w in group),
                inference_s=fmean(w["inference_ns"] for w in group) / 1e9,
                wall_us={k: us(group, [k]) for k in keys},
            )
        )
    other = dict(
        host_cpu_s=fmean(w["host_cpu_s"] for w in flat),
        worker_cpu_s=fmean(w["cpu_ns"] for w in flat) / 1e9,
        scorer_and_other_cpu_s=fmean(w["process_cpu_s"] - w["cpu_ns"] / 1e9 for w in flat),
        inference_s=fmean(w["inference_ns"] for w in flat) / 1e9,
        primary_s=fmean(map(duration, flat)) / 1e9,
        gc_s=fmean(w["gc_ns"] for w in flat) / 1e9,
        barrier_s=fmean(w["barrier_ns"] for w in flat) / 1e9,
        last_menu_spread_s=describe(
            [
                (max(w["last_menu_ns"].values()) - min(w["last_menu_ns"].values())) / 1e9
                for w in flat
            ]
        ),
        peak_private_bytes=max(w["private"] for w in flat),
        hits=sum(w["hits"] for w in flat),
        fallback=sum(w["fallback"] for w in flat),
        stalls=sum(w["calls"].get("score_stall", 0) for w in flat),
    )
    counts = Counter()
    for w in flat:
        counts.update(w["counts"])
    transfer = {
        k: dict(
            wall_s=fmean(r["self_ns"][k] for r in learner) / 1e9,
            cpu_s=fmean(r["self_cpu_ns"][k] for r in learner) / 1e9,
        )
        for k in ("pop_rest", "copy", "loads", "crc")
    }
    return dict(
        sample_rows=sum(w["rows"] for w in flat),
        clocks=other,
        counts=counts,
        stages=stages,
        groups=by_group,
        arrivals=ledger,
        learner_transfer=transfer,
        candidates=candidates(base, groups, sum(map(duration, coordinator)), learner, stages),
        combined=combined(base, groups, sum(map(duration, coordinator))),
    )


def report(production, audit):
    live, diagnostic = [read(f / "run.json") for f in (production, audit)]
    base, observed = baseline(live), baseline(diagnostic)
    provenance = {
        k: live[k]
        for k in (
            "manifest",
            "native",
            "execution_fingerprint",
            "bundle",
            "shape",
            "micro",
            "device",
            "torch",
        )
    }
    require(all(diagnostic[k] == value for k, value in provenance.items()), "Different runtime")
    for path in ("train/protocol.json", "train/v0.json"):
        a, b = [read(f / path) for f in (production, audit)]
        if "contract" in a:
            a, b = a["contract"], b["contract"]
        require(a == b, "Different initial state")
    provenance["protocol"] = read(audit / "train/protocol.json")
    provenance["initial_hashes"] = read(audit / "train/v0.json")["contract"]["hashes"]
    for folder, run in ((production, live), (audit, diagnostic)):
        end = jsonl(folder / "segments.jsonl")[-1]
        require(
            end["event"] == "end"
            and end["start_generation"] == 0
            and end["reason"] in ("safety", "complete")
            and end["end_generation"] == len(run["updates"]),
            "Expected a closed segment from v0",
        )
        provenance[folder.name + "_end"] = end
    comparison = (
        "gap",
        "terminal",
        "practice",
        "fresh",
        "seed_replay",
        "per_decision",
        "macro_decisions",
        "panel_choice_counts",
        "shard_bytes",
    )
    provenance["batch_comparison"] = [
        dict(
            generation=g,
            differences=[k for k in comparison if a[k] != b[k]],
            loss_delta=b["loss"] - a["loss"],
        )
        for g, (a, b) in enumerate(zip(live["updates"], diagnostic["updates"]))
    ]
    provenance["run_sha256"] = {
        f.name: hashlib.sha256((f / "run.json").read_bytes()).hexdigest()
        for f in (production, audit)
    }
    workers = [jsonl(audit / f"profile-{i}.jsonl") for i in range(8)]
    records = jsonl(audit / "coordinator.jsonl")
    coord = {r["generation"]: r for r in records if r["kind"] == "collect"}
    learn = {r["generation"]: r for r in records if r["kind"] == "learner"}
    require(
        all(len(w) == len(coord) == len(diagnostic["updates"]) for w in workers),
        "Missing diagnostic generation",
    )
    modes = defaultdict(list)
    for r in observed["intervals"]:
        g = r["version"]
        mode = workers[0][g]["mode"]
        require(
            all(
                w[g]["mode"] == mode
                and w[g]["generation"] == g
                and w[g]["group"] == i
                and w[g]["rows"] == ROWS // 8
                for i, w in enumerate(workers)
            ),
            "Unmatched profiles",
        )
        modes[mode].append(g)
    require(set(modes) == {"off", "time", "sample", "alloc"}, "Incomplete controls")
    groups = []
    for g in modes["time"]:
        group = [w[g] for w in workers]
        for w in group:
            w["arrival_ns"] = coord[g]["receipts"][str(w["group"])]["received_ns"]
            w["previous_finish_ns"] = workers[w["group"]][g - 1]["finish_ns"]
            require(
                sum(w["self_ns"].values()) == duration(w)
                and abs(sum(w["self_cpu_ns"].values()) - w["cpu_ns"]) < 1
                and len(w["last_menu_ns"]) == 3
                and w["calls"]["sample"] == w["rows"]
                and w["calls"]["mapping"] == w["counts"]["blocks"] == 12
                and w["counts"]["owners"] == w["rows"]
                and w["calls"]["pack"] == w["calls"]["score_wait"],
                "Worker accounting mismatch",
            )
        require(
            learn[g]["calls"]["loads"] == 96
            and learn[g]["calls"]["copy"] == 96
            and learn[g]["calls"]["crc"] == 96
            and learn[g]["bytes"] == coord[g - 1]["bytes"],
            "Learner transfer mismatch",
        )
        groups.append(group)

    def workload(batches):
        return dict(
            **{
                k: fmean(r[k] for r in batches)
                for k in ("macro_decisions", "practice", "seed_replay", "fresh", "shard_bytes")
            },
            **{k: fmean(r["per_decision"][k] for r in batches) for k in batches[0]["per_decision"]},
        )

    # Collection g is consumed by row g+1. Compare these batches by generation.
    base["workload"] = workload(live["updates"][4:])
    controls = {}
    for mode, ids in modes.items():
        data = [r for r in observed["intervals"] if r["version"] in ids]
        controls[mode] = dict(
            generations=ids,
            workload=workload([diagnostic["updates"][g] for g in ids]),
            same_generation_live_s=fmean(live["updates"][g]["collect_s"] for g in ids),
            interval=describe([r["d"] for r in data]),
            collection=describe([r["c"] for r in data]),
            learner=describe([r["l"] for r in data]),
        )
    for control in controls.values():
        for key in ("collection", "interval"):
            control[key]["relative_to_off"] = (
                control[key]["mean"] / controls["off"][key]["mean"] - 1
            )
    return dict(
        provenance=provenance,
        baseline=base,
        live_memory=live["memory"],
        controls=controls,
        audit_intervals=observed["intervals"],
        memory=diagnostic["memory"],
        sampled={k: samples(audit, k, modes["sample"]) for k in ("combat", "other", "calc")},
        route_samples={g: samples(audit, "calc", [g])["routes"] for g in modes["sample"]},
        allocations=allocations([w[g] for w in workers for g in modes["alloc"]]),
        **worker_stats(
            groups, [coord[g] for g in modes["time"]], [learn[g] for g in modes["time"]], base
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = report(args.production, args.audit)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
