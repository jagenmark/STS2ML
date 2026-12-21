"""Reduce closed PERF-15 route-only journals. No live learner or simulator access."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from .collection_model import ROWS, baseline, predict
from .collection_report import allocations, jsonl, read, require
from .perf15_actor import cost, live_price, price, sizes

GROUPS = 8
LOCAL = ROWS // GROUPS


def exposure(intervals, cuts):
    """Hold post-receipt work fixed. A different worker or learner may finish last."""
    require(len(cuts) == GROUPS and min(cuts) >= 0, "Invalid savings")
    collection, deltas = [], []
    for row in intervals:
        arrivals = row["arrival_s"]
        require(len(arrivals) == GROUPS and max(arrivals) <= row["c"], "Invalid arrivals")
        residual = [a - cut for a, cut in zip(arrivals, cuts, strict=True)]
        require(min(residual) >= 0, "Invalid worker residual")
        saving = max(arrivals) - max(residual)
        new_c = row["c"] - saving
        collection.append(new_c)
        deltas.append(max(row["l"], row["c"]) - max(row["l"], new_c))
    old = fmean(r["d"] for r in intervals)
    new = old - fmean(deltas)
    return dict(
        collector_factor=fmean(r["c"] for r in intervals) / fmean(collection),
        collector_s=fmean(collection),
        training_saved_s=fmean(deltas),
        training_factor=old / new,
        decisions_s=ROWS / new,
        saved_by_update_s=deltas,
    )


def other_cpu(trace, start, end):
    """Lower bound on competing Python CPU time from independent five-second samples."""
    if len(trace) < 2 or trace[0]["clock"] > start or trace[-1]["clock"] < end:
        return None
    spent = 0
    for a, b in zip(trace, trace[1:]):
        seconds = min(end, b["clock"]) - max(start, a["clock"])
        if seconds <= 0:
            continue
        prev = {p["pid"]: p["cpu"] for p in a["processes"]}
        for p in b["processes"]:
            if p["pid"] in prev:
                spent += max(0, p["cpu"] - prev[p["pid"]]) * seconds / (b["clock"] - a["clock"])
    return spent / (end - start)


def load_run(folder, proof, expected=19):
    run, probes = read(folder / "run.json"), read(folder / "audit.json")
    require(
        run["execution_fingerprint"] == proof["execution_fingerprint"]
        and run["native"] == proof["dll_sha256"],
        "Unexpected binary",
    )
    require(
        all(
            r["optimizer"] == "normuon"
            and (
                r["critic_only"]
                or abs(r["normuon_lr"] - (1e-5 + 4e-5 * (r["version"] - 3) / 63)) < 1e-12
            )
            for r in run["updates"]
        ),
        "Unmatched optimizer",
    )
    intervals = baseline(run)["intervals"]
    modes = probes["modes"]
    require(len(modes) == len(run["updates"]) == expected, "Short or unpaired run")
    trace = jsonl(folder / "external.jsonl") if (folder / "external.jsonl").exists() else []
    workers = [jsonl(folder / f"profile-{i}.jsonl") for i in range(GROUPS)]
    for i, group in enumerate(workers):
        require(len(group) == len(modes), "Missing worker window")
        for gen, r in enumerate(group):
            require(
                (r["group"], r["generation"], r["rows"], r["mode"]) == (i, gen, LOCAL, modes[gen]),
                "Invalid worker journal",
            )
    records = jsonl(folder / "coordinator.jsonl")
    receipts = [row for row in records if row["kind"] == "collect"]
    require([r["generation"] for r in receipts] == list(range(len(modes))), "Bad receipts")
    by_mode = defaultdict(list)
    for r in intervals:
        g = r["version"]
        current, batch = run["updates"][g - 1 : g + 1]
        receipt = receipts[g]
        start, end = (receipt[k] / 1e9 for k in ("start_ns", "end_ns"))
        require(abs(end - start - r["c"]) < 0.05, "Collection clocks differ")
        require(receipt["bytes"] == batch["shard_bytes"], "Wrong collector generation")
        arrivals = [receipt["receipts"][str(i)]["received_ns"] / 1e9 - start for i in range(GROUPS)]
        r.update(
            mode=modes[g],
            staging_s=current["stage_and_target_s"],
            arrival_s=arrivals,
            last=arrivals.index(max(arrivals)),
            external_cores=other_cpu(trace, start, end) if trace else None,
            macro=batch["macro_decisions"],
        )
        by_mode[modes[g]].extend(group[g] for group in workers)
    probes["memory"] = run["memory"]
    probes["device"] = run["device"]
    probes["torch"] = run["torch"]
    probes["run_sha256"] = digest(folder / "run.json")
    probes["first_batch_bytes"] = run["updates"][0]["shard_bytes"]
    return intervals, by_mode, probes, [r for r in records if r["kind"] == "learner"]


def controls(rows):
    def avg(name):
        return fmean(r[name] for r in rows)

    d, c, learner, fixed = map(avg, ("d", "c", "l", "fixed_s"))
    return dict(
        versions=[r["version"] for r in rows],
        decisions_s=ROWS / d,
        interval_s=d,
        collect_s=c,
        learner_s=learner,
        staging_s=avg("staging_s"),
        fixed_s=fixed,
        ceiling=ROWS / (learner + fixed),
        exposed_s=fmean(max(0, r["c"] - r["l"]) for r in rows),
        factors=[predict(rows, x) for x in (1.25, 1.5, 2, 3)],
    )


def stage(row, key):
    """Exclusive main-thread seconds, clipping cycle apportionment for savings only."""
    wall = row["self_ns"].get(key, 0) * 1e-9
    cpu = row["self_cpu_ns"].get(key, 0) * 1e-9
    hidden = row["before_stall_ns"].get(key, 0) * 1e-9
    available = min(wall, cpu) * max(0, 1 - hidden / wall) if wall else 0
    return Counter(cpu=cpu, wall=wall, eligible=available, calls=row["calls"].get(key, 0))


def stages(rows):
    keys = sorted({k for r in rows for k in r["self_ns"]})
    summaries = {}
    groups = []
    for i in range(GROUPS):
        part = [r for r in rows if r["group"] == i]
        group = {}
        for k in keys:
            stats = sum((stage(r, k) for r in part), Counter())
            group[k] = Counter({field: val / len(part) for field, val in stats.items()})
        groups.append(group)
    for k in keys:
        per = [g[k]["cpu"] for g in groups]
        summaries[k] = dict(
            cpu_us=fmean(per) * 1e6 / LOCAL,
            wall_us=fmean(g[k]["wall"] for g in groups) * 1e6 / LOCAL,
            eligible_us=fmean(g[k]["eligible"] for g in groups) * 1e6 / LOCAL,
            calls_per_decision=fmean(g[k]["calls"] for g in groups) / LOCAL,
            worker_cpu_s=per,
        )
    return groups, summaries


def combined(rows, key):
    return sum((Counter(r[key]) for r in rows), Counter())


def compact_reuse(report):
    """Keep additive role counts and aggregate only rare phase transitions."""
    transitions = report["transitions"]
    small = defaultdict(Counter)
    for key in list(transitions):
        if transitions[key]["pairs"] >= 100 or key.startswith("combat_"):
            continue
        v = transitions.pop(key)
        for k, item in v.items():
            if isinstance(item, dict):
                small[k].update(item)
            else:
                small["counts"][k] += item
    if small:
        transitions["remaining"] = dict(**small.pop("counts"), **small)
    return report


def adjust_shares(ledger, shapes):
    """Reweight the CPU replay by the observed mean panel cost per score."""
    live, _, _ = sizes(shapes)
    curves = ledger["panel_cycles"]

    def relative(*layers):
        def average(histograms, n):
            return (
                sum(
                    count * cost(curves[name], int(size))
                    for name in layers
                    for size, count in histograms[name].items()
                )
                / n
            )

        return average(live, sum(shapes.values())) / average(ledger["shapes"], ledger["scored"])

    multiplier = dict(
        validate=relative("tag"),
        tags=relative("tag"),
        id=relative("tag"),
        scatter=relative("numeric"),
        numeric=relative("numeric"),
        prior=relative("prior1", "prior2"),
        gather=relative("tag"),
        fuse=relative("tag"),
        history=relative("history"),
        first_norm=relative("qkv"),
        first_qkv=relative("qkv"),
        context=relative("qkv", "project", "fc1", "fc2"),
        policy=relative("query", "kv", "read", "sibling_qkv", "sibling_proj", "hidden"),
    )
    weighted = {k: v * multiplier[k] for k, v in ledger["shares"].items()}
    scale = sum(weighted.values())
    return {k: v / scale for k, v in weighted.items()}, scale


def actor_report(ledger, rows, reuse):
    shapes, jobs = combined(rows, "shapes"), combined(rows, "jobs")
    require(
        sum(shapes.values()) + jobs["forced"] == jobs["total"] == LOCAL * len(rows), "Bad scores"
    )
    dims = [Counter() for _ in range(5)]
    for key, n in shapes.items():
        for dim, val in zip(dims, map(int, key.split(",")), strict=True):
            dim[val] += n

    def summary(dim):
        size = dim.total()
        ordered = sorted(dim)

        def percentile(f):
            acc = 0
            for n in ordered:
                acc += dim[n]
                if acc >= f * size:
                    return n

        return dict(
            mean=sum(k * n for k, n in dim.items()) / size,
            p50=percentile(0.5),
            p95=percentile(0.95),
            max=ordered[-1],
        )

    priced = price(ledger, reuse.pop("histograms"))
    phase, scale = adjust_shares(ledger, shapes)
    weights = {
        "tag": phase["id"] + phase["tags"],
        "numeric": phase["numeric"] + phase["scatter"],
        "prior": phase["prior"],
        "history": phase["history"],
        "qkv": phase["first_qkv"] + phase["first_norm"],
    }
    for k, stats in priced.items():
        scored = reuse["counts"]["scored_" + k]
        require(0 < stats["rows"] <= scored, "Broken score histogram")
        coverage = stats["rows"] / scored
        stats.update(
            coverage=coverage, cpu_fraction=weights[k] * stats["projected_share_saved"] * coverage
        )
    tiles = live_price(ledger, shapes)
    hist = sizes(shapes)[0]
    linear = sum(
        count * cost(ledger["panel_cycles"][k], n)
        for k, entries in hist.items()
        for n, count in entries.items()
    ) / sum(shapes.values())
    cycles = fmean(sum(r["cycles"].values()) for r in ledger["passes"]) / ledger["scored"]
    tiles["linear_fraction"] = min(1.0, linear / (cycles * scale))
    tiles["tail_fraction"] = (
        tiles["linear_fraction"] * tiles["ideal_saving"] + tiles["exp_tail_share"] / scale
    )
    return dict(
        jobs=jobs,
        scored=sum(shapes.values()),
        distinct_shapes=len(shapes),
        shapes={
            k: summary(d)
            for k, d in zip(("records", "priors", "board", "menu", "history"), dims, strict=True)
        },
        tiles=tiles,
        priced=priced,
        adjusted=phase,
        scale=scale,
        sha256=ledger["dll_sha256"],
    )


def wait_budget(row, fraction):
    """Charge a shorter score at most once per actual blocking wait, using bucket floors."""
    waits = row["wait_10us"]
    n = sum(waits.values())
    require(n == row["calls"]["score_wait"] and n > 0, "Unpaired waits")
    service = min(row["inference_ns"], row["actor_cpu_s"] * 1e9)
    delta = service * fraction / n
    modeled = sum(count * min(float(k) * 10_000, delta) for k, count in waits.items())
    return min(modeled, row["self_ns"]["score_wait"], service * fraction) / 1e9


def summarize_times(rows):
    by_worker = []
    for group in range(GROUPS):
        part = [r for r in rows if r["group"] == group]
        item = {}
        for label in ("actor_cpu_s", "host_cpu_s", "process_cpu_s", "cpu_ns", "inference_ns"):
            item[label] = fmean(r[label] for r in part)
        item["score_wait_s"] = fmean(r["self_ns"]["score_wait"] / 1e9 for r in part)
        item["stalls"] = fmean(r["calls"]["score_stall"] for r in part)
        item["scored"] = fmean(r["calls"]["score_wait"] for r in part)
        item["decisions"] = LOCAL
        by_worker.append(item)
    return by_worker


def reference_cost(worker):
    """Price only clones of repeated wire IDs. Assume equal cost per invocation."""
    counts = sum((Counter(v) for v in worker["wire"].values()), Counter())
    stats = worker["clone"]["times"]["clone"]
    require(stats["calls"] == counts["hit"] + counts["definition"] > 0, "Unpaired clones")
    return stats["cpu_ns"] * 1e-9 * counts["hit"] / stats["calls"]


def candidates(windows, time, detail, keys, actor, observed, sections, native, shadow):
    """Single changes. Fractions below are sensitivity assumptions, never observed speedups."""
    out = {}
    budgets = {}
    for i in range(GROUPS):
        t, d = time[i], detail[i]
        # Detail hooks add overhead. Allocate only their measured proportion
        # of the ordinary combat scope, then scale by adjacent eligibility.
        prefix = "combat_projection/"
        nested = [k for k in d if k.startswith(prefix)]
        denominator = d["combat_projection"]["cpu"] + sum(d[k]["cpu"] for k in nested)

        def part(*names):
            return sum(d[prefix + k]["cpu"] for k in names if prefix + k in d) / denominator

        adjacent = sections["adjacent"]
        per_decision = adjacent / sections["decisions"]
        combat_rate = t["combat_projection"]["calls"] / LOCAL
        scale = min(1.0, per_decision / combat_rate)
        piles = ("deck_pool_item", "draw_pile", "discard_pile", "exhaust_pile", "play_pile")
        ratios = {k: scale * sections[k] / adjacent for k in (*piles, "inventory", "past_rows")}
        pile_share = sum(part(k) * ratios[k] for k in piles)
        inventory_share = part("relic", "potion") * ratios["inventory"]
        old_share = part("past_rows") * ratios["past_rows"]
        combat = t["combat_projection"]
        available = combat["eligible"] / combat["cpu"]

        def key_cost(label):
            return keys[i]["times"]["encode." + label]["cpu_ns"] * 1e-9 / keys[i]["windows"]

        # Even if the caller was hit, only the *keying* work is new headroom.
        # Cap it by both its measured leaf and the recurring enclosing scopes.
        eligible_keys = min(
            combat["cpu"] * pile_share, key_cost("pile") * pile_share / part(*piles)
        )
        eligible_history = min(
            combat["cpu"] * old_share, key_cost("past_rows") * ratios["past_rows"]
        )
        b = dict(
            inventory=(combat["cpu"] * inventory_share, 0.50),
            pile_keys=(eligible_keys, 0.50),
            past_keys=(eligible_history, 0.50),
            unchanged_sections=(
                eligible_keys + eligible_history + combat["cpu"] * inventory_share,
                0.50,
            ),
        )
        for name, (budget, factor) in b.items():
            budgets.setdefault(name, []).append((budget, budget * available, factor))

        # A reference still produces an independent mutable result. Bound this
        # scenario by the observed consumer, and never charge it to JSON decode.
        consume = t["row_consume"]
        refs = min(consume["cpu"], reference_cost(shadow[i]))
        budgets.setdefault("reference_clones", []).append(
            (refs, refs * consume["eligible"] / consume["cpu"], 0.50)
        )

        for name, ratio in (
            ("large_pool", native["pool_repeat_fraction"]),
            ("revalidation", native["validation_fraction"]),
        ):
            budgets.setdefault(name, []).append(
                (t["pack_native"]["cpu"] * ratio, t["pack_native"]["eligible"] * ratio, 0.5)
            )

        for name, labels, factor in (
            ("decode", "decode row_consume", 0.25),
            ("trace", "aux_before aux_raw aux_after aux_finish aux_pack aux_take", 0.33),
            ("bookkeeping", "trajectory decision_row observation private_inputs", 0.25),
            ("sampling", "sample", 0.33),
            ("owner_indices", "owner_loop owner_arrays history", 0.50),
        ):
            scope = sum((t[k] for k in labels.split()), Counter())
            budgets.setdefault(name, []).append((scope["cpu"], scope["eligible"], factor))

    def estimate(name, cpu, exposed, half, high):
        out[name] = dict(
            cpu_us=fmean(cpu) * 1e6 / LOCAL,
            cpu_s=cpu,
            worker_s=exposed,
            expected=exposure(windows, exposed),
            lower=exposure(windows, half),
            optimistic=exposure(windows, high),
        )

    for name, budget in budgets.items():
        cpu = [c * f for c, _, f in budget]
        saved = [w * f for _, w, f in budget]
        estimate(name, cpu, saved, [w * 0.5 for w in saved], [w for _, w, _ in budget])

    def per_group(fn):
        return [fmean(fn(r) for r in observed if r["group"] == i) for i in range(GROUPS)]

    # Keep reusable actor arithmetic distinct from simultaneous worker activity.
    fractions = {k: row["cpu_fraction"] for k, row in actor["priced"].items()}
    fractions["record"] = sum(fractions[k] for k in ("numeric", "tag", "prior"))
    fractions["combined"] = fractions["record"] + fractions["history"] + fractions["qkv"]
    fractions["tails"] = actor["tiles"]["tail_fraction"]
    for name, ideal in fractions.items():
        estimate(
            "actor_" + name,
            per_group(lambda r: r["actor_cpu_s"] * ideal * 0.5),
            per_group(lambda r: wait_budget(r, ideal * 0.5)),
            per_group(lambda r: wait_budget(r, ideal * 0.25)),
            per_group(lambda r: wait_budget(r, ideal)),
        )
    return out


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def evidence_digest(path):
    """Hash tracked evidence with the same LF endings as the Git index."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def staging(source, dll):
    require(len(source["workers"]) == GROUPS and source["native"] == dll, "Unexpected stage run")
    total = combined(source["workers"], "totals")
    large = defaultdict(Counter)
    for w in source["workers"]:
        for role, counts in w["large"].items():
            large[role].update(counts)
    require(
        total["board_roots"]
        == total["csr_hit"] + total["csr_miss"]
        == total["parts_hit"] + total["parts_miss"],
        "Unpaired root accesses",
    )
    require(
        sum(v["rows"] for v in large.values()) == total["large_rows"]
        and total["large_pool_rows"] == large["deck_pool"]["rows"],
        "Unmatched rows",
    )
    bias = total["cold_clock_cycles"] / total["scores"]
    # Each timed root has a pair of reads, as do the validation and pack calls.
    adjusted = total["cycles"] - bias * (4 * total["board_roots"] + 4 * total["scores"])
    validation = total["validate_cycles"] - bias * total["scores"]
    pool = large["deck_pool"]
    traversals = (
        total["large_pool_csr_cycles"] + total["large_pool_parts_cycles"] - 2 * bias * pool["roots"]
    )
    require(0 < adjusted and 0 <= validation + traversals <= adjusted, "Check native clocks")
    return dict(
        totals=total,
        large=large,
        clock_cycles=bias,
        adjusted_cycles=adjusted,
        validation_fraction=validation / adjusted,
        pool_fraction=traversals / adjusted,
        pool_repeat_fraction=traversals / adjusted * pool["repeated"] / max(1, pool["rows"]),
    )


def summarize(folder, build, evidence, repeat, stage_build):
    from . import perf15_cache, perf15_reuse

    ledger = read(evidence / "perf15-actor.json")
    parity = read(build / "parity.json")
    proof = read(build / "schema15/__pycache__/native/report-4x256x768.json")
    require(ledger["dll_sha256"] == proof["dll_sha256"], "Different actor")
    require(
        parity["replay"]["execution_fingerprint"] == proof["execution_fingerprint"], "Bad build"
    )
    require(
        parity["replay"]["transcript_sha256"] == ledger["replay"]["transcript_sha256"], "Parity"
    )
    intervals, data, probes, learner = load_run(folder, proof)
    controls_run, control_data, clocks, new_learner = load_run(repeat, proof, expected=9)
    require(clocks["sha256"] == probes["sha256"], "Probe builds differ")
    require(clocks["first_batch_bytes"] == probes["first_batch_bytes"], "Different first payload")
    common = list(zip(read(folder / "run.json")["updates"], read(repeat / "run.json")["updates"]))
    cross_run = [
        dict(
            version=a["version"],
            loss_delta=b["loss"] - a["loss"],
            shard_bytes_delta=b["shard_bytes"] - a["shard_bytes"],
            same_panel_counts=a["panel_choice_counts"] == b["panel_choice_counts"],
        )
        for a, b in common
    ]
    for name, value in probes["sha256"].items():
        require(value == digest(build / "schema15" / name), "Probe changed")
    by_mode = {name: [r for r in intervals if r["mode"] == name] for name in data}
    off = by_mode["off"]
    cold = [r for r in controls_run if r["mode"] == "off"]
    quiet = [r for r in cold if r["external_cores"] is not None and r["external_cores"] <= 0.10]
    previous = [r for r in read(evidence / "perf14.json")["primary"]["timed"] if r["arm"] == "B"]
    require(len(quiet) >= 2, "Insufficient uncontended windows")
    basis = quiet
    profiles = {}
    for mode in control_data:
        by_mode["repeat_" + mode] = [r for r in controls_run if r["mode"] == mode]
    for mode, rows in by_mode.items():
        profiles[mode] = dict(
            versions=[r["version"] for r in rows],
            mean_s=fmean(r["c"] for r in rows),
            mean_d=fmean(r["d"] for r in rows),
            relative=fmean(r["c"] for r in rows)
            / fmean(r["c"] for r in (cold if mode.startswith("repeat_") else off)),
        )
    quiet_modes = {
        r["version"]
        for r in controls_run
        if r["external_cores"] is not None and r["external_cores"] <= 0.10
    }

    def choose(key):
        if key == "time":
            return [r for r in control_data[key] if r["generation"] in quiet_modes]
        return data[key]

    timed = choose("time")
    require(len(timed) >= GROUPS, "Missing quiet clocks")
    details = choose("detail")
    timed_groups, main = stages(timed)
    detailed_groups, detail = stages(details)
    reuse = perf15_reuse.aggregate(r["reuse"] for r in data["reuse"])
    for metric in ("equal_boards", "scored_equal_boards"):
        reuse["counts"].setdefault(metric, 0)
    sections = combined(data["reuse"], "sections")
    sections.setdefault("all", 0)
    sections["decisions"] = reuse["counts"]["decisions"]
    actor = actor_report(ledger, data["reuse"], reuse)
    require(reuse["counts"]["decisions"] == len(data["reuse"]) * LOCAL // 8, "Unexpected sampling")
    require(
        sum(v["pairs"] for v in reuse["transitions"].values()) == reuse["counts"]["pairs"],
        "Bad pairs",
    )
    cache_windows = choose("cache")
    cache = perf15_cache.aggregate([r["cache"] for r in cache_windows])
    cache["decisions"] = len(cache_windows) * LOCAL
    group_cache = []
    groups = []
    for i in range(GROUPS):
        local = [r["cache"] for r in cache_windows if r["group"] == i]
        group_cache.append(dict(**perf15_cache.aggregate(local), windows=len(local)))
        sampled = perf15_reuse.aggregate(r["reuse"] for r in data["reuse"] if r["group"] == i)
        groups.append(
            dict(
                counts=sampled["counts"],
                tokens=sum((Counter(m) for m in sampled["all"]["tokens"].values()), Counter()),
                base=sum((Counter(m) for m in sampled["all"]["base"].values()), Counter()),
                keys_us=sum(
                    v["cpu_ns"]
                    for k, v in group_cache[i]["times"].items()
                    if k.startswith("encode.")
                )
                / 1e3
                / (len(local) * LOCAL),
            )
        )
    stage_run = read(evidence / "perf15-stage.json")
    stage_parity = read(stage_build / "parity.json")
    require(
        stage_parity
        == dict(
            parity, replay=dict(parity["replay"], execution_fingerprint=stage_run["fingerprint"])
        ),
        "Instrumented stage replay changed",
    )
    hot = read(evidence / "perf15-hot.json")
    require(hot["transcript_sha256"] == parity["replay"]["transcript_sha256"], "Hot replay")
    require(stage_run["shard_bytes"] == probes["first_batch_bytes"], "Different shadow payload")
    native = staging(stage_run, ledger["dll_sha256"])
    models = candidates(
        basis,
        timed_groups,
        detailed_groups,
        group_cache,
        actor,
        timed,
        sections,
        native,
        stage_run["workers"],
    )
    for model in models.values():
        scale = fmean(r["c"] for r in previous) / fmean(r["c"] for r in basis)
        model["historical"] = exposure(previous, [s * scale for s in model["worker_s"]])
    return dict(
        probe=probes,
        repeat=clocks,
        repeat_intervals=controls_run,
        stage_parity=stage_parity,
        hot_sha256=evidence_digest(evidence / "perf15-hot.json"),
        stage_sha256=evidence_digest(evidence / "perf15-stage.json"),
        cross_run=cross_run,
        busy_workers=summarize_times(data["time"]),
        fingerprint=proof["execution_fingerprint"],
        parity=parity,
        run_sha256=digest(folder / "run.json"),
        intervals=intervals,
        profiles=profiles,
        baseline=controls(basis),
        all_controls=controls(off),
        previous=controls(previous),
        basis="repeat_quiet",
        native=native,
        measurement_versions={
            k: sorted({r["generation"] for r in choose(k)}) for k in ("time", "detail", "cache")
        },
        workers=summarize_times(timed),
        main=main,
        detail=detail,
        cache=cache,
        by_group=groups,
        sections=sections,
        actor=actor,
        reuse=compact_reuse(reuse),
        models=models,
        allocations=allocations(data["alloc"]),
        learner=[{k: r[k] for k in ("generation", "self_ns", "self_cpu_ns")} for r in learner],
        repeat_learner=[
            {k: r[k] for k in ("generation", "self_ns", "self_cpu_ns")} for r in new_learner
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("stage_build", type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("docs/evidence"))
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.folder, args.build, args.evidence, args.repeat, args.stage_build),
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
    )
