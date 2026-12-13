"""Audit the ARCH-11 paired CPU receipts. Model a learner-t prepass, including cut successors."""

import json
import math
import statistics as stats

import arch11_cost as cost
import arch11_ffn as ffn
import arch11_native as native
import arch11_policy as policy
import arch11_report as report


def summarize(passes, key, calls):
    import numpy as np

    runs = [p["results"][key] for p in passes]
    if len(runs) != 4 or len({r["checksum"] for r in runs}) != 1:
        raise ValueError(f"Unmatched outputs for {key}")
    for r in runs:
        if (r["rows"] != 512 or r["calls"] != calls or r["status"] != "publisher" or
                len(r["samples"]) != calls or sum(c for _, c in r["samples"]) != r["sum_cycles"] or
                abs(sum(t for t, _ in r["samples"]) - r["sum_us"]) > .0001):
            raise ValueError(f"Truncated or mismatched calls for {key}")
    samples = np.asarray([r["samples"] for r in runs])
    if not np.isfinite(samples).all() or samples.min() <= 0 or not math.isfinite(runs[0]["checksum"]):
        raise ValueError("Invalid measurement")
    wall, ticks = samples.transpose(2, 0, 1)
    cycles = ticks.sum(axis=1) / 512e6
    return dict(calls_per_pass=calls, checksum=runs[0]["checksum"],
                pass_mcycles=cycles.tolist(), per_decision_mcycles=cycles.mean(),
                wall_us_per_decision=wall.sum()/(512*4), p50_call_us=np.median(wall),
                p95_call_us=np.percentile(wall, 95), p95_call_mcycles=np.percentile(ticks, 95)/1e6,
                p95_pass_us=np.percentile(wall, 95, axis=1).tolist())


def relative(candidate, control):
    passes = [a / b for a, b in zip(candidate["pass_mcycles"], control["pass_mcycles"], strict=True)]
    return dict(ratio=candidate["per_decision_mcycles"] / control["per_decision_mcycles"],
                paired=passes, min_ratio=min(passes), max_ratio=max(passes))


def budget(spec, layout, cards, slots):
    """Approximate dense MACs per row. Only the value path reads private records."""
    t, q = layout["tokens"]["mean"], layout["tokens_squared"]
    trunk = spec.layers * (t*(4*256**2 + 512*spec.ffn) + 512*q)
    policy_head = layout["choices"]["mean"] * 1025 * 512
    scalar = (1 + 426/512) * 513 * 512
    cross = 512*32 + cards * (256*64 + 64) + 32*256
    private = slots * 96 * 256 + 256**2
    return dict(trunk=trunk, policy=policy_head, value=scalar + private + cross)


def work_ratio(parts, base, row):
    """Two forward/backward epochs plus one detached current-learner value pass."""
    if not 0 <= row["nonterminal_cuts"] <= row["unique"] or row["unique"] <= 0:
        raise ValueError("Unexpected cut count")
    prepass = (parts["trunk"] + parts["value"]) * (1 + row["nonterminal_cuts"]/row["unique"])
    return (parts["trunk"] + parts["policy"] + parts["value"] + prepass/6) / base


def learner_margin(rows, cpu, goal):
    """Uniform extra learner seconds affordable at fixed actor cost, with no hiding."""
    def rate(extra):
        return report.overlap(rows, cpu, hide=False, per_update=extra)

    if rate(0) < goal:
        return None
    lo, hi = 0., 2 * report.BUDGET / goal
    if rate(hi) >= goal:
        raise ValueError("Check replay bounds")
    for _ in range(20):
        mid = (lo + hi) / 2
        if rate(mid) >= goal:
            lo = mid
        else:
            hi = mid
    return lo


def project(rows, spec, layout, cards, base, cpu):
    lo, hi = cpu["min_ratio"], cpu["max_ratio"]
    parts = budget(spec, layout, cards, 32)

    def work(row):
        return work_ratio(parts, base, row)

    def bounds(slots):
        variant = budget(spec, layout, cards, slots)

        def factor(row):
            return work_ratio(variant, base, row)

        return [round(report.overlap(rows, hi, factor, .75, False)),
                round(report.overlap(rows, lo, factor, .25, True))]

    return dict(mixed_cpu=cpu, forward_mac=parts,
                work_ratio=stats.fmean(work(a) for a in rows[:-1]),
                ffn_mib_per_1024=spec.layers * layout["tokens"]["mean"] * 1024 * spec.ffn * 4 / 2**20,
                dps_sensitivity=bounds(32), dps_8_slots=bounds(8), dps_128_slots=bounds(128),
                learner_margin_s={str(goal): learner_margin(rows, cpu["ratio"], goal) for goal in (3500, 4000)},
                dps_half_elastic_no_hiding=round(report.overlap(rows, cpu["ratio"], work, .5, False)),
                dps_actor_only_no_hiding=round(report.overlap(rows, hi, 1., 0., False)),
                dps_if_all_device_time_scales=round(report.overlap(rows, hi, work, 1., False)),
                dps_if_extra_500ms=round(report.overlap(rows, hi, work, .75, False, .5)))


def aggregate(folder):
    digests, meta, checks, cpu, projections = {}, [], {}, {}, {}

    def fetch(name):
        blob = (folder / f"{name}.json").read_bytes()
        digests[name] = native.sha(blob)
        r = json.loads(blob)
        if "meta" in r:
            meta.append(r["meta"])
        return r

    builds = {}
    for key in ("ffn512", "ffn768"):
        descriptor = fetch(f"policy-build-{key}")
        dll = (native.ROOT / descriptor["path"]).resolve(strict=True)
        if (dll.parent.parent != native.ART or not dll.parent.name.startswith("arch11-shape-") or
                dll.name != f"policy_{key}.dll" or descriptor["sha256"] != policy.PIN[key] or
                native.sha(dll.read_bytes()) != policy.PIN[key] or
                any((dll.parent / n).read_text(encoding="utf-8") != policy.policy_source(n, key)
                    for n in native.SOURCES)):
            raise ValueError(f"Unmatched native sources or binary for {key}")
        builds[key] = descriptor["sha256"]
    for key, spec in ffn.MODELS.items():
        check = fetch("check-" + key)
        ffn.validate_check(check, spec)
        checks[key] = {k: v for k, v in check.items() if k != "meta"}

    layout = control = None
    for mode, calls in (("one", 512), ("mix", 424)):
        passes = []
        for order in ffn.ORDERS:
            p = fetch(mode + "-" + order)
            keys, direction = ffn.order(order)
            if layout is None:
                layout, control = p["layout"], p["control"]
            if (keys != p["order"] or list(p["results"]) != keys or direction != p["direction"] or
                    layout != p["layout"] or control != p["control"] or p["deck_cards"] != 10736 or
                    layout["choices"] != control["choices"]):
                raise ValueError("Unmatched order or workload")
            passes.append(p)
        for key in ["s13", *ffn.MODELS]:
            cpu.setdefault(key, {})[mode] = summarize(passes, key, calls)
    if (len({x["segment"] for x in meta}) != 1 or len({tuple(x["cpu"]) for x in meta}) != 1 or
            len(meta[0]["cpu"]) != 1 or any(x["seed"] != cost.SEED for x in meta)):
        raise ValueError("Incompatible segment, seed or CPU")
    resources = dict(segment=meta[0]["segment"], cpu=meta[0]["cpu"],
                     peak_process_mib=max(x["peak_mib"] for x in meta),
                     minimum_gib=list(map(min, zip(*(x["minimum_gib"] for x in meta), strict=True))),
                     block_seconds=[x["duration"] for x in meta])
    rows = report.trace_rows()
    trace = report.trace_summary(rows)
    cuts = [r["nonterminal_cuts"] for r in rows[:-1]]
    if any(r["bootstrap_nonzero"] != n for r, n in zip(rows[:-1], cuts, strict=True)):
        raise ValueError("Review bootstrap accounting")
    trace.update(cut_successors=sum(cuts), min_cuts=min(cuts), max_cuts=max(cuts),
                 prepass_rows=trace["decisions"] + sum(cuts))
    base = report.mac(cost.SHAPES["s13"], control)
    for key, spec in ffn.MODELS.items():
        matched = relative(cpu[key]["mix"], cpu["s13"]["mix"])
        projections[key] = project(rows, spec, layout, 10736/512, base, matched)
    comparisons = {f"{a}_vs_{b}": relative(cpu[a]["mix"], cpu[b]["mix"])
                   for a, b in (("L4F768", "L4F512"), ("L5F768", "L5F512"), ("L4F768", "L5F512"))}
    return dict(fixture_sha256=cost.FIXTURE_SHA, control_sha256=native.CONTROL_SHA, seed=cost.SEED,
                builds=builds, raw_sha256=digests, resources=resources, checks=checks,
                layout=layout, control=control, deck_cards=10736, macro_rows=86, trace=trace,
                cpu=cpu, comparisons=comparisons, control_forward_mac=base, projection=projections)
