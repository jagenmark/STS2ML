"""Aggregate private CPU receipts and replay overlap intervals without a learner."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import statistics

import arch11_cost as cost
import arch11_native as native

TRACE = "83ec566361ce4eaba0ff40db815c4fec"
TRACE_SHA = "1eb4840d2d35365e5ab5a65790a33d72084bb168609f1ed94b30644793c8613f"
FIRST, LAST = 27760, 28080
BUDGET = 24576


def trace_rows():
    path = native.MAIN / f"train/metrics-27696-{TRACE}.jsonl"
    with path.open("rb") as f:
        rows = [json.loads(v) for v in itertools.islice(f, FIRST-27696, LAST-27696+1)]
    if hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != TRACE_SHA:
        raise ValueError("Frozen journal slice changed")
    for v, r in enumerate(rows, FIRST):
        if not (r["version"] == v and r["behavior_version"] == v-1 and r["unique"] == BUDGET
                and r["optimizer_steps"] == 48 and r["critic_refresh"]["mode"] == "local"
                and r["critic_refresh"]["anchors"] > 0 and not r["critic_refresh"]["successors"]
                and r["actor_panel_status"].count("publisher") == 1 and r["actor_panel_status"].count("reader") == 7
                and r["learner_fast_packed"] and r["learner_gather_plans"] >= 48 and r["shared_shards"] == 8
                and not r.get("next_prefetch_deferred", 0) and r["barrier"] == r["dispatch"] + max(r["actor_seconds"])
                and not any(r["recovery_seconds"]) and not r["segment_restore_resets"]):
            raise ValueError(f"Unmatched full-speed row {v}")
    return rows


def overlap(rows, cpu=1., work=1., elastic=0., hide=True, per_update=0.):
    """Align learner i (constant work ratio or a per-row function) with collection i+1."""
    seconds = 0.
    for a, b in zip(rows, rows[1:]):
        residual = b["learner_start"] - max(a["learner_end"], b["barrier"])
        ratio = work(a) if callable(work) else work
        learner = (a["learner_end"] - a["learner_start"] +
                   elastic * a["gpu_update_seconds"] * (ratio - 1.) + per_update)
        actors = b["dispatch"] - a["learner_start"] + max(
            t + max(0., timing["forward"]*(cpu-1.) - (timing["idle"] if hide else 0.))
            for t, timing in zip(b["actor_seconds"], b["actor_timing_seconds"], strict=True))
        seconds += max(actors, learner) + residual
    return BUDGET * (len(rows)-1) / seconds


def trace_summary(rows):
    train = rows[:-1]
    n = len(train)
    secs = rows[-1]["learner_start"] - rows[0]["learner_start"]
    dps = n * BUDGET / secs
    if abs(overlap(rows) - dps) > 1e-5:
        raise ValueError("Overlap reconstruction failed")
    return dict(segment=TRACE, start=FIRST, end=LAST, sha256=TRACE_SHA, intervals=n, seconds=secs,
                decisions=n*BUDGET, unique_per_second=dps,
                learner_last=sum(a["learner_end"] >= b["barrier"] for a, b in zip(rows, rows[1:])),
                learner_s=statistics.fmean(a["learner_end"] - a["learner_start"] for a in train),
                collection_s=statistics.fmean(b["barrier"] - b["dispatch"] for b in rows[1:]),
                gpu_event_s=statistics.fmean(a["gpu_update_seconds"] for a in train),
                epochs_s=statistics.fmean(a["learner_timing_seconds"]["epochs"] for a in train),
                adam_ema_submission_s=statistics.fmean(a["learner_submission_seconds"]["adam_ema"] for a in train),
                batch_calls=[sum(r["inference_batches"][i] for r in rows[1:]) for i in range(3)],
                board_tokens=statistics.fmean(r["mean_board_tokens"] for r in train),
                macro_fraction=statistics.fmean(r["macro_decisions"]/BUDGET for r in train),
                step_limits=sum(r["step_limits"] for r in train), restores_failed=sum(
                    r["replay_save_restore_failures"] for r in train),
                vram_peak_allocated_gib=max(r["vram_peak_allocated"] for r in train)/native.GIB,
                vram_peak_reserved_gib=max(r["vram_peak_reserved"] for r in train)/native.GIB)


def summarize(passes, key, include_menus):
    import numpy as np

    a, b = [v["results"][key] for v in passes]
    if (a["checksum"] != b["checksum"] or a["rows"] != 512 or b["rows"] != 512 or
            a["calls"] != b["calls"] or a["calls"] not in (424, 512)):
        raise ValueError(f"Unmatched replay {key}")
    wall, ticks = np.asarray(a["samples"] + b["samples"]).T
    if len(wall) != 2 * a["calls"] or ticks.sum() != a["sum_cycles"] + b["sum_cycles"]:
        raise ValueError("Truncated samples")
    out = dict(calls_per_pass=a["calls"], per_decision_mcycles=ticks.sum()/1024e6,
               pass_mcycles=[r["sum_cycles"]/512e6 for r in (a, b)],
               wall_us_per_decision=wall.sum()/1024, p50_call_us=np.median(wall),
               p95_call_us=np.percentile(wall, 95), p95_call_mcycles=np.percentile(ticks, 95)/1e6)
    if include_menus:
        out["menu_pass_mean_us"] = {k: [r["menus"][k]["wall_us"]["mean"] for r in (a, b)] for k in a["menus"]}
        out["menu_pass_p95_us"] = {k: [r["menus"][k]["wall_us"]["p95"] for r in (a, b)] for k in a["menus"]}
    return out


def mac(spec, info, wide=False, read=False):
    """Forward MAC proxy for transformer + selected dense heads, including continuation."""
    d, f = 256, spec.ffn
    t, t2 = info["tokens"]["mean"], info["tokens_squared"]
    trunk = spec.layers * (t*(4*d*d + 2*d*f) + 2*t2*d)
    policy = info["choices"]["mean"] * 1025 * (512 if wide else 128)
    # Price both scalar and 128-bin projections, plus a separate continuation on combat.
    value = (1 + 426/512) * (512*512*2 + 512*129) if wide else 256*118
    cross = (512*32 + 20.96875*(256*64 + 64) + 32*256) if read else 0
    return trunk + policy + value + cross


def estimate(rows, data, key, info_name, read=False):
    model = key.split("-")[0]
    spec = cost.SHAPES[model]
    info = data["layouts"][info_name]
    times = data["cpu"][key]["mix"]
    baseline = data["cpu"]["s13-pooled" if key.count("-") == 1 else "s13-pooled-grid"]["mix"]
    reference = mac(cost.SHAPES["s13"], data["layouts"]["pooled"])
    relative = mac(spec, info, True, read) / reference
    additions = []
    for k in ("small", "silent"):
        m = data["heads"][k]["heads"]
        extra = (m["policy512"]["cycles"] - m["policy128"]["cycles"] - m["current_value"]["cycles"] +
                 sum(m[part]["cycles"] for part in ("scalar", "hl128", "extra_scalar", "extra_hl128")))
        if read:
            extra += data["reads"][k]["timing"]["fresh"]["cycles"]
        additions.append(extra / 1e6)
    cpu = [(times["per_decision_mcycles"] + v) / baseline["per_decision_mcycles"] for v in additions]
    slow = overlap(rows, max(cpu), relative, .75, False)
    fast = overlap(rows, min(cpu), relative, .25, True)
    return dict(mixed_forward_ratio=times["per_decision_mcycles"]/baseline["per_decision_mcycles"],
                cpu_ratio_with_heads=[min(cpu), max(cpu)], work_ratio_with_heads=relative,
                ffn_mib_per_1024=spec.layers * info["tokens"]["mean"] * 1024 * spec.ffn * 4 / 2**20,
                dps_sensitivity=[round(slow), round(fast)],
                dps_actor_only_no_hiding=round(overlap(rows, max(cpu), 1., 0., False)),
                dps_if_all_device_time_scales=round(overlap(rows, max(cpu), relative, 1., False)))


def public_budget(rows, data, key, *, slots=32, read=True, redo=False):
    """Reproduce the historical context study. Current-learner estimates use arch11_ffn_report."""
    spec = cost.SHAPES[key.split("-")[0]]
    info = data["layouts"][key.split("-")[1]]
    cpu = data["public"][key]["mix"]
    control = data["public"]["s13-pooled"]["mix"]
    ratio = cpu["per_decision_mcycles"] / control["per_decision_mcycles"]
    passes = [a / b for a, b in zip(cpu["pass_mcycles"], control["pass_mcycles"], strict=True)]
    base = mac(cost.SHAPES["s13"], data["layouts"]["pooled"])
    trunk = spec.layers * (info["tokens"]["mean"]*(4*256**2 + 2*256*spec.ffn)
                           + 512*info["tokens_squared"])
    policy = info["choices"]["mean"] * 1025 * 512
    scalar = (1 + 426/512) * 513 * 512
    private = slots * 96 * 256 + 256**2
    cross = (512*32 + data["deck_lengths"]["mean"]*(256*64 + 64) + 32*256) if read else 0
    # Two training epochs, each approximated as three forward-equivalents.
    # One additional pre-GAE forward needs only value inputs if the context was captured.
    value = scalar + private + cross
    work = (trunk + policy + value + (value + (trunk if redo else 0))/6) / base
    slow = overlap(rows, max(passes), work, .75, False)
    fast = overlap(rows, min(passes), work, .25, True)
    return dict(cpu_ratio=ratio, pass_ratio=passes, work_ratio=work,
                dps_actor_only_no_hiding=round(overlap(rows, max(passes), 1., 0., False)),
                dps_sensitivity=[round(slow), round(fast)],
                dps_if_all_device_time_scales=round(overlap(rows, max(passes), work, 1., False)),
                dps_if_extra_500ms=round(overlap(rows, max(passes), work, .75, False, .5)))


def aggregate(folder):
    samples, raw, sessions, cores = [], {}, set(), set()

    def fetch(name):
        blob = (folder / (name + ".json")).read_bytes()
        raw[name] = native.sha(blob)
        r = json.loads(blob)
        meta = r.get("meta", r)
        sessions.add(meta["segment"])
        if "cpu" in meta:
            cores.update(meta["cpu"])
        if len(sessions) != 1 or len(cores) > 1:
            raise ValueError(f"Do not mix timing segments or CPUs at {name}")
        samples.append(meta["minimum_gib"])
        return r

    rows = trace_rows()
    data = dict(fixture_sha256=cost.FIXTURE_SHA, control_sha256=native.CONTROL_SHA, wide_sha256=native.WIDE_SHA,
                seed=cost.SEED, trace=trace_summary(rows), raw_sha256=raw, layouts={}, cpu={},
                checks={k: fetch("check-" + k + "-a") for k in cost.SHAPES},
                heads={k: fetch("heads-" + k) for k in ("small", "silent")}, reads={}, deck_checks={},
                reframe_us={}, estimate={})
    for key in ("small", "silent"):
        data["reads"][key] = fetch("deck-value-" + key)["read"]
        data["deck_checks"][key] = fetch("deck-check-" + key)["parity"]
    for kind in ("one", "mix"):
        for layout in cost.LAYOUTS:
            pair = [fetch(f"{kind}-{layout}-{o}") for o in ("a", "b")]
            for r in pair:
                if data["layouts"].setdefault(layout, r["info"]) != r["info"]:
                    raise ValueError("Layout drift")
            if kind == "one":
                data["reframe_us"][layout] = [r["reframe_us"] for r in pair]
            for name in cost.SHAPES:
                data["cpu"].setdefault(f"{name}-{layout}-grid", {})[kind] = summarize(pair, name, False)
        pair = [fetch(f"deck-{kind}-{o}") for o in ("a", "b")]
        for r in pair:
            for k, info in r["info"].items():
                if data["layouts"].setdefault(k, info) != info:
                    raise ValueError("Deck layout drift")
        data["deck_lengths"] = pair[0]["deck_lengths"]
        if kind == "one":
            data["reframe_us"]["deck_all"] = [r["reframe_us"] for r in pair]
        for name in pair[0]["results"]:
            data["cpu"].setdefault(name, {})[kind] = summarize(pair, name, kind == "one")
    for key in data["cpu"]:
        if key != "s13-pooled":
            data["estimate"][key] = estimate(rows, data, key, key.split("-")[1])
    for key in ("small-pooled", "silent-pooled", "small-deck_macro", "silent-deck_macro"):
        data["estimate"][key+"+read"] = estimate(rows, data, key, key.split("-")[1], True)
    data.update(public={}, public_parity={}, public_budget={}, public_dll={})
    for model in ("small", "silent"):
        manifest = json.loads((folder / f"policy-build-{model}.json").read_text())
        data["public_dll"][model] = manifest["sha256"]
        for layout in ("pooled", "deck_macro", "deck_all"):
            data["public_parity"][f"{model}-{layout}"] = fetch(f"policy-check-{model}-{layout}")
    for kind in ("one", "mix"):
        pair = [fetch(f"policy-{kind}-{o}") for o in ("a", "b")]
        for name in pair[0]["results"]:
            data["public"].setdefault(name, {})[kind] = summarize(pair, name, kind == "one")
    for key in data["public_parity"]:
        data["public_budget"][key] = public_budget(rows, data, key)
    primary = "small-deck_macro"
    data["public_budget"]["small-deck_macro-no-cross"] = public_budget(rows, data, primary, read=False)
    data["public_budget"]["small-deck_macro-redo"] = public_budget(rows, data, primary, redo=True)
    for slots in (8, 128):
        data["public_budget"][f"small-deck_macro-{slots}"] = public_budget(rows, data, primary, slots=slots)
    data["counterfactual_actor_values"] = data.pop("estimate")
    data["minimum_gib"] = [min(v) for v in zip(*samples)]
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    data["machine"] = dict(cpu=processor, os="Windows", priority="BelowNormal", segment=next(iter(sessions)),
                           toolchain="Rtools45", logical_cpu=next(iter(cores)), fp32=True)
    data["notes"] = dict(measured="CPU forward and microkernels in private blocks. Historical full-speed S13 trace.",
                         modeled="public_budget uses 32 synthetic future positions, continuation, rank 32 deck read "
                                 "and pre-GAE context reuse unless labeled otherwise. No GPU trial.",
                         units="Mcycles and us per decision. Call percentiles include preemption. "
                               "See ../arch11-cost.md for cohort definitions and caveats.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    native.setup()
    folder = args.folder.resolve(strict=True)
    if folder.parent != native.ART or not folder.name.startswith("arch11-shape-"):
        parser.error("Use a private build directory")
    result = aggregate(folder)
    target = folder / "summary.json"
    with target.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False, default=float)
        file.write("\n")
    print(target)


if __name__ == "__main__":
    main()
