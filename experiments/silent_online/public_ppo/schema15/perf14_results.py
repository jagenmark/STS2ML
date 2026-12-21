"""Reduce the private PERF-14 crossover, keeping the probe windows separate."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, median, stdev

from .collection_model import ROWS, baseline

TREATMENTS = dict(A="control", B="route", C="combat", D="combined")
ORDER = "ABDCBCADCDBADACB"
PRIMARY = "SAAA" + ORDER * 2 + "ADDA"
CONFIRM = "SASA" + ORDER.translate(str.maketrans("ABCD", "CDAB")) + "DAAD"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def other_python(samples, origin, start, end):
    """Bracket the timed interval with samples of unrelated Python process CPU."""
    offset = origin["unix_s"] - origin["qpc_s"]
    stamps = [s["unix_ms"] / 1000 - offset for s in samples]
    require(stamps and stamps[0] <= start < end <= stamps[-1], "Incomplete contention trace")
    first = max(i for i, t in enumerate(stamps) if t <= start)
    last = min(i for i, t in enumerate(stamps) if t >= end)
    peak = 0
    active = 0
    cpu = 0
    previous = {}
    for sample in samples[first : last + 1]:
        current = {row["pid"]: row["cpu"] for row in sample["processes"]}
        peak = max(peak, len(current))
        active += bool(current)
        cpu += sum(max(0, c - previous.get(pid, c)) for pid, c in current.items())
        previous = current
    return dict(
        samples=last - first + 1,
        max_gap_s=max(b - a for a, b in zip(stamps[first:last], stamps[first + 1 : last + 1])),
        present=active,
        peak=peak,
        observed_cpu_s=cpu,
    )


def balance(receipt, row):
    stamps = receipt["receipts"]
    arrivals = [(stamps[str(i)]["received_ns"] - receipt["start_ns"]) * 1e-9 for i in range(8)]
    require(all(0 < t <= row["c"] + 0.01 for t in arrivals), "Invalid branch clock")
    for group in range(8):
        item = stamps[str(group)]
        require(set(map(int, item["lanes"])) == set(range(group, 24, 8)), "Changed lane ownership")
        require(item["received_ns"] <= item["panel_ns"] <= receipt["end_ns"], "Panel order")
    last = max(arrivals)
    mixed = fmean(arrivals[:6])
    fresh = fmean(arrivals[6:])
    headroom = max(0, row["c"] - row["l"])
    return dict(
        arrival_s=arrivals,
        last=arrivals.index(last),
        fresh_gap_s=fresh - mixed,
        max_mean_s=last - fmean(arrivals),
        last_two_s=last - sorted(arrivals)[-2],
        all_equal_s=min(headroom, last - fmean(arrivals)),
        same_role_s=min(headroom, last - max(mixed, fresh)),
        post_primary_s=row["c"] - last,
    )


def arm_summary(rows):
    def avg(name):
        return fmean(r[name] for r in rows)

    gated = Counter(r["last"] for r in rows)
    return dict(
        n=len(rows),
        decisions=ROWS * len(rows),
        decisions_s=ROWS / avg("d"),
        collector_decisions_s=ROWS / avg("c"),
        median_interval_s=median(r["d"] for r in rows),
        interval_s=avg("d"),
        collector_s=avg("c"),
        learner_s=avg("l"),
        staging_s=avg("staging_s"),
        overhead_s=avg("fixed_s"),
        exposed_s=fmean(max(0, r["c"] - r["l"]) for r in rows),
        conditional_ceiling=ROWS / (avg("l") + avg("fixed_s")),
        learner_last=sum(r["l"] >= r["c"] for r in rows),
        gates=[gated[i] for i in range(8)],
        fresh_last=gated[6] + gated[7],
        worker_mean_s=[fmean(r["arrival_s"][i] for r in rows) for i in range(8)],
        **{
            k: avg(k)
            for k in (
                "fresh_gap_s",
                "max_mean_s",
                "last_two_s",
                "all_equal_s",
                "same_role_s",
                "post_primary_s",
                "macro",
                "board_tokens",
            )
        },
    )


def paired(blocks, ref, arm):
    """Descriptive t interval across complete four-arm blocks."""
    critical = {
        4: 3.182446305,
        7: 2.446911851,
        8: 2.364624251,
        9: 2.306004135,
        10: 2.262157163,
        11: 2.228138852,
        12: 2.20098516,
    }
    require(len(blocks) in critical, "Missing crossover blocks")

    def deltas(metric):
        return [b[ref][metric] - b[arm][metric] for b in blocks]

    values = deltas("d")
    half = critical[len(values)] * stdev(values) / sqrt(len(values))
    gain = fmean(values)
    return dict(
        saved_s=gain,
        paired_interval_s=[gain - half, gain + half],
        positive=sum(t > 0 for t in values),
        delta_s=values,
        collector_saved_s=fmean(deltas("c")),
        throughput_change=gain / fmean(b[arm]["d"] for b in blocks),
        collector_change=fmean(deltas("c")) / fmean(b[arm]["c"] for b in blocks),
    )


def lane_costs(records, row):
    """Normalize scheduled cycles only over resumed work, leaving group overhead in place."""
    cpu = [0.0] * 24
    groups = []
    for group, record in enumerate(records):
        lanes = range(group, 24, 8)
        stage = {}
        for prefix in ("routes_", "combat_"):
            keys = [prefix + str(lane) for lane in lanes]
            stage[prefix[:-1]] = dict(
                calls=sum(record["calls"].get(k, 0) for k in keys),
                cpu_s=sum(record["self_cpu_ns"].get(k, 0) for k in keys) * 1e-9,
                wall_s=sum(record["self_ns"].get(k, 0) for k in keys) * 1e-9,
            )
        for lane in lanes:
            cpu[lane] = (
                sum(
                    record["self_cpu_ns"].get(prefix + str(lane), 0)
                    for prefix in ("", "routes_", "combat_")
                )
                * 1e-9
            )
        groups.append(stage)
    require(min(cpu) > 0, "Missing lane execution")
    return dict(generation=row["version"], arm=row["arm"], lane_cpu_s=cpu, groups=groups)


def swap_gain(row, cpu, pair):
    if pair is None:
        return 0.0
    i, j = pair
    require(6 <= i < 24 and 6 <= j < 24 and i % 8 != j % 8, "Reserved or local swap")
    arrivals = row["arrival_s"].copy()
    arrivals[i % 8] += cpu[j] - cpu[i]
    arrivals[j % 8] += cpu[i] - cpu[j]
    return max(row["c"], row["l"]) - max(row["l"], row["c"] + max(arrivals) - max(row["arrival_s"]))


def best_swap(row, cpu):
    # At most one exchange. A no-op is legal. No practice lane, ticket or
    # collector RNG moves. This models costs only, never dispatches anything.
    pairs = [(i, j) for i, j in combinations(range(6, 24), 2) if i % 8 != j % 8]
    pair = max([None, *pairs], key=lambda p: swap_gain(row, cpu, p))
    return pair, swap_gain(row, cpu, pair)


def diagnose(rows, workers):
    probes = []
    for row in rows:
        index = row["version"]
        records = [w[index] for w in workers]
        probe = lane_costs(records, row)
        pair, gain = best_swap(row, probe["lane_cpu_s"])
        probe.update(best_pair=pair, optimistic_s=gain)
        probes.append(probe)
    for probe in probes:
        other = next(p for p in probes if p is not probe and p["arm"] == probe["arm"])
        row = next(r for r in rows if r["version"] == other["generation"])
        probe["other_window_s"] = swap_gain(row, other["lane_cpu_s"], probe["best_pair"])
    return probes


def comparison(timed):
    arms = {key: arm_summary([r for r in timed if r["arm"] == key]) for key in TREATMENTS}
    blocks = [{r["arm"]: r for r in timed[i : i + 4]} for i in range(0, len(timed), 4)]
    require(all(set(block) == set(arms) for block in blocks), "Unbalanced block")
    comparisons = {
        ref + "_" + arm: paired(blocks, ref, arm) for ref, arm in ("AB", "AC", "AD", "BD", "CD")
    }
    return dict(arms=arms, comparisons=comparisons)


def clean_blocks(timed):
    """Keep assignment balanced even if another Python job spans just one generation."""
    retained = []
    for start in range(0, len(timed), 4):
        block = timed[start : start + 4]
        require(len(block) == 4, "Incomplete crossover block")
        if not any(row.get("other_python", {}).get("present") for row in block):
            retained.extend(block)
    return retained


def reduce_run(folder, build, schedule=PRIMARY):
    journal = folder / "run.json"
    run = json.loads(journal.read_bytes())
    proof_path = build / "schema15" / "__pycache__" / "native" / "report-4x256x768.json"
    proof = json.loads(proof_path.read_bytes())
    replay = json.loads((build / "replay.json").read_bytes())
    require(
        proof["execution_fingerprint"]
        == run["execution_fingerprint"]
        == replay["execution_fingerprint"]
        and proof["manifest"] == run["manifest"]
        and proof["dll_sha256"] == run["native"]
        and proof["gate"]["mask_errors"] == 0
        and replay["combat"]
        and replay["counts"]["decisions"] == 405
        and replay["counts"]["odds_fields"] == 152,
        "Mismatched proof",
    )
    summary = baseline(run)
    updates = run["updates"]
    probe = len(schedule) - 4
    receipts = read_lines(folder / "coordinator.jsonl")
    interrupted = schedule == PRIMARY and len(updates) == 35
    log = folder.with_suffix(".log")
    if interrupted:
        # Keep only complete blocks before the other CPU workload entered
        # window 34. Audit the assertion itself rather than treating this
        # as a successful publication or a planned stop.
        with log.open("rb") as f:
            failure = f.read(65536)
            require(
                len(receipts) == 37
                and (folder / "STOP").exists()
                and all(
                    term in failure for term in (b"CUDA_KERNEL_ASSERT", b"Repeat.hip", b"84945")
                ),
                "Unverified interruption",
            )
    else:
        require(
            len(receipts) == len(updates) == len(schedule)
            and run["publication"]["contract"]["clock"]["version"] == len(schedule),
            "Incomplete run",
        )
    require(
        "".join(r["arm"] for r in receipts) == schedule[: len(receipts)],
        "Wrong assignment",
    )
    for index, (receipt, row) in enumerate(zip(receipts[: len(updates)], updates, strict=True)):
        require(
            receipt["generation"] == index
            and receipt["bytes"] == row["shard_bytes"]
            and row["optimizer"] == "normuon",
            "Unmatched batch",
        )
        require(
            sum(lane["macro"] for g in receipt["receipts"].values() for lane in g["lanes"].values())
            == row["macro_decisions"],
            "Mismatched domains",
        )
    workers = []
    shadow = {i: Counter() for i, arm in enumerate(schedule) if arm == "S"}
    paths = [
        journal,
        folder / "coordinator.jsonl",
        log if interrupted else folder / "learner.jsonl",
        proof_path,
        build / "replay.json",
    ]
    contention = None
    trace = folder / "contention.jsonl"
    if trace.exists():
        origin = folder / "contention-origin.json"
        paths.extend([trace, origin])
        end = 32 if interrupted else probe
        samples, clocks = read_lines(trace), json.loads(origin.read_bytes())
        contention = other_python(
            samples, clocks, updates[3]["start_time"], updates[end - 1]["start_time"]
        )
        for row in summary["intervals"]:
            g = row["version"]
            row["other_python"] = other_python(
                samples, clocks, updates[g - 1]["start_time"], updates[g]["start_time"]
            )
    for group in range(8):
        path = folder / f"worker-{group}.jsonl"
        entries = read_lines(path)
        require(
            [e["generation"] for e in entries] == [*shadow, *range(probe, len(receipts))],
            "Probe range",
        )
        for i, entry in zip(shadow, entries[: len(shadow)], strict=True):
            shadow[i].update(entry["shadow"])
        workers.append({e["generation"]: e for e in entries})
        paths.append(path)
    for generation, counts in shadow.items():
        require(
            counts["projections"] >= ROWS
            and counts["maps"] == counts["map_select"]
            and 0 < counts["native_odds"] <= counts["maps"]
            and 0 < counts["fused"] <= counts["combat_play"],
            "Missing parity observations",
        )
        counts["practice"] = updates[generation]["practice"]
        counts["seed_replay"] = updates[generation]["seed_replay"]
    for row in summary["intervals"]:
        g = row["version"]
        receipt, update, following = receipts[g], updates[g - 1], updates[g]
        row.update(
            arm=receipt["arm"],
            staging_s=update["stage_and_target_s"],
            trim="trim" in update,
            macro=following["macro_decisions"],
            board_tokens=following["per_decision"]["board_tokens"],
            **balance(receipt, row),
        )
    if interrupted:
        timed = summary["intervals"][:28]
        diagnostic, learner = [], []
    else:
        timed = summary["intervals"][:-4]
        diagnostic = summary["intervals"][-4:]
        learner = read_lines(folder / "learner.jsonl")
        require(
            [r["version"] for r in learner] == list(range(probe, len(schedule) + 1)),
            "Learner probes",
        )
    for row in learner:
        update = updates[row["version"] - 1]
        transfers = row["transfers"]
        require(
            transfers["checked"] >= 288 * row["version"]
            and (
                transfers.get("device", 0) >= 288
                if row["version"] == len(schedule)
                else transfers.get("device", 0) == 0
            ),
            "Missing sparse or memory offset checks",
        )
        row.update(
            learner_s=update["learner_s"],
            staging_s=update["stage_and_target_s"],
            board_tokens=update["per_decision"]["board_tokens"],
            overlap=update["overlap"],
        )
        require(
            abs(sum(row["host_s"].values()) - row["staging_s"]) < 0.1, "Mismatched staging clock"
        )
    return dict(
        schema=1,
        interrupted=interrupted,
        updates=len(updates),
        excluded_block=summary["intervals"][28:] if interrupted else [],
        build=build.name,
        run=folder.name,
        fingerprint=run["execution_fingerprint"],
        device=run["device"],
        memory=run["memory"],
        other_python=contention,
        gate=proof["gate"],
        replay=replay,
        sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        shadow=shadow,
        labels=TREATMENTS,
        **comparison(timed),
        timed=timed,
        diagnostic=diagnostic,
        lane_probes=diagnose(diagnostic, workers),
        learner_probes=learner,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--confirm", nargs=2, type=Path, metavar=("FOLDER", "BUILD"))
    args = parser.parse_args()
    report = dict(primary=reduce_run(args.folder, args.build))
    if args.confirm:
        report["confirmation"] = reduce_run(*args.confirm, CONFIRM)
        left, right = report["primary"], report["confirmation"]
        require(
            left["device"] == right["device"]
            and all(
                left["replay"][k] == right["replay"][k]
                for k in ("corpus", "student", "seeds", "transcript_sha256")
            ),
            "Unmatched device or replay",
        )
        timed = clean_blocks(left["timed"]) + clean_blocks(right["timed"])
        report["pooled"] = comparison(timed)
        report["pooled"]["versions_by_run"] = {
            run["run"]: [r["version"] for r in clean_blocks(run["timed"])] for run in (left, right)
        }
    print(json.dumps(report, allow_nan=False, indent=2))
