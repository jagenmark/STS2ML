"""Reduce a closed PERF-16 journal, including every crossover pair and shadow."""

import argparse
from hashlib import file_digest
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from .collection_model import baseline, ROWS
from .collection_report import jsonl, read, require
from .perf14_results import arm_summary, balance
from .perf15_report import other_cpu
from .perf16_benchmark import SCHEDULE, TRANSCRIPT

# Two-sided 95% Student critical values for 1 through 15 degrees of freedom.
CRITICAL = (
    None,
    12.7062,
    4.3027,
    3.1824,
    2.7764,
    2.5706,
    2.4469,
    2.3646,
    2.306,
    2.2622,
    2.2281,
    2.2010,
    2.1788,
    2.1604,
    2.1448,
    2.1314,
)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pairs(rows):
    require(len(rows) % 2 == 0, "Incomplete pair")
    result = []
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        require(
            right["version"] == left["version"] + 1 and {left["arm"], right["arm"]} == {"A", "B"},
            "Unbalanced pair",
        )
        result.append({left["arm"]: left, right["arm"]: right})
    return result


def compare(blocks):
    if not blocks:
        return None
    result = {}
    for arm in "AB":
        rows = [b[arm] for b in blocks]
        totals = [sum(column) for column in zip(*(r["counts"] for r in rows), strict=True)]
        hits, stores, part_hits, part_stores = totals
        result[arm] = dict(
            **arm_summary(rows),
            main_cpu_us=fmean(r["main_cpu_us"] for r in rows),
            worker_cpu_s=[
                fmean(column) for column in zip(*(r["worker_cpu_s"] for r in rows), strict=True)
            ],
            csr_hits=hits,
            csr_stores=stores,
            parts_hits=part_hits,
            parts_stores=part_stores,
            hit_rate=hits / (hits + stores) if hits + stores else None,
        )
    for metric in ("d", "c", "main_cpu_us"):
        diffs = [b["A"][metric] - b["B"][metric] for b in blocks]
        delta = fmean(diffs)
        interval = None
        if len(diffs) > 1:
            half = CRITICAL[len(diffs) - 1] * stdev(diffs) / sqrt(len(diffs))
            interval = [delta - half, delta + half]
        result[metric] = dict(
            saved=delta,
            interval=interval,
            diffs=diffs,
            positive=sum(v > 0 for v in diffs),
            gain=delta / fmean(b["B"][metric] for b in blocks),
        )
    return result


def shadow(workers):
    rows = [w[0] for w in workers]
    scores = sum(r["scores"] for r in rows)
    require(0 < scores <= ROWS and all(r["scores"] > 0 for r in rows), "Missing shadow")
    times = [
        dict(
            cycles=sum(r["times"][i][0] for r in rows),
            wall_us_per_score=sum(r["times"][i][1] for r in rows) / scores / 1e3,
        )
        for i in range(2)
    ]
    return dict(
        scores=scores,
        workers=rows,
        arms=times,
        staging_cycle_reduction=1 - times[1]["cycles"] / times[0]["cycles"],
        counts=[sum(column) for column in zip(*(r["counts"] for r in rows), strict=True)],
    )


def check_receipt(folder, version):
    path = folder / "train" / f"v{version}.pt"
    receipt = read(path.with_suffix(".json"))
    require(
        receipt["sha256"] == digest(path) and receipt["bytes"] == path.stat().st_size,
        "Bad checkpoint",
    )
    return receipt


def quiet_pairs(rows):
    return [
        block
        for block in pairs(rows)
        if all(
            r["external_cores"] is not None and r["external_cores"] <= 0.1 for r in block.values()
        )
    ]


def reduce_run(folder, build, *, stopped=False):
    journal = folder / "run.json"
    run = read(journal)
    updates = run["updates"]
    proof = read(build / "schema15" / "__pycache__" / "native" / "report-4x256x768.json")
    replay = read(build / "replay.json")
    protocol = read(folder / "train" / "protocol.json")
    require(
        proof["execution_fingerprint"]
        == run["execution_fingerprint"]
        == replay["execution_fingerprint"]
        and proof["manifest"] == run["manifest"] == protocol["manifest"]
        and proof["dll_sha256"] == run["native"]
        and proof["gate"]["mask_errors"] == 0
        and replay["transcript_sha256"] == TRANSCRIPT
        and not replay["combat"]
        and replay["counts"]["decisions"] == 405
        and replay["student"] == protocol["student_sha256"]
        and protocol["optimizer"] == "normuon"
        and protocol["normuon_lr"] == 5e-5
        and protocol.get("temperature", 1.0) == 1.0,
        "Mismatched proof or protocol",
    )
    receipts = jsonl(folder / "coordinator.jsonl")
    workers = [read(folder / f"deck-{i}.json") for i in range(8)]
    trace = jsonl(folder / "external.jsonl")
    # Keep the first interrupted run distinct. Only admit its exact closed
    # prefix, including the contaminated final pair for the exclusion audit.
    schedule = SCHEDULE[:16] if stopped else SCHEDULE
    segment = jsonl(folder / "segments.jsonl")[-1]
    require(
        len(updates) == len(receipts) == len(schedule) == segment["end_generation"]
        and all("".join(r["arm"] for r in worker) == schedule for worker in workers)
        and segment["reason"] == ("stop" if stopped else "complete")
        and (not stopped or (folder / "STOP").is_file()),
        "Incomplete run",
    )
    version = len(schedule)
    checkpoint = check_receipt(folder, version)
    require(
        checkpoint == run["publication"]
        and checkpoint["contract"]["clock"]["version"] == version
        and read(folder / "train" / "latest.json")
        == dict(version=version, receipt=digest(folder / "train" / f"v{version}.json")),
        "Invalid final publication",
    )
    for g, (receipt, row) in enumerate(zip(receipts, updates, strict=True)):
        require(
            receipt["generation"] == g
            and receipt["arm"] == SCHEDULE[g]
            and receipt["bytes"] == row["shard_bytes"]
            and row["optimizer"] == "normuon"
            and (
                row["critic_only"]
                or abs(row["normuon_lr"] - (1e-5 + 4e-5 * (row["version"] - 3) / 63)) < 1e-12
            )
            and sum(
                lane["macro"]
                for group in receipt["receipts"].values()
                for lane in group["lanes"].values()
            )
            == row["macro_decisions"],
            "Unmatched batch",
        )
        for w in workers:
            hits, stores, parts, plans = w[g]["counts"]
            require(
                (
                    hits == stores == parts == plans == 0
                    if SCHEDULE[g] == "A"
                    else hits == parts > 0 and stores == plans > 0
                )
                and w[g]["main_cpu_s"] > 0,
                f"Unexpected cache counters in generation {g}",
            )
    intervals = baseline(run)["intervals"]
    for row in intervals:
        g = row["version"]
        current, batch = updates[g - 1 : g + 1]
        receipt = receipts[g]
        start, end = current["start_time"], batch["start_time"]
        cpu = [w[g]["main_cpu_s"] for w in workers]
        row.update(
            arm=SCHEDULE[g],
            staging_s=current["stage_and_target_s"],
            macro=batch["macro_decisions"],
            board_tokens=batch["per_decision"]["board_tokens"],
            counts=[sum(c) for c in zip(*(w[g]["counts"] for w in workers), strict=True)],
            worker_cpu_s=cpu,
            main_cpu_us=sum(cpu) * 1e6 / ROWS,
            external_cores=other_cpu(trace, start, end),
            **balance(receipt, row),
        )
    blocks = pairs(intervals)
    quiet = quiet_pairs(intervals)
    return dict(
        journal_sha256=digest(journal),
        checkpoint_sha256=checkpoint["sha256"],
        protocol=protocol,
        schedule=schedule,
        reason=segment["reason"],
        proof=proof,
        replay=replay,
        shadow=shadow(workers),
        device=run["device"],
        torch=run["torch"],
        memory=run["memory"],
        intervals=intervals,
        all_pairs=compare(blocks),
        quiet_pairs=compare(quiet),
        excluded=[r["version"] for b in blocks if b not in quiet for r in b.values()],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument(
        "--stopped", type=Path, help="Include the interrupted journal as a sensitivity check"
    )
    args = parser.parse_args()
    result = reduce_run(args.folder, args.build)
    if args.stopped:
        interrupted = reduce_run(args.stopped, args.build, stopped=True)
        result["stopped"] = interrupted
        result["pooled_quiet"] = compare(
            quiet_pairs(result["intervals"]) + quiet_pairs(interrupted["intervals"])
        )
    print(json.dumps(result, indent=2, allow_nan=False))
