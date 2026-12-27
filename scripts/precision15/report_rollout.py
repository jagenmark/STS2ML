"""Summarize paired PERF-19 full-size rollouts from the isolated job journal."""

import hashlib
import json
from datetime import datetime
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, median
import sys

ROWS = 98_304
ARMS = ("bf16", "ffn")
DOMAINS = ("combat", "macro")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def timing(rows):
    elapsed = [r["elapsed"] for r in rows]
    collect = [r["collect_s"] for r in rows]
    learner = [r["update"]["learner_s"] for r in rows]
    return dict(
        intervals=len(rows),
        rows=ROWS * len(rows),
        wall_s=fsum(elapsed),
        median_wall_s=median(elapsed),
        mean_wall_s=mean(elapsed),
        mean_collect_s=mean(collect),
        mean_learner_s=mean(learner),
        median_collect_s=median(collect),
        median_learner_s=median(learner),
        learner_last=sum(r["learner_last"] for r in rows),
        rows_per_wall_s=ROWS / mean(elapsed),
        rows_per_collect_s=ROWS / mean(collect),
        fresh_per_wall_s=sum(r["collection"]["fresh"] for r in rows) / fsum(elapsed),
        mean_board=mean(r["update"]["per_decision"]["board_tokens"] for r in rows),
        mean_menu=mean(r["update"]["per_decision"]["menu_tokens"] for r in rows),
        mean_behavior_kl=mean(r["update"]["panel"][0]["behavior"]["combined"] for r in rows),
        mean_ess=mean(r["update"]["importance_weights"]["all"]["ess"] for r in rows),
        mean_outside_20pct=mean(
            r["update"]["importance_weights"]["all"]["outside_20pct"] for r in rows
        ),
    )


def paired(rows):
    groups = {arm: {(r["origin"], r["step"]): r for r in rows if r["arm"] == arm} for arm in ARMS}
    a, b = groups.values()
    require(a and a.keys() == b.keys() and len(a) * 2 == len(rows), "Need unique matched intervals")
    result = {arm: timing(list(group.values())) for arm, group in groups.items()}
    for field in ("elapsed", "collect_s"):
        ratios = [a[k][field] / b[k][field] for k in sorted(a)]
        result[field] = dict(
            speedup=fsum(r[field] for r in a.values()) / fsum(r[field] for r in b.values()),
            min_paired=min(ratios),
            max_paired=max(ratios),
            median_paired=median(ratios),
            ffn_faster=sum(x > 1 for x in ratios),
        )
    return result


def drift(rows):
    # The reservoir has up to 128 combat and 128 macro observations in each
    # rollout. Restore population weights independently for every domain/draw.
    parts = [
        (d, r["sample"]["counts"][i], r["sample"]["strata"][d])
        for r in rows
        for i, d in enumerate(DOMAINS)
    ]
    result = {}
    for domain in (*DOMAINS, "weighted"):
        buckets = [(n, v) for d, n, v in parts if domain in (d, "weighted")]
        total = sum(n for n, v in buckets)
        require(
            all(0 <= v["greedy_changes"] <= v["n"] == min(n, 128) and n > 0 for n, v in buckets),
            "Incomplete audit sample",
        )
        # Float sum changed between the workstation's Python 3.11 and 3.14.
        # Keep the same strict comparison on both interpreters.
        stats = {
            key: fsum(n * v[key] for n, v in buckets) / total
            for key in ("mean_kl", "mean_tv", "entropy_delta", "prob_abs_logp_error_gt_01")
        }
        stats.update(
            eligible=total,
            samples=sum(v["n"] for n, v in buckets),
            max_kl=max(v["max_kl"] for n, v in buckets),
            top_changes=sum(v["greedy_changes"] for n, v in buckets),
            estimated_top_change_rate=fsum(n * v["greedy_changes"] / v["n"] for n, v in buckets)
            / total,
        )
        result[domain] = stats
    return result


def check_blocks(events, inputs):
    sequence = [(r["origin"], r["arm"]) for r in events if r["phase"] == "restored"]
    a, b = sorted(inputs)
    require(sequence == [(a, "bf16"), (a, "ffn"), (b, "ffn"), (b, "bf16")], "Bad arm order")
    for v, arm in sequence:
        block = [r for r in events if (r.get("origin"), r.get("arm")) == (v, arm)]
        first, initial, *overlap, end = block
        c = inputs[v]["contract"]
        require(
            first["streams"] == 24
            and first["proof"]["hashes"] == c["hashes"]
            and first["proof"]["clock"] == c["clock"],
            "Bad state restore",
        )
        require(
            initial["phase"] == "initial"
            and initial["step"] == 0
            and end["phase"] == "completed"
            and end["clock"]["version"] == v + len(overlap)
            and end["clock"]["optimizer_steps"] == (v + len(overlap)) * 48
            and first["steps"] == len(overlap),
            "Bad private block",
        )
        for r in [initial, *overlap]:
            col = r["collection"]
            require(
                col["fresh"] + col["practice"] + col["seed_replay"] == ROWS
                and col["fresh"] >= ROWS * 18 // 24
                and min(col["practice"], col["seed_replay"]) >= 0
                and col["counts"] == r["sample"]["counts"]
                and 0 <= r["sample"]["queue_max_logp_error"][arm] <= 1e-4
                and isfinite(r["collect_s"])
                and r["collect_s"] > 0,
                "Bad queue/collection",
            )
        prev = initial
        for i, r in enumerate(overlap, 1):
            u = r["update"]
            require(
                r["phase"] == "overlap"
                and r["step"] == i
                and r["warm"] == (i > 1)
                and u["version"] == u["policy_update"] == v + i
                and isfinite(u["loss"])
                and u["optimizer"] == "normuon"
                and u["micro"] == 512
                and not u["critic_only"]
                and u["ppo_reference"] == "start"
                and u["panel_choice_counts"] == prev["collection"]["counts"]
                and u["lag"] == int(i > 1)
                and u["nonfinite"] == 0
                and u["lr"] == u["normuon_lr"] == 0.00015
                and u["epochs"] == 2
                and u["steps"] == 48
                and u["rows"] == ROWS
                and u["temperature"] == 1
                and u["collect_s"] == prev["collect_s"]
                and all(
                    u[key] == prev["collection"][key]
                    for key in ("fresh", "practice", "seed_replay")
                )
                and isfinite(r["elapsed"])
                and r["elapsed"] >= r["collect_s"]
                and 0 < u["learner_s"] <= r["elapsed"],
                "Bad overlapped interval",
            )
            prev = r


def summarize(events):
    samples = [r for r in events if "sample" in r]
    warm = [r for r in samples if r.get("warm")]
    intervals = [r for r in samples if "update" in r]
    updates = [r["update"] for r in intervals]
    timing_pairs = {
        str(v): paired([r for r in warm if r["origin"] == v])
        for v in sorted(set(r["origin"] for r in warm))
    }

    def counts(rows):
        return {key: sum(r[key] for r in rows) for key in ("fresh", "practice", "seed_replay")}

    return dict(
        pairs=timing_pairs,
        warm=paired(warm),
        including_first=paired(intervals),
        first=paired([r for r in intervals if r["step"] == 1]),
        fidelity=drift(samples),
        fidelity_by_actor={arm: drift([r for r in samples if r["arm"] == arm]) for arm in ARMS},
        collected=counts([r["collection"] for r in samples]),
        learned=counts(updates),
        warm_collected=counts([r["collection"] for r in warm]),
        warm_learned=counts([r["update"] for r in warm]),
        max_queue_error=max(r["sample"]["queue_max_logp_error"][r["arm"]] for r in samples),
        minimum_free_gib=[
            min(r["memory"]["min_ram_commit_disk_gib"][i] for r in samples if "memory" in r)
            for i in range(3)
        ],
        peak_private=max(r["memory"]["peak_private_bytes"] for r in samples if "memory" in r),
    )


def check_headroom(readings):
    require(
        len(readings) == 4
        and all(
            all(x >= y for x, y in zip(sample, (15, 26, 15), strict=True)) for sample in readings
        ),
        "Preflight mismatch",
    )


def verify_gate(log):
    require(log[0]["phase"] == "preflight", "Missing admission samples")
    check_headroom(log[0]["samples"])
    require(log[1]["phase"] == "device" and log[1]["gap"] == "gap-v7", "Wrong practice setup")


def audit(log, early, incident):
    require(log[-1]["phase"] == "done", "Incomplete job")
    verify_gate(log)
    late = log[0]["late"]
    if incident:
        retry = incident["restart"]
        verify_gate(retry)
        first = incident["attempt_ended_after"]
        require(
            incident["exit_code"] == 1
            and retry[0]["late"] == late
            and all(log[1][k] == retry[1][k] for k in ("torch", "device", "gap"))
            and first["proof"]["hashes"] == late["contract"]["hashes"]
            and first["proof"]["clock"] == late["contract"]["clock"]
            and retry[0]["dll"] == log[0]["dll"]
            and first["phase"] == "restored"
            and first["origin"] == late["version"]
            and first["arm"] == "ffn"
            and first["time"] < retry[0]["time"],
            "Bad retry receipt",
        )
    for key in (
        "schema",
        "format",
        "training_sources",
        "optimizer",
        "kickstart",
        "shape",
        "micro",
        "manifest",
        "execution_fingerprint",
        "bundle",
        "native",
        "scratch",
    ):
        require(early["contract"][key] == late["contract"][key], f"Different {key}")
    check_blocks(log, {i["version"]: i for i in (early, late)})
    return summarize(log)


def check_restart(ops, log):
    """Validate the restart timeline and recorded production rows independently of pilot timing."""
    check_headroom(ops["preflight"])
    stop = ops["stop"]
    start = datetime.fromisoformat(stop["requested"])
    deadline = datetime.fromisoformat(stop["deadline"])
    drained, done, launched, resumed = (
        datetime.fromisoformat(ops[k])
        for k in ("drain_utc", "pilot_completed", "relaunch", "segment_start_utc")
    )
    require(
        (deadline - start).total_seconds() == 1500
        and start <= drained < done < launched < resumed
        and drained.timestamp() <= log[0]["time"] < log[-1]["time"] <= start.timestamp() + 1080
        and abs(done.timestamp() - log[-1]["time"]) < 1e-5,
        "Invalid stop or relaunch timeline",
    )
    rows = ops["updates"]
    v = log[0]["late"]["version"]
    require(len(rows) >= 3 and stop["config"]["mode"] == "scratch", "Incomplete live resume")
    prev = resumed
    for i, row in enumerate(rows, 1):
        when = datetime.fromisoformat(row["utc"])
        require(
            prev < when
            and row["budget_update"] == v + i
            and row["nonfinite"] == 0
            and isfinite(row["loss"])
            and row["overlap"]
            and row["learner_bf16"]
            and row["actor_backend"] == "native"
            and row["practice_lanes"] == 6
            and row["effective_rows"] == 4096
            and row["solver_mix"] == "gap-v7"
            and row["lr"] == row["normuon_lr"] == 0.00015
            and row["fresh"] + row["practice_rows"] + row["seed_replay_rows"] == ROWS,
            "Unhealthy production update",
        )
        if i in (1, 3):
            key = "seconds_to_first_clean" if i == 1 else "seconds_to_third_clean"
            require(
                round((when - start).total_seconds(), 3) == ops[key], "Incorrect restart duration"
            )
        if i == 1:
            require(when <= deadline, "Restart over budget")
        prev = when


def read(folder):
    if folder.is_file():
        evidence = json.loads(folder.read_bytes())
        check = audit(evidence["events"], evidence["early"], evidence["incident"])
        require(check == evidence["summary"], "Summary does not reproduce")
        if "operations" in evidence:
            check_restart(evidence["operations"], evidence["events"])
        return evidence
    journal = folder / "progress.jsonl"
    log = [json.loads(line) for line in journal.read_bytes().splitlines()]
    incident = {}
    retry = folder.with_name(folder.name + "-b")
    if log[-1]["phase"] != "done" and retry.exists():
        replay = [json.loads(line) for line in (retry / "progress.jsonl").read_bytes().splitlines()]
        require(
            log[-1]["phase"] == "restored"
            and log[-2]["phase"] == "completed"
            and log[-1]["arm"] == "ffn"
            and log[-1]["origin"] == log[0]["late"]["version"]
            and replay[0]["late"] == log[0]["late"]
            and replay[0]["dll"] == log[0]["dll"]
            and all(log[1][k] == replay[1][k] for k in ("torch", "device", "gap"))
            and "exited unexpectedly, code 1" in (folder / "run.log").read_text()
            and "exited cleanly" in (retry / "run.log").read_text(),
            "Invalid recovery",
        )
        # Preserve the interrupted launch. It produced no rollout or update.
        incident = dict(
            attempt_ended_after=log[-1],
            exit_code=1,
            retry_sha256=sha(retry / "progress.jsonl"),
            restart=replay[:2],
        )
        log = log[:-1] + replay[2:]
    require(log[0]["phase"] == "preflight" and log[-1]["phase"] == "done", "Incomplete job")
    early, late = json.loads((folder / "early.json").read_bytes()), log[0]["late"]
    for name, pin in (("early", early), ("late", late)):
        src = folder / name
        v = pin["version"]
        require(
            sha(src / f"v{v}.json") == pin["receipt"]
            and sha(src / f"v{v}.pt") == pin["checkpoint"]
            and json.loads((src / f"v{v}.json").read_bytes())["contract"] == pin["contract"],
            "Input changed",
        )
    if incident:
        v = late["version"]
        require(
            sha(retry / f"late/v{v}.json") == late["receipt"]
            and sha(retry / f"late/v{v}.pt") == late["checkpoint"],
            "Retry snapshot changed",
        )
    return dict(
        journal_sha256=sha(journal),
        early=early,
        incident=incident,
        summary=audit(log, early, incident),
        events=log,
    )


def write(path, result):
    # Keep one full private measurement per line and the summary human-readable.
    separate = {k: v for k, v in result.items() if k != "events"}
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(separate, indent=2, allow_nan=False)[:-2])
        f.write(',\n  "events": [\n')
        f.write(
            ",\n".join(
                "    " + json.dumps(r, separators=(",", ":"), allow_nan=False)
                for r in result["events"]
            )
        )
        f.write("\n  ]\n}\n")


if __name__ == "__main__":
    result = read(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        write(Path(sys.argv[2]), result)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))
