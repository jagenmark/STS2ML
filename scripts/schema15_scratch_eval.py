"""Resumable CPU-only SCRATCH-01 milestone panel on the original Block 1 seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

from schema15_eval_milestone import REPO, guard, paired_stats, summarize, torch
import schema15_kick_eval as panel
from schema15.kickstart import LIVE
from schema15.native_actor import DLL
from schema15.overlap_runner import SHAPES, digest, verify_native_parity, write_json
from schema15.s15_main import exclusive

KEYS = ("raw", "ema5m", "ema")


def block1():
    source = REPO / "artifacts/s15-distill-eval10-20261223/comparison.json"
    if digest(source) != "a0acd475765d57f466573b3b66fcafd4c618e579d90cf81495a2425f75e0069e":
        raise ValueError("Block 1 input changed")
    seeds = json.loads(source.read_bytes())["seeds"]
    if len(seeds) != 192 or len(set(seeds)) != 192:
        raise ValueError("Invalid Block 1")
    return seeds


def check():
    guard()
    if torch.version.hip or torch.version.cuda or (LIVE / "STOP").exists():
        raise InterruptedError("Require CPU evaluation and an active run")


def init(blobs):
    check()
    panel.init(blobs, LIVE)
    if any(not a.bf16 or digest(Path(a.dll._name)) != digest(DLL) for a in panel.actors.values()):
        raise ValueError("Unexpected evaluation actor")


def check_game(job, row):
    seed, _, _ = job
    if not (
        row["seed"] == seed
        and type(row["won"]) is bool
        and type(row["capped"]) is bool
        and 0 < row["steps"] <= 3000
        and sum(row["routed"].values()) == row["steps"]
        and (not row["capped"] or (not row["won"] and row["steps"] == 3000))
    ):
        raise ValueError("Incomplete Block 1 game")


def evaluate(version, workers):
    check()
    verify_native_parity(SHAPES[1])
    start = perf_counter()
    torch.set_num_threads(1)
    latest = json.loads((LIVE / "train/latest.json").read_bytes())
    ck = panel.checkpoint(LIVE, version)
    if latest != dict(version=version, receipt=digest(ck.with_suffix(".json"))):
        raise ValueError("Unexpected milestone")
    sha = digest(ck)
    seeds = block1()
    folder = LIVE / f"paired-v{version}"
    folder.mkdir(exist_ok=True)
    jobs = {
        (seed, i, key): folder / f"block1-{key}-{i:03}.json"
        for i, seed in enumerate(seeds)
        for key in KEYS
    }
    missing = [job for job, path in jobs.items() if not path.exists()]
    if missing:
        blobs = {key: panel.extract_actor_blob(ck, key) for key in KEYS}
        with ProcessPoolExecutor(workers, initializer=init, initargs=(blobs,)) as pool:
            results = zip(missing, pool.map(panel.play, missing), strict=True)
            for n, (job, row) in enumerate(results, 1):
                check()
                check_game(job, row)
                if jobs[job].exists():
                    raise FileExistsError(jobs[job])
                write_json(jobs[job], dict(row, checkpoint=sha, actor=job[2], index=job[1]))
                if n % 16 == 0 or n == len(missing):
                    print(
                        f"v{version} Block 1 games {len(jobs) - len(missing) + n}/{len(jobs)}",
                        flush=True,
                    )
    rows = {key: [] for key in KEYS}
    for job, path in jobs.items():
        row = json.loads(path.read_bytes())
        check_game(job, row)
        if (row["index"], row["actor"], row["checkpoint"]) != (*job[1:], sha):
            raise ValueError("Stale game receipt")
        rows[job[2]].append(row)
    wins = {key: [g["won"] for g in rows[key]] for key in KEYS}
    report = dict(
        version=version,
        checkpoint=sha,
        seeds=seeds,
        summary={
            key: dict(summarize(games), caps=sum(g["capped"] for g in games))
            for key, games in rows.items()
        },
        paired={f"{a}_vs_{b}": paired_stats(wins[a], wins[b]) for a, b in combinations(KEYS, 2)},
    )
    check()
    if digest(ck) != sha:
        raise ValueError("Checkpoint changed during evaluation")
    path = LIVE / f"eval-v{version}.json"
    if path.exists():
        previous = json.loads(path.read_bytes())
        if any(previous[k] != value for k, value in report.items()):
            raise ValueError("Evaluation differs from existing receipt")
    else:
        write_json(path, dict(report, seconds=perf_counter() - start))

    # The main dashboard indexes eval_v*_192.json and verifies seed order per actor.
    dashboard = LIVE / f"eval_v{version}_192.json"
    compact = dict(report, ckpt=str(ck.resolve()))
    for key, games in rows.items():
        compact[key] = [dict(seed=g["seed"], won=g["won"]) for g in games]
        compact[f"summary_{key}"] = report["summary"][key]
    if dashboard.exists():
        if json.loads(dashboard.read_bytes()) != compact:
            raise ValueError("Conflicting dashboard evaluation")
    else:
        write_json(dashboard, compact)


def select_full_eval_ema(version):
    ev = json.loads((LIVE / f"eval-v{version}.json").read_bytes())
    score = lambda k: (ev["summary"][k]["wins"], (ev["summary"][k].get("act3_entry") or {}).get("n", 0))
    return "ema" if score("ema") > score("ema5m") else "ema5m"


def select_full_eval_keys(version):
    return (select_full_eval_ema(version), "raw")


def grouped_followup(version, workers):
    """Consume the local v7168 request once, under the existing evaluation lock."""
    if version != 7168:
        return
    folder = LIVE.parent / "s15-two-stage-v2-v7168-request"
    pending = folder / "pending.json"
    if not pending.is_file():
        return
    check()
    claimed = folder / "started.json"
    if claimed.exists():
        raise FileExistsError(claimed)
    pending.rename(claimed)
    try:
        import schema15_grouped_eval as grouped

        request = json.loads(claimed.read_bytes())
        if request != dict(version=version, policy=grouped.POLICY, seeds=192, actors=list(KEYS)):
            raise ValueError("Unexpected grouped evaluation request")
        print(f"v{version} starting {grouped.POLICY} paired comparison", flush=True)
        result = grouped.evaluate(version, workers, 192) / "comparison.json"
        write_json(folder / "completed.json", dict(report=str(result), sha256=digest(result)))
        print(f"Grouped comparison complete: {result}", flush=True)
    except Exception:
        # Preserve evidence of a private panel failure without losing the standard milestone.
        import traceback

        error = traceback.format_exc()
        print(f"Grouped comparison failed: {error}", flush=True)
        write_json(folder / "failed.json", dict(error=error))
        check()
        panel.checkpoint(LIVE, version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-full-eval", action="store_true")
    args = parser.parse_args()
    with exclusive():
        evaluate(args.version, args.workers)
        if not args.skip_full_eval:
            import schema15_full_eval

            for weight_key in select_full_eval_keys(args.version):
                print(
                    f"v{args.version} exporting full Karta + card stats ({weight_key}, 192 seeds)...",
                    flush=True,
                )
                schema15_full_eval.evaluate(
                    version=args.version, weight_key=weight_key, workers=args.workers, limit=192, idle=False
                )
            grouped_followup(args.version, args.workers)
