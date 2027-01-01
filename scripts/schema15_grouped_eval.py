"""Private CPU Block 1 comparison. Run only in an allocated evaluation window."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import mkdtemp

import schema15_scratch_eval as scratch
from schema15_grouped_greedy import POLICY, Selector


def controls(version, sha, seeds):
    root = scratch.LIVE
    report = json.loads((root / f"eval_v{version}_192.json").read_bytes())
    if (report["version"], report["checkpoint"], report["seeds"]) != (version, sha, seeds):
        raise ValueError("Unpaired milestone")
    wins = {}
    for key in scratch.KEYS:
        wins[key] = []
        for i, seed in enumerate(seeds):
            path = root / f"paired-v{version}" / f"block1-{key}-{i:03}.json"
            row = json.loads(path.read_bytes())
            scratch.check_game((seed, i, key), row)
            if (row["index"], row["actor"], row["checkpoint"]) != (i, key, sha):
                raise ValueError("Stale baseline receipt")
            wins[key].append(row["won"])
        if (
            [r["seed"] for r in report[key]] != seeds
            or any(r["won"] is not w for r, w in zip(report[key], wins[key], strict=True))
            or sum(wins[key]) != report["summary"][key]["wins"]
        ):
            raise ValueError("Baseline dashboard mismatch")
    return wins


def play(job):
    return scratch.panel.play(job, selector_factory=Selector)


def evaluate(version, workers, limit):
    scratch.check()
    scratch.torch.set_num_threads(1)
    scratch.verify_native_parity(scratch.SHAPES[1])
    ck = scratch.panel.checkpoint(scratch.LIVE, version)
    sha = scratch.digest(ck)
    seeds = scratch.block1()
    if not 1 <= limit <= len(seeds):
        raise ValueError("Invalid Block 1 prefix")
    baseline = controls(version, sha, seeds)
    seeds = seeds[:limit]
    blobs = {k: scratch.panel.extract_actor_blob(ck, k) for k in scratch.KEYS}
    # Fresh directory for every invocation. No milestone cache, publication or dashboard writes.
    folder = Path(mkdtemp(prefix=f"{POLICY}-v{version}-", dir=scratch.REPO / "artifacts"))
    print(folder, flush=True)
    identity = dict(policy=POLICY, checkpoint=sha, version=version)
    rows = {k: [] for k in scratch.KEYS}
    jobs = [(s, i, k) for i, s in enumerate(seeds) for k in scratch.KEYS]
    with ProcessPoolExecutor(workers, initializer=scratch.init, initargs=(blobs,)) as pool:
        for job, row in zip(jobs, pool.map(play, jobs), strict=True):
            scratch.check()
            scratch.check_game(job, row)
            _, i, key = job
            if row["grouping"]["decisions"] != row["steps"]:
                raise ValueError("Incomplete grouping telemetry")
            rows[key].append(row)
            scratch.write_json(
                folder / f"block1-{key}-{i:03}.json",
                dict(row, **identity, actor=key, index=i, baseline_won=baseline[key][i]),
            )
            if key == scratch.KEYS[-1] and (i + 1) % 8 == 0:
                print(f"v{version} {POLICY} paired seeds {i + 1}/{limit}", flush=True)
    summary = {}
    for key, games in rows.items():
        wins = [g["won"] for g in games]
        summary[key] = dict(
            scratch.summarize(games),
            caps=sum(g["capped"] for g in games),
            grouping={k: sum(g["grouping"][k] for g in games) for k in games[0]["grouping"]},
            grouped_vs_greedy=scratch.paired_stats(wins, baseline[key][:limit]),
        )
    scratch.check()
    if scratch.digest(ck) != sha:
        raise ValueError("Checkpoint changed during evaluation")
    scratch.write_json(folder / "comparison.json", dict(**identity, seeds=seeds, summary=summary))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=192, help="First N Block 1 seeds per actor")
    args = parser.parse_args()
    with scratch.exclusive():
        evaluate(args.version, args.workers, args.limit)
