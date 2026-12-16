"""Reproduce the Silent A10 training audit with read-only local and public logs."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "training/learner_log_silent.csv.gz": "375f23ce59081cb9f7acfc6b333f27e9106a1f18bb2d506302ad0b0e38afefe9",
    "evaluation/routine_eval_silent.jsonl.gz": "b7962c4aeb56ddbcbbead8bd4cb98711990a036e84709a9d474b7cb213ab08af",
}
BASE = "https://raw.githubusercontent.com/hmty-CHEN/AlphaDefect-Public/main/data/"
PANEL = {11: (167700,), 12: (9119,), 13: (13674, 15848, 16265, 16421, 16698, 16916, 17304)}
ENDS = {11: 167769, 12: 9345, 13: 17941}  # generation identifiers in metrics are zero based


def sources(cache, download=False):
    pair = []
    for name, expected in SOURCES.items():
        path = cache / Path(name).name
        if not path.exists() and download:
            data = urllib.request.urlopen(BASE + name, timeout=90).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Upstream data changed at {name}")
            cache.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                file.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected data at {path}")
        pair.append(path)
    return pair


def public_windows(paths):
    with gzip.open(paths[0], "rt", encoding="utf-8-sig") as file:
        # Retries can repeat a version. The last row is authoritative.
        train = {int(r["version"]): r for r in csv.DictReader(file)}
    with gzip.open(paths[1], "rt", encoding="utf-8-sig") as file:
        evaluation = {r["version"]: r for r in map(json.loads, file) if r["version"] in train}
    steps = {v: int(float(r["total_steps"])) for v, r in train.items()}
    total_run = {}
    cumulative = 0
    for v in sorted(train):
        cumulative += int(train[v]["run_steps"] or 0)
        total_run[v] = cumulative
    windows = []
    for center in (200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800,
                   850, 900, 950, 1000, 1100, 1200, 1300):
        vs = sorted(v for v, n in steps.items() if abs(n - center * 1_000_000) <= 12_500_000)
        rows = [train[v] for v in vs]
        eva = [evaluation[v] for v in vs if v in evaluation]
        if not eva or not rows or vs[0] - 1 not in steps:
            raise ValueError(f"Incomplete window for {center}M")
        decisions = steps[vs[-1]] - steps[vs[0] - 1]
        center_version = min(vs, key=lambda v: abs(steps[v] - center * 1_000_000))
        games = sum(int(r["run_episodes"]) for r in rows)
        n = sum(r["runs"] for r in eva)
        # run_steps counts completed runs. Segments that cross either edge make
        # the full-run fraction an estimate, unlike STS2ML's per-row origins.
        windows.append(dict(
            center_m=center, first=vs[0], last=vs[-1], updates=len(rows), decisions=decisions,
            center_estimated_run_steps=total_run[center_version],
            estimated_run_share=sum(int(r["run_steps"]) for r in rows) / decisions,
            train_runs=games,
            train_win=sum(float(r["run_win_rate"] or 0) * int(r["run_episodes"]) for r in rows) / games,
            **{k: mean(float(r[k]) for r in rows if r[k]) for k in
               ("lr_now", "muon_lr", "macro_frac", "entropy_macro", "entropy", "clip_frac", "approx_kl")},
            evaluations=len(eva), games=n,
            **{k: sum(r[k] * r["runs"] for r in eva) / n for k in
               ("win_rate", "reach_act2", "reach_act3", "floor_mean")},
            **{f"boss{stage}": sum(v[1] for r in eva for k, v in (r["bosses3"] or {}).items()
                                    if k.startswith(f"{stage}:")) / n for stage in (1, 2)},
        ))
    return dict(logs=SOURCES, eval_versions=len(evaluation), final_steps=steps[max(steps)], windows=windows)


def run_dir(schema):
    return ROOT / "artifacts" / f"public-ppo-schema{schema}-v114-main"


def receipts(first, stop, files):
    fresh, used, replay_rooms = Counter(), Counter(), Counter()
    for file in files:
        with file.open("rb") as stream:
            for row in map(json.loads, stream):
                if not first <= row["version"] < stop:
                    continue
                origin = row.get("replay_kind", "fresh")
                used[origin + "/" + row["status"]] += 1
                if origin == "encounter_replay":
                    room = next(iter(row.get("replay_fights") or []), {}).get("room")
                    replay_rooms[f"{row['replay_act']}/{room}"] += row["steps"]
                if (row.get("replayed") or row["source"] != row["seed"]
                        or row["status"] not in ("terminal", "step_limit")):
                    continue
                fresh["n"] += 1
                for key in ("a1", "a2", "win", "floor"):
                    fresh[key] += row[key]
    return dict(counts=dict(used), encounter_steps_by_start_room=dict(replay_rooms),
                n=fresh["n"], **{k: fresh[k]/fresh["n"] for k in ("a1", "a2", "win", "floor")})


def local():
    history, previous, metrics = [], 0, {}
    for schema, stop in ENDS.items():
        folder = run_dir(schema)
        sizes, exposure = {}, {}
        for path in sorted((folder / "train").glob("metrics-*.jsonl")):
            if int(path.name.split("-")[1]) >= stop:
                continue
            with path.open("rb") as file:
                for row in map(json.loads, file):
                    v = row["version"]
                    if v < stop:
                        if sizes.setdefault(v, row["unique"]) != row["unique"]:
                            raise ValueError(f"Conflicting generation length for S{schema} v{v}")
                        if schema == 13:
                            exposure[v] = {key: round(row[f"{key}_decision_fraction"] * row["unique"])
                                           for key in ("fresh", "encounter", "seed", "practice")}
                            if sum(exposure[v].values()) != row["unique"]:
                                raise ValueError(f"Incomplete origins for v{v}")
                        if schema == 13 and 17719 <= v:
                            if v in metrics:
                                raise ValueError(f"Repeated measurement for v{v}")
                            metrics[v] = row
        if set(sizes) != set(range(stop)):
            raise ValueError(f"Missing generation in S{schema}")
        snapshots = []
        for version in PANEL[schema]:
            file = folder / f"ema-eval-v{version}.json"
            evaluation = json.loads(file.read_bytes())
            steps = sum(n for v, n in sizes.items() if v < version)
            strength = evaluation["strength"]
            snapshots.append(dict(version=version, steps=steps, inherited_plus_steps=previous + steps,
                                  seeds=evaluation["seeds"], runtime=evaluation["runtime"],
                                  step_limits=evaluation["step_limits"], mean_floor=strength["mean_floor"],
                                  **{k: strength[k]["count"] for k in ("act1_clear", "act2_clear", "act3_boss",
                                                                     "act3_boss1_clear", "wins")}))
        history.append(dict(schema=schema, stop=stop, decisions=sum(sizes.values()), ema_sampled=snapshots))
        if exposure:
            history[-1]["origins"] = {key: sum(row[key] for row in exposure.values()) for key in exposure[0]}
        previous += sum(sizes.values())
    counts = sum(r["unique"] for r in metrics.values())
    profile = dict(first=17719, stop=ENDS[13], decisions=counts, **{
        k: mean(r[k] for r in metrics.values() if r.get(k) is not None)
        for k in ("combat_entropy", "macro_entropy", "entropy", "combat_clip_fraction", "macro_clip_fraction",
                  "approximate_kl", "policy_grad_norm", "value_grad_norm", "macro_continuation_grad_norm",
                  "aux_grad_norm", "gradient_norm_max", "learning_rate")})
    for key in ("fresh", "encounter", "seed", "practice"):
        profile[key] = sum(round(r[f"{key}_decision_fraction"] * r["unique"]) for r in metrics.values())
    if sum(profile[k] for k in ("fresh", "encounter", "seed", "practice")) != counts:
        raise ValueError("Decision counts do not reconcile")
    profile["macro"] = sum(r["macro_decisions"] for r in metrics.values())
    profile["episodes"] = receipts(17719, ENDS[13], (run_dir(13)/"train").glob("episodes-17719-*.jsonl"))
    return dict(history=history, profile=profile)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "sts2ml-ad-silent-study")
    cli.add_argument("--download", action="store_true", help="Download missing public logs and verify SHA256")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = dict(alphadefect=public_windows(sources(args.cache, args.download)), sts2ml=local())
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
