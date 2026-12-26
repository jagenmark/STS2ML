"""Audit the two orders of the private Schema 13 PPO reference cost trial.

Input is the four completed trial folders and monitor receipts. This analyzer
starts no learner or engine and reports no game win rates. Resample version
positions jointly across arms to describe sensitivity of the short windows.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from ppo_throughput import summarize

ORDER = ("A1", "B1", "B2", "A2")
START = 21618
UPDATES = 18
DECISIONS = 24576
SAMPLES = 20_000
SEED = 21618


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        raise ValueError(f"Incomplete log {path.name}")
    return [json.loads(line) for line in data.splitlines()]


def single(directory, pattern):
    path, = directory.glob(pattern)
    return path


def verify_row(r, i, reference, expected_actor):
    if (r["version"] != START + i or r["behavior_version"] != START + i - 1
            or r["behavior_sha"] != expected_actor or r["unique"] != DECISIONS
            or r["combat_decisions"] + r["macro_decisions"] != DECISIONS
            or r["epochs"] != 2 or r["optimizer_steps"] != 48 or r["minibatch"] != 1024
            or r["horizon"] != 1024 or r["gamma"] != 1.0 or r["gae_lambda"] != .95
            or r["learning_rate"] != .00005 or r["shared_shards"] != 8
            or not r["learner_fast_packed"] or r["learner_gather_plans"] != 0
            or sorted(r["actor_panel_status"]) != ["publisher"] + ["reader"] * 7
            or r["reply_readers"] != ["TextIOWrapper"] * 24 or r["segment_restore_resets"]
            or r["replay_save_restore_failures"] or r["replay_save_capture_failures"]
            or not all(math.isfinite(r[k]) for k in (
                "gradient_norm_max", "policy_grad_norm", "value_grad_norm", "loss_mean", "entropy",
                "hl_gauss_loss", "update_seconds", "learner_start", "learner_end", "barrier", "dispatch"))):
        raise ValueError("Invalid training receipt at offset " + str(i))
    if reference != ("clip_reference" in r):
        raise ValueError("Incorrect treatment")
    if reference:
        q = r["clip_reference"]
        if (q["actor"] != r["behavior_version"] or q["learner"] != r["version"]
                or q["rows"] != DECISIONS or not 0 < q["seconds"] < r["update_seconds"]
                or not 0 < q["relative_ess"] <= 1.00001 or not 0 <= q["outside"] <= 1
                or not 0 < q["minimum"] <= q["mean"] <= q["maximum"]
                or not all(math.isfinite(v) for v in q.values())):
            raise ValueError("Invalid pre-pass receipt")


def arm(base, tag, source):
    directory = base / tag
    train = directory / "train"
    metrics = single(train, "metrics-*.jsonl")
    episodes = single(train, "episodes-*.jsonl")
    data = rows(metrics)
    events = rows(episodes)
    info = read(base / (tag + "-receipt.json"))
    timeline = read(base / (tag + "-samples.json"))
    segment = rows(directory / "segments.jsonl")[-1]
    if (tag not in ORDER or len(data) != UPDATES or info["tag"] != tag or info["sha"] != source
            or info["start"] != START or info["updates"] != UPDATES or info["lanes"] != 3
            or segment["event"] != "end" or segment["returncode"] or segment["emergency"]
            or segment["start_generation"] != START or segment["end_generation"] != START + UPDATES
            or any(e["status"] == "host_error" for e in events) or len(set(info["processes"])) != 8
            or not timeline or any(s["game"] or s["disk"] < 10.72 or s["ram"] < 2.6
                                    or s["commit_free"] < 3 for s in timeline)
            or info["min_disk"] < 10.72 or info["peak_gib"] >= 16
            or info["min_commit_gib"] < 3 or info["min_ram_gib"] < 2.6):
        raise ValueError("Ineligible run " + tag)
    preflight = info["preflight"]
    processes = preflight["before"]
    if (any(processes[k] for k in ("game", "dotnet", "learner", "evaluations"))
            or preflight["available_gib"] < 11 or preflight["commit_free_gib"] < 20.5
            or preflight["disk_gib"] < 11.5 + (4 - ORDER.index(tag)) * (
                .25 + (1.54/4 if preflight["retain"] else 0))
            or min(preflight["cpu_load"]) > 25
            or any(v > 15 for row in preflight["graphics"] for k, v in row.items()
                   if not k.startswith("Video"))):
        raise ValueError("Preflight failed for " + tag)
    chain = [source["v21617.npz"], source["v21618.npz"]]
    for i, r in enumerate(data):
        verify_row(r, i, tag[0] == "B", chain[i])
        chain.append(r["sha"])
    for v in (START-1, START, START+UPDATES-1, START+UPDATES):
        if sha256((train / f"v{v}.npz").read_bytes()).hexdigest() != chain[v - START + 1]:
            raise ValueError("Checkpoint does not match the learner log")
    timing = summarize([data], episodes=events)
    window = timing["windows"][0]
    if window != info["windows"] or window["intervals"] != 16 or sum(r["prefight_rows"] for r in data) == 0:
        raise ValueError("Inconsistent warm window")
    intervals = []
    for a, b in zip(data[1:-1], data[2:], strict=True):
        intervals.append(dict(
            version=a["version"], duration=b["learner_start"] - a["learner_start"],
            actor=b["barrier"] - b["dispatch"], learner=a["learner_end"] - a["learner_start"],
            combat=b["combat_decisions"], prepass=a.get("clip_reference", {}).get("seconds", 0.),
            update=a["update_seconds"], epochs=a["learner_timing_seconds"]["epochs"],
            cap=b["step_limits"], learner_last=a["learner_end"] > b["barrier"],
            diagnostics="behavior_logp_max_error" in a,
        ))
    extra = [r["clip_reference"] for r in data if "clip_reference" in r]
    return dict(
        tag=tag, intervals=intervals, window=window, wall_seconds=segment["seconds"],
        all_decisions_per_second=UPDATES * DECISIONS / segment["seconds"],
        cpu=info["cpu"], peak_private_gib=info["peak_gib"], min_disk_gib=info["min_disk"],
        min_ram_gib=info["min_ram_gib"], min_commit_gib=info["min_commit_gib"], preflight=preflight,
        vram_peak_allocated=max(r["vram_peak_allocated"] for r in data),
        max_gradient=max(r["gradient_norm_max"] for r in data),
        median_max_gradient=median(r["gradient_norm_max"] for r in data),
        mean_entropy=[r["entropy"] for r in data],
        prefight_rows=sum(r["prefight_rows"] for r in data),
        backfill_rows=sum(r["aux_backfill_rows"] for r in data),
        step_limits=sum(r["step_limits"] for r in data),
        prepass=extra, initial_combat=data[0]["combat_decisions"],
        initial_actions=data[0]["unique"], orders=[r["minibatch_order_sha256"] for r in data],
        chain=chain, metrics_sha=sha256(metrics.read_bytes()).hexdigest(),
        episodes_sha=sha256(episodes.read_bytes()).hexdigest(), protocol=read(train / "protocol.json"),
    )


def summarize_path(scores, policies):
    """The first two positions are the actor and original learner.

    Sum the mass reversed over every action before dividing by the aggregate
    initial gap. The half-difference of the three total-variation distances gives
    exactly that shared motion, including only the common part of overshoots.
    """
    if scores.ndim != 2 or policies.ndim != 3 or len(scores) != len(policies) or len(scores) < 3:
        raise ValueError("A path needs an actor, a learner and at least one update")
    if (not scores.shape[1] or not policies.shape[1] or not np.isfinite(scores).all()
            or np.any(policies < 0) or not np.allclose(policies.sum(axis=2), 1., atol=1e-8, rtol=0.)):
        raise ValueError("Invalid fixture scores or probabilities")

    def tv(x, y):
        return np.abs(x - y).sum(axis=-1).mean(axis=-1) / 2

    previous = tv(policies[1:-1], policies[:-2])
    step = tv(policies[2:], policies[1:-1])
    through = tv(policies[2:], policies[:-2])
    shared = np.clip((previous + step - through) / 2., 0, np.minimum(previous, step))
    gap = scores[:-2] - scores[1:-1]
    shift = scores[2:] - scores[1:-1]

    def collect(s):
        denom = float(previous[s].sum())
        energy = float(np.sum(gap[s]**2))
        return dict(n=len(step[s]), starting_gap=float(previous[s].mean()),
                    movement=float(step[s].mean()), two_step=float(through[s].mean()),
                    retraced=float(shared[s].sum()/denom) if denom else None,
                    remaining=float((step[s] - shared[s]).mean()),
                    value_move_rms=float(np.mean(shift[s]**2)**.5),
                    value_two_step_rms=float(np.mean((shift[s]-gap[s])**2)**.5),
                    value_projection=float(np.sum(shift[s]*gap[s])/energy) if energy else None)

    return dict(all=collect(slice(None)), last_six=collect(slice(-6, None)),
                trajectory=[collect(slice(i, i+1)) for i in range(len(previous))],
                tv_from_start=tv(policies[2:], policies[1]).tolist(),
                top_change_from_start=(policies[2:].argmax(axis=-1)
                                       != policies[1].argmax(axis=-1)).mean(axis=-1).tolist(),
                value_means=scores.mean(axis=1).tolist())


def compare(arms, repetitions=("1", "2"), *, omit_caps=False):
    """Use complete matched version positions in all retained blocks."""
    if not repetitions:
        return None
    tags = [kind + n for kind in "AB" for n in repetitions]
    positions = [i for i in range(UPDATES - 2)
                 if not omit_caps or not any(arms[t]["intervals"][i]["cap"] for t in tags)]
    if not positions:
        return None
    # Mean seconds per warm interval, pooled across repetitions in each arm.
    keys = ("duration", "actor", "learner", "combat", "prepass", "update", "epochs")
    paired = np.array([[[arms[t]["intervals"][i][k] for k in keys] for i in positions] for t in tags])
    paired = paired.reshape(2, len(repetitions), len(positions), len(keys)).mean(axis=1)
    if not np.isfinite(paired).all() or np.any(paired[:, :, :3] <= 0):
        raise ValueError("Invalid warm interval")
    values = paired.mean(axis=1)

    def changes(v):
        a, b = v
        return dict(
            decisions_pct=100 * (a[..., 0] / b[..., 0] - 1),
            combat_pct=100 * (b[..., 3] * a[..., 0] / (a[..., 3] * b[..., 0]) - 1),
            actor_pct=100 * (b[..., 1] / a[..., 1] - 1),
            learner_pct=100 * (b[..., 2] / a[..., 2] - 1),
            duration_s=b[..., 0] - a[..., 0], learner_s=b[..., 2] - a[..., 2],
            prepass_s=b[..., 4] - a[..., 4], update_s=b[..., 5] - a[..., 5],
            epochs_s=b[..., 6] - a[..., 6],
        )

    # Draw whole rows in stream order and retain only the contrasts for exact quantiles.
    points = changes(values)
    boot = {name: np.empty(SAMPLES, dtype=paired.dtype) for name in points}
    rng = np.random.default_rng(SEED)
    batch = 256
    for start in range(0, SAMPLES, batch):
        stop = min(start + batch, SAMPLES)
        draws = rng.integers(len(positions), size=(stop - start, len(positions)))
        for name, result in changes(paired[:, draws].mean(axis=2)).items():
            boot[name][start:stop] = result
    contrasts = {name: dict(delta=float(point), bootstrap95=np.quantile(boot[name], [.025, .975]).tolist())
                 for name, point in points.items()}
    output = {}
    for kind, means in zip("AB", values, strict=True):
        rows = [arms[kind + n] for n in repetitions]
        output[kind] = dict(
            intervals=len(repetitions) * len(positions), decisions_per_second=DECISIONS / float(means[0]),
            combat_per_second=float(means[3] / means[0]), mean=dict(zip(keys, means.tolist(), strict=True)),
            learner_last=sum(sum(a["intervals"][i]["learner_last"]
                                 for i in positions) for a in rows),
        )
    return dict(repetitions=list(repetitions), positions=positions, arms=output, changes=contrasts)


def low_background(arms, n):
    a, b = (arms[k + n]["cpu"] for k in "AB")
    return (min(a["coverage"], b["coverage"]) > .9
            and max(a["background_cores"], b["background_cores"]) <= 2
            and abs(a["background_cores"] - b["background_cores"]) <= .75)


def report(base):
    manifest = read(base.parent / "manifest.json")
    frozen = read(base / "source.json")
    if (frozen["manifest_sha"] != sha256((base.parent / "manifest.json").read_bytes()).hexdigest()
            or frozen["source"] != manifest["source"] or frozen["arms"] != list(ORDER)
            or not frozen["private"] or frozen["updates"] != UPDATES):
        raise ValueError("Mismatched source manifest")
    code = manifest["code"]
    if (code["A"].keys() != code["B"].keys() or
            {k for k in code["A"] if code["A"][k] != code["B"][k]} != {"ppo_learner.py"}):
        raise ValueError("Unexpected code change")
    results = {t: arm(base, t, frozen["source"]) for t in ORDER}
    for b in results.values():
        if b["orders"] != results["A1"]["orders"] or b["protocol"] != results["A1"]["protocol"]:
            raise ValueError("Different minibatch order or protocol")
    compatible = tuple(n for n in ("1", "2") if low_background(results, n))
    return dict(start=START, updates=UPDATES, samples=SAMPLES, seed=SEED, frozen=frozen,
                learner_sha={t: d["ppo_learner.py"] for t, d in code.items()},
                trial_sha=code["A"]["clip_reference_trial.py"], blocks=results, pooled=compare(results),
                by_order={n: compare(results, (n,)) for n in ("1", "2")},
                low_background=compare(results, compatible), without_caps=compare(results, omit_caps=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.base), indent=2, allow_nan=False))
