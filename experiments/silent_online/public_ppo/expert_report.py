"""Paired pilot report. Never count multiple worlds from one public root as independent games."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean, median
import sys

import numpy as np

from expert_stream import decode_target, read_slot
from policy_pilot import MAIN, digest, read, write


def _bootstrap_means(values, samples):
    rng = np.random.default_rng(17920)
    # Avoid batching small panels and leave unusual counts and shapes to NumPy.
    if type(samples) is not int or not 512_000 < samples * len(values) <= sys.maxsize // values.itemsize:
        return rng.choice(values, (samples, len(values))).mean(1)

    # Target 49,152 values (256 trials at 192 roots), keeping each reduction intact.
    batch = max(1, 49_152 // len(values))
    draws = np.empty(samples)
    for start in range(0, samples, batch):
        chunk = min(batch, samples - start)
        draws[start:start + chunk] = rng.choice(values, (chunk, len(values))).mean(1)
    return draws


def effect(data, samples=20000):
    values = np.asarray(data, dtype=float)
    if values.ndim != 1 or len(data) == 0 or not np.isfinite(values).all():
        raise ValueError("Expected finite per-root contrasts")
    draws = _bootstrap_means(values, samples)
    return dict(mean=float(values.mean()), median=median(data),
                bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
                positive=int(sum(values > 0)), negative=int(sum(values < 0)))


def results(pairs):
    if not all(p[arm]["complete"] for p in pairs for arm in ("proposed", "original")):
        raise ValueError("An unfinished branch must be investigated")
    sums = {}
    for arm in ("original", "proposed"):
        sums[arm] = {k: sum(p[arm][k] for p in pairs) for k in ("dead", "hp", "used", "potions", "win")}
    for winner, loser in (("proposed", "original"), ("original", "proposed")):
        sums[winner]["saves"] = sum(not p[winner]["dead"] and p[loser]["dead"] for p in pairs)
    return sums


def compare(rows):
    if len(set(r["owner"] for r in rows)) != len(rows):
        raise ValueError("Both decisions from one game must be clustered before bootstrapping")
    return dict(independent_roots=len(rows), paired_worlds=sum(r["worlds"] for r in rows),
                gain=effect([r["heldout"] for r in rows]),
                sums={arm: {k: sum(r[arm][k] for r in rows) for k in rows[0][arm]}
                      for arm in ("original", "proposed")},
                **{k: effect([(r["proposed"][k] - r["original"][k]) / r["worlds"] for r in rows])
                   for k in ("dead", "hp", "used", "potions")})


def pruning(original, pruned):
    """Compare every retained quantity, including unused validation worlds."""
    first, second = [read(folder / "manifest.json") for folder in (original, pruned)]
    if (first.get("prune") or not second["prune"] or not first["verify"] or first["restore_only"]
            or any(first[k] != second[k] for k in ("runtime", "actor", "sha", "budget", "teacher",
                                                  "verify", "restore_only", "inputs"))):
        raise ValueError("Pruning comparison requires the same panel and search configuration")
    total = [0, 0]
    same = set()
    visited = set()
    for i in range(len(first["inputs"])):
        name = f"result-{i:04d}.json"
        pair = [read(folder / name) for folder in (original, pruned)]
        source = pair[0]["source"]
        if source not in first["inputs"] or source in visited:
            raise ValueError(f"Unpaired source at {name}")
        visited.add(source)
        for j, r in enumerate(pair):
            if r["source"] != source or r["reason"] not in ("ineligible", "screen", "weak", "reversed", "confirmed"):
                raise ValueError(f"Unmatched search at {name}")
            total[j] += r.pop("trees", 0)
            del r["seconds"]
        if pair[0]["reason"] == "screen":
            # Only the rejected challenger's unused second stage was skipped.
            for field in ("gain", "se", "margin", "worlds"):
                del pair[0][field]
        if pair[0] != pair[1]:
            raise ValueError(f"Pruning changed evidence at {name}")
        if pair[0]["reason"] == "confirmed":
            label = f"target-{i:04d}.z"
            if digest(original / label) != digest(pruned / label):
                raise ValueError(f"Pruning changed label {label}")
            same.add(label)
    if any({p.name for p in folder.glob("target-*.z")} != same for folder in (original, pruned)):
        raise ValueError("Unexpected additional labels")
    return dict(matched_roots=len(first["inputs"]), identical_labels=len(same),
                original_trees=total[0], pruned_trees=total[1], reduction=1 - total[1] / total[0],
                source=second["source"])


def report(base, search, outcomes):
    cfg = read(search / "manifest.json")
    out = read(outcomes / "manifest.json")
    if (out["manifest"] != digest(search / "manifest.json") or not cfg["verify"] or out["first"] < 10
            or out.get("reassessment") or any(cfg[k] != out[k] for k in ("runtime", "actor", "budget"))):
        raise ValueError("Missing out-of-sample worlds")
    by_reason, accepted, checked, compared = Counter(), [], set(), Counter()
    baseline, new = {}, {}
    for key, target in (("restore-fast5", baseline), ("restore-map", new)):
        folder = base / key
        manifest = read(folder / "manifest.json")
        if cfg["inputs"] != manifest["inputs"] or any(cfg[k] != manifest[k] for k in ("sha", "actor")):
            raise ValueError("Different restoration panel")
        for i in range(len(cfg["inputs"])):
            r = read(folder / f"result-{i:04d}.json")
            target[r["source"]] = r["reason"]
    time = 0.
    for i in range(len(cfg["inputs"])):
        name = f"result-{i:04d}.json"
        data = read(search / name)
        file = base / "inputs2" / data["source"]
        if digest(file) != cfg["inputs"][file.name] or file.name in checked:
            raise ValueError("Unpaired source")
        checked.add(file.name)
        by_reason[data["reason"]] += 1
        compared[baseline[file.name], new[file.name]] += 1
        time += data["seconds"]
        if data["reason"] != "confirmed":
            continue
        label = search / f"target-{i:04d}.z"
        if out["sources"][str(i)] != [digest(search / name), digest(label)]:
            raise ValueError("Results changed after selecting the outcome panel")
        job = read_slot(file)
        finish = read(outcomes / name)
        target = read_slot(label)
        _, probs, pair, margin = decode_target(target)
        if (job["digest"] != data["digest"] or finish["digest"] != data["digest"]
                or target["digest"] != data["digest"] or target["teacher_sha"] != cfg["sha"]
                or len(finish["pairs"]) != out["worlds"] or len(data["unseen"]) != 4
                or pair != (data["winner"], data["baseline"])):
            raise ValueError("Pair or provenance mismatch")
        actions = [job["actions"][idx] for idx in pair]
        hand = job["observation"]["hand"]

        def describe(action):
            kind, args = action
            if kind == "play_card":
                return next(c["id"] for c in hand if c["index"] == args["card_index"])
            return kind

        accepted.append(dict(index=i, owner=finish["owner"], digest=data["digest"],
                             stage=data["stage"], act=data["act"], room=data["room"],
                             source=file.name.split("-")[2], worlds=out["worlds"],
                             change=[describe(a) for a in reversed(actions)],
                             baseline_p=float(probs[pair[1]]), winner_p=float(probs[pair[0]]),
                             screen=data["screen"], confirm=data["gain"], margin=margin,
                             heldout=fmean(data["unseen"]), **results(finish["pairs"])))
    if len(accepted) != len(out["sources"]):
        raise ValueError("Different accepted panel")
    return dict(protocol={k: v for k, v in cfg.items() if k != "inputs"},
                roots=read(base / "inputs2/sources.json"),
                restore={f"{a}_to_{b}": count for (a, b), count in compared.items()},
                count=len(checked), screen=dict(by_reason), seconds=time,
                confirmed=compare(accepted), excluding_last_boss=compare(
                    [r for r in accepted if r["stage"] != "act3_boss2"]),
                roots_confirmed=accepted)


def branch_check(folder, sha):
    """Verify opt-in shadow/control/training branches after the actual PPO processes exit."""
    data = read(folder / "verification.json")
    split, length = data["segments"]
    control, shadow, trained = (folder / name for name in ("control", "shadow", "train"))
    if data["source"] != sha or not data["archived_question"] or data["first_pair_loss"] <= 0:
        raise ValueError("Different source checkpoint or missing live search")

    def metrics(arm):
        return [json.loads(line) for line in (arm / f"metrics-{split}-test.jsonl").read_bytes().splitlines()]

    before, watched, learned = map(metrics, (control, shadow, trained))
    for arm, rows in zip((control, shadow, trained), (before, watched, learned), strict=True):
        if (len(rows) != length or digest(arm / f"opt-{split}.pt") != data["start_optimizer"]
                or digest(arm / f"boundary-{split}.json") != data["start_boundary"]
                or digest(arm / f"v{split+length:03d}.npz") != rows[-1]["sha"]):
            raise ValueError("Modified checkpoint in the three-arm pilot")
    keys = ("version", "behavior_sha", "unique", "optimizer_steps", "minibatch_order_sha256",
            "reward", "prefight_rows", "step_limits", "segment_restore_resets")
    for a, b in zip(before, watched, strict=True):
        if any(a[k] != b[k] for k in (*keys, "sha")) or b["expert_rows"] or "expert_rows" in a:
            raise ValueError("Shadow feedback changed PPO")
    if (learned[0]["sha"] == watched[0]["sha"] or learned[0]["expert_rows"] != 1
            or learned[0]["expert_pair_error"] != data["first_pair_loss"]
            or any(learned[0][k] != watched[0][k] for k in keys)):
        raise ValueError("Mismatched first supervised update")
    opt = [digest(arm / f"opt-{split+length}.pt") for arm in (control, shadow, trained)]
    if opt[0] != opt[1] or opt[0] == opt[2]:
        raise ValueError("Unexpected final optimizer identity")
    return dict(data, final_optimizer=opt, seed_replay=read(control / "protocol.json")["seed_replay"])


def training(pilot, resume):
    """Keep local update effects separate from the independent test of the protocol."""
    cfg = read(pilot / "manifest.json")
    control = pilot / "control"
    protocol = read(control / "protocol.json")
    status = read(control / "feedback-0.json")
    rows = read(control / "training.json")
    integration = read(resume / "verification.json")
    settings = read(resume / "protocol.json")["pimc_feedback"]
    if (settings != {k: v for k, v in protocol.items() if k not in ("replay", "training_host")}
            or settings["mode"] != "train" or not settings["isolated_pair_forward"]
            or status.get("failed") or status["io_errors"] or status["alive"]
            or len(rows) != cfg["generations"] or not rows[0]["metrics"]["empty_equal"]):
        raise ValueError("Incomplete or incompatible CPU tests")
    previous = cfg["files"]["initial.npz"]
    if integration["source"] != previous:
        raise ValueError("Different source checkpoint")
    trace, differences = [], []
    for i, record in enumerate(rows):
        m = record["metrics"]
        inbox = m["expert_inbox"]
        delta = m.get("delta_vs_ppo", [])
        if (record["gen"] != i or m["behavior_sha"] != previous or len(delta) != m["expert_rows"]
                or m["unique"] != cfg["horizon"] * cfg["lanes"]
                or m["optimizer_steps"] != 2 * m["unique"] // cfg["minibatch"]
                or not record["service"]["alive"] or inbox.get("invalid")
                or (delta and m["expert_pair_error"] == 0 and
                    (not m["zero_feedback_equal"] or any(delta)))):
            raise ValueError(f"Unmatched control or inactive correction at {i}")
        previous = record["sha"]
        differences.extend(delta)
        trace.append(dict(gen=i, offered=record["offer"], accepted=inbox.get("accepted", 0), age=inbox["max_age"],
                          **{k: m[k] for k in ("expert_rows", "expert_tv", "expert_drift_rejected",
                              "expert_pair_error", "empty_equal", "zero_feedback_equal", "delta_vs_ppo") if k in m}))
    if digest(control / f"v{len(rows):03d}.npz") != previous:
        raise ValueError("Final pilot weights changed")
    protocol.pop("runtime")
    cfg.pop("runtime")
    return dict(pilot=cfg, protocol=protocol, service=status, checkpoint=previous,
                decisions=sum(r["metrics"]["unique"] for r in rows),
                optimizer_steps=sum(r["metrics"]["optimizer_steps"] for r in rows),
                accepted=sum(r["accepted"] for r in trace), comparisons=len(differences),
                median_logit_difference=median(differences) if differences else None,
                positive=sum(x > 0 for x in differences), negative=sum(x < 0 for x in differences),
                zero=sum(x == 0 for x in differences), max_age=max(r["age"] for r in trace),
                trace=trace, integration=integration)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--resume", type=Path, help="Summarize a paired CPU pilot and its separate resume test")
    cli.add_argument("--second-resume", type=Path, help="A longer test of the same protocol")
    cli.add_argument("--shadow", type=Path, help="A three-way test with an archived question")
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a private report path")
    if args.resume:
        study = training(args.base, args.resume)
        if args.second_resume:
            study["long_integration"] = training(args.base, args.second_resume)["integration"]
        if args.shadow:
            study["three_arm"] = branch_check(args.shadow, study["pilot"]["files"]["initial.npz"])
        write(args.out, study)
        print(json.dumps({k: study[k] for k in ("decisions", "accepted", "positive", "zero", "negative")}))
        raise SystemExit()
    if args.shadow or args.second_resume:
        cli.error("--shadow and --second-resume require --resume")
    study = report(args.base, args.base / "tested-map", args.base / "outcomes16")
    if (args.base / "pruned-map/manifest.json").is_file():
        study["pruning"] = pruning(args.base / "tested-map", args.base / "pruned-map")
    write(args.out, study)
    print(json.dumps({k: study[k] for k in ("restore", "screen", "confirmed")}))
