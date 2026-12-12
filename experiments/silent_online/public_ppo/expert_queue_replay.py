"""EI-01. Replay archived timings and policy checks without a worker, engine or training.

The clock is counterfactual. Historical jobs keep their real generations. A
policy pass in this script is only a request for further review, never a label.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np

from expert_bridge import Waiting, policy, priority, select, student_gate, variation
from expert_learning import DRIFT_LIMIT, eligible_version
from expert_search import search_observation
from expert_stream import (
    MAX_LABEL_AGE, MAX_QUEUE_AGE, Offer, canonical, decode_target, owner_digest, read_slot, row_digest,
)
from policy_pilot import ART, MAIN, digest, read


LAB = ART / "schema13-pilots"
BASE = LAB / "feedback-v17920"
TRACE = ART / "throughput-v21293/teach33a.jsonl"
PINS = {
    "trace": "b1fd932ad26c828e2700c3d416870427514ebfe585cb5a37830f7bbbc21222fb",
    "inputs": "390e88b06a4867e908e8129283063a3e8d6847f55e9e2b827a8d3063f0623692",
    "targets": "c8d5ad95e2524d2c3219dec1b67dc813cdf86b678ccfdd77a63159cf0befa3ae",
    "clock": "7f1ea2ebe1028091d8720b56ba6d2b99e9bdcbaa2dbd5d81a88cdd866081302a",
    "history": "96d3062845c9201057c0951c4c1317cee1bc129725fbab50e14396c77570925e",
}
ORDERS = 32


@dataclass(frozen=True)
class Request:
    # Only the public snapshots and route participate in ranking.
    student: np.ndarray
    ema: np.ndarray
    route: str
    seconds: float
    outcome: str
    tv: float | None = None
    third: bool = False


def timeline(rows):
    """Use the original per-actor lottery and logged overlap, adapted to 8 x 3."""
    events = []
    for i, row in enumerate(rows):
        gen = row["version"]
        start, end, poll = row["dispatch"], row["barrier"], row["learner_start"]
        if (gen != rows[0]["version"] + i or row["behavior_version"] != gen - 1
                or (row["shared_shards"], row["horizon"], row["unique"]) != (8, 1024, 24576)
                or not start < end <= poll < row["learner_end"]
                or i and rows[i-1]["learner_end"] > poll):
            raise ValueError("Incompatible learner timeline")
        for actor in range(8):
            fraction = Offer(".", actor, 3, 1024, gen).start / 1024
            events.append((start + (end - start) * fraction, "offer", gen, i * 8 + actor))
        events.append((poll, "poll", gen, i + 1))
    events.sort()
    if not events or any(a[2] > b[2] for a, b in zip(events, events[1:])):
        raise ValueError("Missing or non-monotone replay events")
    return events


def simulate(events, requests, scheduling, *, impaired=False):
    """One busy slot through result collection, just like Bridge.take.

    Since there is no independent review panel, hold one further poll for
    every policy pass. Never generate review outcomes or count usable advice.
    """
    pending = Waiting(4, scheduling)
    active = None
    reviewing = False
    counts, samples = Counter(), defaultdict(list)
    for at, kind, gen, index in events:
        if kind == "offer":
            r = requests[index]
            counts["offered"] += 1
            if r.route == "confident":
                counts["filtered"] += 1
                continue
            rank = priority(gen, r.student, r.ema, r.route)
            status = pending.put(rank, (gen, at, r), busy=active is not None)
            if status != "queued":
                counts[status] += 1
        elif impaired and index % 4 == 0:
            counts["missed_poll"] += 1
            continue
        elif active is not None:
            source, arrival, r, finish = active
            if reviewing:
                reviewing = False
                counts["review_slot"] += 1
                if gen - source > MAX_LABEL_AGE:
                    counts["review_stale"] += 1
            elif at < finish:
                counts["unfinished_poll"] += 1
                continue
            elif impaired and counts["dispatched"] % 5 == 0:
                counts["lost"] += 1
            else:
                counts["answered"] += 1
                samples["finished_to_poll_s"].append(at - finish)
                samples["source_age"].append(gen - source)
                if gen - source > MAX_LABEL_AGE:
                    counts["stale"] += 1
                elif r.tv is not None:
                    counts["confirmed"] += 1
                    samples["tv"].append(r.tv)
                    counts[r.outcome] += 1
                    if r.outcome == "ready":
                        counts["third"] += int(r.third)
                        samples["ready_age"].append(gen - source)
                        samples["ready_s"].append(at - arrival)
                        reviewing = True
                        continue
            active = None

        while pending and active is None:
            source, arrival, r = pending.pop()
            if gen - source > MAX_QUEUE_AGE:
                counts["expired"] += 1
                continue
            counts["dispatched"] += 1
            samples["wait_s"].append(at - arrival)
            samples["service_s"].append(r.seconds)
            active = source, arrival, r, at + r.seconds

    counts["waiting"] = len(pending)
    counts["unpolled"] = int(active is not None and not reviewing)
    counts["review_pending"] = int(reviewing)
    if (counts["offered"] != sum(counts[k] for k in (
            "filtered", "full", "replaced", "expired", "waiting", "dispatched"))
            or counts["dispatched"] != counts["answered"] + counts["lost"] + counts["unpolled"]
            or counts["ready"] != counts["review_slot"] + counts["review_pending"]
            or counts["confirmed"] != sum(counts[k] for k in (
                "drift", "satisfied", "unsupported", "already_top", "ready"))):
        raise ValueError("Lost or double-counted requests")
    return counts, samples


def describe(values):
    if not values:
        return None
    return dict(n=len(values), mean=fmean(values), p95=float(np.percentile(values, 95)), maximum=max(values))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(runs):
    counts, samples = Counter(), defaultdict(list)
    for c, s in runs:
        counts.update(c)
        for key, values in s.items():
            samples[key].extend(values)
    return dict(per_window={k: v / len(runs) for k, v in counts.items()},
                mean_wait_s=fmean(fmean(s["wait_s"]) for _, s in runs),
                pooled={k: describe(v) for k, v in samples.items()},
                ready_per_offer=ratio(counts["ready"], counts["offered"]),
                ready_per_confirmation=ratio(counts["ready"], counts["confirmed"]),
                verified_usable=None)


def compare(events, requests, *, impaired):
    runs = {"fifo": [], "fresh": []}
    for seed in range(ORDERS):
        order = sorted(range(len(requests)), key=lambda i: sha256(f"ei01/{seed}/{i}".encode()).digest())
        panel = [requests[i] for i in order]
        for mode, results in runs.items():
            results.append(simulate(events, panel, mode, impaired=impaired))
    fifo, fresh = map(summarize, runs.values())
    diff = [b["ready"] - a["ready"] for (a, _), (b, _) in zip(*runs.values(), strict=True)]
    reduction = 1 - fresh["mean_wait_s"] / fifo["mean_wait_s"]
    return dict(fifo=fifo, fresh=fresh, wait_reduction=reduction, mean_ready_delta=fmean(diff),
                more=sum(d > 0 for d in diff), ties=diff.count(0), fewer=sum(d < 0 for d in diff),
                passed=reduction >= .25 and sum(diff) >= 0)


def clocks(start, length, pin):
    path, = MAIN.glob(f"metrics-{start}-*.jsonl")
    lines = path.read_bytes().splitlines()[-length:]
    if len(lines) != length or sha256(b"\n".join(lines)).hexdigest() != PINS[pin]:
        raise ValueError("Changed metrics window")
    return list(map(json.loads, lines))


def public_row(job):
    """Reconstruct only the public features. Bypass Rollout's host constructor."""
    from pimc_v2 import install
    from rollout import Rollout, native, numeric

    state = search_observation(job["observation"])
    game = Rollout.__new__(Rollout)
    game._game = SimpleNamespace(closed=False, _observation_digest=lambda: native.digest(state),
                                 _install_observation=lambda *_: None)
    game._encode = numeric.encode
    install(game, state, job["memory"])
    _, row = game.features(include_teacher=False)
    actions = [(a.kind, a.args) for a in game._pending[1]]
    root = [numeric.public_board(job["observation"]), actions, job["memory"]]
    if (game.phase != "combat_play" or row_digest(row) != job["row_digest"]
            or canonical(actions) != canonical(job["actions"])
            or sha256(canonical(root)).hexdigest() != job["digest"]):
        raise ValueError("Changed public root, menu or encoding")
    return row


def predictions(path, sha, mode, rows):
    from ppo_actor import distribution, evaluation_weights, infer_np

    if digest(path) != sha:
        raise ValueError("Unpinned weights")
    weights = evaluation_weights(path, mode)
    for row in rows:
        logits = infer_np(weights, [row])[0, :len(row[1])]
        logits, probs = policy(row, logits)
        if mode == "ema":
            # Match the FP64 softmax and FP32 wire decoding in the teacher.
            probs = distribution(logits).astype(np.float32)
        yield logits, probs


def panel(clock, inputs):
    trace = [json.loads(line) for line in TRACE.read_bytes().splitlines()]
    names = sorted(inputs, key=lambda x: sha256(x.encode()).digest())[:280]
    calls = sorted((t for t in trace if t["arm"] == "T"), key=lambda t: (t["repeat"], t["i"]))
    if len(calls) != 560 or len(names) != 280:
        raise ValueError("Incomplete paired service trace")
    rows, roots, keys, games, original_ages = [], set(), set(), set(), []
    for i, name in enumerate(names):
        call, repeat = calls[i], calls[i + len(names)]
        path = BASE / "inputs2" / name
        job = read_slot(path)
        if (digest(path) != inputs[name] or call["i"] != i or call["repeat"] != 0
                or repeat["i"] != i or repeat["repeat"] != 1
                or any(call[k] != repeat[k] for k in ("digest", "request", "action", "gate", "owner"))
                or call["request"] != job["digest"] or call["owner"] != owner_digest(job)
                or job["digest"] in roots or job["row_digest"] in keys
                or not isfinite(call["time"]) or call["time"] <= 0):
            raise ValueError("Changed or repeated service trace input")
        roots.add(job["digest"])
        keys.add(job["row_digest"])
        games.add(call["owner"])
        original_ages.append(21618 - job["generation"])
        rows.append(public_row(job))

    ema = list(predictions(MAIN / "v21618.npz", clock[-1]["sha"], "ema", rows))
    before = list(predictions(MAIN / "v21617.npz", clock[-2]["sha"], "raw", rows))
    after = list(predictions(MAIN / "v21618.npz", clock[-1]["sha"], "raw", rows))
    requests, changes, gates, by_route = [], [], Counter(), Counter()
    changed_top = 0
    for call, (_, teacher), (_, student), (logits, current) in zip(
            calls[:280], ema, before, after, strict=True):
        outcome, tv, third = call["gate"], None, False
        if outcome == "confirmed":
            winner = call["action"]
            if not 0 <= winner < len(teacher) or teacher[winner] <= 0 or winner == teacher.argmax():
                raise ValueError("Invalid archived winner")
            outcome, top, tv = student_gate(logits, current, teacher, winner)
            third = top not in (winner, teacher.argmax())
            gates[outcome] += 1
        changes.append(variation(current, student))
        changed_top += int(student.argmax() != current.argmax())
        route = select(student, teacher)
        if outcome == "ready":
            by_route[route] += 1
        requests.append(Request(student, teacher, route, call["time"], outcome, tv, third))
    return requests, dict(questions=len(requests), games=len(games), raw_step_tv=describe(changes),
                          original_source_age_range=[min(original_ages), max(original_ages)],
                          expired_originals=sum(age > MAX_LABEL_AGE for age in original_ages),
                          raw_changed_top=changed_top, raw_step_tv_ge_limit=sum(x >= DRIFT_LIMIT for x in changes),
                          policy_ready_by_route=dict(by_route),
                          route=dict(Counter(r.route for r in requests)), confirmed_policy_gates=dict(gates),
                          confirmed_tv=describe([r.tv for r in requests if r.tv is not None]))


def historical_checks():
    """Keep actual generation, teacher and digests. No outcome data enters this check."""
    history = clocks(17719, 22, "history")
    source = read(BASE / "outcomes16/manifest.json")
    if source["manifest"] != PINS["inputs"]:
        raise ValueError("Unmatched teacher manifest")
    targets, rows, probs, winners = [], [], [], []
    for key, (_, expected) in source["sources"].items():
        path = BASE / "tested-map" / f"target-{int(key):04d}.z"
        target = read_slot(path)
        if (digest(path) != expected or target["teacher"] != 17920
                or target["teacher_sha"] != history[0]["sha"]):
            raise ValueError("Unmatched historical advice")
        row, teacher, pair, _ = decode_target(target)
        targets.append(target)
        rows.append(row)
        probs.append(teacher)
        winners.append(pair[0])
    checkpoints = LAB / "feedback-v18560/checkpoints"
    first, last = checkpoints / "v17920.npz", checkpoints / "v17941.npz"
    versions = {"17920": history[0]["sha"]}
    rebuilt = predictions(first, history[0]["sha"], "ema", rows)
    max_error = max(variation(p, q) for (_, p), q in zip(rebuilt, probs, strict=True))
    if max_error > 1e-4:
        raise ValueError("Unreproducible historical teacher")
    old = predictions(first, history[0]["sha"], "raw", rows)
    new = predictions(last, history[-1]["sha"], "raw", rows)
    counts, same_source = Counter(), Counter()
    tv0, tv21, movement = [], [], []
    for target, ema, winner, a, b in zip(targets, probs, winners, old, new, strict=True):
        before, top, initial = student_gate(*a, ema, winner)
        after, _, final = student_gate(*b, ema, winner)
        recheck, _, _ = student_gate(*b, ema, winner, top)
        tv0.append(initial)
        tv21.append(final)
        movement.append(variation(a[1], b[1]))
        valid = eligible_version(target, versions, 17941) == "ready"
        for c in (counts, same_source) if valid else (counts,):
            c["targets"] += 1
            c["initial_" + before] += 1
            c["later_" + after] += 1
            if before == "ready":
                c["recheck_" + recheck] += 1
    return dict(policy_only=dict(counts), version_eligible=dict(same_source),
                source_ages_at_recheck=dict(Counter(17941 - t["generation"] for t in targets)),
                teacher_age_at_recheck=21,
                raw_vs_ema_0=describe(tv0), raw_vs_ema_21=describe(tv21), raw_step_tv=describe(movement),
                checkpoint_elapsed_s=history[-1]["learner_end"] - history[0]["learner_end"],
                max_ema_error=max_error, weights={17920: history[0]["sha"], 17941: history[-1]["sha"]})


def run():
    from policy_options import ACTIVE

    if (os.getenv("PUBLIC_MODEL_SCHEMA") != "13" or not os.getenv("PUBLIC_PATCH_RUNTIME")
            or os.getenv("PUBLIC_SCHEMA13_INFERENCE") != "native" or not os.getenv("PUBLIC_SCHEMA13_DLL")
            or ACTIVE != {"commit_smith": True}):
        raise ValueError("Use the documented offline Schema 13 CPU environment")
    if (digest(TRACE) != PINS["trace"] or digest(BASE / "tested-map/manifest.json") != PINS["inputs"]
            or digest(BASE / "outcomes16/manifest.json") != PINS["targets"]):
        raise ValueError("Changed archived inputs")
    clock = clocks(21293, 35, "clock")
    events = timeline(clock)
    requests, summary = panel(clock, read(BASE / "tested-map/manifest.json")["inputs"])
    normal = compare(events, requests, impaired=False)
    impaired = compare(events, requests, impaired=True)
    return dict(pins=PINS, actor=digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])),
                weights={21617: clock[-2]["sha"], 21618: clock[-1]["sha"]},
                historical=historical_checks(), panel=summary, paired_orders=ORDERS,
                clock_versions=[clock[0]["version"], clock[-1]["version"]],
                window_s=clock[-1]["learner_start"] - clock[0]["dispatch"],
                normal=normal, impaired=impaired, queue_screen_passed=normal["passed"] and impaired["passed"])


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
