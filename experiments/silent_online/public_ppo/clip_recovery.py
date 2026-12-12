"""REG-04. Read the two private trajectories and existing games, without a host."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from strategy_probe import offline_process

if __name__ == "__main__":
    offline_process()  # Single CPU thread, before importing NumPy.

import numpy as np

from clip_reference_cost import rows, single
from clip_start_report import check_design
from clip_strength_report import (MAIN, SOURCE_ID, START, digest, evaluation, read, require,
                                  training)
from policy_pilot import ROOT
import win_trend as trend


EVIDENCE = ROOT / "docs/evidence"
LAB = ROOT / "artifacts/clip-reference-v21618/strength1"
DRAWS, SEED = 20_000, 20570
ORIGINS = ("fresh", "seed", "encounter_replay")
LANES, HORIZON = 24, 1024
MID = 22016


def wins(games):
    flags = [e["win"] for e in games]
    return [len(flags), sum(flags)]


def check_lag(ms):
    for i, r in enumerate(ms):
        v = r["version"]
        require(r["behavior_version"] == v-1 and r["rollout_id"] == v and
                r["unique"] == LANES * HORIZON and r["optimizer_steps"] == 48 and
                r["ema_steps"] == (v+1)*48 and not r["segment_restore_resets"] and
                (i < 2 or r["behavior_sha"] == ms[i-2]["sha"]), f"Invalid lag at {v}")


def lane_state(boundary):
    return [(n, game["ep"] if game else None) for actor in boundary["actors"]
            for n, game in zip(actor["ordinal"], actor["lanes"], strict=True)]


def replay_draw(seed):
    draw = Random(seed).random()
    return "encounter_replay" if draw < .12 else "seed" if draw < .12 + .05 else "fresh"


def reconstruct(ms, events, start, end):
    """Rebuild each lane's clock from the ordinal and episode lengths, including both cuts."""
    require(len(start) == len(end) == LANES, "Wrong lane count")
    clocks = [-ep["steps"] if ep else 0 for _, ep in start]
    next_ids = [n-int(ep is not None) for n, ep in start]
    episodes = {k: {} for k in ORIGINS}
    decisions = [Counter() for _ in ms]
    first = ms[0]["version"]
    missing, open_fresh = [], []
    for e in events + [ep for _, ep in end if ep]:
        seed = e["seed"]
        index = int(seed.removeprefix("TIME1129_TRAIN_"))
        n, lane = divmod(index, LANES)
        require(seed == f"TIME1129_TRAIN_{index:07d}" and n == next_ids[lane], "Broken seed stream")
        next_ids[lane] += 1
        left = clocks[lane]
        right = clocks[lane] = left + e["steps"]
        kind = e.get("replay_kind", "fresh")
        require(kind in episodes and bool(e.get("replayed")) == (kind != "fresh")
                and e["source"].startswith("TIME1129_TRAIN_"), "Invalid source")
        if left < 0:
            old = start[lane][1]
            require(old["seed"] == seed and old["source"] == e["source"], "Changed carried game")
        elif replay_draw(seed) != kind:
            require(kind == "fresh", "Replay type changed")
            missing.append([first + left//HORIZON, replay_draw(seed)])
        require(0 < right <= len(ms)*HORIZON, "Length outside segment")
        if "status" in e:
            require(first + (right-1)//HORIZON == e["version"], "Wrong completion update")
            episodes[kind][seed] = (first + left//HORIZON, e)
        elif kind == "fresh":
            open_fresh.append(first + left//HORIZON)
        for t in range(max(left, 0)//HORIZON, (right-1)//HORIZON+1):
            decisions[t][kind] += min(right, (t+1)*HORIZON) - max(left, t*HORIZON)
    require(all(t == HORIZON*len(ms) for t in clocks) and next_ids == [n for n, _ in end],
            "Unreconciled lane tail")
    for r, counts in zip(ms, decisions, strict=True):
        for kind in ORIGINS:
            field = kind.removesuffix("_replay") + "_decision_fraction"
            require(abs(r[field]*r["unique"] - counts[kind]) < 1e-5, "Incorrect replay accounting")
    return episodes, dict(fallback_starts=missing, open_fresh_starts=open_fresh, reconciled_updates=len(ms))


def interval(before, after, block=32):
    return [100*x for x in trend.interval(before, after, block, DRAWS, SEED)]


def onset(intervals):
    """First window of the uninterrupted positive suffix. None if the last one fails."""
    last = max((i for i, (low, _) in enumerate(intervals, 1) if low <= 0), default=0)
    return last+1 if last < len(intervals) else None


def describe(ms, fresh):
    cells, r = trend.window(ms, fresh)
    extra = {key: r[key] for key in ("start", "end_exclusive", "counts", "caps", "maps_games_wins")}
    for key in ("seed_decision_fraction", "encounter_decision_fraction", "combat_entropy", "macro_entropy"):
        extra[key] = r["diagnostics"][key]["mean"]
    extra["win_pct"] = 100*r["win_rate"]
    parity = ms[0]["version"] % 2
    by_parity = [cells[i::2].sum(0) for i in (parity, 1-parity)]
    extra["win_pct_even_odd"] = [100*int(g[-1])/int(g[0]) for g in by_parity]
    return cells, extra


def timing(ms, games, reference):
    result, windows = {}, []
    ref_cells, ref = reference
    for i in range(0, len(ms), 128):
        part = ms[i:i+128]
        cells, r = describe(part, games)
        r["elapsed_s"] = part[-1]["learner_end"] - ms[0]["dispatch"]
        if len(part) == 128:
            r["block32_games_wins"] = cells.reshape(4, 32, -1).sum(1)[:, [0, -1]].tolist()
            r["delta95_pp"] = interval(ref_cells, cells)
            r["sensitivity16_pp"] = interval(ref_cells, cells, 16)
            r["sensitivity64_pp"] = interval(ref_cells, cells, 64)
        windows.append(r)
    require(len(windows) == 6 and "delta95_pp" not in windows[-1], "Different private duration")
    for key in ("delta95_pp", "sensitivity16_pp", "sensitivity64_pp"):
        result["onset_"+key] = onset([r[key] for r in windows[:5]])
    result["windows"] = windows
    last, summary = describe(ms[256:640], games)
    summary["delta95_pp"] = interval(ref_cells, last)
    summary["transition_pp"] = 100*np.array(trend.split_delta(ref_cells.sum(0), last.sum(0)))
    maps, old = summary["maps_games_wins"], ref["maps_games_wins"]
    require(maps.keys() == old.keys() and len(maps) == 2, "Changed starting maps")
    summary["delta_equal_map_pp"] = 50*sum(maps[k][1]/maps[k][0]-old[k][1]/old[k][0] for k in maps)
    return dict(result, late=summary, all_eligible=describe(ms, games)[1],
                mid_publication_s=ms[MID-START-1]["learner_end"] - ms[0]["dispatch"],
                first_combat_count=ms[0]["combat_decisions"])


def seed_audit(arms, prior):
    result = {}
    for kind in ORIGINS:
        a, b = [v[kind] for v in arms]
        shared = sorted(a.keys() & b.keys())
        require(shared, "No common seeds")
        key = dict(common=len(shared), same_source=sum(a[s]["source"] == b[s]["source"] for s in shared))
        if kind == "fresh":
            require(not (set(prior) & (a.keys() | b.keys())), "Fresh seed reused from main")
            require(all(a[s]["act1_name"] == b[s]["act1_name"] for s in shared), "Opening mismatch")
            offsets = [abs(a[s]["version"]-b[s]["version"]) for s in shared]
            key.update(common_wins=[sum(arm[s]["win"] for s in shared) for arm in (a, b)],
                       unique_games_wins=[wins(arm[s] for s in arm.keys()-set(shared)) for arm in (a, b)],
                       median_abs_update_gap=float(np.median(offsets)), max_abs_update_gap=max(offsets),
                       paired_by_window=[])
            for i in range(0, 640, 128):
                sample = [s for s in shared if all(START+i <= arm[s]["version"] < START+i+128
                                                  for arm in (a, b))]
                key["paired_by_window"].append([len(sample), *(sum(arm[s]["win"] for s in sample)
                                                              for arm in (a, b))])
        result[kind] = key
    return result


def histories(trial, pins):
    mm, me, proof = trend.logs(MAIN, 19374, START)
    history = read(EVIDENCE / "critic-timeline-v21618.json")["sources"]["sources"]
    require(proof["sources"] == [x for x in history if x["start"] >= 19374], "Changed main log")
    check_lag(mm)
    require([m["sha"] for m in mm[-2:]] == [trial["plan"]["source"][f"v{v}.npz"]
                                            for v in (START-1, START)], "Different final main pair")
    hm = [describe(mm[j:j+256], me)[1] for j in range(len(mm)-2048, len(mm), 256)]
    ref = describe(mm[-256:], me)
    history = dict(aligned_main=hm, pre_pause_32=ref[0].reshape(8, 32, -1).sum(1)[:, [0, -1]].tolist())
    # Check other segment starts after binding Smith, with complete 128-update flanks.
    cuts = [e["start"] for e in proof["sources"] if e["start"] > 19926]
    history["historical_restarts"] = {
        str(v): [wins(e for e in me if v+lo <= e["version"] < v+lo+128) for lo in (-128, 0)]
        for v in cuts if v+128 <= START and v-128 >= 19926}
    seed_pool = pins[START]["seed_replay_state"]
    protocol = read(MAIN / "protocol.json")
    require(digest(MAIN / "protocol.json") == trial["plan"]["source"]["protocol.json"]
            and seed_pool["runtime"] == [protocol["host"], protocol["runtime_sha256"]]
            and protocol["encounter_replay"]["fraction"] == .12 and protocol["seed_replay"]["fraction"] == .05
            and len(seed_pool["entries"]) == protocol["seed_replay"]["window"], "Replay state changed")
    initial = lane_state(pins[START])
    history["carried"] = dict(Counter(ep.get("replay_kind", "fresh") for _, ep in initial if ep))
    history["seed_pool_size"] = len(seed_pool["entries"])
    # The last main segment spans the entire reference. Repeat using start cohorts.
    prior = [e["seed"] for e in me]
    first = 21293
    path = single(MAIN, f"episodes-{first}-*.jsonl")
    orig, audit = reconstruct(mm[first-START:], rows(path), lane_state(pins[first]), initial)
    baseline = START-256
    history["main_audit"] = dict(audit, started=cohort(orig["fresh"], baseline, START, audit))
    long_ref = describe(mm[-1024:], me)[0]
    former = describe(mm[-2048:-1024], me)[0]
    arms, configurations = [], []
    for arm in "AB":
        data, shuffles, settings = training(LAB, arm, trial["plan"])
        require(all(v == trial[arm][k] for k, v in data.items()), "Private training receipts changed")
        configurations.append((shuffles[:trial["common_orders"]], settings))
        stop = data["endpoint"]["version"]
        folder = LAB / arm / "train"
        ms, games, proof = trend.logs(folder, START, stop)
        check_lag(ms)
        # Reconcile the entire clock including drain, then cut BEFORE analyzing wins.
        complete = rows(single(folder, "metrics-*.jsonl"))
        highest = START+len(complete)
        final = read(folder / f"boundary-{highest}.json")
        episodes, audit = reconstruct(complete, rows(single(folder, "episodes-*.jsonl")),
                                      initial, lane_state(final))
        eligible = {k: {s: e for s, (_, e) in pool.items() if e["version"] < stop}
                    for k, pool in episodes.items()}
        require(len(eligible["fresh"]) == len(games) and
                all(eligible["fresh"][e["seed"]] == e for e in games), "Fresh accounting differs")
        arms.append(eligible)
        private = timing(ms, games, ref)
        private["audit"] = dict(audit, drain=highest-stop, replay_counts=proof["excluded_replays"],
                                started=[cohort(episodes["fresh"], START+i, START+i+128, audit)
                                         for i in range(0, 640, 128)],
                                new_actors_first_window=cohort(episodes["fresh"], START+2, START+128, audit),
                                fresh_drain=wins(e for _, e in episodes["fresh"].values()
                                                 if e["version"] >= stop))
        private["vs_last1024_pp"] = {name: interval(long_ref, describe(part, games)[0])
                                     for name, part in (("first", ms[:128]), ("second", ms[128:256]),
                                                        ("late", ms[256:640]))}
        private["late_vs_former1024_pp"] = interval(former, describe(ms[256:640], games)[0])
        history[arm] = private
    require(configurations[0] == configurations[1], "Different training settings or permutations")
    history["seed_overlap"] = seed_audit(arms, prior)
    history["last_two_positive"] = all(history[k]["onset_delta95_pp"] in (1, 2, 3, 4) for k in "AB")
    return history


def cohort(episodes, lo, hi, audit):
    """Keep unresolved starts separate so a cut at the pause cannot silently remove them."""
    sample = [e for start, e in episodes.values() if lo <= start < hi]
    pending = sum(lo <= start < hi for start in audit["open_fresh_starts"])
    return dict(start=lo, completed_games_wins=wins(sample), pending=pending,
                spanning_end=sum(e["version"] >= hi for e in sample))


def smith(games):
    n = sum(r["choices"].get("rest_SMITH", 0) for r in games)
    other = sum(r["choices"].get("rest_HEAL", 0) for r in games)
    return [n, n+other]


def boss_index(row):
    result = {}
    for b in row["bosses"]:
        act, floor = b["key"]
        i = act if act < 3 else {15: 3, 16: 4}[floor]
        require(i not in result and 1 <= i <= 4, "Duplicate or unknown boss")
        result[i] = b
    require(not row["win"] or 4 in result, "Win missing final boss")
    return result


def paired_panel(old, new):
    pairs = list(zip(old, new, strict=True))
    require(all(x["seed"] == y["seed"] and x["act1_name"] == y["act1_name"] for x, y in pairs),
            "Different game assignments")
    stages = [np.sum([trend.counts(e) for e in games], axis=0) for games in (old, new)]
    resources = {}
    boss_pairs = [(boss_index(x), boss_index(y)) for x, y in pairs]
    for i in range(1, 5):
        common = [(a[i], b[i]) for a, b in boss_pairs if i in a and i in b]
        require(common and all(a["enemy"] == b["enemy"] for a, b in common), "Enemy differs for paired seed")
        resources[i] = dict(common=len(common), observed=[sum(i in j[k] for j in boss_pairs) for k in (0, 1)],
                            **{key: [sum(z[k][key] for z in common)/len(common) for k in (0, 1)]
                               for key in ("hp", "potions")})
    # Two distinct partitions. Floor reach is the original endpoint definition.
    partitions = {}
    for key, flags in (("floor", [tuple(trend.counts(e)[4] for e in p) for p in pairs]),
                       ("observed", [(4 in a, 4 in b) for a, b in boss_pairs])):
        groups = {}
        for tag, mask in (("both", (True, True)), ("only_start", (True, False)),
                          ("only_endpoint", (False, True)), ("neither", (False, False))):
            selected = [z for z, status in zip(pairs, flags, strict=True) if status == mask]
            gains = sum(b["win"] and not a["win"] for a, b in selected)
            losses = sum(a["win"] and not b["win"] for a, b in selected)
            groups[tag] = [len(selected), gains, losses]
        require(sum(g-l for _, g, l in groups.values()) == stages[1][-1]-stages[0][-1], "Unpaired wins")
        partitions[key] = groups
    same = [z for z in pairs if trend.counts(z[0]) == trend.counts(z[1])]
    result = dict(transition_pp=100*np.array(trend.split_delta(*stages)), shared_boss=resources,
                  final_entry=partitions, same_stage=dict(n=len(same), smith=[smith(g) for g in zip(*same)]),
                  by_map={name: [wins(e for e in g if e["act1_name"] == name) for g in (old, new)]
                          for name in sorted({e["act1_name"] for e in old})},
                  by_quarter=[[wins(g[i:i+1024]) for g in (old, new)] for i in range(0, len(old), 1024)])
    return result


def panel_audit(trial):
    base = read(EVIDENCE / "ppo-start-v21618.json")
    require(digest(EVIDENCE / "ppo-strength-v21618.json") == base["original_sha256"]
            and digest(LAB.parent / "manifest.json") == SOURCE_ID
            and digest(LAB / "plan.json") == trial["evaluation"]["plan"], "Unknown trial")
    check_design(base["design"], trial["evaluation"], trial["plan"])
    require(digest(LAB / "selected-start" / f"v{START}.npz") == trial["plan"]["source"][f"v{START}.npz"],
            "Changed initial weights")
    source = read(LAB.parent / "manifest.json")
    result, games = {}, {}
    for tag in ("start", "A", "B"):
        directory = "start-eval" if tag == "start" else "eval"
        cfg = base["design"] if tag == "start" else trial["evaluation"]
        summary = dict(endpoint=cfg["endpoints"][tag])
        panel = games[tag] = evaluation(LAB, tag, summary, cfg, source, directory=directory)
        require(all(base["panels"][tag][k] == v for k, v in summary.items()), "Changed evaluation")
        result[tag] = dict(counts=summary["counts"], smith=smith(panel))
        if tag != "start":
            result[tag].update(paired_panel(games["start"], panel))
    return result


def compact(data):
    if isinstance(data, dict):
        return {str(k): compact(v) for k, v in data.items()}
    if isinstance(data, (tuple, list, np.ndarray)):
        return [compact(x) for x in data]
    if isinstance(data, (float, np.floating)):
        return round(float(data), 6)
    return data


def report():
    from clip_recovery_menus import menu_audit
    trial = read(EVIDENCE / "ppo-strength-v21618.json")
    records = read(EVIDENCE / "resume-audit-v21618.json")["records"]
    require([rec["version"] for rec in records] == [18583, 19903, 20630, 21293, 21376, 21504, START],
            "Different historical menu panel")
    pins = {}
    for rec in records:
        v = rec["version"]
        if v >= 20630:
            path = MAIN / f"boundary-{v}.json"
            require(digest(path) == rec["marker"], "Changed main boundary")
            pins[v] = read(path)
    history = histories(trial, pins)
    return compact(dict(stages=trend.STAGES, seed=SEED, draws=DRAWS, history=history,
                        frozen=panel_audit(trial), menus=menu_audit(pins, records, trial, LAB)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="New compact JSON file, otherwise stdout")
    args = cli.parse_args()
    output = json.dumps(report(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as dest:
            print(output, file=dest)
    else:
        print(output)
