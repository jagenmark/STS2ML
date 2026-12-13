"""Reconcile private RL-01 actor logs with completed PPO updates."""

from collections import Counter, defaultdict
import json
import math

from pipeline_state import LANES


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def audit(lanes, metric, allocation):
    if sorted(row["lane"] for row in lanes) != list(range(LANES)):
        raise ValueError("Missing or repeated global lane")
    counts = defaultdict(Counter)
    for row in lanes:
        if row["reserved"] != (row["lane"] in allocation.reserved):
            raise ValueError("Reservation changed")
        if sum(o["decisions"] for o in row["origins"].values()) != metric["horizon"]:
            raise ValueError("Incomplete lane")
        draws, resets = row["draws"], row["resets"]
        if (sum(draws.values()) != sum(resets.values())
                or draws.get("empty", 0) != resets.get("fallback", 0)
                or (not row["reserved"] and draws)
                or (allocation.selection == "uniform" and set(draws) - {"empty", "uniform"})):
            raise ValueError("Unexplained reset, restore failure or selection change")
        for origin, entry in row["origins"].items():
            if origin not in ("fresh", "seed", "encounter"):
                raise ValueError("Unexpected episode origin")
            n = entry["decisions"]
            if (any(type(value) is not int or value < 0 for value in entry.values())
                    or not entry.get("macro_choice", 0) <= entry.get("macro", 0) <= n
                    or entry.get("inherited", 0) > n):
                raise ValueError("Invalid macro or inherited exposure")
            counts[origin].update(entry)
    if metric["unique"] != LANES * metric["horizon"] or metric["macro_decisions"] != sum(
            c["macro"] for c in counts.values()):
        raise ValueError("Decision accounting mismatch")
    for origin in ("fresh", "seed", "encounter"):
        for key, column, total in (("decision", "decisions", "unique"),
                                   ("macro_decision", "macro", "macro_decisions")):
            fraction = metric[f"{origin}_{key}_fraction"]
            if metric[total] and not math.isclose(counts[origin][column] / metric[total], fraction, abs_tol=1e-8):
                raise ValueError("Learner and actor exposure differ")


def summarize(lanes, seconds):
    by_origin = {name: Counter(decisions=0, macro=0, macro_choice=0, inherited=0)
                 for name in ("fresh", "seed", "encounter")}
    draws, resets = Counter(), Counter()
    enemies = defaultdict(Counter)
    reserved = dedicated = 0
    for lane in lanes:
        draws.update(lane["draws"])
        resets.update(lane["resets"])
        for name, entry in lane["origins"].items():
            by_origin[name].update(entry)
            if lane["reserved"]:
                reserved += entry["decisions"]
                if name == "encounter":
                    dedicated += entry["decisions"] - entry.get("inherited", 0)
        for f in lane["fights"]:
            key = tuple(f[k] for k in ("origin", "act", "room", "boss", "enemy"))
            c = enemies[key]
            if f["partial"] or f["result"] == "unknown":
                c["unscored"] += 1
                continue
            c[f["result"]] += 1
            if f["hp_loss"] is not None:
                c["hp_loss"] += f["hp_loss"]
                c["hp_count"] += 1
            c["steps"] += f["steps"]
            if (p := f["prior"]) is not None:
                c["forecasts"] += 1
                c["expected"] += p
                c["observed"] += int(f["result"] == "survived")
                c["squared"] += (p - int(f["result"] == "survived")) ** 2

    outcomes = []
    for (origin, act, room, boss, enemy), c in sorted(enemies.items(), key=lambda pair: str(pair[0])):
        n = c["died"] + c["survived"]
        forecasts = c["forecasts"]
        outcomes.append(dict(origin=origin, act=act, room=room, boss=boss, enemy=enemy,
                             n=n, survived=c["survived"], died=c["died"], unscored=c["unscored"],
                             survival=ratio(c["survived"], n), hp_count=c["hp_count"],
                             mean_hp_loss=ratio(c["hp_loss"], c["hp_count"]),
                             mean_steps=ratio(c["steps"], n), forecasts=forecasts,
                             predicted=ratio(c["expected"], forecasts), observed=ratio(c["observed"], forecasts),
                             brier=ratio(c["squared"], forecasts)))
    total = sum(c["decisions"] for c in by_origin.values())
    macro = sum(c["macro"] for c in by_origin.values())
    fresh, seed = by_origin["fresh"], by_origin["seed"]
    for entry in by_origin.values():
        entry["combat"] = entry["decisions"] - entry["macro"]
        entry["share"] = ratio(entry["decisions"], total)
    return dict(decisions=total, seconds=seconds, decisions_per_second=total / seconds,
                origins=by_origin, draws=draws, resets=resets, enemies=outcomes,
                reserved=reserved, dedicated=dedicated, utilization=ratio(dedicated, reserved),
                encounter_share=by_origin["encounter"]["share"],
                macro=macro, full_run_macro=fresh["macro"] + seed["macro"],
                fresh_macro=fresh["macro"], fresh_macro_choice=fresh["macro_choice"])


def refresh_summary(metrics):
    """Pool per-update RMS over the rows each critic actually uses."""
    def pooled(field, combat):
        squares = count = 0
        for row in metrics:
            n = row["unique"] - (row["macro_decisions"] if combat else 0)
            if n:
                rms = row["critic_refresh"][field]
                if not math.isfinite(rms) or rms < 0:
                    raise ValueError("Invalid critic refresh RMS")
                squares += n * rms ** 2
                count += n
        return math.sqrt(squares / count) if count else None

    return dict(anchors=sum(m["critic_refresh"]["anchors"] for m in metrics),
                nonterminal_cuts=sum(m["nonterminal_cuts"] for m in metrics),
                value_rms=pooled("value_rms", False), continuation_rms=pooled("continuation_rms", True))


def read_arm(folder, allocation, start, updates, warmup=2):
    metrics_file, = folder.glob("metrics-*.jsonl")
    metrics = rows(metrics_file)
    expected = list(range(start, start + updates))
    if [m["rollout_id"] for m in metrics] != expected or not 0 < warmup < updates:
        raise ValueError("Require one complete segment and a nonempty measurement period")
    batches = defaultdict(list)
    for path in folder.glob("combat_practice-*.jsonl"):
        for actor in rows(path):
            batches[actor["rollout"]].extend(actor["lanes"])
    if sorted(batches) != expected:
        raise ValueError("Unmatched actor rollouts")
    for metric in metrics:
        if any(metric[k] for k in ("replay_save_capture_failures", "replay_save_restore_failures",
                                   "segment_restore_resets")):
            raise ValueError("Replay or restore failed")
        if not (metric["learner_fast_packed"] and metric["horizon"] == metric["minibatch"] == 1024
                and metric["learning_rate"] == .00005 and metric["gamma"] == 1.
                and metric["gae_lambda"] == .95 and metric["unique"] == 24576):
            raise ValueError("Unexpected trial protocol")
        audit(batches[metric["rollout_id"]], metric, allocation)
    episodes, = folder.glob("episodes-*.jsonl")
    if any(e["status"] == "host_error" for e in rows(episodes)):
        raise ValueError("Host interrupted a trial episode")
    measured = [lane for version in expected[warmup:] for lane in batches[version]]
    seconds = metrics[-1]["seconds"] - metrics[warmup - 1]["seconds"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid measurement clock")
    arm = summarize(measured, seconds)
    if any("critic_refresh" in m for m in metrics):
        if not all(m.get("critic_refresh", {}).get("mode") == "local" for m in metrics):
            raise ValueError("Inconsistent critic refresh")
        arm["critic_refresh"] = refresh_summary(metrics[warmup:])
    return arm


def compare(control, candidate, phase):
    if phase not in ("volume", "selection") or control["decisions"] != candidate["decisions"]:
        raise ValueError("Require paired decision budgets")
    losses = {}
    for key in ("macro", "full_run_macro", "fresh_macro", "fresh_macro_choice"):
        a, b = control[key], candidate[key]
        losses[key] = dict(rows=a - b, fraction=ratio(a - b, a),
                           per_second=a / control["seconds"] - b / candidate["seconds"])
    delta = candidate["encounter_share"] - control["encounter_share"]
    speed = candidate["decisions_per_second"] / control["decisions_per_second"]
    guard = losses["fresh_macro"]["fraction"]
    enough = guard is not None and guard <= .15 and speed >= .9
    if phase == "volume":
        enough &= delta >= .05
    else:
        enough &= abs(delta) <= .01 and candidate["draws"].get("weighted", 0) > 0
    return dict(phase=phase, control=control, candidate=candidate, macro_lost=losses,
                encounter_change_pp=delta * 100, relative_speed=speed,
                exposure_gate="pass" if enough else "hold", strength="unmeasured")
