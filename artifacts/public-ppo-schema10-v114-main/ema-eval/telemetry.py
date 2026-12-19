"""Summaries of the EMA panel's observed route and decisions."""

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from math import isfinite
from statistics import StatisticsError, correlation, mean


ACTS = (1, 2, 3)
CALIBRATION_POINTS = {1: "act1_mid", 2: "act2_start"}
ROOMS = {"Monster": "Hallway", "Elite": "Elite", "Boss": "Boss"}
HP_BOUNDARIES = (25, 40, 55, 70, 85, 95)
# v0.114 exports the Ancient room as Event. Use the model IDs for saved runs.
ANCIENT_IDS = frozenset(f"EVENT.{name}" for name in (
    "NEOW", "DARV", "NONUPEIPE", "OROBAS", "PAEL", "TANX", "TEZCATARA", "VAKUU",
))


def is_ancient(ident, room):
    return room == "Ancient" or ident in ANCIENT_IDS


def average(values):
    values = list(values)
    return round(mean(values), 5) if values else None


def percentage(count, total):
    return round(100 * count / total, 5) if total else None


def hp_bins(visits):
    bins = [Counter() for _ in range(len(HP_BOUNDARIES) + 1)]
    visits_per_bin = Counter()
    for visit in visits:
        if visit.get("hp") is None or not visit.get("max_hp"):
            continue
        index = bisect_right(HP_BOUNDARIES, 100 * visit["hp"] / visit["max_hp"])
        visits_per_bin[index] += 1
        bins[index].update(kind.lower() for kind in visit["completed"])
    bounds = (0, *HP_BOUNDARIES, 100)
    rows = []
    for index, counts in enumerate(bins):
        total = visits_per_bin[index]
        def share(n):
            return dict(count=n, pct=percentage(n, total))

        special = {key: share(n) for key, n in sorted(counts.items()) if key not in ("smith", "heal")}
        rows.append(dict(min_pct=bounds[index], max_pct=bounds[index + 1], decisions=total,
                         smith=share(counts["smith"]), heal=share(counts["heal"]), special=special,
                         other=share(sum(v["count"] for v in special.values()))))
    return rows


def shop_details(traces):
    visits = [visit for trace in traces for visit in trace.shop_visits.values()]
    exits = [visit["exit_gold"] for visit in visits if "exit_gold" in visit]
    with_gold = sum(gold >= 150 for gold in exits)
    entry_gold = defaultdict(list)
    for visit in visits:
        entry_gold[visit["act"]].append(visit["entry_gold"])
    return dict(
        avg_first_shop_floor=average(next(iter(trace.shop_visits.values()))["run_floor"]
                                     for trace in traces if trace.shop_visits),
        avg_entry_gold=average(visit["entry_gold"] for visit in visits),
        entry_gold_by_act={str(act): dict(visits=len(entry_gold[act]), avg_gold=average(entry_gold[act]))
                           for act in ACTS},
        exit_with_150_gold=dict(count=with_gold, exits=len(exits), pct=percentage(with_gold, len(exits))),
    )


def combat_and_route(traces):
    by_room = defaultdict(list)
    bosses = defaultdict(list)
    for trace in traces:
        elites = Counter()
        reached = set()
        for fight in trace.encounters:
            act, room = fight["act"], fight["room_type"]
            by_room[room].append(fight)
            if room == "Elite":
                elites[act] += 1
            elif room == "Boss" and act not in reached:
                bosses[act].append((fight, elites[act]))
                reached.add(act)
    combat = {}
    for room, label in ROOMS.items():
        fights = by_room[room]
        turns = sum(fight.get("end_turns", 0) for fight in fights)
        combat[label] = dict(
            fights=len(fights),
            avg_rounds=average(fight["rounds"] for fight in fights if fight.get("rounds")),
            energy_turns=turns,
            avg_unused_energy=(round(sum(fight.get("unused_energy", 0) for fight in fights) / turns, 5)
                               if turns else None),
        )
    route = {}
    boss_hp = {}
    for act in ACTS:
        reached = bosses[act]
        route[str(act)] = dict(
            runs_reached_boss=len(reached), avg_elites=average(elites for _, elites in reached),
            avg_boss_deck_size=average(fight["deck_size"] for fight, _ in reached if "deck_size" in fight),
        )
        boss_hp[str(act)] = average(fight["start_hp"] for fight, _ in reached)
    return dict(by_room=combat, boss_entry_hp=boss_hp), dict(by_act=route)


def potion_behavior(traces):
    cells = defaultdict(Counter)
    items = defaultdict(Counter)
    labels = {}
    held = defaultdict(list)
    turns = defaultdict(list)
    discarded = Counter()
    for trace in traces:
        for fight in trace.encounters:
            cells[fight["act"], fight["room_type"]]["fights"] += 1
        for action in trace.potion_actions:
            ident, kind = action["id"], action["kind"]
            labels[ident] = action["name"]
            items[ident][kind] += 1
            if kind == "discarded":
                discarded[action["context"]] += 1
            if kind == "used":
                if action.get("rooms_held") is not None:
                    held[ident].append(action["rooms_held"])
                if action.get("turn") is not None:
                    turns[ident].append(action["turn"])
                if action.get("combat"):
                    cells[action["act"], action["room_type"]]["used"] += 1
    by_act_room = {}
    for act in ACTS:
        by_act_room[str(act)] = {}
        for room, label in ROOMS.items():
            counts = cells[act, room]
            fights, used = counts["fights"], counts["used"]
            by_act_room[str(act)][label] = dict(
                fights=fights, used=used, avg_used=round(used / fights, 5) if fights else None)
    return dict(
        by_act_room=by_act_room,
        discarded=dict(total=discarded.total(), by_context=dict(sorted(discarded.items()))),
        items=[dict(id=ident, name=labels[ident], obtained=counts["obtained"], used=counts["used"],
                    discarded=counts["discarded"], avg_rooms_held=average(held[ident]),
                    avg_turn=average(turns[ident]))
               for ident, counts in sorted(items.items())],
    )


def event_summary(traces, ancient):
    grouped = defaultdict(list)
    for trace in traces:
        for visit in trace.event_visits.values():
            if visit["ancient"] == ancient:
                grouped[visit["id"]].append(visit)
    rows = []
    for ident, visits in sorted(grouped.items()):
        offered = Counter(key for visit in visits for key in visit["offered"])
        chosen = Counter(key for visit in visits for key in visit["chosen"])
        options = {key: name for visit in visits for key, name in visit["options"].items()}
        rolls = [visit["roll_delta_v"] for visit in visits if "roll_delta_v" in visit]
        deltas = defaultdict(list)
        for visit in visits:
            for key, value in visit.get("option_deltas", ()):
                deltas[key].append(value)
        rows.append(dict(
            id=ident, name=visits[0]["name"], acts=sorted({visit["act"] for visit in visits}),
            encounters=len(visits), roll_delta_v=average(rolls), roll_delta_n=len(rolls),
            options=[dict(id=key, name=name, offered=offered[key], chosen=chosen[key],
                          delta_v=average(deltas[key]), delta_n=len(deltas[key]),
                          pct=percentage(chosen[key], offered[key] if ancient else len(visits)))
                     for key, name in sorted(options.items())],
        ))
    return rows


def average_ranks(values):
    ranks = [0.0] * len(values)
    ranked = sorted(enumerate(values), key=lambda pair: pair[1])
    start = 1
    for _, tied in groupby(ranked, key=lambda pair: pair[1]):
        group = list(tied)
        end = start + len(group) - 1
        for index, _ in group:
            ranks[index] = (start + end) / 2
        start = end + 1
    return ranks


def value_calibration(results):
    terminal = [(row, trace.calibration_values) for row, trace in results if row["status"] == "terminal"]
    calibration = {}
    for act, point in CALIBRATION_POINTS.items():
        scored = [(values[point], row) for row, values in terminal
                  if point in values and isfinite(values[point])]
        scored.sort(key=lambda pair: (pair[0], pair[1]["seed"]))
        ranks = average_ranks([value for value, _ in scored])
        try:
            rho = round(correlation(ranks,
                                    average_ranks([row["floor"] for _, row in scored])), 5)
        except StatisticsError:
            rho = None

        # Macro values predict returns, not probabilities. Midranks give tied
        # win/loss pairs half credit in the Mann-Whitney form of ROC-AUC.
        auc = None
        if all(row.get("win") is not None for _, row in scored):
            win_ranks = [rank for rank, (_, row) in zip(ranks, scored) if row["win"]]
            wins = len(win_ranks)
            losses = len(scored) - wins
            if wins and losses:
                auc = (sum(win_ranks) - wins * (wins + 1) / 2) / (wins * losses)

        count, prefix = (4, "Q") if len(scored) >= 40 else (3, "T")
        size, remainder = divmod(len(scored), count)
        buckets, start = [], 0
        for index in range(min(count, len(scored))):
            length = size + (index < remainder)
            group = scored[start:start + length]
            outcomes = [row.get("win") for _, row in group]
            buckets.append({
                "bucket": f"{prefix}{index + 1}",
                "runs": length,
                "mean_v_macro": average(value for value, _ in group),
                "mean_final_floor": average(row["floor"] for _, row in group),
                "win_pct": percentage(sum(outcomes), length) if None not in outcomes else None,
                f"act{act}_clear_pct": percentage(sum(row[f"a{act}"] for _, row in group), length),
                "act3_boss_pct": percentage(sum(row.get("reached_a3_boss", False) for _, row in group), length),
            })
            start += length
        calibration[point] = dict(runs=len(scored), spearman_rho=rho, win_auc=auc,
                                  win_rank_biserial=None if auc is None else 2 * auc - 1,
                                  buckets=buckets)
    return calibration


def summarize_telemetry(results):
    traces = [trace for _, trace in results]
    combat, route = combat_and_route(traces)
    return dict(
        potions=potion_behavior(traces), combat_profile=combat, route=route,
        ancients=event_summary(traces, ancient=True), events=event_summary(traces, ancient=False),
        value_calibration=value_calibration(results),
    )
