"""Audit greedy boss chains and completed Omarchy combat replays without a game host.

Pass --panels RUN_ROOT with --versions 28288 28544 28836. For a solver audit,
also pass --state OMARCHY_STATE --solver-version 25664. All output is aggregate.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def panel(root, version):
    name = f"v{version}"
    path = root / "paired-evals" / f"{name}-192.json"
    data = read(path if path.exists() else root / path.name)
    rows = data["greedy"]
    require(data["checkpoint"] == name and data["schema"] == 14 and data["weights"] == "ema"
            and data["act_list"] == "seeded" and data["menu_rules"] == "s14-fast18b-seeded-a10-v2"
            and data["games"] == len(rows) == 192, "Wrong greedy panel")
    for i, row in enumerate(rows):
        require(row["seed"] == f"S14_EVAL_{i:07d}" and row["status"] == "terminal"
                and not row["step_limit"] and type(row["win"]) is bool, "Invalid panel receipt")
    return rows


def boss_visits(root, version, rows):
    # A compact extract contains only boss visits in the same checked seed order.
    name = f"v{version}-greedy"
    routes = root / "ema-eval" / name / "routes"
    if not routes.exists():
        return read(root / f"boss-v{version}.json")
    result = []
    for row in rows:
        doc = read(routes / (row["seed"] + ".json"))
        require(doc["receipt"] == row and doc["checkpoint"] == name, "Route mismatch")
        visits = doc["acts"].get("3", {}).get("visits", [])
        result.append([visit for visit in visits if visit.get("room") == "Boss"])
    return result


def chains(rows, visits):
    grouped, second = defaultdict(list), {}
    deaths = Counter()
    for i, (row, visits_i) in enumerate(zip(rows, visits, strict=True)):
        require((row["reached_a3_boss"] or not row["act3_boss1_clear"])
                and len(visits_i) == int(row["reached_a3_boss"]) + int(row["act3_boss1_clear"])
                and all(len(v["fights"]) == 1 for v in visits_i), "Boss visits mismatch")
        require(len(visits_i) == 2 or not row["win"], "Win without both bosses")
        if not visits_i:
            continue
        a = visits_i[0]["fights"][0]
        require((a["end_hp"] > 0) == row["act3_boss1_clear"], "Boss one result mismatch")
        if not row["win"]:
            deaths[visits_i[-1]["fights"][0]["name"]] += 1
        if len(visits_i) != 2:
            continue
        b = visits_i[1]["fights"][0]
        bridge = visits_i[0]["next"]
        require((b["end_hp"] > 0) == row["win"] and
                bridge["potions"] == visits_i[1]["inventory"][0]["potions"], "Boss two mismatch")
        cost = a["start_hp"] - a["end_hp"]
        hp, belt = b["start_hp"], len(bridge["potions"])
        half = "at_least_half" if 2 * hp >= bridge["max_hp"] else "below_half"
        inventory = "nonempty" if belt else "empty"
        order = a["name"] + " -> " + b["name"]
        result = dict(win=row["win"], first_hp=a["start_hp"], cost=cost, second_hp=hp,
                      belt=belt, order=order)
        second[i] = result
        for key in ("all", "cost_ge25" if cost >= 25 else "cost_lt25", half, inventory,
                    half + "_" + inventory, order, "second_" + b["name"], "won" if row["win"] else "lost"):
            grouped[key].append(result)
    stats = {}
    for key, games in grouped.items():
        stats[key] = dict(n=len(games), wins=sum(g["win"] for g in games),
                          **{k: median(g[k] for g in games) for k in ("first_hp", "cost", "second_hp", "belt")})
    return dict(deaths=deaths, second=stats), second


def changed(left, right):
    shared = left.keys() & right.keys()
    counts = Counter(shared=len(shared))
    for i in shared:
        a, b = left[i], right[i]
        require(a["order"] == b["order"], "Boss order changed between checkpoints")
        if a["win"] == b["win"]:
            continue
        counts["gained" if b["win"] else "lost"] += 1
        winner, loser = (a, b) if a["win"] else (b, a)
        for key in ("first_hp", "cost", "second_hp", "belt"):
            direction = "higher" if winner[key] > loser[key] else "lower" if winner[key] < loser[key] else "tied"
            counts[key + "_" + direction] += 1
    return counts


def outcomes(state, report, version, rows, track):
    identity = {k: report[k] for k in ("anchor_sha256", "k", "protocol_version", "rules", "mix", "gap_sha256")}
    tag = digest([identity, report["ema_sha256"], track, digest(rows)])
    data = read(state / f"progress-v{version}-{track}-{tag}.json")
    result, skipped = data["results"], data["skipped_openings"]
    require(data["sha256"] == digest([result, skipped] if skipped else result), "Bad progress digest")
    seen = set()
    for row in rows:
        cap = row["start"]
        key = digest(cap)
        require(key not in seen and cap["id"] == f"S14_EVAL_{row['index']:07d}"
                and row["act_floor"] == cap["loc"][1], "Invalid opening")
        seen.add(key)
        if key in skipped:
            continue
        prefix = f"{key}/{row['index']}/{row['act_floor']}/"
        greedy, solver = result[prefix + "greedy/0"], result[prefix + "solver/0"]
        sampled = [result[prefix + f"sampled/{i}"] for i in range(1, report["k"] + 1)]
        if track == "fresh":
            require(greedy is False and row["greedy_alive"] is False
                    and all(type(v) is bool for v in [solver, *sampled]), "Invalid loss results")
        else:
            require(all(type(v) is int and v >= 0 for v in [greedy, solver, *sampled])
                    and greedy == row["greedy_end_hp"] > 0, "Invalid survivor results")
        yield row, solver, sampled
    require(skipped.keys() <= seen, "Unknown skipped opening")


def costly_wins(directory, panel_rows):
    wins = []
    for i, row in enumerate(panel_rows):
        obj = read(directory / (row["seed"] + ".json"))
        receipt = obj["row"]
        require(obj["sha"] == digest(receipt) and receipt["seed"] == row["seed"], "Bad HP receipt")
        for entry in receipt["wins"]:
            start = entry["start"]
            require(entry["index"] == i and start["id"] == row["seed"] and entry["hp_loss"] >= 25
                    and start["hp"] - entry["greedy_end_hp"] == entry["hp_loss"], "Bad HP loss")
            wins.append(entry)

    def rank(entry):
        start = entry["start"]
        act, floor = start["loc"]
        room = start["room"]
        priority = 0 if room == "Elite" or (room == "Boss" and act <= 2) else 1 if room == "Monster" else 2
        return -entry["hp_loss"], priority, start["id"], act, floor

    return sorted(wins, key=rank)


def solver_audit(state, version, rows):
    report = read(state / f"recommendation-v{version}.json")
    staging = state / "staging"
    fresh = read(staging / "openings" / f"v{version}-greedy.json")
    require(report["version"] == version and report["k"] == 5 and fresh["checkpoint"] == f"v{version}"
            and fresh["policy"] == "greedy" and fresh["ema_sha256"] == report["ema_sha256"]
            and digest(fresh) == report["fresh_sha256"], "Mismatched solver report")
    hp = costly_wins(staging / f"hp-v{version}-{report['ema_sha256']}-{report['protocol_version']}", rows)
    require(digest(hp[:40]) == report["hp_bleed_sha256"], "HP panel mismatch")
    prior = {w["index"]: w["start"] for w in hp if w["start"]["loc"] == [3, 15]}
    survivors = list(outcomes(state, report, version, hp[:40], "hp_bleed"))
    hp_cost = dict(n=len(survivors), distinct=len({r["index"] for r, _, _ in survivors}),
                   solver_difference=sum(s - r["greedy_end_hp"] for r, s, _ in survivors),
                   sampled_best_difference=sum(max(a) - r["greedy_end_hp"] for r, _, a in survivors),
                   solver_deaths=sum(s == 0 for _, s, _ in survivors))
    groups = defaultdict(list)
    openings = fresh["openings"]
    drift = fresh["outcome_drift"]
    require(len({x["index"] for x in openings}) == len(openings) and
            {x["start"]["id"] for x in openings}.isdisjoint(drift) and
            {x["start"]["id"] for x in openings} | set(drift) <= {r["seed"] for r in rows if not r["win"]},
            "Mismatched panel losses")
    for r, solver, samples in outcomes(state, report, version, openings, "fresh"):
        i, s = r["index"], r["start"]
        require(s["loc"] == [rows[i]["act"], rows[i]["act_floor"]], "Wrong loss floor")
        phase = f"A{s['loc'][0]} {s['room']}"
        half = "at_least_half" if 2 * s["hp"] >= s["maxhp"] else "below_half"
        if phase == "A3 Boss":
            phase += " 2" if rows[i]["act3_boss1_clear"] else " 1"
        tags = ["all", phase, r["encounter"], half, r["encounter"] + "_" + half]
        if not r["step_delta"]:
            tags.append("exact_steps")
        if phase == "A3 Boss 2":
            tags.extend((phase + "_" + half, phase + ("_cost_ge25" if i in prior else "_no_cost_tag")))
            if i in prior:
                prefix = prior[i]["commands"]
                require(s["commands"][:len(prefix)] == prefix, "Unmatched earlier boss")
        for tag in tags:
            groups[tag].append((solver, sum(samples), s["hp"], s["potions"]))
    stats = {}
    for key, cases in groups.items():
        tally = Counter("both" if s and n else "solver_only" if s else "sampled_only" if n else "neither"
                        for s, n, _, _ in cases)
        stats[key] = dict(n=len(cases), **tally, sampled_wins=sum(x[1] for x in cases),
                          median_hp=median(x[2] for x in cases), empty_belt=sum(x[3] == 0 for x in cases))
    require(stats["all"]["n"] == sum(x["n"] for x in report["fresh"].values()), "Missing outcomes")
    return dict(openings=len(openings), drift=len(drift), cases=stats, hp_cost=hp_cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--versions", type=int, nargs="+", required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--solver-version", type=int)
    args = parser.parse_args()
    if bool(args.state) != bool(args.solver_version):
        parser.error("Provide --state and --solver-version together")
    results, previous = {}, {}
    for v in sorted(set(args.versions)):
        rows = panel(args.panels, v)
        stats, second = chains(rows, boss_visits(args.panels, v, rows))
        summary = read(args.panels / f"ema-eval-v{v}-greedy.json")
        deaths = Counter()
        for encounter in summary["encounters"]:
            if encounter["act"] == 3 and encounter["room_type"] == "Boss":
                deaths[encounter["name"]] += encounter["deaths"]
        require(summary["checkpoint"] == f"v{v}" and summary["policy"] == "greedy"
                and not summary["step_limits"] and not summary["host_errors"]
                and stats["deaths"] == deaths, "Boss results mismatch")
        stats["paired"] = {old: changed(data, second) for old, data in previous.items()}
        previous[v] = second
        results[v] = stats
    if args.state:
        v = args.solver_version
        results.setdefault(v, {})["solver"] = solver_audit(args.state, v, panel(args.panels, v))
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
