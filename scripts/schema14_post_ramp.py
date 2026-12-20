"""AUDIT-04. Read the first ordinary paired EMA panel after two full-gain half-lives."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import schema14_progress_audit as audit
from schema14_progress_audit import MAIN, EVENT, ROWS, RAMP_END, read, require

REFERENCE = 30208
TARGET = RAMP_END + math.ceil(2 * 40_000_000 / ROWS)
POTIONS = "EVENT.THE_FUTURE_OF_POTIONS"
RANWID = "EVENT.RANWID_THE_ELDER"


def schedules(folder):
    versions = sorted(int(m[1]) for path in folder.glob("v*-192.json")
                      if (m := re.fullmatch(r"v([1-9][0-9]*)-192.json", path.name)))
    endpoint = next((v for v in versions if v >= TARGET), None)
    require(endpoint is not None, f"Waiting for a scheduled panel at or beyond v{TARGET}")
    return [v for v in versions if REFERENCE < v <= endpoint]


def event_choices(route, ancients):
    """First multi-option menu of each non-Ancient event in a visit. Preserve slot ties."""
    for act, section in route["acts"].items():
        for visit in section["visits"]:
            seen = set()
            for step in visit.get("steps", []):
                menu = route["menus"][step["menu"]]
                if menu["phase"] != "event_choice" or len(menu["options"]) < 2:
                    continue
                event = menu["event"]
                if event in seen or event in ancients or event == "EVENT.THE_ARCHITECT":
                    continue
                seen.add(event)
                p = step["p"]
                options = menu["options"]
                require(len(options) == len(p) and all(0 <= x <= 1 for x in p)
                        and abs(sum(p) - 1) < 1e-5 and 0 <= step["pick"] < len(p)
                        and p[step["pick"]] == max(p)
                        and all(x["kind"] == "choose_option" for x in options), "Bad greedy event")
                ids = tuple(o["id"] for o in options)
                key = (route["seed"], int(act), visit["floor"], event, ids)
                yield key, dict(slot=step["pick"], choice=ids[step["pick"]], tied=p.count(max(p)) > 1,
                                decisive=max(p) >= .99, spread=max(p)-min(p))


def event_summary(root, v, games):
    tag = f"v{v}-greedy"
    ancient = {a["id"] for a in read(root / f"ema-eval-{tag}.json")["ancients"]}
    require(len(ancient) == 8, "Unexpected Ancient roster")
    rows = {}
    for g in games:
        route = read(root / "ema-eval" / tag / "routes" / (g["seed"] + ".json"))
        require(route["receipt"] == g and route["checkpoint"] == tag and route["seed"] == g["seed"],
                "Event route mismatch")
        for key, entry in event_choices(route, ancient):
            require(key not in rows, "Duplicate visit")
            rows[key] = entry
    potion = [e for k, e in rows.items() if k[3] == POTIONS]
    ranwid = [e for k, e in rows.items() if k[3] == RANWID]
    return dict(menus=len(rows), at_least_99=sum(e["decisive"] for e in rows.values()),
                tied_top=sum(e["tied"] for e in rows.values()),
                potion_menus=len(potion), potion_first=sum(e["slot"] == 0 for e in potion),
                potion_tied=sum(e["tied"] for e in potion),
                potion_mean_spread=round(sum(e["spread"] for e in potion)/len(potion), 5) if potion else None,
                ranwid_menus=len(ranwid), ranwid_relic=sum(e["choice"].endswith(".RELIC") for e in ranwid)), rows


def event_comparison(left, right):
    counts = Counter()
    for k in left.keys() & right.keys():
        if len(k[-1]) != len(set(k[-1])):
            counts["overlapping_ids_excluded"] += 1
            continue
        counts["matched_labels"] += 1
        counts["changed_label"] += left[k]["choice"] != right[k]["choice"]
    return counts


def mass(v):
    require(v >= RAMP_END, "Coefficient still ramping")
    return round(1 - 2 ** (-(v - RAMP_END) * ROWS / 40_000_000), 6)


def evaluate(root, catalog):
    later = schedules(root / "paired-evals")
    end = later[-1]
    contract = audit.manifests(root / "train")
    superseded = []
    data = audit.training(root, end, contract, superseded=superseded)
    pool = {c["id"] for c in read(catalog) if c["color"] == "silent"}
    require(audit.DISCARD | audit.POISON_SKILL | {"TACTICIAN", "REFLEX", "BURST"} <= pool,
            "Missing reward identities")
    details, panels, resources, second, events, menus = {}, {}, {}, {}, {}, {}
    sequence = [v for v in audit.PANELS if v >= 28288] + later
    for v in sequence:
        doc, point = audit.panel(root, v, contract)
        metric = data[v - 1][0]
        require(doc["decisions"] == metric["decisions"] and doc["timestamp"] >= metric["timestamp"],
                "Inconsistent checkpoint branch")
        panels[v], details[v] = doc, point
        if v >= RAMP_END:
            point["full_coefficient_mass"] = mass(v)
        if v in (28288, 28836, 29696) or v >= REFERENCE:
            resources[v], second[v] = audit.resources(root, v, doc["greedy"])
            resources[v]["rewards"] = audit.reward_screen(root, v, doc["greedy"], pool)
        if v >= 29440:
            events[v], menus[v] = event_summary(root, v, doc["greedy"])
    contrasts = {}
    for before in (28288, 28836, REFERENCE):
        pair = {p: audit.paired_progress(panels[before][p], panels[end][p]) for p in ("greedy", "sampled")}
        pair["shared_second"] = audit.shared_second(second[before], second[end])
        contrasts[before] = pair
    left, right = EVENT - 512, end - 512
    return dict(endpoint=end, threshold=TARGET, first_full_input=RAMP_END,
                segment=audit.LIVE_RESTART, superseded=superseded, panels=details, comparisons=contrasts,
                resources=resources, ordinary_events=events,
                common_event_labels=event_comparison(menus[REFERENCE], menus[end]),
                fresh_windows=[audit.window(data, start, start + 512) for start in (left, right)],
                fresh_difference=[audit.fresh_contrast(data, left, right, 512, block) for block in (16, 32, 64)],
                fresh_stages=[audit.fresh_contrast(data, left, right, 512, 32, num, den) for num, den in (
                    ("last_pair_floor", "n"), ("act3_boss1_clear", "last_pair_floor"),
                    ("win", "act3_boss1_clear"), ("win", "last_pair_floor"))],
                slopes={key: audit.trend(panels, sequence, key) for key in ("win", "reached_a3_boss")},
                repeated=audit.repeated_results(panels, sequence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=MAIN)
    parser.add_argument("--catalog", type=Path, default=Path("artifacts/human-synergy-analysis/cards.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(evaluate(args.root, args.catalog), allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8", newline="\n")
    else:
        print(payload, end="")
