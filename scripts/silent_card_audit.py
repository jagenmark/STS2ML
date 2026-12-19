"""Read-only Silent A10 v0.114.0 reward screen. Output contains aggregates only.

Run at repository root with ascending EMA versions (e.g. 28288 28544 28836).
The private human input is the deduplicated HUM-01 cohort in 114.gz.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys

RUN = Path("artifacts/public-ppo-schema14-v114-main")
HUM = Path("artifacts/human-synergy-analysis/114.gz")
ROOMS = {"monster", "elite", "boss"}
DISCARD = {"CALCULATED_GAMBLE", "TOOLS_OF_THE_TRADE", "PREPARED", "ACROBATICS", "DAGGER_THROW"}
SHIV = {"BLADE_DANCE", "LEADING_STRIKE", "CLOAK_AND_DAGGER", "INFINITE_BLADES"}
POISON_SKILL = {"DEADLY_POISON", "BOUNCING_FLASK", "BUBBLE_BUBBLE"}
PAIRS = [
    ("TACTICIAN", DISCARD), ("REFLEX", DISCARD), ("ACROBATICS", DISCARD),
    ("TACTICIAN", {"TOOLS_OF_THE_TRADE"}), ("REFLEX", {"TOOLS_OF_THE_TRADE"}),
    ("ACCURACY", SHIV), ("PHANTOM_BLADES", SHIV), ("BLADE_DANCE", {"AFTERIMAGE"}),
    ("LEADING_STRIKE", {"AFTERIMAGE"}), ("BLADE_DANCE", {"ACCURACY"}),
    ("BURST", POISON_SKILL), ("BUBBLE_BUBBLE", {"SNAKEBITE"}),
    ("FAN_OF_KNIVES", {"LEADING_STRIKE"}), ("UNTOUCHABLE", {"PIERCING_WAIL"}),
    ("WELL_LAID_PLANS", {"PIERCING_WAIL", "CALCULATED_GAMBLE"}),
]


@dataclass(frozen=True)
class Offer:
    run: int
    card: str
    context: tuple
    picked: str | None
    prior: frozenset
    probability: float | None = None


def offers(run, choices, pool):
    """Track earlier qualifying reward picks without assuming current deck membership."""
    prior = set()
    for act, room, options, chosen in choices:
        names = {k for k, _, _ in options}
        if (room not in ROOMS or len(options) != 3 or len(names) != 3 or not names <= pool):
            continue
        if chosen is not None and chosen not in names:
            raise ValueError("Picked card is absent")
        for card, upgraded, probability in options:
            yield Offer(run, card, (act, room, upgraded), chosen, frozenset(prior), probability)
        if chosen is not None:
            prior.add(chosen)


def player_choices(game):
    for act, floors in enumerate(game["map_point_history"], 1):
        for floor in floors:
            if len(floor["rooms"]) != 1 or len(floor["player_stats"]) != 1:
                continue
            stats = floor["player_stats"][0]
            options = stats.get("card_choices", [])
            chosen = [o["card"]["id"] for o in options if o["was_picked"]]
            if len(chosen) > 1 or chosen != [c["id"] for c in stats.get("cards_gained", [])]:
                continue
            cards = [(o["card"]["id"].removeprefix("CARD."),
                      bool(o["card"].get("current_upgrade_level")), None) for o in options]
            yield act, floor["rooms"][0]["room_type"], cards, chosen[0][5:] if chosen else None


def human(path, pool):
    sys.path.insert(0, str(Path("scripts").resolve()))
    from human_decks import cohort
    seen, rows = set(), []
    with gzip.open(path) as source:
        for i, line in enumerate(source):
            game = json.loads(line)
            key = cohort(game, "v0.114.0")[0]
            if key in seen:
                raise ValueError("Duplicate human game")
            seen.add(key)
            rows.extend(offers(i, player_choices(game), pool))
    return len(seen), rows


def route_choices(route, counts):
    for act, section in sorted(route["acts"].items()):
        for visit in section["visits"]:
            for step in visit.get("steps", []):
                menu = route["menus"][step["menu"]]
                if menu["phase"] != "card_reward":
                    continue
                actions = menu["options"]
                choice = actions[step["pick"]]
                if choice["kind"] not in {"select_card_reward", "skip_card_reward",
                                           "choose_card_reward_alternative"}:
                    continue
                cards = [(o["id"].removeprefix("CARD."), bool(o.get("upgrades")), p)
                         for o, p in zip(actions, step["p"], strict=True)
                         if o["kind"] == "select_card_reward"]
                pick = choice["id"][5:] if choice["kind"] == "select_card_reward" else None
                for _ in range(step.get("count", 1)):
                    counts["menus", None] += 1
                    counts.update(("offered", k) for k, _, _ in cards)
                    if pick:
                        counts["picked", pick] += 1
                    if sorted(o["kind"] for o in actions) == ["select_card_reward"] * 3 + ["skip_card_reward"]:
                        yield int(act), visit.get("room", "").lower(), cards, pick


def panel(root, version, pool):
    tag = f"v{version}"
    report = json.loads((root / f"ema-eval-{tag}-greedy.json").read_bytes())
    expected = dict(checkpoint=tag, policy="greedy", weights="ema", panel="S14_EVAL", schema=14,
                    runtime="schema14-combat-v2", terminal_runs=192, seeds=192, host_errors=0, step_limits=0)
    if any(report[k] != v for k, v in expected.items()):
        raise ValueError("Invalid or incomplete greedy panel")
    totals = report["card_reward"]
    picks = {x["id"][5:]: [x["picked"], x["offered"]] for x in totals["all_cards"]}
    folder = root / "ema-eval" / f"{tag}-greedy" / "routes"
    counts, rows, losses = Counter(), [], set()
    for i in range(192):
        key = f"S14_EVAL_{i:07d}"
        route = json.loads((folder / f"{key}.json").read_bytes())
        if route["seed"] != key or route["checkpoint"] != f"{tag}-greedy":
            raise ValueError("Wrong route identity")
        receipt = route["receipt"]
        if receipt["seed"] != key or receipt["status"] != "terminal" or type(receipt["win"]) is not bool:
            raise ValueError("Invalid route result")
        if not receipt["win"]:
            losses.add(i)
        rows.extend(offers(i, route_choices(route, counts), pool))
    if len(losses) != 192 - report["strength"]["wins"]["count"]:
        raise ValueError("Route win count disagrees with greedy summary")
    computed = {k: [counts["picked", k], counts["offered", k]]
                for field, k in counts if field == "offered"}
    if counts["menus", None] != totals["decisions"] or computed != picks:
        raise ValueError("Route totals disagree with greedy summary")
    values = {x["id"][5:]: round(x["delta_v"], 4) for x in report["card_values"] if not x["upgrades"]}
    return picks, rows, values, losses


def contrast(players, model, losses, prior=None):
    if prior:
        players = [r for r in players if prior & r.prior]
        model = [r for r in model if prior & r.prior]
    stats = defaultdict(Counter)
    for r in players:
        stats[r.context].update([r.picked == r.card])
    shared = [r for r in model if stats[r.context].total() >= 10]
    skips = [r for r in model if r.picked is None]
    return dict(human=[sum(r.picked == r.card for r in players), len(players)],
                model=[sum(r.picked == r.card for r in model), len(model)],
                model_runs=len({r.run for r in model}), skip=len(skips),
                skip_runs=len({r.run for r in skips}), lost_skip_runs=len({r.run for r in skips} & losses),
                prob_pct=round(100 * sum(r.probability for r in model) / len(model), 3) if model else None,
                shared_n=len(shared),
                model_shared_picks=sum(r.picked == r.card for r in shared),
                human_expected=round(sum(stats[r.context][True] / stats[r.context].total() for r in shared), 1))


def by_card(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.card].append(r)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="+", type=int)
    args = parser.parse_args()
    if args.versions != sorted(set(args.versions)):
        parser.error("Use distinct ascending checkpoint versions")
    catalog = json.loads((HUM.parent / "cards.json").read_bytes())
    pool = {x["id"] for x in catalog if x["color"] == "silent"}
    n, players = human(HUM, pool)
    reference = by_card(players)
    result = dict(human_games=n, human_menus=len(players) // 3, versions={})
    for v in args.versions:
        picks, rows, values, losses = panel(RUN, v, pool)
        model = by_card(rows)
        cards = {k: dict(all=picks[k], value=values.get(k), **contrast(reference[k], model[k], losses))
                 for k in sorted(pool & picks.keys())}
        pairs = [dict(card=k, prior=sorted(prior), **contrast(reference[k], model[k], losses, prior))
                 for k, prior in PAIRS]
        probes = {"BURST": POISON_SKILL, "TACTICIAN": DISCARD, "REFLEX": DISCARD}
        skipped = {r.run for r in rows if r.picked is None and r.card in probes and probes[r.card] & r.prior}
        result["versions"][v] = dict(menus=len(rows) // 3, cards=cards, pairs=pairs,
                                     probe_skip_runs=len(skipped), probe_skip_losses=len(skipped & losses))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
