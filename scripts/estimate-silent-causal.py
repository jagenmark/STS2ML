"""Estimate reward effects from the local STS2.fun Silent A10 v0.111.0 snapshot."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from math import erfc, sqrt
from pathlib import Path

CACHE = Path("data/v0.111.0")
RARITIES = {"Common", "Uncommon", "Rare"}
ALTERED_CARD_REWARDS = {
    "DINGY_RUG",
    "DRIFTWOOD",
    "LASTING_CANDY",
    "PAELS_WING",
    "PRAYER_WHEEL",
    "PRISMATIC_GEM",
}
Z95 = 1.959963984540054


@dataclass
class Reward:
    run: str
    player: int
    win: bool
    items: frozenset[str]
    picked: str | None
    previously_acquired: frozenset[str] = frozenset()


def catalog(path, key):
    data = json.loads(path.read_bytes())
    if data["source_patch"] != "beta-v0.111":
        raise ValueError(f"Wrong catalog patch in {path}")
    return {entry["id"]: entry for entry in data[key] if entry["rarity"] in RARITIES}


def entity(game_id):
    return game_id.rsplit(".", 1)[-1]


def collect_rewards(path, cards, relics):
    card_groups = defaultdict(list)
    relic_groups = defaultdict(list)
    counts = Counter()
    seen = set()
    uploaders = set()
    with gzip.open(path, "rt", encoding="utf-8") as records:
        for line in records:
            run = json.loads(line)
            run_id = run["run_hash"]
            if (
                run_id in seen
                or run["build_id"] != "v0.111.0"
                or run["ascension"] != 10
                or len(run["players"]) != 1
                or run["players"][0]["character"] != "CHARACTER.SILENT"
                or run["game_mode"] != "standard"
                or run["modifiers"]
                or type(run["win"]) is not bool
            ):
                raise ValueError(f"Run {run_id} violates the input cohort")
            seen.add(run_id)
            counts["runs"] += 1
            counts["wins"] += run["win"]
            source = run["sts2_fun"]
            counts["flagged_abandoned_runs"] += source["was_abandoned"] is True
            player = source["player_id"]
            uploaders.add(player)
            win = run["win"]
            acquired = {"RING_OF_THE_SNAKE"}
            for act, floors in enumerate(run["map_point_history"], 1):
                for floor, logged in enumerate(floors, 1):
                    players = logged.get("player_stats", [])
                    if len(players) != 1:
                        continue
                    stats = players[0]
                    rooms = tuple(room["room_type"] for room in logged["rooms"])
                    card_choices = stats.get("card_choices", [])
                    relic_choices = stats.get("relic_choices", [])
                    next_relics = [
                        entity(choice["choice"]) for choice in relic_choices if choice["was_picked"]
                    ]
                    if rooms == ("monster",) and len(card_choices) == 3:
                        counts["three_choice_monster_rooms"] += 1
                        items = frozenset(entity(choice["card"]["id"]) for choice in card_choices)
                        picks = [
                            entity(choice["card"]["id"])
                            for choice in card_choices
                            if choice["was_picked"]
                        ]
                        if acquired & ALTERED_CARD_REWARDS:
                            counts["rooms_after_reward_rule_change"] += 1
                        elif len(items) == 3 and len(picks) <= 1 and items <= cards.keys():
                            rarities = tuple(sorted(cards[item]["rarity"] for item in items))
                            group = (act, floor, rarities)
                            card_groups[group].append(
                                Reward(run_id, player, win, items, picks[0] if picks else None)
                            )
                            counts["card_rewards"] += 1
                    if rooms in {("elite",), ("treasure",)} and len(relic_choices) == 1:
                        if len(next_relics) == 1 and next_relics[0] in relics:
                            item = next_relics[0]
                            if item not in acquired:
                                group = (act, floor, rooms[0], relics[item]["rarity"])
                                relic_groups[group].append(
                                    Reward(
                                        run_id,
                                        player,
                                        win,
                                        frozenset({item}),
                                        item,
                                        frozenset(acquired),
                                    )
                                )
                                counts["relic_rewards"] += 1
                    acquired.update(next_relics)
                    acquired.update(entity(item) for item in stats.get("bought_relics", []))
    return card_groups, relic_groups, {**counts, "uploaders": len(uploaders)}


def analyze(item, groups, *, estimate_iv=False):
    """Within-stratum contrasts, weighted by exposed × unexposed / group size."""
    eligible = []
    run_ids = set()
    exposed_players = set()
    n = exposed = picked = won_exposed = won_unexposed = 0
    weight = win_numerator = pick_numerator = 0.0

    for group in groups:
        rows = [row for row in group if item not in row.previously_acquired]
        treated = [row for row in rows if item in row.items]
        if not 0 < len(treated) < len(rows):
            continue
        treated_win = sum(row.win for row in treated)
        all_wins = sum(row.win for row in rows)
        taken = sum(row.picked == item for row in treated)
        prop = len(treated) / len(rows)
        eligible.append((rows, prop, all_wins / len(rows), taken / len(rows)))
        weight += len(treated) * (1 - prop)
        win_numerator += treated_win - prop * all_wins
        pick_numerator += taken * (1 - prop)
        n += len(rows)
        exposed += len(treated)
        picked += taken
        won_exposed += treated_win
        won_unexposed += all_wins - treated_win
        run_ids.update(row.run for row in rows)
        exposed_players.update(row.player for row in treated)

    coverage = {
        "observations": n,
        "runs": len(run_ids),
        "strata": len(eligible),
        "exposed": exposed,
        "not_exposed": n - exposed,
        "picked": picked,
        "wins_exposed": won_exposed,
        "wins_not_exposed": won_unexposed,
        "players_exposed": len(exposed_players),
    }
    if not eligible:
        return {**coverage, "players": 0, "effect": None, "iv": None}

    effect = win_numerator / weight
    first_stage = pick_numerator / weight
    scores = defaultdict(lambda: [0.0, 0.0])
    for rows, prop, mean_win, mean_pick in eligible:
        for row in rows:
            z = (item in row.items) - prop
            scores[row.player][0] += z * (row.win - mean_win - effect * z)
            scores[row.player][1] += z * ((row.picked == item) - mean_pick - first_stage * z)

    clusters = len(scores)
    residual_df = n - len(eligible) - 1
    result = {**coverage, "players": clusters, "effect": {"estimate_pp": 100 * effect}}
    if clusters < 2 or residual_df <= 0:
        return {**result, "iv": None}
    scale = (clusters / (clusters - 1)) * ((n - 1) / residual_df) / weight**2
    win_var = scale * sum(y * y for y, _ in scores.values())
    pick_var = scale * sum(d * d for _, d in scores.values())
    cov = scale * sum(y * d for y, d in scores.values())
    se = sqrt(win_var)
    result["effect"].update(
        {
            "se_pp": 100 * se,
            "ci95_pp": [100 * (effect - Z95 * se), 100 * (effect + Z95 * se)] if se else None,
            "p_value": erfc(abs(effect / se) / sqrt(2)) if se else None,
        }
    )
    result["iv"] = None
    if estimate_iv and picked:
        # Invert the clustered test of an offer effect on win - beta * pick.
        q = Z95**2
        a = first_stage**2 - q * pick_var
        b = -2 * (effect * first_stage - q * cov)
        c = effect**2 - q * win_var
        disc = b * b - 4 * a * c
        interval = None
        status = "unbounded" if a <= 0 else "empty"
        if a > 0 and disc >= 0:
            interval = [100 * (-b - sqrt(disc)) / (2 * a), 100 * (-b + sqrt(disc)) / (2 * a)]
            status = "bounded"
        result["iv"] = {
            "estimate_pp": 100 * effect / first_stage,
            "first_stage_pp": 100 * first_stage,
            "first_stage_f": first_stage**2 / pick_var if pick_var else None,
            "ar95_pp": interval,
            "ar95_status": status,
        }
    return result


def holm(entries):
    tested = [
        row["effect"]
        for row in entries
        if row["effect"] and row["effect"].get("p_value") is not None
    ]
    adjusted = 0.0
    for tests_left, result in zip(
        range(len(tested), 0, -1), sorted(tested, key=lambda effect: effect["p_value"]), strict=True
    ):
        adjusted = max(adjusted, min(1.0, tests_left * result["p_value"]))
        result["p_holm"] = adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-dir", type=Path, default=CACHE)
    args = parser.parse_args()
    patch = args.patch_dir
    runs = patch / "silent-a10/sts2-fun-runs.jsonl.gz"
    card_catalog = patch / "sts2.fun/cards-silent.json"
    relic_catalog = patch / "sts2.fun/relics.json"
    cards = catalog(card_catalog, "cards")
    relics = {
        key: row
        for key, row in catalog(relic_catalog, "relics").items()
        if row["character_pool"] in {"SILENT", "COLORLESS"}
    }
    card_groups, relic_groups, counts = collect_rewards(runs, cards, relics)
    card_estimates = [
        {
            "id": item,
            "name": card["name"],
            "rarity": card["rarity"],
            **analyze(
                item,
                (rows for key, rows in card_groups.items() if card["rarity"] in key[2]),
                estimate_iv=True,
            ),
        }
        for item, card in sorted(cards.items())
    ]
    relic_estimates = [
        {
            "id": item,
            "name": relic["name"],
            "rarity": relic["rarity"],
            **analyze(
                item, (rows for key, rows in relic_groups.items() if relic["rarity"] == key[3])
            ),
        }
        for item, relic in sorted(relics.items())
    ]
    holm(card_estimates)
    holm(relic_estimates)
    result = {
        "cohort": {
            "build_id": "v0.111.0",
            "character": "SILENT",
            "ascension": 10,
            "players": 1,
            "game_mode": "standard",
            "include_abandoned": True,
        },
        "source_url": "https://sts2.fun/static/sts2_public.db.zst",
        "method_reference": "https://www.emilkirkegaard.com/p/the-data-based-approach-to-winning",
        "inputs": [
            {
                "file": path.relative_to(patch).as_posix(),
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
            for path in (runs, card_catalog, relic_catalog)
        ],
        "counts": counts,
        "method": {
            "unit": "One logged reward on a floor in a run. Outcome is the recorded run win.",
            "cards": "Single monster room with 3 distinct known Silent reward cards and at most "
            "1 picked. Exclude offers after logged acquisition of a relic that adds, substitutes, "
            "sacrifices or rerolls card rewards. Match act, floor within act and rarity mix.",
            "card_reward_rule_relics_excluded": sorted(ALTERED_CARD_REWARDS),
            "relics": "Single elite or treasure room with one recorded picked Common, Uncommon "
            "or Rare relic. Match source, act, floor within act and rarity. Controls exclude "
            "runs with an earlier logged acquisition of the target relic.",
            "effect": "Within-stratum win-rate difference in percentage points with vs without "
            "the card offered or relic received. Weight each stratum by exposed * unexposed / total.",
            "iv": "Card offer effect divided by the corresponding effect on choosing the card. "
            "Interpretation as a pick effect requires that the offer affects wins through the "
            "target choice only. Replacing an alternative card can violate this assumption.",
            "uncertainty": "CR1 standard errors clustered by uploader, normal 95% intervals, "
            "Anderson–Rubin inversion for card IV, Holm adjustment separately for cards and relics.",
            "limits": "Exploratory estimates from a single upload snapshot. Logged reward source "
            "and catalog rarity approximate the random draw pool; unlocks, special reward rules "
            "and unlogged relic acquisitions can affect eligibility. Game effects can vary by deck.",
        },
        "cards": card_estimates,
        "relics": relic_estimates,
    }
    destination = patch / "silent-a10/sts2-fun-causal.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    print(f"{destination}: {counts}")


if __name__ == "__main__":
    main()
