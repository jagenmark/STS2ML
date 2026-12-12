"""Cross-check the regular EMA campfire menus against host choices, without launching a game."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from policy_pilot import MAIN, digest, read, validate, write


def unpack(visit, menus):
    """Expand repeated macro entries, preserving gaps that break an adjacent pair."""
    for entry in visit.get("steps", []):
        if "menu" not in entry:
            yield None, None
            continue
        index, pick, n = entry["menu"], entry["pick"], entry.get("count", 1)
        if not (0 <= index < len(menus) and 1 <= n <= 3000):
            raise ValueError("Invalid menu reference or count")
        menu = menus[index]
        options = menu["options"]
        p = entry["p"]
        if (not 0 <= pick < len(options) or len(p) != len(options) or not all(0 <= v <= 1 for v in p)
                or abs(sum(p) - 1) > 1e-7 * len(p)):
            raise ValueError("Inconsistent action probabilities")
        for _ in range(n):
            yield menu, options[pick]


def check_selection(host, menu, picked, committed):
    """The host lists all cards before the policy's legal-action filter."""
    cards = host["cards"]
    if (host["max_select"] != 1 or not cards or menu.get("phase") != "card_select"
            or menu.get("purpose") != "smith" or any(type(c["picked"]) is not bool for c in cards)):
        raise ValueError("Expected a complete single-card smith menu")
    offered = [(str(c["index"]), c["id"]) for c in cards]
    select = [a for a in menu["options"] if a["kind"] == "select_cards"]
    indices = [(a["args"]["indices"], a["id"]) for a in select]
    if indices != offered or len(set(i for i, _ in indices)) != len(indices):
        raise ValueError("Unexpected card identity, order or selection index")
    skips = sum(a["kind"] == "skip_select" for a in menu["options"])
    if skips != int(not committed) or len(select) + skips != len(menu["options"]):
        raise ValueError("Unexpected cancellation option or alternative action")
    marked = [str(c["index"]) for c in cards if c["picked"]]
    chosen = [picked["args"]["indices"]] if picked["kind"] == "select_cards" else []
    if marked != chosen:
        raise ValueError("Selected upgrade differs from the engine choice")
    return "upgraded" if chosen else "cancelled"


def check_game(route, choices, committed):
    sites = iter(choices["rest_site"])
    cards = iter(choices["smith"])
    stats = Counter()
    for act, part in sorted(route["acts"].items()):
        for visit in part["visits"]:
            if visit["room"] != "RestSite":
                continue
            stats["visits"] += 1
            pending = None
            healed = upgraded = False
            for menu, pick in unpack(visit, route["menus"]):
                if pending is not None:
                    if not menu:
                        raise ValueError("Missing card selection after SMITH")
                    outcome = check_selection(pending, menu, pick, committed)
                    stats[outcome] += 1
                    stats["checked_card_options"] += len(pending["cards"])
                    stats["cancel_offered"] += int(any(a["kind"] == "skip_select" for a in menu["options"]))
                    upgraded |= outcome == "upgraded"
                    pending = None
                    continue
                if menu and menu["phase"] == "card_select" and menu.get("purpose") == "smith":
                    raise ValueError("Card selection without SMITH at this campfire")
                if not menu or menu["phase"] != "rest_site":
                    continue
                if pick["kind"] == "use_potion":  # Separate tracker in the EMA evaluator.
                    continue
                site = next(sites, None)
                # The host records enabled option IDs. A separate leave_room
                # command can appear after a service with Miniature Tent.
                offered = [a["id"] for a in menu["options"] if a["kind"] == "choose_option"]
                exits = sum(a["kind"] == "leave_room" for a in menu["options"])
                potions = sum(a["kind"] == "use_potion" for a in menu["options"])
                if exits > 1 or len(menu["options"]) != len(offered) + exits + potions:
                    raise ValueError("Unexpected rest menu action")
                stats["leave_offered"] += exits
                chosen = pick.get("id") or pick["kind"].upper()
                if (not site or site["act"] != int(act) or site["floor"] != visit["floor"]
                        or site["offered"] != offered or site["chosen"] != chosen):
                    raise ValueError("Rest menu differs from enabled engine options or recorded choice")
                stats["rest_menus"] += 1
                stats["chose_" + chosen] += 1
                if chosen != "SMITH":
                    healed |= chosen == "HEAL"
                    continue
                pending = next(cards, None)
                if not pending or pending["act"] != int(act) or pending["floor"] != visit["floor"]:
                    raise ValueError("Missing or displaced smith offer")
            if pending is not None:
                # The last allowed decision can be the menu entry itself.
                if (route["receipt"]["status"] != "step_limit" or not pending["cards"]
                        or route["receipt"]["act"] != int(act) or route["receipt"]["act_floor"] != visit["floor"]
                        or any(c["picked"] is not None for c in pending["cards"])):
                    raise ValueError("Upgrade did not produce the expected follow-up")
                stats["capped_before_selection"] += 1
            stats["healed_and_upgraded"] += int(healed and upgraded)
    if next(sites, None) is not None or next(cards, None) is not None:
        raise ValueError("Unmatched campfire in engine choices")
    return stats


def audit(folder, *, committed, checkpoint=None):
    protocol = folder / "eval-protocol.json"
    cfg = read(protocol)
    expected = dict(schema=13, weights="ema", act_list="seeded", seeds=192, seed_start=0,
                    panel="TIME1129_EVAL", rng_entropy=[21129, 2, "index"], max_episode=3000,
                    action_selection="sample", search_gamma=None, long_diagnostic=False,
                    policy_options={"commit_smith": True} if committed else {})
    if any(k not in cfg or cfg[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected EMA configuration or upgrade rule")
    version = folder.name
    if (Path(cfg["checkpoint"]).stem != version or not all(cfg[k] for k in (
            "checkpoint_sha256", "host_sha256", "actor_dll_sha256"))):
        raise ValueError("Missing EMA identity or wrong checkpoint name")
    if checkpoint is not None and digest(checkpoint) != cfg["checkpoint_sha256"]:
        raise ValueError("Different checkpoint contents")
    receipts, recorded = folder / "receipts.json", folder / "choices.json"
    rows, choices = read(receipts), read(recorded)
    validate(rows, dict(first=0, seeds=192))
    if choices.keys() != {r["seed"] for r in rows}:
        raise ValueError("Engine choices do not cover the same seeds")
    routes, totals = hashlib.sha256(), Counter()
    for row in sorted(rows, key=lambda x: x["seed"]):
        seed = row["seed"]
        raw = (folder / "routes" / (seed + ".json")).read_bytes()
        routes.update(hashlib.sha256(raw).digest())
        route = json.loads(raw)
        if route["seed"] != seed or route["receipt"] != row or route["checkpoint"] != version:
            raise ValueError(f"Different route identity or receipt for {seed}")
        try:
            totals.update(check_game(route, choices[seed], committed))
        except ValueError as e:
            raise ValueError(f"{seed}: {e}") from e
    if not totals["upgraded"]:
        raise ValueError("No completed upgrade to verify")
    for k in ("cancelled", "capped_before_selection"):
        totals.setdefault(k, 0)
    return dict(version=version, protocol=digest(protocol), receipts=digest(receipts), choices=digest(recorded),
                routes=routes.hexdigest(), checkpoint_checked=checkpoint is not None,
                **{k: cfg[k] for k in ("checkpoint_sha256", "host_sha256", "actor_dll_sha256", "policy_options")},
                games=len(rows), wins=sum(e["win"] for e in rows), steps=sum(e["steps"] for e in rows),
                caps=sum(e["status"] == "step_limit" for e in rows), counts=dict(totals))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--original", action="store_true", help="Expect the archived menu with cancel")
    cli.add_argument("--checkpoint", type=Path, help="Also verify the provided checkpoint by content")
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent) or args.out.exists() or args.out.suffix != ".json":
        cli.error("Use a new private report file")
    result = audit(args.folder, committed=not args.original, checkpoint=args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, result)
    print(result["version"], result["counts"])
