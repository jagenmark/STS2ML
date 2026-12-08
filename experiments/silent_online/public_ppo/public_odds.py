"""Conditional priors derived from the versioned public sts2notes wiki."""

from pathlib import Path
import json

from wiki_odds import event_is_allowed, grab_bag_next_odds

WIKI = json.loads(Path(__file__).with_name("wiki-v0111.json").read_text(encoding="utf8"))
SOURCE = "sts2notes/wiki v0.111.0 " + WIKI["dll_sha256"]
PATCH = json.loads(Path(__file__).with_name("wiki-v0114-overrides.json").read_text(encoding="utf8"))
PATCH_SOURCE = f"STS2 {PATCH['version']} {PATCH['dll_sha256']}"
PATCH_MONSTERS = {key: {**WIKI["monsters"][key], **patch} for key, patch in PATCH["monsters"].items()}
EVENT_PETS = {"RELIC.BYRDINE", "RELIC.BYRDPIP", "RELIC.PAELS_LEGION", "RELIC.WUPPY"}


def patch_monster_rule(rule):
    return PATCH_MONSTERS.get(rule.get("id"), rule)


def patch_odds(odds):
    if "monster_rules" not in odds:
        return odds
    rules = [patch_monster_rule(rule) for rule in odds["monster_rules"]]
    if all(a is b for a, b in zip(rules, odds["monster_rules"], strict=True)):
        return odds
    return dict(odds, source=PATCH_SOURCE, monster_rules=rules)


def ident(value):
    return value.upper().replace(" ", "_").replace("'", "")


class OddsMemory:
    def __init__(self):
        self.act = None
        self.rooms = []
        self.elites = []
        self.unknown = []
        self.previous_shop = False
        self.seen_events = []
        self.floor_offset = 0
        self.compass_act = None

    def observe(self, board, action, after):
        ctx = after["context"]
        if self.act != ctx["act"]:
            if self.act is not None:
                self.floor_offset += board["context"]["floor"]
            self.act = ctx["act"]
            self.rooms, self.elites, self.unknown = [], [], []
            self.previous_shop = False
        if any(r["id"] == "RELIC.GOLDEN_COMPASS" for r in after["player"]["relics"]) and not any(
            r["id"] == "RELIC.GOLDEN_COMPASS" for r in board["player"]["relics"]
        ):
            self.compass_act = self.act
        if after.get("event_name"):
            event = ident(after["event_name"])
            if event not in self.seen_events:
                self.seen_events.append(event)
        if action.kind != "select_map_node":
            return
        node = next(
            n for n in board["choices"] if all(n[k] == action.args[k] for k in ("row", "col"))
        )
        room = ctx["room_type"]
        if node["type"] == "Unknown":
            blocked = shop_block(board, node, self.previous_shop)
            modifiers = self.room_modifiers(board)
            self.unknown.append(dict(outcome=room, shop_blocked=blocked, **modifiers))
        self.previous_shop = room == "Shop"
        if room not in ("Monster", "Elite"):
            return
        act = WIKI["acts"].get(ctx["act_name"])
        if act is None:
            return
        pool = (
            act["elite_encounters"]
            if room == "Elite"
            else act[
                "weak_encounters"
                if len(self.rooms) < act["num_weak_encounters"]
                else "regular_encounters"
            ]
        )
        observed = {e["id"].removeprefix("MONSTER.") for e in after.get("enemies", [])}
        possible = [
            eid for eid in pool if observed and observed <= set(WIKI["encounters"][eid]["monsters"])
        ]
        (self.rooms if room == "Monster" else self.elites).append(
            possible[0] if len(possible) == 1 else None
        )

    def room_modifiers(self, board):
        act = board["context"]["act"]
        p = board["player"]
        return {
            "event_only": self.compass_act == act
            or (act == 3 and any(c["id"] == "CARD.LANTERN_KEY" for c in p["deck"])),
            "no_monster": any(r["id"] == "RELIC.JUZU_BRACELET" for r in p["relics"]),
        }

    def inputs(self, board, *, schema=11):
        ctx = board["context"]
        biome = ctx["act_name"]
        act = WIKI["acts"].get(biome)
        if not act:
            return {"source": SOURCE, "unknown_biome": biome}
        p = board["player"]
        if board["decision"] != "map_select":
            odds = {
                "source": SOURCE,
                "monster_rules": [
                    WIKI["monsters"].get(e["id"].removeprefix("MONSTER."), {"unlisted": e["id"]})
                    for e in board.get("enemies", [])
                ],
            }
            return patch_odds(odds) if schema >= 12 else odds
        shared = WIKI["shared_events"]
        event_rule = WIKI["encounter_rolling_rule"]
        if schema >= 12:
            act = {**act, **PATCH["acts"].get(biome, {}), "act_index": ctx["act"] - 1}
            shared = PATCH["shared_events"]
            event_rule = dict(event_rule, events=event_rule["events"].replace("(18)", f"({len(shared)})"))
        n = act["num_weak_encounters"]
        weak = len(self.rooms) < n
        pool = act["weak_encounters" if weak else "regular_encounters"]
        hist = self.rooms if weak else self.rooms[n:]
        hallway = None if None in hist else grab_bag_next_odds(pool, hist, WIKI["encounters"])
        if len(self.rooms) == n:
            prev = self.rooms[-1]
            if prev is None:
                hallway = None
            else:
                tags = set(WIKI["encounters"][prev]["tags"])
                eligible = [
                    eid
                    for eid in pool
                    if eid != prev and not tags.intersection(WIKI["encounters"][eid]["tags"])
                ] or pool
                hallway = {eid: float(eid in eligible) / len(eligible) for eid in pool}
        eligible = []
        conditions = {}
        for eid in dict.fromkeys(act["act_events"] + shared):
            allowed, reason = event_is_allowed(
                eid,
                act_index=act["act_index"],
                total_floor=self.floor_offset + ctx["floor"],
                gold=p["gold"],
                hp=p["hp"],
                max_hp=p["max_hp"],
                potions=len(p["potions"]),
                relics=len(p["relics"]),
            )
            predicate = WIKI["events"].get(eid, {}).get("is_allowed_cs")
            if eid == "THE_LEGENDS_WERE_TRUE":
                allowed = act["act_index"] == 0 and bool(p["deck"]) and p["hp"] >= 10
            if eid == "FAKE_MERCHANT":
                allowed = act["act_index"] >= 1 and (
                    p["gold"] >= 100
                    or any(potion["id"] == "POTION.FOUL_POTION" for potion in p["potions"])
                )
            if schema >= 12:
                predicate = PATCH["event_predicates"].get(eid, predicate)
                if eid == "MUSEUM_OF_TORTURE":
                    allowed = act["act_index"] == 1
                elif eid == "WUPPY_IN_TROUBLE":
                    allowed = (p["hp"] > 0 and not any(r["id"] in EVENT_PETS for r in p["relics"])
                               and not any(c["id"] == "CARD.BYRDONIS_EGG" for c in p["deck"]))
                elif eid == "SHRINE_OF_THE_WARLORD":
                    allowed = "TANX" not in self.seen_events
                elif eid == "THERMAE_NONUPEIPE":
                    allowed = p["gold"] > 175 and p["hp"] <= p["max_hp"] * 0.75 and "NONUPEIPE" not in self.seen_events
            conditions[eid] = dict(
                wiki_eligible=allowed, engine_predicate=predicate, seen=eid in self.seen_events
            )
            if allowed and eid not in self.seen_events:
                eligible.append(eid)
        unknown = []
        for node in board["choices"]:
            if node["type"] == "Unknown":
                block = shop_block(board, node, self.previous_shop)
                modifiers = self.room_modifiers(board)
                odds = room_distribution(self.unknown, block, modifiers)
                unknown.append(
                    dict(
                        row=node["row"],
                        col=node["col"],
                        shop_blocked=block,
                        modifiers=modifiers,
                        odds=odds,
                    )
                )
        event_method = (
            "uniform over wiki-eligible unseen events; extra engine predicates supplied separately"
        )
        event_odds = {eid: 1 / len(eligible) for eid in eligible}
        if ctx["act"] == 3 and any(card["id"] == "CARD.LANTERN_KEY" for card in p["deck"]):
            event_method = "LanternKey.ModifyNextEvent in act 3"
            event_odds = {"WAR_HISTORIAN_REPY": 1.0}
        return dict(
            source=PATCH_SOURCE if schema >= 12 else SOURCE,
            rules=event_rule,
            unknown_rule=WIKI["unknown_room_odds"],
            unknown_choices=unknown,
            hallway_pool=pool,
            hallway_history=self.rooms,
            hallway_odds=hallway,
            elite_history=self.elites,
            elite_odds=None
            if None in self.elites
            else grab_bag_next_odds(act["elite_encounters"], self.elites, WIKI["encounters"]),
            event_conditions=conditions,
            event_prior_method=event_method,
            event_odds=event_odds,
        )


def shop_block(board, choice, previous_shop):
    if previous_shop:
        return True
    nodes = {(n["row"], n["col"]): n for row in board.get("map_rows", []) for n in row}
    node = nodes.get((choice["row"], choice["col"]))
    if node is None:
        return None
    children = [nodes.get((c["row"], c["col"])) for c in node["children"]]
    return bool(children) and all(c and c["type"] == "Shop" for c in children)


def room_distribution(history, blocked, modifiers):
    """Public v0.111.0 Roll, including changes to the set of allowed rooms."""
    base = dict(Monster=0.10, Treasure=0.02, Shop=0.03)
    odds = base.copy()

    def active(kind, step):
        return not (
            step["event_only"]
            or (kind == "Shop" and step["shop_blocked"])
            or (kind == "Monster" and step["no_monster"])
        )

    for step in history:
        if (
            not isinstance(step, dict)
            or step["shop_blocked"] is None
            or step["outcome"] not in (*base, "Event")
        ):
            return (
                dict(Event=1.0, Monster=0.0, Shop=0.0, Treasure=0.0)
                if modifiers["event_only"]
                else None
            )
        for kind, b in base.items():
            if step["outcome"] == kind:
                odds[kind] = b
            elif active(kind, step):
                odds[kind] += b
    if blocked is None and not modifiers["event_only"]:
        return None
    result = {}
    remaining = 1.0
    for kind in base:
        result[kind] = (
            min(remaining, odds[kind])
            if active(kind, dict(shop_blocked=blocked, **modifiers))
            else 0.0
        )
        remaining -= result[kind]
    result["Event"] = remaining
    return result
