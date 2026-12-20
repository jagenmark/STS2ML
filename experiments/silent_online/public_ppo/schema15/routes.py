"""Public path summaries and conditional UnknownMapPointOdds.Roll transitions."""

from dataclasses import dataclass, replace
from functools import cache
from math import log2

ROOMS = ("Monster", "Treasure", "Shop", "Event")
BASE = (10, 2, 3)
KINDS = ROOMS + ("Elite", "RestSite", "Unknown", "Boss")
PREFIX = ("neither", "shop", "rest", "shop_rest")
FIELDS = (
    "paths",
    "log_paths",
    "boss_distance",
    "nearest_fire",
    "nearest_shop",
    "elites_to_fire",
    "fights_to_fire",
    "covered",
    "all_covered",
    "fires_0",
    "fires_1",
    "fires_2",
    "fires_3plus",
    *(p + k for p in ("min_", "max_") for k in KINDS),
)


@dataclass(frozen=True)
class Memory:
    """Supply only verified history for this act. Odds use percentage points."""

    odds: tuple | None = BASE
    shop: bool = False
    fire: bool | None = False
    no_monster: bool = False
    event_only: bool = False

    def options(self, blocked):
        if self.event_only:
            return {"Event": 1.0}
        if self.odds is None:
            return None
        left = 100
        out = {}
        for kind, n in zip(ROOMS, self.odds):
            if (kind == "Shop" and (blocked or self.shop)) or (
                kind == "Monster" and self.no_monster
            ):
                n = 0
            taken = min(n, left)
            left -= taken
            out[kind] = taken / 100
        return dict(out, Event=left / 100)

    def advance(self, kind, outcome=None, *, blocked=False):
        odds = self.odds
        if kind == "Unknown":
            chances = self.options(blocked)
            if not chances or not chances.get(outcome):
                odds = None
            elif odds and not self.event_only:
                odds = tuple(
                    b
                    if k == outcome
                    else n
                    if (k == "Shop" and (self.shop or blocked))
                    or (k == "Monster" and self.no_monster)
                    else n + b
                    for k, n, b in zip(ROOMS, odds, BASE)
                )
        return replace(
            self,
            odds=odds,
            shop=(outcome or kind) == "Shop",
            fire=kind == "RestSite" if kind in ("RestSite", "Elite") else self.fire,
        )


def modifiers(memory, player, act):
    relics = {r["id"] for r in player.get("relics", ())}
    cards = {c["id"] for c in player.get("deck", ())}
    return replace(
        memory,
        odds=None if "CARD.DOWSING" in cards else memory.odds,
        no_monster=memory.no_monster or "RELIC.JUZU_BRACELET" in relics,
        event_only=memory.event_only or (act == 3 and "CARD.LANTERN_KEY" in cards),
    )


class RouteHistory:
    """One lane's public map prefix, reconstructed by verified command replay."""

    def __init__(self):
        self.act = None
        self.compass = None
        self.memory = None
        self.boss = None

    def observe(self, state):
        act = (state.get("context") or {}).get("act")
        if act is None:
            self.memory = None
            self.boss = None
            return
        if self.act == act and self.memory is None:
            return
        if self.act != act:
            self.act = act
            self.memory = Memory()
            self.boss = None
        if self.compass is None and any(
            r["id"] == "RELIC.GOLDEN_COMPASS" for r in state.get("player", {}).get("relics", ())
        ):
            self.compass = act
            self.memory = replace(self.memory, event_only=True)
        if state["context"].get("room_type") == "Shop":
            self.memory = replace(self.memory, shop=True)

    def advance(self, state, action, after):
        if action.kind != "select_map_node" or self.memory is None:
            return

        def point(node):
            return node["row"], node["col"]

        key = point(action.args)
        (choice,) = (c for c in state["choices"] if point(c) == key)
        nodes = {point(n): n for row in state.get("map_rows", ()) for n in row}
        boss = state.get("map_boss") or {}
        if "row" in boss:
            nodes.setdefault(point(boss), boss)
        node = nodes.get(key, choice)
        kind = choice["type"]
        if node["type"] != kind:
            raise ValueError("Inconsistent selected room")
        children = [nodes.get(point(c), {}).get("type") for c in node.get("children") or ()]
        self.boss = None
        if children and all(c == "Boss" for c in children):
            self.boss = True
        elif children and all(c in ("Elite", "Monster") for c in children):
            self.boss = False
        memory = modifiers(self.memory, state["player"], self.act)
        if kind == "Unknown" and ("children" not in node or None in children):
            memory = replace(memory, odds=None)
        outcome = (after.get("context") or {}).get("room_type")
        advanced = memory.advance(
            kind, outcome, blocked=bool(children) and all(c == "Shop" for c in children)
        )
        # Card/relic modifiers are sampled again at the next decision.
        self.memory = replace(
            self.memory, odds=advanced.odds, shop=advanced.shop, fire=advanced.fire
        )


def summaries(graph, roots, memory):
    """Graph maps (row,col) to (room, child coordinates). Dead ends have zero mass."""
    dp = {}
    for point in sorted(graph, reverse=True):
        kind, edges = graph[point]
        if any(c not in graph or c[0] <= point[0] for c in edges):
            raise ValueError("Invalid public DAG")
        children = [dp[c] for c in edges if c in dp]
        if kind == "Boss":
            children = []
        elif not children:
            continue
        shop, rest, elite = kind == "Shop", kind == "RestSite", kind == "Elite"
        paths = sum(c["paths"] for c in children) or 1
        data = dict(
            paths=paths,
            log_paths=log2(paths + 1),
            boss_distance=min((c["boss_distance"] + 1 for c in children), default=0),
        )
        for room in KINDS:
            for fn in (min, max):
                name = fn.__name__ + "_" + room
                data[name] = (kind == room) + fn((c[name] for c in children), default=0)
        for key, here, amount in (
            ("nearest_fire", rest, 1),
            ("nearest_shop", shop, 1),
            ("elites_to_fire", rest, int(elite)),
            ("fights_to_fire", rest, int(elite or kind == "Monster")),
        ):
            if here:
                data[key] = amount if key.startswith("nearest") else 0
            elif any(key in c for c in children):
                data[key] = amount + min(c[key] for c in children if key in c)
        data["fires"] = {0: 0} if not children else {}
        data["prefix"] = {0: 0} if elite else {}
        for c in children:
            for n, count in c["fires"].items():
                e = min(3, n + elite)
                data["fires"][e] = max(data["fires"].get(e, 0), count + rest)
            if not elite:
                for flags, count in c["prefix"].items():
                    f = flags | int(shop) | (2 * rest)
                    data["prefix"][f] = min(
                        data["prefix"].get(f, count + 1), count + (kind == "Monster")
                    )
        for fire in (False, True):
            nxt = rest or (fire and not elite)
            data["cov", fire] = int(elite and fire) + max(
                (c["cov", nxt] for c in children), default=0
            )
            if not elite or fire:
                valid = [c["all", nxt] for c in children if ("all", nxt) in c]
                if not children or valid:
                    data["all", fire] = int(elite) + max(valid, default=0)
        dp[point] = data

    @cache
    def expected(point, mem):
        kind, edges = graph[point]
        blocked = bool(edges) and all(graph[c][0] == "Shop" for c in edges)
        distribution = mem.options(blocked) if kind == "Unknown" else {kind: 1.0}
        if distribution is None:
            return None
        result = [0.0] * 4
        for outcome, p in distribution.items():
            if not p:
                continue
            after = mem.advance(kind, outcome, blocked=blocked)
            if outcome in ROOMS:
                result[ROOMS.index(outcome)] += p
            for child in sorted(edges):
                if kind == "Boss" or child not in dp:
                    continue
                suffix = expected(child, after)
                if suffix is None:
                    return None
                weight = p * dp[child]["paths"] / dp[point]["paths"]
                for i, x in enumerate(suffix):
                    result[i] += weight * x
        return result

    result = {}
    for point in roots:
        if point not in dp:
            continue
        d = dp[point]
        out = {"route." + k: d[k] for k in FIELDS if k in d}
        if memory.fire is not None:
            out["route.covered"] = d["cov", memory.fire]
            if ("all", memory.fire) in d:
                out["route.all_covered"] = d["all", memory.fire]
        for n, count in d["fires"].items():
            out["route.fires_" + ("3plus" if n == 3 else str(n))] = count
        out.update({"before_elite." + PREFIX[f]: n for f, n in d["prefix"].items()})
        odds = expected(point, memory)
        if odds is not None:
            out.update({"odds." + k: x for k, x in zip(ROOMS, odds)})
        result[point] = out
    return result
