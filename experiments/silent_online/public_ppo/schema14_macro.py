"""Public route and campfire projection, applied after the pinned CPU encoder."""
from functools import lru_cache
import hashlib
import json
import math

KINDS = ("Monster", "Elite", "Unknown", "Shop", "RestSite")
ROUTE = ("boss_distance", "log_paths", *("max_" + k for k in KINDS),
         "min_Monster", "min_Elite", "min_RestSite", "covered", "all_covered",
         "fires_0", "fires_1", "fires_2", "fires_3plus", "nearest_fire", "nearest_shop",
         "elites_to_fire", "fights_to_fire")
REST = ("actual", "nominal", "extras", "upcoming", "marginal", "upgradeable")
FIELDS = (tuple("route." + k for k in ROUTE) + tuple("rest." + k for k in REST)
          + tuple("odds." + k for k in ("Monster", "Treasure", "Shop", "Event"))
          + tuple(f"reachable.{i}" for i in range(7)))
MARKER = json.dumps(["number", "rest.marginal"])


def vocabulary():
    from schema14_vocab import build_public_vocab, public_vocab_manifest
    vocab, info = build_public_vocab(), public_vocab_manifest().copy()
    for field in FIELDS:
        for tag in ("present", "number"):
            term = json.dumps([tag, field])
            if term in vocab:
                raise ValueError("Duplicate macro field")
            vocab[term] = len(vocab)
    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    info.update(macro="routes-rest-odds-v1", vocab_sha256=digest, size=len(vocab))
    return vocab, info


def coord(n):
    return n["row"], n["col"]


def graph(state):
    nodes = {coord(n): n for level in state.get("map_rows", ()) for n in level}
    boss = state.get("map_boss") or {}
    if "row" in boss and "col" in boss:
        nodes.setdefault(coord(boss), boss)
    for n in state.get("choices", ()):
        if n["type"] == "Ancient" and n["row"] == 0:
            nodes.setdefault(coord(n), dict(n, children=[v for k, v in nodes.items() if k[0] == 1]))
        elif n["type"] == "Boss":
            nodes.setdefault(coord(n), n)
    return nodes


def routes(nodes, roots, fire):
    """Dynamic program on the visible DAG. Keep coherent paths for joint counts."""
    boss = min((k[0] for k, n in nodes.items() if n["type"] == "Boss"), default=None)
    if boss is None:
        return {}, {}
    memo = {}
    children = {}
    for key in sorted(nodes, reverse=True):
        node = nodes[key]
        kind = node["type"]
        kids = tuple(coord(c) for c in node.get("children") or ())
        if kind == "Boss":
            kids = ()
        children[key] = kids
        if not kids:
            memo[key] = (1, (0,)*5, (0,)*5, (0, 0), (0, 0), (0, -1, -1, -1), -1, -1, 0, 0)
            continue
        if any(c not in memo or c[0] <= key[0] for c in kids):
            continue
        cs = [memo[c] for c in kids]
        elite, rest = int(kind == "Elite"), int(kind == "RestSite")
        nxt = (1, 1) if rest else (0, 0) if elite else (0, 1)
        covered = tuple(max(c[3][j] for c in cs) + i*elite for i, j in enumerate(nxt))
        all_cov = []
        for i, j in enumerate(nxt):
            best = max(c[4][j] for c in cs)
            all_cov.append(-1 if best < 0 or (elite and not i) else best + elite)
        table = [-1]*4
        for e in range(4):
            best = max(c[5][e] for c in cs)
            if best >= 0:
                target = min(3, e + elite)
                table[target] = max(table[target], best + rest)
        def counts(fn, pos):
            return tuple(fn(c[pos][i] for c in cs) + int(kind == k) for i, k in enumerate(KINDS))
        def nearest(pos):
            return min((c[pos]+1 for c in cs if c[pos] >= 0), default=-1)
        memo[key] = (sum(c[0] for c in cs), counts(max, 1), counts(min, 2), covered,
                     all_cov, table, 1 if rest else nearest(6), 1 if kind == "Shop" else nearest(7),
                     0 if rest else min(c[8] for c in cs)+elite,
                     0 if rest else min(c[9] for c in cs)+elite+int(kind == "Monster"))
    summaries, reach = {}, {}
    for i, key in enumerate(sorted(set(roots), key=lambda x: (x[1], x[0]))[:7]):
        if key not in memo:
            continue
        paths, hi, lo, cov, all_cov, table, *tail = memo[key]
        values = (max(0, boss-key[0]), math.log2(paths+1), *hi, lo[0], lo[1], lo[4],
                  cov[fire], all_cov[fire], *table, *tail)
        summaries[key] = {"route."+k: v for k, v in zip(ROUTE, values, strict=True)}
        todo, seen = [key], set()
        while todo:
            point = todo.pop()
            if point not in seen:
                seen.add(point)
                reach.setdefault(point, {})[f"reachable.{i}"] = 1
                todo.extend(children[point])
    return summaries, reach


def rest_info(player):
    hp, cap = player["hp"], player["max_hp"]
    relics = player.get("relics") or ()
    ids = [r["id"] for r in relics]
    nominal = cap*3//10 + 15*ids.count("RELIC.REGAL_PILLOW")
    actual = min(nominal, max(0, cap-hp))
    extras = sum(k in ("RELIC.DREAM_CATCHER", "RELIC.TINY_MAILBOX", "RELIC.STONE_HUMIDIFIER")
                 for k in ids)
    upcoming = 2*ids.count("RELIC.BLOOD_VIAL") + ids.count("RELIC.FAKE_BLOOD_VIAL")
    upcoming += 25*sum(r["id"] == "RELIC.PANTOGRAPH" and r.get("status") == "Active" for r in relics)
    deck = player.get("deck") or ()
    eligible = sum(c.get("after_upgrade") is not None if "max_upgrades" not in c
                   else c.get("upgrades", 0) < c["max_upgrades"] for c in deck)
    return {"rest.actual": actual/cap, "rest.nominal": nominal/cap, "rest.extras": extras,
            "rest.upcoming": upcoming/cap,
            "rest.marginal": (min(hp+actual+upcoming, cap)-min(hp+upcoming, cap))/cap,
            "rest.upgradeable": eligible/max(1, len(deck))}


@lru_cache(maxsize=1)
def _rules():
    from public_odds import room_distribution, shop_block
    return room_distribution, shop_block


class MapMemory:
    """Rebuilt by verified command replay. No seed, save or RNG input."""
    def __init__(self):
        self.act = self.compass = None
        self.ahead = ()
        self.history = []
        self.shop = False
        self.fire = False

    def sync(self, state):
        act = state["context"]["act"]
        if self.act != act:
            self.act = act
            self.history.clear()
            self.shop = self.fire = False
            self.ahead = ()

    def first_map(self, layout):
        """Show the first visible paths at the act opening before a map action."""
        nodes = graph(dict(map_rows=layout["rows"], map_boss=layout.get("boss")))
        current = next((k for k, n in nodes.items() if n.get("current")), None)
        roots = ([coord(c) for c in nodes[current].get("children") or ()]
                 if current and current[0] else [k for k in nodes if k[0] == 1])
        self.set_ahead(nodes, roots)

    def set_ahead(self, nodes, roots):
        summary, _ = routes(nodes, roots, self.fire)
        self.ahead = tuple(dict(role="map", type=nodes[k]["type"], row=k[0], col=k[1], **v)
                           for k, v in summary.items())

    def rules(self, state, node):
        ids = {x["id"] for x in state["player"].get("relics", ())}
        cards = {c["id"] for c in state["player"].get("deck", ())}
        return dict(shop_blocked=_rules()[1](state, node, self.shop),
                    event_only=self.compass == self.act or (self.act == 3 and "CARD.LANTERN_KEY" in cards),
                    no_monster="RELIC.JUZU_BRACELET" in ids)

    def advance(self, state, action, after):
        self.sync(state)
        if action.kind == "select_map_node":
            key = coord(action.args)
            node = next(n for n in state["choices"] if coord(n) == key)
            room = (after.get("context") or {}).get("room_type")
            if node["type"] == "Unknown":
                item = self.rules(state, node)
                if any(c["id"] == "CARD.DOWSING" for c in state["player"].get("deck", ())):
                    item["shop_blocked"] = None
                self.history.append(dict(outcome=room, **item))
            self.shop = room == "Shop"
            if node["type"] in ("Elite", "RestSite"):
                self.fire = node["type"] == "RestSite"
            nodes = graph(state)
            roots = [coord(c) for c in nodes.get(key, {}).get("children") or ()]
            if key[0] == 0:
                roots = [k for k in nodes if k[0] == 1]
            self.set_ahead(nodes, roots)
        if (after.get("context") or {}).get("room_type") == "Shop":
            self.shop = True
        if self.compass is None and any(r["id"] == "RELIC.GOLDEN_COMPASS"
                for r in after.get("player", {}).get("relics", ())):
            self.compass = self.act
            self.ahead = ()

    def project(self, state, public, menu):
        if not public["macro"]:
            return menu
        self.sync(state)
        rows, refs = public["records"], public["refs"]
        if state["decision"] == "map_select":
            nodes = graph(state)
            summary, reach = routes(nodes, map(coord, state["choices"]), self.fire)
            for k, features in summary.items():
                rows[refs["map", *k]].update(features)
            for k, features in reach.items():
                if ("map_node", *k) in refs:
                    rows[refs["map_node", *k]].update(features)
            for node in state["choices"]:
                if node["type"] != "Unknown" or any(c["id"] == "CARD.DOWSING"
                                                   for c in state["player"].get("deck", ())):
                    continue
                mods = self.rules(state, node)
                odds = _rules()[0](self.history, mods.pop("shop_blocked"), mods)
                if odds:
                    rows[refs["map", *coord(node)]].update({"odds."+k: v for k, v in odds.items()})
        else:
            rows.extend(dict(r) for r in self.ahead)
        if state["decision"] != "rest_site":
            return menu
        info = rest_info(state["player"])
        options = {}
        for i, opt in enumerate(state["options"]):
            idx = opt.get("index", i)
            ident = opt.get("option_id")
            options[idx] = ident
            row = rows[refs["option", idx]]
            if ident == "HEAL":
                row.update({k: v for k, v in info.items() if k != "rest.upgradeable"})
            elif ident == "SMITH":
                row["rest.upgradeable"] = info["rest.upgradeable"]
        kinds = [options.get(a.args["option_index"]) if a.kind == "choose_option" else None
                 for a in menu["bindings"]]
        if "SMITH" in kinds and "HEAL" in kinds and not info["rest.actual"] and not info["rest.extras"]:
            keep = [i for i, kind in enumerate(kinds) if kind != "HEAL"]
            return {k: type(v)(v[i] for i in keep) for k, v in menu.items()}
        return menu
