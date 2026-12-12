"""Opt-in public map observations for the Schema 13 rollout adapter."""

from functools import lru_cache
from typing import NamedTuple

from schema10_features import HEADER
from schema13_features import record
from policy_options import ACTIVE


_PHASES = {"map_select", "card_reward", "card_select", "bundle_select", "shop", "rest_site", "event_choice"}
_ROOMS = ("Monster", "Unknown", "Shop", "RestSite")


def relevant(view):
    return (view["decision"] in _PHASES and not view.get("in_combat") and not view.get("combat_state")
            and bool((view.get("context") or {}).get("act")))


def _point(node):
    return node["row"], node["col"]


def _roots(view, layout, nodes):
    if view["decision"] == "map_select":
        # Legal moves may include travel modifiers or the second Act 3 boss.
        for choice in view["choices"]:
            key = _point(choice)
            if choice["type"] == "Boss":
                nodes.setdefault(key, choice)
            elif key[0] == 0 and choice["type"] == "Ancient":
                nodes.setdefault(key, dict(choice, children=[n for k, n in nodes.items() if k[0] == 1]))
        return {_point(c) for c in view["choices"]}
    current = layout.get("current_coord") or next((n for n in nodes.values() if n.get("current")), None)
    if current is None:
        return set()
    if current["row"] == 0:
        # GetFullMap omits the starting Ancient.
        return {k for k in nodes if k[0] == 1}
    return {_point(c) for c in nodes.get(_point(current), {}).get("children") or ()}


class _Routes(NamedTuple):
    paths: int
    min_elites: int
    max_elites: int
    nearest_shop: int | None
    nearest_rest: int | None
    low: tuple
    high: tuple
    options: dict[int, int]


def summarize(view, layout, *, joint=False):
    """Return bounds over real forward paths per destination, using only public room types.

    Count the rooms *before* the first elite, limited to paths containing one
    whenever possible. A branch entirely without elites counts up to its boss.
    """
    nodes = {_point(n): n for row in layout.get("rows", ()) for n in row}
    if boss := layout.get("boss"):
        nodes[_point(boss)] = boss
    roots = _roots(view, layout, nodes)

    @lru_cache(maxsize=None)
    def visit(key):
        node = nodes[key]
        room = node["type"]
        row = key[0]
        stop = (row, 0, 0, 0, 0)
        if room == "Boss":
            return _Routes(1, 0, 0, None, None, stop, stop, {0: 0} if joint else {})
        branches = [path for c in node.get("children") or ()
                    if c["row"] > row and _point(c) in nodes and (path := visit(_point(c))) is not None]
        if not branches:
            return None

        def nearest(kind, attr):
            return row if room == kind else min((v for b in branches if (v := getattr(b, attr)) is not None),
                                               default=None)

        paths = [b for b in branches if b.max_elites] or branches

        def bounds(attr, fn):
            if room == "Elite":
                return stop
            # If some paths bypass elites, do not mix counts up to the boss
            # into the ranges describing paths that actually reach an elite.
            values = zip(*(getattr(b, attr) for b in paths), strict=True)
            return tuple(fn(column) + (kind == room) for kind, column in zip((None, *_ROOMS), values, strict=True))

        # Exact facility combinations. Keep the cheapest Monster count for
        # each of four masks, even when many paths converge on the same node.
        options = {}
        if joint:
            if room == "Elite":
                options[0] = 0
            else:
                bit = {"Shop": 1, "RestSite": 2}.get(room, 0)
                for path in paths:
                    for mask, cost in path.options.items():
                        key_mask = mask | bit
                        cost += int(room == "Monster")
                        options[key_mask] = min(options.get(key_mask, cost), cost)

        return _Routes(sum(b.paths for b in branches),
                       min(b.min_elites for b in branches) + (room == "Elite"),
                       max(b.max_elites for b in branches) + (room == "Elite"),
                       nearest("Shop", "nearest_shop"), nearest("RestSite", "nearest_rest"),
                       bounds("low", min), bounds("high", max), options)

    summaries = {}
    for key in sorted(roots):
        if key not in nodes or (routes := visit(key)) is None:
            continue
        row, col = key
        base = dict(row=row, col=col, paths_to_boss=routes.paths,
                    min_elites_on_path=routes.min_elites, max_elites_on_path=routes.max_elites)
        if routes.nearest_shop is not None:
            base["distance_shop"] = routes.nearest_shop - row
        if routes.nearest_rest is not None:
            base["distance_rest"] = routes.nearest_rest - row
        records = []
        for index, (last, *counts) in enumerate((routes.low, routes.high)):
            payload = dict(base, index=index)
            if routes.max_elites:
                payload["distance_elite"] = last - row
            payload.update({f"room_{kind}": count for kind, count in zip(_ROOMS, counts, strict=True)})
            records.append(payload)
        if len(routes.options) > 1:
            for mask, cost in sorted(routes.options.items()):
                records.append(dict(row=row, col=col, index=2, room_Shop=int(bool(mask & 1)),
                                    room_RestSite=int(bool(mask & 2)), room_Monster=cost))
        summaries[key] = records
    return summaries


def augment(row, view, legal, layout):
    """Append standalone route tokens and the matching children of each map action."""
    if not relevant(view) or not layout:
        return row
    raw, actions, *rest = row
    domain, count, history = HEADER.unpack_from(raw)
    if domain:
        return row
    routes = summarize(view, layout, joint="route_options" in ACTIVE)
    if not routes:
        return row
    encoded = {key: b"".join(record("map_route", fields) for fields in pair) for key, pair in routes.items()}
    # Insert group sizes before the unchanged history. All existing card,
    # enemy and deck references continue to address their original groups.
    offset = HEADER.size + count * 2
    extra = sum(map(len, routes.values()))
    raw = b"".join((HEADER.pack(domain, count + extra, history), raw[HEADER.size:offset],
                    b"\x01\x00" * extra, raw[offset:], *encoded.values()))
    if view["decision"] == "map_select":
        actions = [doc + encoded.get(_point(action.args), b"") if action.kind == "select_map_node" else doc
                   for doc, action in zip(actions, legal, strict=True)]
    return raw, actions, *rest
