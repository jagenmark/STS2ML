"""Episode-local public map topology and incremental conditional expectations."""

from math import log2

from . import routes
from .accelerated import FastRows

KINDS = {name: i for i, name in enumerate(routes.KINDS)}
STATIC = tuple(
    "route." + name
    for name in routes.FIELDS
    if not name.startswith("fires_") and name not in ("covered", "all_covered")
) + ("route.covered", "route.all_covered")
FIRES = ("route.fires_0", "route.fires_1", "route.fires_2", "route.fires_3plus")
PREFIX = tuple("before_elite." + name for name in routes.PREFIX)
ODDS = tuple("odds." + name for name in routes.ROOMS)


def field_order(nodes):
    # The reference visits children in edge order for categorical fields,
    # but sorts children by coordinates for floating point reductions.
    orders = {}
    for i in reversed(range(len(nodes))):
        kind, edges = nodes[i]
        if kind == KINDS["Boss"]:
            orders[i] = ((0,), ())
            continue
        shop, rest, elite = kind == 2, kind == 5, kind == 4
        fires = {}
        prefix = {0: None} if elite else {}
        for j in edges:
            if j in orders:
                groups, flags = orders[j]
                fires.update((min(3, g + elite), None) for g in groups)
                if not elite:
                    prefix.update((f | shop | (2 * rest), None) for f in flags)
        if fires:
            orders[i] = tuple(fires), tuple(prefix)
    return orders


class Topology:
    def __init__(self, signature, native):
        self.signature = signature
        self.ids = {pt: i for i, (pt, _, _) in enumerate(signature)}
        for point, _, edges in signature:
            if any(c not in self.ids or c[0] <= point[0] for c in edges):
                raise ValueError("Invalid public DAG")
        self.nodes = tuple(
            (KINDS.get(kind, -1), tuple(self.ids[c] for c in edges)) for _, kind, edges in signature
        )
        self.handle = native.route_plan(self.nodes)
        self.orders = field_order(self.nodes) if self.handle is not None else {}
        self.static = {}
        self.native = native

    def structural(self, ids, fire):
        todo = tuple(i for i in ids if (i, fire) not in self.static)
        if not todo:
            return
        rows = self.native.routes(
            self.nodes, todo, routes.KINDS, routes.PREFIX, routes.ROOMS, bool(fire)
        )
        for i, row in zip(todo, rows, strict=True):
            if not row:
                self.static[i, fire] = {}
                continue
            row["route.log_paths"] = log2(row["route.paths"] + 1)
            if fire is None:
                row.pop("route.covered")
                row.pop("route.all_covered", None)
            ordered = {k: row[k] for k in STATIC if k in row}
            groups, flags = self.orders[i]
            ordered.update((FIRES[g], row[FIRES[g]]) for g in groups)
            ordered.update((PREFIX[f], row[PREFIX[f]]) for f in flags)
            self.static[i, fire] = ordered


class RouteRows(FastRows):
    topology = None

    def summaries(self, roots, memory):
        odds = memory.odds
        if odds is None and not memory.event_only:
            return super().summaries(roots, memory)
        if (
            type(memory) is not routes.Memory
            or (memory.fire is not None and type(memory.fire) is not bool)
            or routes.BASE != (10, 2, 3)
            or len(self.graph) > 256
            or (
                not memory.event_only
                and (
                    type(odds) is not tuple
                    or len(odds) != 3
                    or any(type(n) is not int or n < 0 for n in odds)
                )
            )
        ):
            return routes.summaries(self.graph, roots, memory)
        signature = tuple(
            (k, kind, tuple(edges)) for k, (kind, edges) in sorted(self.graph.items())
        )
        plan = self.topology
        if plan is None or plan.signature != signature:
            self.topology = plan = Topology(signature, self.native)
        if plan.handle is not None:
            points = tuple(pt for pt in roots if pt in plan.ids)
            ids = tuple(plan.ids[pt] for pt in points)
            values = self.native.route_odds(
                plan.handle,
                ids,
                (0, 0, 0) if memory.event_only else tuple(min(n, 100) for n in odds),
                memory.shop,
                memory.no_monster,
                memory.event_only,
            )
            if values is not None:
                suffixes, self.route_hits, self.route_misses = values
                plan.structural(ids, memory.fire)
                return {
                    point: {**plan.static[i, memory.fire], **dict(zip(ODDS, suffix, strict=True))}
                    for point, i, suffix in zip(points, ids, suffixes, strict=True)
                    if suffix is not None
                }
            # The bounded memo can decline a query after consuming a one-shot iterator.
            return routes.summaries(self.graph, points, memory)
        return routes.summaries(self.graph, roots, memory)
