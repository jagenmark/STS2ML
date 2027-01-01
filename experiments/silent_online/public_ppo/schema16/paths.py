"""Bounded dynamic programming over the visible map and remaining Boots.

Each table entry covers exactly the complete continuations to a visible boss.
A profile records the opportunities before the first elite and after it,
stopping at the next elite. Combining independent best-case counts would
incorrectly join mutually exclusive branches at a fork.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import log2
from types import MappingProxyType
from typing import NamedTuple

COUNT = (
    "Monster",
    "Elite",
    "Shop",
    "RestSite",
    "Unknown",
    "Treasure",
    "Boss",
    "fight",
    "fight_including_boss",
    "steps",
    "jumps",
)
VISIBLE = ("Elite", "RestSite", "Monster", "Shop", "Unknown", "Boss", "fork", "elite_fork")
BUCKETS = ("1", "2", "3", "4", "5plus")
FLAGS = ("none", "shop", "rest", "both")
FIELDS = (
    "paths",
    "log_paths",
    "branches",
    "no_elite",
    "possible_elite",
    "forced_elite",
    "rest_before_elite",
    "rest_after_elite",
    "rest_both_sides",
    "shop_before_elite",
    "escape_to_rest",
    "escape_to_shop",
    "restless",
    "possible_prepared",
    "safe_prefix",
    "fork_escape",
    "elite_without_rest",
    "covered_by_rests",
    "covered_with_previous",
    "max_rests_before_elite",
    "max_rests_after_elite",
    "max_rests_avoiding_elites",
    "rest_forced_before_elite",
    "rest_forced_after_elite",
    *(f"{name}.{bound}" for name in COUNT for bound in ("min", "max")),
    *(f"{name}.nearest" for name in VISIBLE),
    *(f"{name}.at.{step}" for name in VISIBLE for step in BUCKETS),
    *(
        f"{name}.to_rest.{bound}"
        for name in ("fight", "Elite", "Unknown")
        for bound in ("min", "max")
    ),
    *(f"joint.{pre}.{post}" for pre in FLAGS for post in FLAGS),
    *(
        f"with_elites.{n}.{key}"
        for n in ("0", "1", "2", "3plus")
        for key in (
            "max_rests",
            "min_fights_before_rest",
            "max_shops",
            "min_uncovered",
            "min_uncovered_with_previous",
        )
    ),
    *(f"before_elite.{pre}.min_hallways" for pre in FLAGS),
)


def coord(node):
    if type(node["row"]) is not int or type(node["col"]) is not int:
        raise ValueError("Non-integer map coordinate")
    return node["row"], node["col"]


def read(rows, boss=None, choices=(), *, second_boss=False):
    nodes = {}
    current = None
    for level in rows:
        for node in level:
            point = coord(node)
            if point in nodes:
                raise ValueError("Duplicate map coordinate")
            nodes[point] = node
            if node.get("current"):
                if current is not None:
                    raise ValueError("Multiple current map points")
                current = point
    if boss and "row" in boss:
        first = coord(boss)
        if nodes.setdefault(first, boss)["type"] != "Boss":
            raise ValueError("Invalid public boss point")
        # GetFullMap reports just the first boss. In StandardActMap the
        # publicly announced second boss is its only successor, one row up.
        if second_boss and not nodes[first].get("children"):
            last = (first[0] + 1, first[1])
            target = dict(type="Boss", row=last[0], col=last[1])
            if nodes.setdefault(last, target)["type"] != "Boss":
                raise ValueError("Second boss conflicts with the public map")
            nodes[first] = dict(nodes[first], children=[target])
    for choice in choices:
        previous = nodes.setdefault(coord(choice), choice)
        if previous["type"] != choice["type"]:
            raise ValueError("Selected room type disagrees with public map")
    graph = []
    for key, node in sorted(nodes.items()):
        targets = tuple(sorted(coord(e) for e in node.get("children") or ()))
        kind = node["type"]
        if kind == "Ancient" and not targets:
            targets = tuple(sorted(k for k in nodes if k[0] == 1))
        if (
            len(set(targets)) != len(targets)
            or any(k not in nodes or k[0] <= key[0] for k in targets)
            or (
                kind == "Boss"
                and targets
                and (len(targets) != 1 or nodes[targets[0]]["type"] != "Boss")
            )
        ):
            raise ValueError("Invalid public map edge")
        graph.append((key, kind, targets))
    return tuple(graph), current


class Profile(NamedTuple):
    """Bounds within one (elite count, pre, post) group of feasible paths."""

    halls: int
    rests: int
    to_fire: int
    shops: int
    pre_rests: int
    post_rests: int
    uncovered: int
    uncovered_ready: int

    def merge(self, other):
        return Profile(
            min(self.halls, other.halls),
            max(self.rests, other.rests),
            min(self.to_fire, other.to_fire),
            max(self.shops, other.shops),
            max(self.pre_rests, other.pre_rests),
            max(self.post_rests, other.post_rests),
            min(self.uncovered, other.uncovered),
            min(self.uncovered_ready, other.uncovered_ready),
        )


@dataclass(frozen=True)
class Paths:
    profiles: MappingProxyType
    counts: MappingProxyType
    depth: MappingProxyType
    paths: int
    cover: tuple
    fork_escape: bool


def _fold(kind, children, *, root=False):
    """Merge a real node, or a zero-step virtual root for the current screen."""
    if not children and kind != "Boss":
        return None
    shop, fire, elite, hall = (int(kind == k) for k in ("Shop", "RestSite", "Elite", "Monster"))
    fight = elite + hall
    flag = shop + fire * 2
    profiles = {}
    counts = {}
    here = int(not root)
    for name in COUNT:
        if name == "fight_including_boss":
            add = fight + (kind == "Boss")
        else:
            add = fight if name == "fight" else here if name == "steps" else int(kind == name)
        offsets = [(jump if name == "jumps" else 0, c.counts[name]) for c, jump in children]
        counts[name] = (
            add + min((j + v[0] for j, v in offsets), default=0),
            add + max((j + v[1] for j, v in offsets), default=0),
        )
    for name, add in (("fight", fight), ("Elite", elite), ("Unknown", int(kind == "Unknown"))):
        key = name + ".to_rest"
        counts[key] = (
            (0, 0)
            if fire
            else (
                add + min((c.counts[key][0] for c, _ in children), default=0),
                add + max((c.counts[key][1] for c, _ in children), default=0),
            )
        )
    depth = {}
    # This is stronger than an ordinary fork. At least one choice forces an
    # elite and a different choice still permits avoiding all remaining elites.
    fork = any(c.counts["Elite"][0] > 0 for c, _ in children) and any(
        c.counts["Elite"][0] == 0 for c, _ in children
    )
    for name in VISIBLE:
        # Bit i-1 means a path reaches this kind in exactly i steps. At a
        # virtual root the immediate choice is a fork at distance zero.
        value = int(
            (
                name == kind
                or (name == "fork" and len(children) > 1)
                or (name == "elite_fork" and fork)
            )
            and not root
        )
        for child, _ in children:
            value |= child.depth[name] << here
        depth[name] = value
    if kind == "Boss" and not children:
        profiles[(0, 0, 0)] = Profile(0, 0, 0, 0, 0, 0, 0, 0)
    for child, _ in children:
        for (n, pre, post), p in child.profiles.items():
            shape = (min(n + 1, 3), 0, pre) if elite else (n, flag | pre, post)
            data = Profile(
                0 if elite else hall + p.halls,
                p.rests + fire,
                0 if fire else fight + p.to_fire,
                p.shops + shop,
                0 if elite else p.pre_rests + fire,
                p.pre_rests if elite else p.post_rests,
                p.uncovered_ready if fire else p.uncovered + elite,
                p.uncovered if elite else p.uncovered_ready,
            )
            old = profiles.get(shape)
            profiles[shape] = data if old is None else old.merge(data)
    cover = tuple(
        int(bool(armed and elite))
        + max(
            (child.cover[int(bool(fire or (armed and not elite)))] for child, _ in children),
            default=0,
        )
        for armed in (False, True)
    )
    escape = (
        len(children) > 1
        and any(c.counts["Elite"][1] for c, _ in children)
        and any(c.counts["Elite"][0] == 0 for c, _ in children)
    )
    return Paths(
        MappingProxyType(profiles),
        MappingProxyType(counts),
        MappingProxyType(depth),
        sum(c.paths for c, _ in children) or 1,
        cover,
        escape or any(c.fork_escape for c, _ in children),
    )


def features(value, branches):
    if not value:
        return {}
    out = dict(
        paths=value.paths,
        log_paths=log2(value.paths),
        branches=branches,
        covered_by_rests=value.cover[0],
        covered_with_previous=value.cover[1],
        fork_escape=int(value.fork_escape),
    )
    for name, (lo, hi) in value.counts.items():
        out[name + ".min"], out[name + ".max"] = lo, hi
    for name, bits in value.depth.items():
        if bits:
            out[name + ".nearest"] = (bits & -bits).bit_length()
        for i, step in enumerate(BUCKETS):
            out[name + ".at." + step] = int(bool(bits >> i if i == 4 else bits & 1 << i))
    lo, hi = value.counts["Elite"]
    out.update(
        no_elite=int(lo == 0),
        possible_elite=int(hi > 0),
        forced_elite=int(lo > 0),
        restless=int(value.counts["RestSite"][0] == 0),
    )
    if hi:
        out.update(
            rest_forced_before_elite=1,
            rest_forced_after_elite=1,
            max_rests_before_elite=0,
            max_rests_after_elite=0,
        )
    for key in (
        "rest_before_elite",
        "rest_after_elite",
        "rest_both_sides",
        "shop_before_elite",
        "escape_to_rest",
        "escape_to_shop",
        "possible_prepared",
        "safe_prefix",
        "elite_without_rest",
    ):
        out[key] = 0
    for a in FLAGS:
        for b in FLAGS:
            out[f"joint.{a}.{b}"] = 0
    for (n, pre, post), p in value.profiles.items():
        group = str(n) if n < 3 else "3plus"
        for key, datum, fn in (
            ("max_rests", p.rests, max),
            ("min_fights_before_rest", p.to_fire, min),
            ("max_shops", p.shops, max),
            ("min_uncovered", p.uncovered, min),
            ("min_uncovered_with_previous", p.uncovered_ready, min),
        ):
            name = f"with_elites.{group}.{key}"
            out[name] = fn(out.get(name, datum), datum)
        if not n:
            out["max_rests_avoiding_elites"] = max(out.get("max_rests_avoiding_elites", 0), p.rests)
            out["escape_to_rest"] |= int(bool(pre & 2))
            out["escape_to_shop"] |= int(bool(pre & 1))
            continue
        out[f"joint.{FLAGS[pre]}.{FLAGS[post]}"] = 1
        out["rest_forced_before_elite"] &= int(bool(pre & 2))
        out["rest_forced_after_elite"] &= int(bool(post & 2))
        out["max_rests_before_elite"] = max(out["max_rests_before_elite"], p.pre_rests)
        out["max_rests_after_elite"] = max(out["max_rests_after_elite"], p.post_rests)
        key = f"before_elite.{FLAGS[pre]}.min_hallways"
        out[key] = min(out.get(key, p.halls), p.halls)
        out["rest_before_elite"] |= int(bool(pre & 2))
        out["rest_after_elite"] |= int(bool(post & 2))
        out["shop_before_elite"] |= int(bool(pre & 1))
        out["rest_both_sides"] |= int(bool(pre & post & 2))
        out["possible_prepared"] |= int(pre == 3)
        out["safe_prefix"] |= int(bool(pre & 2) and p.to_fire == 0)
        out["elite_without_rest"] |= int(not (pre & 2))
    return out


class Table:
    def __init__(self, topology):
        self.nodes = MappingProxyType({point: (kind, targets) for point, kind, targets in topology})
        rows = {}
        for point, kind, _ in topology:
            if kind not in ("Ancient", "Boss"):
                rows.setdefault(point[0], []).append(point)
        self.rows = MappingProxyType({k: tuple(v) for k, v in rows.items()})
        self._memo = {}
        self._frontiers = {}

    def next(self, key, charges):
        if key is None or (key[0] == 0 and key not in self.nodes):
            return tuple((p, 0) for p in self.rows.get(1, ()))
        if key not in self.nodes:
            return ()
        kind, edges = self.nodes[key]
        choices = [(p, 0) for p in edges]
        if charges and edges and kind not in ("Ancient", "Boss"):
            choices.extend((p, 1) for p in self.rows.get(key[0] + 1, ()) if p not in edges)
        return tuple(choices)

    def visit(self, key, charges):
        ident = (key, charges)
        if ident not in self._memo:
            kind = self.nodes[key][0]
            options = self.next(key, charges)
            children = [
                (c, jump)
                for point, jump in options
                if (c := self.visit(point, charges - jump)) is not None
            ]
            # A missing continuation cannot be pruned as a proven dead
            # end. Doing so can make a merely possible elite look forced.
            value = _fold(kind, children) if len(children) == len(options) else None
            self._memo[ident] = value, len(children)
        return self._memo[ident][0]

    def rows_from(self, roots, charges, *, branches=True):
        roots = tuple(roots)
        key = (roots, charges)
        if key in self._frontiers:
            context, rows = self._frontiers[key]
            return dict(context), {p: dict(row) for p, row in rows.items()} if branches else {}
        children, result = [], {}
        for point, jump in roots:
            if point not in self.nodes or jump > charges:
                continue
            entry = self.visit(point, charges - jump)
            if entry:
                children.append((entry, jump))
                row = features(entry, self._memo[point, charges - jump][1])
                row["jumps.min"] += jump
                row["jumps.max"] += jump
                result[point] = row
        context = (
            features(_fold(None, children, root=True), len(children))
            if len(roots) == len(children)
            else {}
        )
        if len(self._frontiers) < 64:
            self._frontiers[key] = context, result
            return dict(context), {p: dict(row) for p, row in result.items()} if branches else {}
        return context, result if branches else {}

    def blocked(self, point):
        edges = self.nodes[point][1]
        return all(self.nodes[p][0] == "Shop" for p in edges) if edges else None


@lru_cache(maxsize=32)
def table(topology):
    return Table(topology)
