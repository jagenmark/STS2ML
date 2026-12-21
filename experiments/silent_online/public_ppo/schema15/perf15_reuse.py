"""Read-only consecutive public-input counters for the isolated PERF-15 audit.

Keys are exact tuples and bytes. Python hashes only locate candidates. Histograms
record a hypothetical lookup by content at fixed actor weights. A repeated Python
object is evidence of existing reuse, not a proof of a hit in the native cache.
"""

from collections import Counter
from dataclasses import dataclass

from .native_actor import Staged

PROJECTIONS = ("tag", "numeric", "prior", "history", "qkv")


@dataclass
class Snapshot:
    trajectory: object
    step: int | None
    position: int | None
    phase: str
    turn: int | None
    scored: bool
    rows: dict
    # Keep one frame alive so that object IDs cannot be recycled between observations.
    owners: tuple


def _inputs(d, staged):
    # Forced decisions normally skip scoring. Use an independent owner for analysis,
    # leaving the collector's own packer, cache and control flow untouched.
    s = staged if staged is not None else Staged(d)
    _, offset, layout, flags, ordinal, values, ids, frozen, _, _ = (a.tobytes() for a in s.arrays)
    off = memoryview(offset).cast("I")
    prior = tuple(frozen[j : j + 512] for j in range(0, len(frozen), 512))
    owners = tuple(row for root in (*d.board, *d.menu) for row in root.walk())
    if len(owners) != len(s.nodes) or len(prior) != s.input.priors:
        raise ValueError("Unaligned PERF-15 actor forest")
    rows = {name: [] for name in (*PROJECTIONS, "base", "fused", "board", "menu", "tokens")}
    rows["prior"] = [("static", key, None) for key in prior]
    roots, children, targets, weights = [], [], [], []
    start = 0
    # Rebase tag and CSR offsets, dereference interned prior indices. Preserve the
    # actual ordered tag IDs, layout, flags, ordinals and binary32 payload.
    for i, (end, tag_end, slot, target, kind, weight) in enumerate(s.nodes.tolist()):
        row = owners[i]
        role, ident = row.role, id(row)
        a, b = off[i : i + 2]
        numeric = (layout[2 * i : 2 * i + 2], flags[i], ordinal[a:b], values[4 * a : 4 * b])
        tag = ids[4 * start : 4 * tag_end]
        start = tag_end
        base = (tag, numeric, prior[slot] if slot >= 0 else None)
        rows["tag"].append((role, tag, ident))
        rows["numeric"].append((role, numeric, ident))
        rows["base"].append((role, base, ident))
        if kind:
            roots.append(i)
        children.append(end)
        targets.append(target)
        weights.append(weight)

    # Enemy subtrees are resolved before dependent previews, as in records().
    # A child weight belongs to the add into its parent, not the child's own norm.
    fused = [None] * len(owners)

    def visit(i):
        target = targets[i]
        if target >= 0 and fused[target] is None:
            raise ValueError("Unresolved PERF-15 preview target")
        parts = []
        j = i + 1
        while j < children[i]:
            parts.append((weights[j], visit(j)))
            j = children[j]
        key = (rows["base"][i][1], fused[target] if target >= 0 else None, tuple(parts))
        fused[i] = key
        return key

    for enemy in (True, False):
        for i in roots:
            if (owners[i].role == "enemy") == enemy:
                visit(i)
    rows["fused"] = [(r.role, k, id(r)) for r, k in zip(owners, fused, strict=True)]
    histories = {"history": [], "past_enemy": []}
    for index, i in enumerate(roots):
        row = owners[i]
        role = row.role
        if index >= len(d.board):
            rows["menu"].append((role, row, id(row)))
            continue
        rows["board"].append((role, row, id(row)))
        if role in histories:
            histories[role].append((weights[i], fused[i]))
            rows["history"].append((role, fused[i], id(row)))
        else:
            rows["tokens"].append((role, fused[i], id(row)))
    for role, parts in histories.items():
        if parts:
            rows["tokens"].append((role, tuple(parts), None))
    # tokens excludes CLS. qkv includes it because block 0 projects it too.
    rows["qkv"] = [("cls", b"CLS", None), *rows["tokens"]]
    if len(rows["qkv"]) != s.input.board or len(rows["menu"]) != s.input.menu:
        raise ValueError("Unaligned PERF-15 gathered tokens")
    return rows, owners


def _compare(previous, current):
    """Compare within role. Multiset intersection uses each old occurrence once.

    Position, multiset and object identity are independent maximum matches.
    'rebuilt' counts the excess of equal occurrences over equal-object matches.
    'lookup' allows fan-out of an exact old key to multiple current locations.
    """
    by_role = {}
    available = Counter((role, key) for role, key, _ in previous)
    same = Counter((role, key, ident) for role, key, ident in previous if ident is not None)
    for i, item in enumerate(current):
        role, key, ident = item
        pair = (role, key)
        if role not in by_role:
            by_role[role] = Counter()
        out = by_role[role]
        out["total"] += 1
        if i < len(previous) and previous[i][:2] == pair:
            out["slot"] += 1
        if pair in available:
            out["lookup"] += 1
            if available[pair]:
                available[pair] -= 1
                out["equal"] += 1
        if ident is not None and same[item]:
            same[item] -= 1
            out["identity"] += 1
    # Pooled history slots and interned prior matrix rows are not Records.
    # Their object-identity coverage is undefined.
    synthetic = {role for role, _, ident in current if ident is None}
    for role, out in by_role.items():
        if role not in synthetic:
            out["rebuilt"] = out["equal"] - out["identity"]
    return by_role


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict):
            _merge(dst.setdefault(k, {}), v)
        else:
            dst[k] = dst.get(k, 0) + v


def aggregate(reports):
    """Add worker counters without averaging ratios across unequal samples."""
    result = {}
    for report in reports:
        _merge(result, report)
    return result


def _transition(before, after):
    if before.phase == after.phase == "combat_play":
        if before.turn is None or after.turn is None:
            return "combat_unknown_turn"
        return "combat_same_turn" if before.turn == after.turn else "combat_changed_turn"
    return before.phase + "->" + after.phase


class Reuse:
    """Keep adjacent nonterminal decisions in one actor version per instance.

    'board' and 'menu' compare the immutable roots (not command bindings).
    'tokens' compares the gathered board slots, including pooled histories.
    'base' and 'fused' include every row in both forests. 'scored' requires
    two real scorer submissions. Projection histograms ignore role labels
    once the complete binary inputs match, and include CLS for first QKV.
    """

    def __init__(self):
        self.previous = {}
        self.data = dict(counts=Counter(), all={}, scored={}, transitions={}, histograms={})

    def observe(
        self,
        lane,
        decision,
        staged,
        *,
        trajectory=None,
        step=None,
        position=None,
        phase="unknown",
        turn=None,
    ):
        rows, owners = _inputs(decision, staged)
        after = Snapshot(trajectory, step, position, phase, turn, staged is not None, rows, owners)
        before = self.previous.get(lane)
        self.previous[lane] = after
        counts = self.data["counts"]
        counts["decisions"] += 1
        counts["scored"] += int(after.scored)
        if after.scored:
            for name in PROJECTIONS:
                counts["scored_" + name] += len(rows[name])
        if (
            before is None
            or before.trajectory != trajectory
            or (position is not None and position - 1 != before.position)
            or (step is not None and step - 1 != before.step)
        ):
            counts["breaks"] += 1
            return
        scored = before.scored and after.scored
        counts["pairs"] += 1
        counts["scored_pairs"] += int(scored)
        if len(before.rows["tokens"]) == len(rows["tokens"]) and all(
            a[:2] == b[:2] for a, b in zip(before.rows["tokens"], rows["tokens"])
        ):
            counts["equal_boards"] += 1
            counts["scored_equal_boards"] += int(scored)
        transition = self.data["transitions"].setdefault(_transition(before, after), {})
        _merge(transition, dict(pairs=1, scored_pairs=int(scored)))
        for family, items in rows.items():
            previous = before.rows[family]
            if scored and family in PROJECTIONS:
                keys = {key for _, key, _ in previous}
                miss = sum(key not in keys for _, key, _ in items)
                histogram = self.data["histograms"].setdefault(family, Counter())
                histogram[f"{len(items)},{miss}"] += 1
            if family == "qkv":
                continue
            metrics = _compare(previous, items)
            _merge(self.data["all"].setdefault(family, {}), metrics)
            if scored:
                _merge(self.data["scored"].setdefault(family, {}), metrics)
            if family in ("board", "tokens", "base", "fused", "menu"):
                for out in metrics.values():
                    _merge(transition.setdefault(family, {}), out)

    def report(self):
        return aggregate([self.data])
