"""An explicitly opted-in, offline greedy rule. PPO never calls this module."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from .base import projection, selection
from .deck import Card

VERSION = "schema16.single-removal.greedy.v1"


def removal_groups(state, decision, source=None):
    """Prove equality for every deck position compatible with each public card.

    FromDeckForRemoval can filter and sort curses first. A menu index, raw
    handle, or adjacent options do not identify positions in the actual deck.
    Ambiguous matches can be merged only if *all* assignments leave the same
    ordered deck. Include every public card field, including modifiers.
    """
    singletons = tuple((i,) for i in range(len(decision.menu)))
    try:
        return _verified_groups(state, decision, source, singletons)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        # A caller may offer an incomplete or stale view for an otherwise
        # valid, already projected menu. No exception changes the bindings.
        return singletons


def _verified_groups(state, decision, source, singletons):
    if (
        not decision.macro
        or state.get("decision") != "card_select"
        or type(state.get("max_select")) is not int
        or type(state.get("min_select")) is not int
        or state.get("max_select") != 1
        or state.get("min_select") not in (0, 1)
        or state.get("subset_progress") is not None
        or state.get("in_combat")
        or state.get("combat_state")
        or not state.get("player", {}).get("deck")
    ):
        return singletons
    embedded = state.get("selection_source")
    source = selection.provenance(state, source or embedded)
    if embedded and selection.provenance(state, embedded) != source:
        return singletons
    if source.get("entry") != "FromDeckForRemoval" or source["purpose"] != "remove":
        return singletons
    # A service hook has no model ID in trace.decode. Allow only the
    # single-removal services and unambiguous single permanent model causes.
    # Wellspring also grants Guilty, and Pael's Tooth returns chosen cards.
    if source.get("id") not in (
        None,
        "RELIC.PRECISE_SCISSORS",
        "EVENT.DOORS_OF_LIGHT_AND_DARK",
        "EVENT.ZEN_WEAVER",
    ):
        return singletons
    expected_family = source["id"].partition(".")[0] if source.get("id") else "HOOK"
    if source.get("family", expected_family) != expected_family or any(
        key in source for key in ("level", "upgrades", "result_id")
    ):
        return singletons
    if (state.get("card_selection") or {}).get("kind", "remove") != "remove":
        return singletons
    if any(row.role not in ("select_cards", "skip_select") for row in decision.menu):
        return singletons
    expected, _ = projection.context(state, state, source)

    def binding(ctx):
        return [r for r in ctx.children if r.relation == "source"]

    if len(binding(expected)) != 1 or binding(expected) != binding(decision.board[0]):
        return singletons

    # Compare normalized deck-role projections without looking at external IDs.
    deck = tuple(projection.card(c, "deck", {}).public_key() for c in state["player"]["deck"])
    if deck != tuple(r.public_key() for r in decision.board if r.role == "deck"):
        return singletons
    candidates = [i for i, r in enumerate(decision.board) if r.role == "selectable"]
    if len(candidates) != len(state["cards"]):
        return singletons
    keys = {}
    for i, raw in zip(candidates, state["cards"], strict=True):
        if projection.card(raw, "selectable", {}, membership="undecided") != decision.board[i]:
            return singletons
        card = Card.read(decision.board[i])
        if card.removable is False or "Eternal" in card.keywords:
            return singletons
        keys[i] = projection.card(raw, "deck", {}).public_key()
    if Counter(keys.values()) - Counter(deck):
        return singletons
    positions = defaultdict(list)
    for position, key in enumerate(deck):
        positions[key].append(position)

    classes = defaultdict(list)
    seen = set()
    for i, (row, (a, b)) in enumerate(zip(decision.menu, decision.refs, strict=True)):
        if row.role == "skip_select":
            classes[("skip", i)].append(i)
            continue
        if a not in keys or b != -1 or a in seen or row.reasons:
            return singletons
        seen.add(a)
        key = keys[a]
        outcomes = {deck[:j] + deck[j + 1 :] for j in positions[key]}
        # Mad Science can carry different, unobserved Tinker Time riders
        # under an identical card ID and identical stat placeholders.
        if len(outcomes) == 1 and decision.board[a].identity != "CARD.MAD_SCIENCE":
            # Siblings share the verified initiating source. Also require an
            # identical selected card and calculated selector consequences.
            classes[(key, outcomes.pop(), row.public_key())].append(i)
        else:
            classes[("uncertain", i)].append(i)
    if seen != set(keys):
        return singletons
    return tuple(tuple(members) for members in classes.values())


@dataclass(frozen=True)
class Receipt:
    rule: str
    groups: tuple
    group_scores: tuple
    baseline: int
    selected: int
    post_bias_logits: tuple
    public_sha256: str | None = None


def choose(post_bias_logits, *, groups=None):
    """Score only legal siblings after event bias and any S16 corrections."""
    logits = tuple(float(x) for x in post_bias_logits)
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("Invalid legal scores")
    baseline = max(range(len(logits)), key=logits.__getitem__)
    if groups is None:
        return baseline, None
    groups = tuple(tuple(members) for members in groups)
    if (
        not all(groups)
        or any(type(i) is not int for members in groups for i in members)
        or sorted(i for members in groups for i in members) != list(range(len(logits)))
    ):
        raise ValueError("Expected an exhaustive disjoint partition of the legal menu")
    # Center all groups by a common maximum to retain multiplicity even
    # when the logits have a very large common offset.
    offset = logits[baseline]

    def score(members):
        maximum = max(logits[i] for i in members)
        return (maximum - offset) + math.log(
            math.fsum(math.exp(logits[i] - maximum) for i in members)
        )

    scores = tuple(score(g) for g in groups)
    winner = max(range(len(groups)), key=lambda j: (scores[j], -min(groups[j])))
    picked = min(groups[winner])
    return picked, Receipt(VERSION, groups, scores, baseline, picked, logits)


def receipt_path(directory):
    return Path(directory) / (VERSION + ".jsonl")


def save_receipts(directory, receipts):
    """Exclusive file and distinct format. Never append to an S15 evaluation."""
    path = receipt_path(directory)
    data = tuple(receipts)
    if not data or any(not isinstance(r, Receipt) or r.rule != VERSION for r in data):
        raise ValueError("Expected grouped greedy receipts only")
    encoded = "".join(json.dumps(asdict(r), allow_nan=False, sort_keys=True) + "\n" for r in data)
    with path.open("x", encoding="utf-8") as output:
        output.write(encoded)
    return path
