"""Role-only projection for ordinary public combat observations in the pinned v92 model."""

from functools import lru_cache
from types import SimpleNamespace

from sts2rl.combat_search_v2 import encounters_v91, encounters_v91b
from sts2rl.combat_search_v2.silent_cards import history_counts
from sts2rl.combat_search_v2.state import (
    HAND_CAP, Card, Enemy, Intent, Relic, State, Variant,
    _indices, _powers, entry, integer, power,
)


class _FullProjection(Exception):
    pass


@lru_cache(maxsize=512)
def _role(card_id, kind, cost, target):
    # The pinned role kernels read only name, kind and resolved energy cost.
    # Cache only validated strings and integer costs, never a mutable observation.
    return Variant(entry(card_id), kind, cost, target)


def _check_numbers(fields):
    if fields:
        for value in fields.values():
            if type(value) is not int:
                raise _FullProjection


def _card(row):
    # The planner also constructs damage, keyword and modifier previews.
    # Restrict the shortcut to values that pass its numeric and sort checks;
    # delegate every unusual shape (including integer-valued floats) to it.
    if (type(row["id"]) is not str or type(row["type"]) is not str or
            type(row["target_type"]) is not str or type(row["cost"]) is not int or
            type(row.get("star_cost", -1)) is not int or type(row.get("upgrades", 0)) is not int):
        raise _FullProjection
    for key in ("enchantment_state", "affliction_state"):
        item = row.get(key)
        if item and (type(item["id"]) is not str or type(item.get("amount", 0)) is not int):
            raise _FullProjection
    for word in row.get("keywords") or ():
        if type(word) is not str:
            raise _FullProjection
    _check_numbers(row.get("stats"))
    for hit in row.get("damage_by_target") or ():
        if "damage" in hit and (type(hit["target_index"]) is not int or
                                type(hit["damage"]) is not int or type(hit.get("repeat", 1)) is not int):
            raise _FullProjection
    return _role(row["id"], row["type"], row["cost"], row["target_type"])


def _enemy(slot, row):
    name = entry(row["id"])
    # Resurrection and segment witnesses can append or replace physical slots.
    # Knowledge Demon also interprets the previous turns' selection history.
    if name in encounters_v91b.SEGMENTS or name == "KNOWLEDGE_DEMON" or row["hp"] <= 0:
        raise _FullProjection
    powers = _powers(row.get("powers"))
    intents = tuple(Intent(i["type"], integer(i["damage"]) if "damage" in i else None,
                           integer(i.get("hits", 1))) for i in row.get("intents") or ())
    return Enemy(slot, name, integer(row["hp"]), integer(row["max_hp"]), integer(row.get("block", 0)),
                 powers, intents, power(powers, "STRENGTH"), power(powers, "WEAK") > 0)


@lru_cache(maxsize=256)
def _relic_view(name, counter, used, status, stacks):
    return Relic(name, counter, used, (), status, stacks)


def _relic(row):
    _check_numbers(row.get("vars"))
    counter = row.get("counter")
    status = row.get("status", "Normal")
    if type(status) is not str:
        raise _FullProjection
    return _relic_view(entry(row["id"]), integer(counter) if counter is not None else None,
                       bool(row.get("is_used_up")), status, integer(row.get("stack_count", 1)))


def _build(view):
    if (view["decision"] != "combat_play" or view.get("observation_version") != 2 or
            view.get("pile_order") != "unordered" or len(view["hand"]) > HAND_CAP or not view["enemies"]):
        return None
    if "runtime_identity" in view and type(view["runtime_identity"]) is not dict:
        return None
    ctx, player = view["context"], view["player"]
    hand, enemies, potions = view["hand"], view["enemies"], player["potions"]
    foes = tuple(_enemy(slot, e) for slot, e in enumerate(enemies))
    for rows in (hand, enemies, potions):
        _indices(rows)
    for potion in potions:
        if type(potion["id"]) is not str or "target_type" not in potion or "can_use" not in potion:
            return None
        _check_numbers(potion.get("vars"))
    cards = []
    for slot, card in enumerate(hand):
        if "can_play" not in card:
            return None
        cards.append(Card(slot, _card(card)))
    piles = []
    for key in ("draw", "discard", "exhaust", "play"):
        rows = view[key + "_pile"]
        if integer(view.get(key + "_pile_count", len(rows))) != len(rows):
            return None
        # The two pile reductions count categories only, independent of order.
        piles.append(tuple(map(_card, rows)))
    powers = _powers(view.get("player_powers"))
    relics = tuple(map(_relic, player.get("relics", ())))
    # In v92 these are the only two state fields used for history inversion.
    counts = history_counts(hand, SimpleNamespace(powers=powers, relics=relics))
    board = State(
        integer(player["hp"]), integer(player["max_hp"]), integer(player.get("block", 0)),
        integer(view["energy"]), integer(view["max_energy"]), integer(view["round"]),
        integer(ctx["act"]), ctx["room_type"], powers, foes, tuple(cards), *piles,
        relics=relics, floor=integer(ctx.get("floor", 0)),
        seal_gold=integer(player["gold"]) if any(r.name == "SEAL_OF_GOLD" for r in relics) else 0,
        **counts,
    )
    if any(e.name in encounters_v91.PROFILES for e in foes):
        board = encounters_v91.project(board, view, view)
    return board


def role_board(view):
    """Return only the fields needed for role counts. Never use as a planner state."""
    try:
        return _build(view)
    except (_FullProjection, KeyError, TypeError, AttributeError, ArithmeticError, ValueError):
        # The full projector determines error precedence and unsupported reasons.
        return None
