# cython: language_level=3, nonecheck=True
"""Role-only projection for ordinary public combat observations in the pinned v92 model."""

from collections import namedtuple
from functools import lru_cache
from types import SimpleNamespace

from public_cache import with_session_globals

from sts2rl.combat_search_v2 import encounters_v91, encounters_v91b
from sts2rl.combat_search_v2.silent_cards import history_counts
from sts2rl.combat_search_v2.state import (
    HAND_CAP, Intent, Relic, Variant, _public_prompt,
    entry, integer,
)


def _number(value):
    # Preserve the certified treatment of bools, floats and unusual numeric types.
    return value if type(value) is int else integer(value)


class _FullProjection(Exception):
    pass


@lru_cache(maxsize=512)
def _role(card_id, kind, cost, target, upgrade):
    # The pinned role kernels read only name, kind and resolved energy cost.
    # Cache only validated strings and integer costs, never a mutable observation.
    return Variant(entry(card_id), kind, cost, target, upgrade)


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
    return _role(row["id"], row["type"], row["cost"], row["target_type"], row.get("upgrades", 0))


# Only these fields are read by the pinned v91 projection, its attack
# helper and the retained-hand kernel. Never pass these records to the planner.
_Card = namedtuple("_Card", "slot variant")
_Enemy = namedtuple("_Enemy", (
    "slot name hp max_hp block powers intents attack_delta v91_moves v91_previous "
    "slow_plays shell_damage skittish_used stolen_gold"
), defaults=(0, (), (), 0, 0, False, 0))


def _replace(row, **changes):
    return row._replace(**changes)


# Run the pinned code with its own globals left untouched. Its immutable update
# targets are now our local named tuples instead of full planning dataclasses.
_project_roles = with_session_globals(encounters_v91.project, replace=_replace)
_project_witness = with_session_globals(encounters_v91b.project, replace=_replace)


def _special(view, enemies, public):
    # v91b.project can append or replace physical slots from the visible turn
    # history. Retain the full projector for prompts, mixed groups, missing
    # observations, nonpositive HP and unusual Knowledge Demon histories.
    names = {e.name for e in enemies}
    segments = names.intersection(encounters_v91b.SEGMENTS)
    if not segments and "KNOWLEDGE_DEMON" not in names:
        return False
    history = view.get("public_combat_history")
    if public is not None or type(history) is not list or not history:
        raise _FullProjection
    if segments:
        if names != segments:
            raise _FullProjection
    else:
        if len(enemies) != 1 or type(view.get("round")) is not int or not 1 <= view["round"] <= 1000:
            raise _FullProjection
        # The separate curse ordinal is only used by the planner. Check the
        # exact row shapes it can read before omitting that unrelated field.
        for turn in history:
            rows = turn["enemies"]
            if (type(turn["round"]) is not int or type(rows) is not list or len(rows) != 1
                    or rows[0]["id"] != "MONSTER.KNOWLEDGE_DEMON"):
                raise _FullProjection
            if type(rows[0].get("intents")) is not list:
                raise _FullProjection
            for intent in rows[0]["intents"]:
                if type(intent.get("type")) is not str:
                    raise _FullProjection
    return True


def _power_rows(rows):
    if not rows:
        return ()
    result = []
    names = set()
    for row in rows:
        if type(row["id"]) is not str or type(row["amount"]) is not int:
            raise _FullProjection
        name = entry(row["id"]).removesuffix("_POWER")
        if name in names:
            raise _FullProjection
        names.add(name)
        result.append((name, row["amount"]))
    result.sort()
    return tuple(result)


def _enemy(slot, row):
    name = entry(row["id"])
    if row["hp"] <= 0:
        raise _FullProjection
    powers = _power_rows(row.get("powers"))
    intents = tuple([Intent(i["type"], _number(i["damage"]) if "damage" in i else None,
                           _number(i.get("hits", 1))) for i in row.get("intents") or ()])
    return _Enemy(slot, name, _number(row["hp"]), _number(row["max_hp"]), _number(row.get("block", 0)),
                 powers, intents)


@lru_cache(maxsize=256)
def _relic_view(name, counter, used, status, stacks):
    return Relic(name, counter, used, (), status, stacks)


def _relic(row):
    _check_numbers(row.get("vars"))
    counter = row.get("counter")
    status = row.get("status", "Normal")
    if type(status) is not str:
        raise _FullProjection
    return _relic_view(entry(row["id"]), _number(counter) if counter is not None else None,
                       bool(row.get("is_used_up")), status, _number(row.get("stack_count", 1)))


# Validate the input fields even when the role reductions ignore them.
_Roles = namedtuple("_Roles", (
    "hp max_hp block energy max_energy round act room powers enemies hand "
    "draw discard exhaust play relics floor seal_gold attacks_this_turn "
    "discards_this_turn draws_this_combat shivs_this_turn encounters_complete_v91 "
    "silent_cards_v66 silent_cards_v67 prompt combat_bugs_v91b reattach_pending "
    "combat_ascension draw_select_v91b_v2"
), defaults=(-1, -1, -1, -1, False, True, True, None, False, False, 10, True))


_validate_prompt = with_session_globals(_public_prompt, replace=_replace)


def _build(view, public=None):
    if public is not None:
        source = public.get("selection_source") or {}
        if (public.get("decision") != "card_select" or not public.get("in_combat")
                or public.get("combat_state") is not view or source.get("kind") != "play_card"
                or entry(source.get("id", "")) not in ("SURVIVOR", "ACROBATICS", "PREPARED", "DAGGER_THROW")):
            return None
    if (view["decision"] != "combat_play" or view.get("observation_version") != 2 or
            view.get("pile_order") != "unordered" or len(view["hand"]) > HAND_CAP or not view["enemies"]):
        return None
    if "runtime_identity" in view and type(view["runtime_identity"]) is not dict:
        return None
    ctx, player = view["context"], view["player"]
    hand, enemies, potions = view["hand"], view["enemies"], player["potions"]
    foes = tuple(_enemy(slot, e) for slot, e in enumerate(enemies))
    special = _special(view, foes, public)
    # Validate exactly the physical indices checked by v92. Neither their
    # order nor the tuple itself is consumed by the role reductions.
    for rows in (hand, enemies, potions):
        seen = set()
        for row in rows:
            index = _number(row["index"])
            if index in seen:
                raise _FullProjection
            seen.add(index)
    for potion in potions:
        if type(potion["id"]) is not str or "target_type" not in potion or "can_use" not in potion:
            return None
        _check_numbers(potion.get("vars"))
    cards = []
    for slot, card in enumerate(hand):
        if "can_play" not in card:
            return None
        cards.append(_Card(slot, _card(card)))
    piles = []
    for key in ("draw", "discard", "exhaust", "play"):
        rows = view[key + "_pile"]
        if _number(view.get(key + "_pile_count", len(rows))) != len(rows):
            return None
        # The two pile reductions count categories only, independent of order.
        piles.append(tuple([_card(row) for row in rows]))
    powers = _power_rows(view.get("player_powers"))
    relics = tuple([_relic(r) for r in player.get("relics", ())])
    # In v92 these are the only two state fields used for history inversion.
    counts = history_counts(hand, SimpleNamespace(powers=powers, relics=relics))
    profiled = any(e.name in encounters_v91.PROFILES for e in foes)
    board = _Roles(
        _number(player["hp"]), _number(player["max_hp"]), _number(player.get("block", 0)),
        _number(view["energy"]), _number(view["max_energy"]), _number(view["round"]),
        _number(ctx["act"]), ctx["room_type"], powers, foes, tuple(cards), *piles,
        relics=relics, floor=_number(ctx.get("floor", 0)),
        seal_gold=_number(player["gold"]) if any(r.name == "SEAL_OF_GOLD" for r in relics) else 0,
        **counts,
    )
    if profiled:
        board = _project_roles(board, view if public is None else public, view)
    if special:
        board = _project_witness(board, view)
    if public is not None:
        # Only the four ordinary play prompts above reach this path. v92 treats
        # them identically for both values of late_prompts, and validates the
        # enclosing selection by card ID, upgrade status and physical indices.
        _validate_prompt(public, board)
    return board


def role_board(view, public=None):
    """Return only the fields needed for role counts. Never use as a planner state."""
    try:
        return _build(view, public)
    except (_FullProjection, KeyError, TypeError, AttributeError, ArithmeticError, ValueError):
        # The full projector determines error precedence and unsupported reasons.
        return None
