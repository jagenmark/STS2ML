"""Private PERF-14 dispatch for decoded, single-board combat decisions."""

from . import projection as p
from .accelerated import CONTEXT, FastRows, insert_main
from .calc import calculator_hooks
from .dispatch import replace, scoped
from .staging import Sparse

PLAYER_KEYS = frozenset("hp max_hp block gold deck_size deck potions potion_slots relics".split())
DEFAULT = p.Hooks()


def equipment(player, refs, get, offset):
    """Cold path. Validate host addresses before caching an immutable inventory."""
    slots, belt = player.get("potion_slots"), player.get("potions") or ()
    if slots is not None:
        if any(type(x) is not int for x in slots) or sorted(x for x in slots if x != -1) != sorted(
            p.public._index(item, i) for i, item in enumerate(belt)
        ):
            raise ValueError("Invalid potion slots")
    items, local = [], {}
    for role, raw in (("potion", belt), ("relic", player.get("relics") or ())):
        for i, item in enumerate(raw):
            index = p.public._index(item, i) if role == "potion" else i
            if (role, index) in local:
                raise ValueError("Duplicate local address")
            if role == "potion" and slots is not None:
                local["potion_slot", slots.index(index)] = offset + len(items)
            local[role, index] = offset + len(items)
            items.append(get(item, role, refs))
    return tuple(items), local


def player_row(fast, player, powers, size):
    if size != player.get("deck_size", size):
        raise ValueError("Incomplete deck")
    info = p.health(player)
    info.update(deck_size=size, potion_occupancy=len(player.get("potions") or ()))
    if player.get("gold") is not None:
        info["gold"] = player["gold"]
    if player.get("potion_slots") is not None:
        info["potion_capacity"] = len(player["potion_slots"])
    return fast.player(info, player, powers)


SPEC = (
    CONTEXT.fields,
    CONTEXT.layout_id,
    p.MAIN["enemy"].fields.index("targetable"),
    p.PILES,
    p.Record,
    Sparse,
    insert_main,
    equipment,
    player_row,
    p.public._index,
)


@scoped
def project(
    state,
    actions,
    *,
    mode=1,
    event_bias=None,
    selection_source=None,
    hooks=DEFAULT,
    calculate=False,
    facts=None,
    on_projected=None,
    cache=None,
):
    if (
        not isinstance(cache, FastRows)
        or type(state) is not dict
        or type(state.get("player")) is not dict
        or state.get("decision") != "combat_play"
        or state.get("combat_state")
        or state.get("known_draw")
        or state.get("orbs")
        or state.get("osty")
        or hooks != DEFAULT
    ):
        return p.project(
            state,
            actions,
            mode=mode,
            event_bias=event_bias,
            selection_source=selection_source,
            hooks=hooks,
            calculate=calculate,
            facts=facts,
            on_projected=on_projected,
            cache=cache,
        )
    p.check(state, p.ROOT_KEYS)
    if state.get("pile_order", "unordered") != "unordered":
        raise ValueError("Unreviewed pile visibility")
    p.check(state["player"], PLAYER_KEYS)
    source = selection_source or state.get("selection_source") or {}
    if calculate:
        hooks, source = calculator_hooks(state, source, facts, cache)
    elif facts is not None:
        raise ValueError("Calc facts require calculate=True")
    board, candidates, pairs, bindings = cache.native.combat_project(
        cache, state, actions, source, SPEC
    )
    bias = tuple(event_bias) if event_bias is not None else (0.0,) * len(candidates)
    result = cache.validate(
        p.Decision(tuple(board), candidates, pairs, bindings, False, bias, mode)
    )
    if on_projected:
        on_projected()
    if hooks.forecast:
        cache.predict_all(state, board, hooks.forecast)
        result = replace(result, board=tuple(board))
    if hooks.calc:
        updated = cache.validate(hooks.calc(result))
        if (updated.bindings, updated.refs, updated.macro, updated.mode) != (
            result.bindings,
            result.refs,
            result.macro,
            result.mode,
        ):
            raise ValueError("Calc changed legal bindings")
        return updated
    return result
