"""S14-03 public action rows and exact, external command bindings.

Pass one public host state, its original legal commands and encode_public(state).
The input order is also the candidate order. Only the verb and public effects
enter action features. The two references address local public records, never
engine IDs, menu offsets or action priors. Keep bindings outside tensorization.

The caller owns snapshot validation and optional policy restrictions (e.g.
committed smith and already paid shop purchases). We validate public addresses
and command shapes without importing a runtime or constructing new commands.
Flat selections of more than two cards need a wider reference contract.
"""

from itertools import combinations


_UNTARGETED = {"Self", "AnyPlayer", "None", "All", "AllEnemies", "RandomEnemy",
               "TargetedNoCreature"}


def _key(kind, args):
    # In Python False, 0 and 0.0 would otherwise address the same entity.
    if (type(kind) is not str or not isinstance(args, dict)
            or any(type(k) is not str or type(v) not in (int, str) for k, v in args.items())):
        raise ValueError("Malformed command")
    return kind, tuple(sorted(args.items()))


def _indexed(items, *, targets=False):
    result = {}
    for offset, item in enumerate(items):
        if targets and (item["hp"] <= 0 or not item.get("targetable", True) or item.get("is_reviving")):
            continue
        index = item.get("index", offset)
        if type(index) is not int or index < 0 or index in result:
            raise ValueError("Invalid or ambiguous host index")
        result[index] = item
    return result


def _combat(state, add):
    # A reviving body can have a sentinel index shared with other bodies.
    targets = _indexed(state["enemies"], targets=True)
    for role, items, enabled, kind, field in (
        ("hand", state["hand"], "can_play", "play_card", "card_index"),
        ("potion", state["player"].get("potions", ()), "can_use", "use_potion", "potion_index"),
    ):
        for index, item in _indexed(items).items():
            if not item[enabled]:
                continue
            args = {field: index}
            target = item.get("target_type")
            if target == "AnyEnemy":
                damage = {}
                for preview in item.get("damage_by_target") or ():
                    enemy = preview["target_index"]
                    if type(enemy) is not int or enemy in damage:
                        raise ValueError("Ambiguous damage preview")
                    damage[enemy] = preview.get("damage")
                for enemy in targets:
                    features = {"preview_damage": damage[enemy]} if damage.get(enemy) is not None else {}
                    add(kind, dict(args, target_index=enemy), (role, index), ("enemy", enemy),
                        features=features)
            elif target in _UNTARGETED:
                add(kind, args, (role, index))
            else:
                raise ValueError(f"Unsupported target type {target!r}")
    add("end_turn", {})
    # Only the revised host explicitly grants combat discard. Missing means
    # legacy menu, even if a potion is usable. Preserve all old action indices.
    for i, potion in _indexed(state["player"].get("potions", ())).items():
        if potion.get("can_discard") is True:
            add("discard_potion", {"potion_index": i}, ("potion", i))


def _selection(state, add):
    cards = list(_indexed(state["cards"]))
    lo, hi = state["min_select"], min(len(cards), state["max_select"])
    if not 0 <= lo <= hi:
        raise ValueError("Invalid selection bounds")
    progress = state.get("subset_progress")
    if progress is not None:
        cursor, selected = progress["cursor"], progress["selected"]
        if (type(cursor) is not int or not 0 <= cursor < len(cards) or len(selected) > hi
                or any(type(i) is not int for i in selected)
                or [i for i in cards[:cursor] if i in selected] != list(selected)):
            raise ValueError("Invalid sequential selection")
        index = cards[cursor]
        if len(selected) + len(cards) - cursor - 1 >= lo:
            add("omit_card", {"card_index": index}, ("selectable", index))
        if len(selected) < hi:
            add("include_card", {"card_index": index}, ("selectable", index))
        if cursor == 0 and lo and state.get("can_skip"):
            add("skip_select", {}, optional=True)
        return
    if hi > 2:
        raise ValueError("Flat selections with more than two references are unsupported")
    if not lo:
        add("skip_select", {})
    for size in range(max(1, lo), hi + 1):
        for chosen in combinations(cards, size):
            add("select_cards", {"indices": ",".join(map(str, chosen))},
                *(("selectable", i) for i in chosen))
    if lo and state.get("can_skip"):
        add("skip_select", {}, optional=True)


def _shop(state, add):
    player = state["player"]
    gold = player["gold"]
    for role in ("card", "relic", "potion"):
        for i, item in _indexed(state.get(role + "s", ())).items():
            if not item.get("is_stocked") or item["cost"] > gold:
                continue
            if role == "potion" and not item.get("can_procure", len(player["potions"]) < 2):
                continue
            add("buy_" + role, {role + "_index": i}, ("shop_" + role, i), optional=True)
    add("leave_room", {})
    if state.get("card_removal_available") and state["card_removal_cost"] <= gold:
        add("remove_card", {}, features={"cost": state["card_removal_cost"]})
    for i, potion in _indexed(player["potions"]).items():
        if -1 not in player.get("potion_slots", ()) and potion.get("can_discard", True):
            add("discard_potion", {"potion_index": i}, ("potion", i), optional=True)
        if potion.get("can_use"):
            add("use_potion", {"potion_index": i}, ("potion", i), optional=True)


def visit_actions(state, add, *, potion_extension=False):
    """Visit public command shapes in host order. The caller applies episode restrictions."""
    phase = state["decision"]
    if phase == "combat_play":
        _combat(state, add)
    elif phase == "card_reward":
        for i in _indexed(state["cards"]):
            add("select_card_reward", {"card_index": i}, ("reward", i))
        if state.get("can_skip"):
            add("skip_card_reward", {})
        for i, option in enumerate(state.get("reward_alternatives") or ()):
            if option not in ("REROLL", "SACRIFICE"):
                raise ValueError("Unsupported reward alternative")
            add("choose_card_reward_alternative", {"option_id": option}, ("alternative", i))
    elif phase == "map_select":
        for node in state["choices"]:
            row, col = node["row"], node["col"]
            add("select_map_node", {"row": row, "col": col}, ("map", row, col))
    elif phase in ("event_choice", "rest_site"):
        enabled = False
        for i, option in _indexed(state["options"]).items():
            if not option.get("is_locked") and option.get("is_enabled", True):
                add("choose_option", {"option_index": i}, ("option", i))
                enabled = True
        if not enabled or (phase == "rest_site" and state.get("can_leave")):
            add("leave_room", {}, optional=enabled)
    elif phase == "bundle_select":
        for i in range(len(state["bundles"])):
            add("select_bundle", {"bundle_index": i}, ("bundle", i))
    elif phase == "card_select":
        _selection(state, add)
    elif phase == "shop":
        _shop(state, add)
    else:
        raise ValueError(f"Unsupported decision {phase!r}")

    # The optional out-of-combat potion extension can supply additional
    # commands. Never create them or treat a pending reward swap as a use.
    if (potion_extension and phase in ("map_select", "card_reward", "rest_site", "event_choice")
            and not state.get("in_combat") and not state.get("from_event")
            and not any(o.get("option_id") == "POTION_KEEP" for o in state.get("options", ()))):
        for i, potion in _indexed(state.get("player", {}).get("potions", ())).items():
            if potion.get("can_use") and potion.get("target_type") in ("Self", "AnyPlayer", "None"):
                add("use_potion", {"potion_index": i}, ("potion", i), optional=True)


def _resolve(public, owners, key):
    """Keep the resolver out of the Cython menu closure so it cannot retain its own frame."""
    if key is None:
        return -1
    row = public["refs"].get(key)
    if type(row) is not int or not 0 <= row < len(public["records"]):
        raise ValueError(f"Missing or invalid public reference {key}")
    if owners.setdefault(row, key) != key:
        raise ValueError(f"Aliased public reference {key}")
    return row


def encode_actions(state, actions, public):
    """Align the supplied legal menu with public features or reject it as a whole."""
    bindings = list(actions)
    if not bindings:
        raise ValueError("Empty action menu")
    pending = {}
    for i, action in enumerate(bindings):
        key = _key(action.kind, action.args)
        if key in pending:
            raise ValueError(f"Duplicate command {key}")
        pending[key] = i

    records = [None] * len(bindings)
    refs = [None] * len(bindings)
    owners = {}

    def add(kind, args, first=None, second=None, *, optional=False, features=None):
        key = _key(kind, args)
        i = pending.pop(key, None)
        if i is None:
            if optional:
                return
            raise ValueError(f"Missing or ambiguous command {key}")
        records[i] = {"kind": kind, **(features or {})}
        refs[i] = _resolve(public, owners, first), _resolve(public, owners, second)

    visit_actions(state, add, potion_extension=True)
    if pending:
        raise ValueError(f"Unexpected command {next(iter(pending))}")
    return {"records": records, "refs": refs, "bindings": bindings}
