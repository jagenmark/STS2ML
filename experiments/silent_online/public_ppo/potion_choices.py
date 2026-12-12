"""Optional Schema 13 out-of-combat potion choices, using public host data only."""


def extend_actions(state, actions, fingerprint, native):
    """Append usable untargeted potions to an existing, validated menu.

    Called by both the actor and the session's independent command check.
    Combat and shops already have their own rules. A pending reward swap must
    finish before the inventory can change again.
    """
    if state["decision"] not in ("map_select", "card_reward", "rest_site", "event_choice"):
        return
    if state.get("in_combat") or state.get("from_event"):
        return
    if any(option.get("option_id") == "POTION_KEEP" for option in state.get("options", ())):
        return
    for potion in state["player"].get("potions") or ():
        if not potion.get("can_use") or potion.get("target_type") not in ("Self", "AnyPlayer", "None"):
            continue
        args = {"potion_index": potion["index"]}
        actions.append(native.Action(native.digest(["use_potion", args])[:20], "use_potion", args, fingerprint))
