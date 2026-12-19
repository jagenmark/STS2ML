"""ARCH-15 offline public combat projection. No imports from the live runner.

Use encode(state, actions) instead of the two reference encoders on an offline
sample. The caller still supplies the legal menu, in its original order.
"""
import hashlib
import json

from schema14_actions import encode_actions
from schema14_macro import vocabulary as macro_vocabulary
from schema14_public import encode_public


GROUPS = {
    "energy": ("cost_without_free", "free_charges", "consumes_free", "grants_free_skill"),
    "repeat": ("grants_skill_replays", "replay_expires_eot", "consumes_skill_replay",
               "play_count", "affordable_skill_followups"),
    "target": ("block_removed", "artifact_removed", "vulnerable_applied"),
    "cards": ("draw_count", "discard_count", "shivs_created", "dex_loss_per_turn"),
}
ALL = frozenset(GROUPS)
MARKER = json.dumps(["present", GROUPS["energy"][0]])
FREE = {"Skill": "POWER.FREE_SKILL_POWER", "Attack": "POWER.FREE_ATTACK_POWER",
        "Power": "POWER.FREE_POWER_POWER"}


_FOLLOWUP_LIMITS = {"POWER.VOID_FORM_POWER", "POWER.SMOGGY_POWER", "POWER.ENCORE_POWER",
                    "POWER.RINGING_POWER", "POWER.SLOTH_POWER"}


def vocabulary():
    """Append after the macro extension. Ablations keep identical vocabularies."""
    vocab, info = macro_vocabulary()
    for fields in GROUPS.values():
        for field in fields:
            for tag in ("present", "number"):
                key = json.dumps([tag, field])
                if key in vocab:
                    raise ValueError(f"Duplicate sequencing term {key}")
                vocab[key] = len(vocab)
    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode())
    info.update(sequencing="silent-offline-v1", vocab_sha256=digest.hexdigest(), size=len(vocab))
    return vocab, info


def extend_rows(tensor):
    """Zero-extend one baseline embedding or matching Adam moment, out of place."""
    import torch

    old, _ = macro_vocabulary()
    if tensor.ndim != 2 or tensor.shape[0] != len(old):
        raise ValueError("Expected the baseline macro vocabulary row count")
    extra = len(vocabulary()[0]) - len(old)
    return torch.cat((tensor, tensor.new_zeros(extra, tensor.shape[1])))


def _amount(powers, name):
    return sum(p["amount"] for p in powers or () if p.get("visible", True) and p["id"] == name)


def _cost(card, charges):
    if card.get("costs_x"):
        return None
    # A legacy hand contains no reliable counterfactual under a waiver.
    return (card.get("sequence") or {}).get("cost_without_free") if charges else card.get("cost")


def _plays(card, target):
    preview = card.get("sequence") or {}
    if target is None:
        count = preview.get("play_count")
    else:
        counts = {}
        for item in preview.get("target_plays", ()):
            index = item["target_index"]
            if type(index) is not int or index < 0 or index in counts:
                raise ValueError("Ambiguous target play count")
            counts[index] = item["play_count"]
        count = counts.get(target)
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("Invalid play count")
    return count


def _followups(state, burst, charges, plays, playable):
    """Count distinct currently playable Skills individually affordable after Burst."""
    if state.get("energy") is None or burst.get("cost") is None or burst.get("costs_x"):
        return None
    # Void Form spends a separate, global allowance. Its price can change
    # after Burst even when the type-specific Free Skill count stays fixed.
    # Also abstain on play caps rather than guessing a remaining counter.
    if any(p.get("visible", True) and p["id"] in _FOLLOWUP_LIMITS
           for p in state.get("player_powers") or ()):
        return None
    if any(r["id"] == "RELIC.VELVET_CHOKER" for r in state["player"].get("relics") or ()):
        return None
    if charges > 1 and plays is None:
        return None
    left = state["energy"] - burst["cost"]
    # Free Skill decrements on each resolution, including a repeated zero-cost Skill.
    free_left = charges > (plays or 1)
    count = 0
    for card in playable:
        if card is burst or card["type"] != "Skill":
            continue
        if card.get("costs_x") or card.get("stars_x") or card.get("star_cost", 0) > 0:
            return None
        cost = card.get("cost") if free_left else _cost(card, charges)
        if cost is None:
            return None
        count += cost <= left
    return count


# Public printed operations per resolution. Never infer the contents of a draw.
_OPERATIONS = {
    "CARD.ACROBATICS": dict(draw_count="cards", discard_count=1),
    "CARD.PREPARED": dict(draw_count="cards", discard_count="cards"),
    "CARD.BACKFLIP": dict(draw_count=2),
    "CARD.ADRENALINE": dict(draw_count=2),
    "CARD.ESCAPE_PLAN": dict(draw_count=1),
    "CARD.DAGGER_THROW": dict(draw_count=1, discard_count=1),
    "CARD.SURVIVOR": dict(discard_count=1),
    "CARD.BLADE_DANCE": dict(shivs_created="cards"),
    "CARD.CLOAK_AND_DAGGER": dict(shivs_created="cards"),
    "CARD.LEADING_STRIKE": dict(shivs_created="shivs"),
    "CARD.HIDDEN_DAGGERS": dict(discard_count="cards", shivs_created="shivs"),
    "CARD.WRAITH_FORM": dict(dex_loss_per_turn="wraithformpower"),
}


def encode(state, actions, *, groups=ALL):
    public = encode_public(state)
    menu = encode_actions(state, actions, public)
    return enrich(state, public, menu, groups=groups)


def enrich(state, public, menu, *, groups=ALL):
    """Add fields to fresh, aligned rows from the Python or compiled projector."""
    groups = frozenset(groups)
    if not groups <= ALL:
        raise ValueError("Unknown sequencing group")
    if state["decision"] != "combat_play" or not groups:
        return public, menu

    # Multiple hand cards can consult the same power. Aggregate visible
    # stacks once and leave the underlying public state untouched.
    amounts = {}
    for power in state.get("player_powers") or ():
        if power.get("visible", True):
            key = power["id"]
            if key in FREE.values() or key == "POWER.BURST_POWER":
                amounts[key] = amounts.get(key, 0) + power["amount"]
    burst_active = amounts.get("POWER.BURST_POWER", 0) > 0
    hand = {c.get("index", i): c for i, c in enumerate(state["hand"])}
    legal = {cmd.args["card_index"] for cmd in menu["bindings"] if cmd.kind == "play_card"}
    enemies = None
    for card_index, card in hand.items():
        row = public["records"][public["refs"]["hand", card_index]]
        name, stats = card["id"], card.get("stats") or {}
        if "cards" in groups:
            for key, source in _OPERATIONS.get(name, {}).items():
                value = stats.get(source) if isinstance(source, str) else source
                if value is not None:
                    row[key] = value
        if "energy" in groups:
            if name == "CARD.POUNCE":
                row["grants_free_skill"] = 1
            if card_index in legal and card["type"] in FREE:
                charges = amounts.get(FREE[card["type"]], 0)
                row.update(free_charges=charges, consumes_free=int(charges > 0))
                cost = _cost(card, charges)
                if cost is not None:
                    row["cost_without_free"] = cost
        if "repeat" in groups and name == "CARD.BURST":
            if "skills" in stats:
                row["grants_skill_replays"] = stats["skills"]
            row["replay_expires_eot"] = 1
            if card_index in legal:
                count = _followups(state, card, amounts.get(FREE["Skill"], 0), _plays(card, None),
                                   (hand[i] for i in legal))
                if count is not None:
                    row["affordable_skill_followups"] = count

    for action, row in zip(menu["bindings"], menu["records"], strict=True):
        if action.kind != "play_card":
            continue
        card = hand[action.args["card_index"]]
        target = action.args.get("target_index")
        expose = "target" in groups and card["id"] == "CARD.EXPOSE"
        if "repeat" not in groups and not expose:
            continue
        plays = _plays(card, target)
        if "repeat" in groups:
            if plays is not None:
                row["play_count"] = plays
            if card["type"] == "Skill":
                row["consumes_skill_replay"] = int(burst_active)
        if expose:
            if enemies is None:
                enemies = {e.get("index", i): e for i, e in enumerate(state["enemies"])
                           if e["hp"] > 0 and not e.get("is_reviving") and e.get("targetable", True)}
            enemy = enemies[target]
            # Expose strips Artifact and Block before applying Vulnerable.
            if "block" in enemy:
                row["block_removed"] = enemy["block"]
            row["artifact_removed"] = _amount(enemy.get("powers"), "POWER.ARTIFACT_POWER")
            value = (card.get("stats") or {}).get("power")
            if value is not None and plays is not None:
                row["vulnerable_applied"] = value * plays
    return public, menu
