"""ARCH-16 tactical combat calculator. Apply after EVENT-06, before packing."""
import hashlib
import json
from numbers import Real
import math
from pathlib import Path

from schema14_tensor import _terms

PREFIX = "calc."
MARKER = json.dumps(["present", PREFIX + "incoming_damage"])

NUMERIC_FIELDS = (
    # Context
    "incoming_damage",
    "incoming_hits",
    "unblocked_damage",
    "block_covers_all",
    "end_turn_hp_loss",
    "hp_after_turn",
    "end_turn_lethal",
    "alive_enemies",
    "attacking_enemies",
    "playable_cards",
    "hand_max_block",
    "hand_can_full_block",
    "hand_min_hp_loss",
    "hand_can_survive",
    "hand_max_damage",
    "hand_can_kill_all",
    "hand_max_kills",
    # Enemy
    "effective_hp",
    "enemy_incoming_damage",
    "poison_stacks",
    "poison_kills_eot",
    "hp_after_poison",
    # Hand
    "block_preview",
    "block_covers_unblocked",
    "unblocked_after_card",
    "energy_after_card",
    # Menu
    "action_kills_target",
    "target_hp_after",
    "action_stops_damage",
    "action_block",
    "action_saves_hp",
    "aoe_kills_count",
    "end_turn_unblocked",
)

ENERGY_BUCKETS = ("0", "1", "2", "3", "4plus")
COST_BUCKETS = ("x", "0", "1", "2", "3", "4plus")
CATEGORICAL_FIELDS = {
    "energy_bucket": ENERGY_BUCKETS,
    "cost_bucket": COST_BUCKETS,
}


def vocabulary():
    """Append tactical combat calculator terms after the EVENT-06 vocabulary."""
    from schema14_events import vocabulary as baseline

    vocab, info = baseline()
    names = set()

    def add(key, val=1):
        names.update(k for k, _ in _terms({PREFIX + key: val}))

    for field in NUMERIC_FIELDS:
        add(field, 1)
    for field, values in CATEGORICAL_FIELDS.items():
        for value in values:
            add(field, value)

    for name in sorted(names):
        if name in vocab:
            raise ValueError(f"Non-append-only calc vocabulary term {name}")
        vocab[name] = len(vocab)

    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode())
    calc_hash = hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest()
    info.update(calc=calc_hash, vocab_sha256=digest.hexdigest(), size=len(vocab))
    return vocab, info


def _is_numeric(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _num(value, default=0):
    return value if _is_numeric(value) else default


def _first_numeric(mapping, *keys):
    for key in keys:
        value = mapping.get(key)
        if _is_numeric(value):
            return value
    return None


def _power_amount(powers, power_id):
    total = 0
    for power in powers or ():
        if (isinstance(power, dict)
                and power.get("visible", True)
                and power.get("id") == power_id
                and _is_numeric(power.get("amount"))):
            total += power["amount"]
    return total


def _bucket(value):
    if not _is_numeric(value) or value <= 0:
        return "0"
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    if value == 3:
        return "3"
    return "4plus"


def _end_turn_loss(eff_hits, block, buffer):
    rem_block = block
    rem_buffer = int(buffer) if buffer > 0 else 0
    loss = 0
    for h in eff_hits:
        if h <= rem_block:
            rem_block -= h
        else:
            unblocked_hit = h - rem_block
            rem_block = 0
            if rem_buffer > 0:
                rem_buffer -= 1
            else:
                loss += unblocked_hit
    return loss


def _knapsack_max(items, energy, free_by_type):
    """Max value achievable within energy budget from (cost, value, card_type) items."""
    if not items:
        return 0
    base = 0
    paid = []
    for cost, value, ctype in items:
        if value <= 0:
            continue
        if cost <= 0:
            base += value
        else:
            paid.append([int(cost), value, ctype])
    # Waive the highest-cost positive-value cards per free-play power type.
    for ctype, charges in free_by_type.items():
        if charges <= 0:
            continue
        eligible = [item for item in paid if item[2] == ctype and item[0] > 0]
        eligible.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for item in eligible[:int(charges)]:
            item[0] = 0
    budget = max(0, min(int(energy), 20))
    dp = [0] * (budget + 1)
    for cost, value, _ in paid:
        if cost <= 0:
            base += value
            continue
        if cost > budget:
            continue
        for e in range(budget, cost - 1, -1):
            cand = dp[e - cost] + value
            if cand > dp[e]:
                dp[e] = cand
    return base + dp[budget]


def enrich(state, public, menu):
    """Attach purely public tactical combat features to fresh, aligned rows."""
    if state.get("decision") != "combat_play":
        return public, menu

    player = state.get("player") or {}
    player_hp = _num(player.get("hp"), 0)
    player_block = _num(player.get("block"), 0)
    energy = _num(state.get("energy"), 0)
    player_powers = state.get("player_powers") or ()
    intangible = _power_amount(player_powers, "POWER.INTANGIBLE_POWER")
    buffer = _power_amount(player_powers, "POWER.BUFFER_POWER")

    records = list(public["records"])
    refs = public["refs"]

    incoming_damage = 0
    incoming_hits = 0
    attacking_enemies = 0
    alive_enemies = 0
    hit_damages = []

    enemy_eff_hp = {}
    enemy_incoming = {}
    enemy_protected = {}

    for i, enemy in enumerate(state.get("enemies") or ()):
        if not isinstance(enemy, dict):
            continue
        hp = _num(enemy.get("hp"), 0)
        block = _num(enemy.get("block"), 0)
        alive_non_reviving = hp > 0 and not enemy.get("is_reviving")
        targetable = alive_non_reviving and bool(enemy.get("targetable", True))
        idx = enemy.get("index", i)

        e_dmg = 0
        e_hits = 0
        if alive_non_reviving:
            for intent in enemy.get("intents") or ():
                if not isinstance(intent, dict):
                    continue
                total = intent.get("total_damage")
                damage = intent.get("damage")
                raw_hits = intent.get("hits")
                hits = max(1, int(raw_hits)) if _is_numeric(raw_hits) else 1
                if _is_numeric(total):
                    if total > 0:
                        e_dmg += total
                        e_hits += hits
                        if _is_numeric(damage) and damage > 0 and damage * hits == total:
                            per_hit = damage
                        elif hits == 1:
                            per_hit = total
                        elif isinstance(total, int) and total % hits == 0:
                            per_hit = total // hits
                        else:
                            per_hit = total / hits
                        hit_damages.extend([per_hit] * hits)
                elif _is_numeric(damage) and damage > 0:
                    e_dmg += damage * hits
                    e_hits += hits
                    hit_damages.extend([damage] * hits)
            incoming_damage += e_dmg
            incoming_hits += e_hits
            if e_dmg > 0:
                attacking_enemies += 1

        if targetable:
            alive_enemies += 1
            eff_hp = hp + block
            enemy_eff_hp[idx] = eff_hp
            enemy_incoming[idx] = e_dmg
            powers = enemy.get("powers") or ()
            protected = (
                _power_amount(powers, "POWER.INTANGIBLE_POWER") > 0
                or _power_amount(powers, "POWER.BUFFER_POWER") > 0
            )
            enemy_protected[idx] = protected
            poison = _power_amount(powers, "POWER.POISON_POWER")
            ref_idx = refs.get(("enemy", idx))
            if ref_idx is not None:
                ef = {
                    PREFIX + "effective_hp": eff_hp,
                    PREFIX + "enemy_incoming_damage": e_dmg,
                }
                if poison > 0:
                    ef[PREFIX + "poison_stacks"] = poison
                    ef[PREFIX + "poison_kills_eot"] = int(poison >= hp and not protected)
                    ef[PREFIX + "hp_after_poison"] = max(0, hp - poison)
                records[ref_idx] = {**records[ref_idx], **ef}

    unblocked_damage = max(0, incoming_damage - player_block)
    block_covers_all = int(unblocked_damage == 0)

    eff_hits = [min(1, h) for h in hit_damages] if intangible > 0 else hit_damages
    end_turn_hp_loss = _end_turn_loss(eff_hits, player_block, buffer)
    hp_after_turn = max(0, player_hp - end_turn_hp_loss)
    end_turn_lethal = int(end_turn_hp_loss >= player_hp)

    playable_cards = {
        action.args["card_index"]
        for action in menu["bindings"]
        if action.kind == "play_card"
    }

    hand_by_index = {}
    hand_block_preview = {}
    block_items = []
    damage_items = []
    free_by_type = {
        "Skill": _power_amount(player_powers, "POWER.FREE_SKILL_POWER"),
        "Attack": _power_amount(player_powers, "POWER.FREE_ATTACK_POWER"),
        "Power": _power_amount(player_powers, "POWER.FREE_POWER_POWER"),
    }
    for i, card in enumerate(state.get("hand") or ()):
        if not isinstance(card, dict):
            continue
        idx = card.get("index", i)
        hand_by_index[idx] = card
        stats = card.get("stats") or {}
        block_raw = _first_numeric(stats, "calculatedblock", "block")
        block_preview = block_raw if block_raw is not None and block_raw > 0 else 0
        hand_block_preview[idx] = block_preview
        cost = card.get("cost")
        if idx in playable_cards and not card.get("costs_x") and _is_numeric(cost):
            seq_cost = (card.get("sequence") or {}).get("cost_without_free")
            eff_cost = seq_cost if _is_numeric(seq_cost) and free_by_type.get(card.get("type"), 0) > 0 else cost
            ctype = card.get("type")
            if block_preview > 0:
                block_items.append((eff_cost, block_preview, ctype))
            # Estimate best damage this card can deal for whole-hand knapsack.
            card_dmg = 0
            if card.get("target_type") == "AnyEnemy":
                for p in card.get("damage_by_target") or ():
                    if isinstance(p, dict) and p.get("target_index") in enemy_eff_hp:
                        d = p.get("damage")
                        if _is_numeric(d) and d > card_dmg:
                            card_dmg = d
            elif card.get("target_type") == "AllEnemies" and alive_enemies > 0:
                d = _first_numeric(stats, "calculateddamage", "damage")
                if d is not None and d > 0:
                    card_dmg = d * alive_enemies
            else:
                d = _first_numeric(stats, "calculateddamage", "damage")
                if d is not None and d > 0:
                    card_dmg = d
            if card_dmg > 0:
                damage_items.append((eff_cost, card_dmg, ctype))
        ref_idx = refs.get(("hand", idx))
        if ref_idx is None:
            continue
        hf = {}
        if card.get("costs_x"):
            hf[PREFIX + "cost_bucket"] = "x"
        elif _is_numeric(cost):
            hf[PREFIX + "cost_bucket"] = _bucket(cost)
        if block_preview > 0:
            hf[PREFIX + "block_preview"] = block_preview
            hf[PREFIX + "block_covers_unblocked"] = int(
                unblocked_damage > 0 and block_preview >= unblocked_damage
            )
            if unblocked_damage > 0:
                hf[PREFIX + "unblocked_after_card"] = max(0, unblocked_damage - block_preview)
        if idx in playable_cards and not card.get("costs_x") and _is_numeric(cost):
            hf[PREFIX + "energy_after_card"] = max(0, energy - cost)
        if hf:
            records[ref_idx] = {**records[ref_idx], **hf}

    hand_max_block = _knapsack_max(block_items, energy, free_by_type)
    hand_can_full_block = int(hand_max_block >= unblocked_damage)
    hand_min_hp_loss = _end_turn_loss(eff_hits, player_block + hand_max_block, buffer)
    hand_can_survive = int(hand_min_hp_loss < player_hp)
    hand_max_damage = _knapsack_max(damage_items, energy, free_by_type)
    killable_hps = sorted(
        enemy_eff_hp[e_idx]
        for e_idx in enemy_eff_hp
        if not enemy_protected[e_idx]
    )
    rem_dmg = hand_max_damage
    hand_max_kills = 0
    for e_hp in killable_hps:
        if rem_dmg >= e_hp:
            rem_dmg -= e_hp
            hand_max_kills += 1
        else:
            break
    hand_can_kill_all = int(
        alive_enemies > 0
        and len(killable_hps) == alive_enemies
        and hand_max_kills == alive_enemies
    )

    if records and records[0].get("role") == "context":
        records[0] = {
            **records[0],
            PREFIX + "incoming_damage": incoming_damage,
            PREFIX + "incoming_hits": incoming_hits,
            PREFIX + "unblocked_damage": unblocked_damage,
            PREFIX + "block_covers_all": block_covers_all,
            PREFIX + "end_turn_hp_loss": end_turn_hp_loss,
            PREFIX + "hp_after_turn": hp_after_turn,
            PREFIX + "end_turn_lethal": end_turn_lethal,
            PREFIX + "energy_bucket": _bucket(energy),
            PREFIX + "alive_enemies": alive_enemies,
            PREFIX + "attacking_enemies": attacking_enemies,
            PREFIX + "playable_cards": len(playable_cards),
            PREFIX + "hand_max_block": hand_max_block,
            PREFIX + "hand_can_full_block": hand_can_full_block,
            PREFIX + "hand_min_hp_loss": hand_min_hp_loss,
            PREFIX + "hand_can_survive": hand_can_survive,
            PREFIX + "hand_max_damage": hand_max_damage,
            PREFIX + "hand_can_kill_all": hand_can_kill_all,
            PREFIX + "hand_max_kills": hand_max_kills,
        }

    menu_records = list(menu["records"])
    menu_changed = False
    for i, (action, row) in enumerate(zip(menu["bindings"], menu_records, strict=True)):
        mf = {}
        if action.kind == "play_card":
            card_idx = action.args["card_index"]
            card = hand_by_index.get(card_idx)
            plays = row.get("play_count")
            if not _is_numeric(plays) or plays < 1:
                plays = 1
            target_idx = action.args.get("target_index")
            preview_dmg = row.get("preview_damage")
            if target_idx is not None and _is_numeric(preview_dmg) and target_idx in enemy_eff_hp:
                total_dmg = preview_dmg * plays
                eff_hp = enemy_eff_hp[target_idx]
                kills = int(not enemy_protected[target_idx] and total_dmg >= eff_hp)
                mf[PREFIX + "action_kills_target"] = kills
                mf[PREFIX + "target_hp_after"] = max(0, eff_hp - total_dmg)
                inc = enemy_incoming[target_idx]
                if kills == 1 and inc > 0:
                    mf[PREFIX + "action_stops_damage"] = inc
            block_preview = hand_block_preview.get(card_idx, 0)
            if block_preview > 0:
                action_block = block_preview * plays
                mf[PREFIX + "action_block"] = action_block
                if unblocked_damage > 0:
                    mf[PREFIX + "action_saves_hp"] = min(unblocked_damage, action_block)
            if card is not None and card.get("target_type") == "AllEnemies":
                stats = card.get("stats") or {}
                aoe_dmg = _first_numeric(stats, "calculateddamage", "damage")
                if aoe_dmg is not None and aoe_dmg > 0:
                    total_aoe = aoe_dmg * plays
                    mf[PREFIX + "aoe_kills_count"] = sum(
                        1
                        for e_idx in enemy_eff_hp
                        if not enemy_protected[e_idx] and enemy_eff_hp[e_idx] <= total_aoe
                    )
        elif action.kind == "end_turn":
            mf[PREFIX + "end_turn_lethal"] = end_turn_lethal
            mf[PREFIX + "end_turn_hp_loss"] = end_turn_hp_loss
            mf[PREFIX + "end_turn_unblocked"] = unblocked_damage
        if mf:
            menu_records[i] = {**row, **mf}
            menu_changed = True

    public = {**public, "records": records}
    if menu_changed:
        menu = {**menu, "records": menu_records}
    return public, menu


def encode(state, actions):
    from schema14_events import encode as base

    return enrich(state, *base(state, actions))
