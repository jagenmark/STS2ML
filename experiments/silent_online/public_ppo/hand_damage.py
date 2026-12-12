"""Offline Silent experiment. No encoder, policy or host dependency.

Each target gets its own budget and witness, never a joint kill prediction.
Only combat_play snapshots are meaningful. All costs and previews are frozen.
See hand_damage.md for the horizon, uncertainty and validation protocol.
"""

from dataclasses import dataclass
from typing import NamedTuple

from schema10_effects import (
    ENEMY_ACTION_POWERS, PLAYER_ACTION_POWERS, REACTIVE_RELICS,
    before_attack, damage_after, entry, powers,
)


class Play(NamedTuple):
    card_index: int
    target_index: int | None  # None means one AllEnemies play, paid only once.


@dataclass(frozen=True, slots=True)
class Estimate:
    target_index: int
    max_direct_preview: int  # Separate budget optimum, including overkill.
    plays: tuple[Play, ...]
    energy_spent: int
    stars_spent: int
    preview_damage: int      # Direct preview of the chosen plays only.
    direct_hp_loss: int
    poison_hp_loss: int      # After the chosen plays, including existing poison.
    passive_hp_loss: int     # Counterfactual poison loss with NO plays.
    hp_left: int
    block_left: int          # Before enemy turn block reset.
    damage_needed: int       # Nominal HP + block after passive only.
    damage_gap: int          # Nominal HP + block after plays and poison.
    estimated_lethal: bool
    warnings: tuple[str, ...]


# Only these cards may support a lethal estimate from their static previews.
_SIMPLE = frozenset("""
    STRIKE_SILENT NEUTRALIZE SLICE SHIV BACKSTAB PREDATOR DASH SUCKER_PUNCH
    DAGGER_SPRAY DISMANTLE SUPPRESS POISONED_STAB
""".split())
_POISON = {"DEADLY_POISON", "SNAKEBITE", "POISONED_STAB"}
_DRAW = {"ACROBATICS", "ADRENALINE", "BACKFLIP", "CALCULATED_GAMBLE", "DAGGER_THROW",
         "ESCAPE_PLAN", "EXPERTISE", "PREPARED", "REFLEX"}
_NO_DAMAGE = {"DEFEND_SILENT", "DEFLECT", "FOOTWORK", "DODGE_AND_ROLL", "NOXIOUS_FUMES",
              "LEG_SWEEP", "BLUR"}
_PLAYER = PLAYER_ACTION_POWERS | {"VIGOR", "THORNS", "REGEN", "RETAIN_HAND"}
_ENEMY = ENEMY_ACTION_POWERS | {"HARDENED_SHELL", "PLATING", "RITUAL", "VIGOR"}


def _visible(rows):
    return [p for p in rows or () if p.get("visible", True)]


class _Option(NamedTuple):
    play: Play
    energy: int
    stars: int
    damage: int
    hits: int
    poison: int
    risky: bool
    grants_vulnerable: bool
    dismantle: bool


def _option(card, idx, active, warnings):
    name = entry(card)
    if card.get("costs_x") or card.get("stars_x"):
        warnings.add("x_cost")
        return
    if not card.get("can_play"):
        return
    if name in _DRAW:
        warnings.add("draw")
    if card.get("target_type") == "RandomEnemy" or name == "BOUNCING_FLASK":
        warnings.add("random")
        return
    attack = card.get("type") == "Attack"
    if not attack and name not in _POISON:
        if name not in _NO_DAMAGE:
            warnings.add("unmodeled_card")
        return
    cost, stars = card.get("cost"), card.get("star_cost", -1)
    if not isinstance(cost, int) or cost < 0 or not isinstance(stars, int) or stars < -1:
        warnings.add("unknown_cost")
        return
    mode = card.get("target_type")
    if mode not in ("AnyEnemy", "AllEnemies"):
        warnings.add("unknown_target")
        return
    play = Play(card["index"], idx if mode == "AnyEnemy" else None)
    damage = hits = poison = 0
    if attack:
        rows = [p for p in card.get("damage_by_target") or () if p["target_index"] == idx]
        if len(rows) != 1 or "damage" not in rows[0]:
            warnings.add("missing_preview")
            return
        damage, hits = max(0, rows[0]["damage"]), max(0, rows[0].get("repeat", 1))
        if name == "DISMANTLE":
            hits = 2 if active.get("VULNERABLE") else 1
    if name in _POISON:
        stats = card.get("stats") or {}
        if "poisonpower" not in stats:
            warnings.add("missing_poison")
        poison = max(0, stats.get("poisonpower", 0))
    risky = name not in _SIMPLE and name not in _POISON
    if risky:
        # Includes conditional hits, discards and cards with changing costs.
        warnings.add("conditional_card")
    if card.get("affliction_state") or card.get("enchantment_state"):
        warnings.add("modified_card")
        risky = True
    if damage * hits or poison:
        grants = (name == "ASSASSINATE" and not active.get("VULNERABLE") and not active.get("ARTIFACT")
                  and (card.get("stats") or {}).get("vulnerablepower", 0) > 0)
        return _Option(play, cost, max(0, stars), damage, hits, poison, risky, grants, name == "DISMANTLE")


class _State(NamedTuple):
    energy: int
    stars: int
    hp: int
    block: int
    buffer: int
    slippery: int
    poison: int
    artifact: int
    attack_spent: bool
    new_vulnerable: bool


def _preview(opt, spent, vulnerable, nib):
    # Current previews already include existing Vulnerable and an armed Pen Nib.
    # Only update the modifiers that change during this sequence.
    damage, hits = opt.damage, opt.hits
    if nib and spent:
        damage //= 2
    if vulnerable:
        damage = damage * 3 // 2
        if opt.dismantle:
            hits = 2
    return damage, hits


def _max_direct(options, energy, stars, vigor, nib):
    """AlphaDefect-style attack potential regardless of remaining HP or poison."""
    if vigor:
        return max((o.damage * o.hits for o in options if o.energy <= energy and o.stars <= stars),
                   default=0)
    best = {(0, 0, False, False): 0}
    for opt in options:
        if not opt.hits:
            continue
        for (e, t, spent, vulnerable), raw in tuple(best.items()):
            cost = e + opt.energy, t + opt.stars
            if cost[0] <= energy and cost[1] <= stars:
                damage, hits = _preview(opt, spent, vulnerable, nib)
                key = (*cost, nib, vulnerable or opt.grants_vulnerable)
                best[key] = max(best.get(key, 0), raw + damage * hits)
    return max(best.values())


def _project(enemy, player, hazards, hand, energy, stars, nib):
    idx, hp, block = enemy["index"], enemy["hp"], enemy["block"]
    rows = _visible(enemy.get("powers"))
    active = powers(rows)
    hazards = hazards.copy()
    if active.keys() - _ENEMY:
        hazards.add("enemy_power")
    if "ADAPTABLE" in active or "REATTACH" in active or entry(enemy).startswith("DECIMILLIPEDE_SEGMENT"):
        hazards.add("death_prevention")
    shell = next((p for p in rows if entry(p).removesuffix("_POWER") == "HARDENED_SHELL"), None)
    floor = 0
    if shell:
        if "display_amount" not in shell:
            hazards.add("unknown_shell_left")
        remaining = max(0, min(shell["amount"], shell.get("display_amount", shell["amount"])))
        floor = max(0, hp - remaining)
    warnings = set()
    options = [opt for card in hand if (opt := _option(card, idx, active, warnings))]
    vigor = bool(player.get("VIGOR"))
    if any(o.grants_vulnerable for o in options):
        warnings.add("vulnerable_sequence")
        if not (vigor or nib):
            options.sort(key=lambda o: not o.grants_vulnerable)
    if vigor and sum(opt.hits > 0 for opt in options) > 1:
        warnings.add("one_attack_only")
    if len(options) > 1 and (active.get("BUFFER") or active.get("SLIPPERY") or active.get("ARTIFACT")):
        warnings.add("hand_order")

    initial = _State(0, 0, hp, block, active.get("BUFFER", 0), active.get("SLIPPERY", 0),
                     max(0, active.get("POISON", 0)), active.get("ARTIFACT", 0), False, False)

    def poison_loss(s):
        if not s.poison or not s.hp:
            return 0
        after = before_attack(s.hp, s.poison, player.get("ACCELERANT", 0),
                              dict(active, BUFFER=s.buffer, SLIPPERY=s.slippery))
        # Enemy turn starts a fresh shell allowance. Poison bypasses block.
        return min(s.hp - after, shell["amount"]) if shell else s.hp - after

    # Sparse 0/1 knapsack. Keep distinct defensive states and poison stacks:
    # equal preview totals can behave differently even at the same cost.
    paths = {initial: (False, (), 0)}
    for opt in options:
        for s, (risky, plays, raw) in tuple(paths.items()):
            e, t = s.energy + opt.energy, s.stars + opt.stars
            if not s.hp or e > energy or t > stars or (vigor and s.attack_spent and opt.hits):
                continue
            damage, hits = _preview(opt, s.attack_spent, s.new_vulnerable, nib)
            life, armor, left = damage_after(s.hp, s.block, damage, hits,
                                            dict(active, BUFFER=s.buffer, SLIPPERY=s.slippery))
            poison = s.poison + (0 if s.artifact else opt.poison)
            artifact = max(0, s.artifact - bool(opt.poison))
            nxt = _State(e, t, max(floor, life), armor, left["BUFFER"], left["SLIPPERY"],
                         poison, artifact, s.attack_spent or ((vigor or nib) and bool(hits)),
                         s.new_vulnerable or opt.grants_vulnerable)
            risk = risky or opt.risky
            if nxt not in paths or (paths[nxt][0] and not risk):
                paths[nxt] = risk, plays + (opt.play,), raw + damage * hits

    def score(s):
        # Prefer credible finishes, then save resources on equivalent outcomes.
        life = s.hp - poison_loss(s)
        return life, s.block if life else 0, paths[s][0], s.energy, s.stars, len(paths[s][1])

    best = min(paths, key=score)
    risky, plays, raw = paths[best]
    passive, poison = poison_loss(initial), poison_loss(best)
    life = best.hp - poison
    if len(plays) > 1:
        warnings.add("frozen_sequence")
    if risky:
        warnings.add("risky_play")
    return Estimate(
        target_index=idx, max_direct_preview=_max_direct(options, energy, stars, vigor, nib),
        plays=plays, energy_spent=best.energy, stars_spent=best.stars, preview_damage=raw,
        direct_hp_loss=hp - best.hp, poison_hp_loss=poison, passive_hp_loss=passive,
        hp_left=life, block_left=best.block,
        damage_needed=hp - passive + block if passive < hp else 0,
        damage_gap=life + best.block if life else 0,
        estimated_lethal=not life and not hazards and not risky,
        warnings=tuple(sorted(warnings | hazards)),
    )


def estimate_hand(state: dict) -> dict[int, Estimate]:
    """Estimate independent focus-fire alternatives from a public combat_play."""
    if state.get("decision") != "combat_play":
        raise ValueError("Expected combat_play, not a pending selection or macro state")
    player = powers(_visible(state.get("player_powers")))
    hazards = set()
    if player.keys() - _PLAYER:
        hazards.add("player_power")
    relics = {entry(r): r for r in state["player"].get("relics", ()) if not r.get("is_used_up")}
    nib = relics.get("PEN_NIB", {}).get("status") == "Active"
    if relics.keys() & (REACTIVE_RELICS | {"STONE_CALENDAR", "SCREAMING_FLAGON", "PEN_NIB"}):
        hazards.add("relic_hook")
    return {
        enemy["index"]: _project(enemy, player, hazards, state["hand"],
                                 max(0, state["energy"]), max(0, state.get("stars", 0)), nib)
        for enemy in state["enemies"]
        if enemy["hp"] > 0 and enemy.get("targetable", True) and not enemy.get("is_reviving")
    }
