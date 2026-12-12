"""Offline Silent previews from a public combat_play state and its legal actions.

The horizon stops after enemy actions, before next-turn draw/healing or rewards.
Both losses are net changes from original HP (negative for net healing).
A direct win uses immediate HP as the endpoint. None means unavailable,
including for unresolved choices. All values are estimates.
No encoded feature or existing Effects output is changed.
"""

from copy import copy
from dataclasses import dataclass, replace

from numeric import candidate_fields
import schema10_effects as base
from schema10_effects import damage_after, entry, upgrades
from schema12_effects import Effects


@dataclass(frozen=True, slots=True)
class Projection:
    hp_before: int
    status: str
    immediate_hp: int | None = None
    immediate_block: int | None = None
    final_hp: int | None = None
    uncertain: bool = True
    hp_saved: int | None = None  # positive if better than ending now

    @property
    def immediate_loss(self):
        return None if self.immediate_hp is None else self.hp_before - self.immediate_hp

    @property
    def final_loss(self):
        return None if self.final_hp is None else self.hp_before - self.final_hp


@dataclass(frozen=True, slots=True)
class BoardProjection:
    end_now: Projection
    choices: tuple[Projection, ...]  # same order as actions, including end_turn


# Restrict numeric previews to reviewed action families. In particular a Block
# stat need not mean unconditional block (Escape Plan).
_BLOCK = set("DEFEND_SILENT SURVIVOR DEFLECT DODGE_AND_ROLL BLUR LEG_SWEEP DASH BACKFLIP BLOCK_POTION".split())
_WEAK = set("NEUTRALIZE SUCKER_PUNCH SUPPRESS LEG_SWEEP WEAK_POTION POTION_OF_BINDING HAZE".split())
_POISON = base.POISON_SKILLS | {"POISONED_STAB", "POISON_POTION", "HAZE", "BOUNCING_FLASK"}
_SELECTION = set("""
    ATTACK_POTION SKILL_POTION POWER_POTION COLORLESS_POTION GAMBLERS_BREW LIQUID_MEMORIES
    DISCOVERY TOOLBOX
""".split())
_SUPPORTED = _BLOCK | _WEAK | _POISON | set("""
    STRIKE_SILENT SLICE SHIV SKEWER BACKSTAB PREDATOR DAGGER_SPRAY ECHOING_SLASH
    ACCELERANT AFTERIMAGE WRAITH_FORM MALAISE PIERCING_WAIL FOOTWORK NOXIOUS_FUMES
    OUTMANEUVER FIRE_POTION EXPLOSIVE_AMPOULE ENERGY_POTION SPEED_POTION FLEX_POTION
    STRENGTH_POTION DEXTERITY_POTION STABLE_SERUM BLESSING_OF_THE_FORGE REGEN_POTION
""".split())
_DEBUFFS = _POISON | _WEAK | {"MALAISE", "PIERCING_WAIL"}


class _Board(Effects):
    def __init__(self, state):
        super().__init__(state)
        self.hp = self.player["hp"]
        self.block = self.player["block"]
        self.hand = self.board.get("hand", ())
        self.initial = self.project_enemies({}, {})
        self.hittable = tuple(i for i, (e, _) in self.targets.items() if e.get("targetable", True))
        self.enrage = any(p.get("ENRAGE") for _, p in self.targets.values())
        self.sparks = [p["VITAL_SPARK"] for _, p in self.targets.values() if p.get("VITAL_SPARK")]
        self.extra_block = self.active.get("AFTERIMAGE") or self.relics.keys() & {
            "DAUGHTER_OF_THE_WIND", "INTIMIDATING_HELMET"}
        self.uncertain = bool(
            self.reviving or self.has_unhandled_powers(
                base.PLAYER_TURN_POWERS | {"THORNS", "NOXIOUS_FUMES", "BURST"},
                base.ENEMY_TURN_POWERS | {"ENRAGE"})
            or self.relics.keys() & base.TURN_RELICS_WITH_HOOKS
            or any(c.get("type") in ("Curse", "Status") for c in self.hand)
            or any(entry(e) in base.UNRELIABLE_ATTACK_INTENTS | {"WRIGGLER"}
                   or any(a.get("type") not in ("Attack", "Stun", "Sleep") for a in e.get("intents") or ())
                   for e, _ in self.targets.values())
        )
        self.missing_intents = {
            i for i, (e, _) in self.targets.items()
            if e.get("intents") is None
            or any(a.get("type") == "Attack" and a.get("damage") is None for a in e["intents"])
            or (e.get("intends_attack") and not any(a.get("damage") is not None for a in e["intents"]))
        }
        self.passive = max(0, self.active.get("PLATING", 0))
        self.ripple = (self.relic_var("RIPPLE_BASIN", "Block", 4)
                       if self.relics.get("RIPPLE_BASIN", {}).get("status") == "Active" else 0)
        self.clasp = self.relic_var("CLOAK_CLASP", "Block", 1)
        self.orichalcum = self.relic_var("ORICHALCUM", "Block", 6)
        self.scale = 2 ** max(0, self.active.get("SHADOWMELD", 0))

    def finish(self, projected, player, hand, hp, block, uncertain=False, *, attack=False, draws=0):
        uncertain |= self.uncertain
        direct = self.remove_amalgam({i: row[0] for i, row in projected.items()})
        if not hp or not self.enemy_remaining(direct):
            return Projection(self.hp, "combat_ended" if hp else "player_dead", hp, block, hp, uncertain)
        if self.missing_intents:
            survivors = self.remove_amalgam(self.after_poison(projected))
            if any(survivors[i] for i in self.missing_intents):
                return Projection(self.hp, "missing_intent", hp, block)
        # Re-evaluate the hand and zero-block trigger after the action.
        bonus = (self.passive + (0 if attack else self.ripple)
                 + (len(hand) + draws) * self.clasp + (0 if block else self.orichalcum))
        calc = self
        # Regen is a player end-of-turn heal. Ordering with hand damage or
        # other healing modifiers remains uncertain.
        phase_hp = hp
        if player.get("REGEN"):
            uncertain = True
            phase_hp = min(self.player.get("max_hp", hp), hp + player["REGEN"])
        if phase_hp != self.hp:
            calc = copy(self)
            calc.player = dict(self.player, hp=phase_hp)
        _, survivors, final, _, _, hits = calc.add_incoming({}, projected, player, hand, block=block + bonus * self.scale)
        status = "end_turn"
        if not final:
            status = "died_during_turn"
            if any(entry(p) == "FAIRY_IN_A_BOTTLE" for p in self.player.get("potions") or ()):
                # The inherited damage calculation stops at the first zero. Only
                # apply the heal if that hit was the last possible enemy attack.
                planned = sum(i.get("hits", 1) for enemy, _ in self.targets.values()
                              for i in enemy.get("intents") or () if "damage" in i)
                maximum = self.player.get("max_hp")
                if not hits or hits != planned or not maximum or "LIZARD_TAIL" in self.relics:
                    return Projection(self.hp, "revival_unresolved", hp, block)
                final = maximum * 3 // 10
                status, uncertain = "fairy_revived", True
        elif not self.enemy_remaining(survivors):
            status = "won_during_turn"
        return Projection(self.hp, status, hp, block, final, uncertain)

    def candidate(self, action):
        if action.kind not in ("play_card", "use_potion"):
            return Projection(self.hp, "unsupported")
        bound = candidate_fields(self.board, action)
        card = bound.get("card")
        item = card or bound["potion"]
        name = entry(item)
        hand = self.hand if not card else [c for c in self.hand if c["index"] != card["index"]]
        if name in _SELECTION or (name in base.DISCARD_CARDS and (hand or name != "SURVIVOR")):
            return Projection(self.hp, "selection")
        random = name == "BOUNCING_FLASK" or item.get("target_type") == "RandomEnemy"
        if random and len(self.hittable) != 1:
            return Projection(self.hp, "random_target")
        if name not in _SUPPORTED:
            return Projection(self.hp, "unsupported")
        stats = (item.get("stats") or {}) if card else {k.lower(): v for k, v in (item.get("vars") or {}).items()}
        if name in _BLOCK and stats.get("block", stats.get("calculatedblock") if card else None) is None:
            return Projection(self.hp, "missing_block")
        # Skip the full local preview when only the target's public hit data
        # is needed. Never take HP from it: some branches run add_incoming.
        local = {}
        if name in _BLOCK or name in ("ACCELERANT", "SKEWER") or (card and self.extra_block):
            local = self.action(action.kind, bound)
        block = local.get("player_block_after", self.block)
        hp, player = self.hp, self.active.copy()
        skill = item.get("type") == "Skill"
        copies = 1 + bool(skill and player.get("BURST"))
        uncertain = bool(item.get("affliction_state") or item.get("enchantment_state")
                         or self.relics.keys() & base.REACTIVE_RELICS
                         or (skill and "LETTER_OPENER" in self.relics)
                         or name in ("BACKFLIP", "ECHOING_SLASH", "BLESSING_OF_THE_FORGE"))
        if name == "WRAITH_FORM":
            player["INTANGIBLE"] = 1
        if name == "ACCELERANT":
            player["ACCELERANT"] = player.get("ACCELERANT", 0) + local["accelerant_gain"]
        if name == "REGEN_POTION":
            if "regenpower" not in stats:
                return Projection(self.hp, "missing_regen")
            player["REGEN"] = player.get("REGEN", 0) + stats["regenpower"]
        if entry(item.get("affliction_state") or {}) == "TAINTED":
            sparks = (self.sparks * copies)[max(0, player.get("ARTIFACT", 0)):]
            player["TAINTED"] = player.get("TAINTED", 0) + sum(sparks)

        targets = self.hittable
        if "target" in bound:
            targets = (bound["target"]["index"],)
        elif item.get("target_type") == "AnyEnemy" or name in ("FIRE_POTION", "POISON_POTION", "WEAK_POTION"):
            return Projection(self.hp, "missing_target")
        damage = {}
        if item.get("type") == "Attack":
            hit = bound.get("damage_on_target")
            previews = {hit["target_index"]: hit} if hit else {
                p["target_index"]: p for p in item.get("damage_by_target") or ()
            }
            for i in targets:
                row = previews.get(i, {})
                if row.get("damage") is None:
                    return Projection(self.hp, "missing_damage")
                count = local["hits"] if name == "SKEWER" else row.get("repeat", 1)
                damage[i] = (row["damage"],) * count
                if thorns := self.targets[i][1].get("THORNS"):
                    # Ordering vs block gain and lethal hits is approximate.
                    hp, block, player = damage_after(hp, block, thorns, count, player)
                    uncertain = True
        elif name in ("FIRE_POTION", "EXPLOSIVE_AMPOULE"):
            if stats.get("damage") is None:
                return Projection(self.hp, "missing_damage")
            damage = {i: (stats["damage"],) for i in targets}

        projected = self.initial
        if damage or name in _DEBUFFS or (skill and self.enrage):
            projected = self.project_enemies(damage, {}, envenom=player.get("ENVENOM", 0) if card else 0)
            if missing := self.apply_powers(projected, targets, name, item, stats, skill, copies):
                return Projection(self.hp, missing)
        return self.finish(projected, player, hand, hp, block, uncertain,
                           attack=bool(card and item.get("type") == "Attack"),
                           draws=self.extra_draws(name, stats, hand, copies))

    def extra_draws(self, name, stats, hand, copies):
        # Count public draw capacity only. The contents of the new cards are unknown.
        if name != "BACKFLIP" or not self.clasp or self.active.get("NO_DRAW"):
            return 0
        available = self.board.get("draw_pile_count", 0) + self.board.get("discard_pile_count", 0)
        return max(0, min(10 - len(hand), available, copies * stats.get("cards", 0)))

    def apply_powers(self, projected, targets, name, item, stats, skill, copies):
        # Each copy spends Artifact in application order, e.g. poison before
        # Weak for Haze and Strength before Weak for Malaise.
        for i, (_, _, powers) in projected.items():
            if skill and powers.get("ENRAGE"):
                powers["STRENGTH"] = powers.get("STRENGTH", 0) + copies * powers["ENRAGE"]
            if i not in targets:
                continue
            for _ in range(copies):
                if name in _POISON and (name != "BUBBLE_BUBBLE" or powers.get("POISON")):
                    amount = stats.get("poisonpower")
                    if amount is None:
                        return "missing_poison"
                    if name == "POISON_POTION":
                        amount += self.relic_var("SNECKO_SKULL", "PoisonPower", 1)
                    repeats = stats.get("repeat", 3 + upgrades(item)) if name == "BOUNCING_FLASK" else 1
                    for _ in range(repeats):
                        _debuff(powers, "POISON", amount)
                if name in _WEAK:
                    _debuff(powers, "WEAK", stats.get("weakpower", 1))
                if name == "MALAISE":
                    x = self.board["energy"] + bool(upgrades(item)) + self.relic_var("CHEMICAL_X", "Increase", 2)
                    _debuff(powers, "STRENGTH", -x)
                    _debuff(powers, "WEAK", x)
                if name == "PIERCING_WAIL":
                    if "strengthloss" not in stats:
                        return "missing_strength"
                    _debuff(powers, "STRENGTH", -stats["strengthloss"])


def _debuff(powers, name, amount):
    if amount:
        if powers.get("ARTIFACT"):
            powers["ARTIFACT"] -= 1
        else:
            powers[name] = powers.get(name, 0) + amount


def project_end_turn(state, actions):
    """Pass the full legal list. No action is executed or sampled.

    A comparison is unavailable if either endpoint is missing. When present
    the row's uncertainty flag also includes uncertainty in the baseline.
    """
    actions = tuple(actions)
    if state.get("decision") != "combat_play" or not any(a.kind == "end_turn" for a in actions):
        missing = Projection((state.get("combat_state") or state)["player"]["hp"], "end_unavailable")
        return BoardProjection(missing, (missing,) * len(actions))
    board = _Board(state)
    now = board.finish(board.initial, board.active, board.hand, board.hp, board.block)
    if now.final_hp is not None:
        now = replace(now, hp_saved=0)
    rows = []
    for action in actions:
        row = now if action.kind == "end_turn" else board.candidate(action)
        if row is not now and row.final_hp is not None and now.final_hp is not None:
            row = replace(row, hp_saved=row.final_hp - now.final_hp, uncertain=row.uncertain or now.uncertain)
        rows.append(row)
    return BoardProjection(now, tuple(rows))
