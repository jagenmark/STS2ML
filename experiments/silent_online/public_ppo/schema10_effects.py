"""Local consequences derived from the current public observation.

Damage and block use the host's resolved previews. Unknown draws, reaction
hooks and uncertain enemy phases remain visible through the reliability fields.
"""

from collections import Counter, defaultdict


def entry(model):
    return (model.get("id") or "").partition(".")[2]


def powers(owner):
    return {
        ("ADAPTABLE" if p.get("id") in ("AdaptablePower", "POWER.AdaptablePower")
         else entry(p).removesuffix("_POWER")): p["amount"]
        for p in owner or ()
    }


def sly(card):
    return card.get("sly_this_turn", False) or "Sly" in (card.get("keywords") or ())


def upgrades(card):
    return int(card.get("upgrades", card.get("upgraded", 0)))


def selected_discard(out, cards):
    out["discard"] = len(cards)
    out["sly"] = sum(map(sly, cards))
    out["energy_gain"] = out.get("energy_gain", 0) + sum(
        (card.get("stats") or {}).get("energy", 1 + upgrades(card))
        for card in cards if sly(card) and entry(card) == "TACTICIAN"
    )
    reflex = sum((card.get("stats") or {}).get("cards", 2 + upgrades(card))
                 for card in cards if sly(card) and entry(card) == "REFLEX")
    if reflex:
        out["draw"] = out.get("draw", 0) + reflex
    if out["sly"] or out.get("draw", 0):
        out["uncertain"] = True


def damage_after(hp, block, amount, hits, active, *, poison=False):
    # v92 lose_hp ordering: Intangible, block, Buffer, Slippery, Hard to Kill.
    active = dict(active)
    for hit in range(hits):
        if not hp:
            break
        damage = max(0, amount - hit) if poison else amount
        if active.get("INTANGIBLE"):
            damage = min(damage, 1)
        if not poison:
            absorbed = min(block, damage)
            block -= absorbed
            damage -= absorbed
        if damage and active.get("BUFFER"):
            active["BUFFER"] -= 1
            continue
        if damage and active.get("SLIPPERY"):
            active["SLIPPERY"] -= 1
            damage = 1
        if cap := active.get("HARD_TO_KILL"):
            damage = min(damage, cap)
        hp = max(0, hp - damage)
    return hp, block, active


def poison_hits(amount, accelerant):
    return min(amount, 1 + max(0, accelerant))


def before_attack(hp, amount, accelerant, active):
    if not amount or not hp:
        return hp
    return damage_after(hp, 0, amount, poison_hits(amount, accelerant), active, poison=True)[0]


DISCARD_CARDS = {
    "SURVIVOR": 1, "ACROBATICS": 1, "PREPARED": 1, "DAGGER_THROW": 1,
    "HIDDEN_DAGGERS": 2, "CONCENTRATE": 3,
}
POISON_SKILLS = frozenset(("DEADLY_POISON", "SNAKEBITE", "BUBBLE_BUBBLE"))
SHIV_CARDS = {"BLADE_DANCE": (3, 1, "cards"), "CLOAK_AND_DAGGER": (1, 1, "cards"),
              "LEADING_STRIKE": (2, 0, "shivs"), "FAN_OF_KNIVES": (4, 1, "cards"),
              "HIDDEN_DAGGERS": (2, 0, "shivs"), "UP_MY_SLEEVE": (3, 1, "cards"),
              "BLADE_OF_INK": (2, 1, "cards")}
LOCAL_CARDS = POISON_SKILLS | SHIV_CARDS.keys() | DISCARD_CARDS.keys() | set(
    "STRIKE_SILENT DEFEND_SILENT NEUTRALIZE SHIV SLICE BACKSTAB PREDATOR SKEWER "
    "POISONED_STAB SUCKER_PUNCH DASH DEFLECT DODGE_AND_ROLL LEG_SWEEP BLUR "
    "BACKFLIP ADRENALINE TACTICIAN REFLEX BOUNCING_FLASK ACCELERANT AFTERIMAGE "
    "CALCULATED_GAMBLE STORM_OF_STEEL OUTMANEUVER".split()
)
REACTIVE_RELICS = frozenset(("INK_BOTTLE", "ORNAMENTAL_FAN", "NUNCHAKU", "SUNDIAL", "TUNING_FORK"))
TURN_RELICS_WITH_HOOKS = frozenset("""
    DARKSTONE_PERIAPT LIZARD_TAIL MERCURY_HOURGLASS MR_STRUGGLES
    STONE_CALENDAR TORII TUNGSTEN_ROD UNCEASING_TOP
""".split())
RECEIVE_DAMAGE_POWERS = frozenset("BUFFER HARD_TO_KILL INTANGIBLE SLIPPERY".split())
# These powers are handled locally, already reflected in host previews, or
# have no effect on the fields we predict at this action boundary.
PREVIEW_POWERS = frozenset("STRENGTH DEXTERITY WEAK FRAIL VULNERABLE".split())
PLAYER_ACTION_POWERS = PREVIEW_POWERS | frozenset("""
    ACCELERANT AFTERIMAGE BLUR BARRICADE BLOCK_NEXT_TURN DRAW_CARDS_NEXT_TURN
    ENERGY_NEXT_TURN NOXIOUS_FUMES PLATING POISON SHADOWMELD
""".split())
ENEMY_ACTION_POWERS = PREVIEW_POWERS | RECEIVE_DAMAGE_POWERS | {"ARTIFACT", "POISON"}
PLAYER_TURN_POWERS = PREVIEW_POWERS | RECEIVE_DAMAGE_POWERS | frozenset("""
    ACCELERANT AFTERIMAGE BARRICADE BLOCK_NEXT_TURN BLUR CLARITY DRAW_CARDS_NEXT_TURN
    ENERGY_NEXT_TURN INFINITE_BLADES MIND_ROT PLATING RADIANCE RETAIN_HAND SHADOWMELD WELL_LAID_PLANS
""".split())
ENEMY_TURN_POWERS = PREVIEW_POWERS | RECEIVE_DAMAGE_POWERS | {"ARTIFACT", "POISON"}
# The exported Fuzzy Wurm Crawler Attack intent diverges from HP loss in v5118.
UNRELIABLE_ATTACK_INTENTS = frozenset(("FUZZY_WURM_CRAWLER",))


class Effects:
    def __init__(self, state):
        self.state = state
        self.board = state.get("combat_state") or state
        self.player = self.board["player"]
        self.active = powers(self.board.get("player_powers"))
        self.targets = {
            e["index"]: (e, powers(e.get("powers"))) for e in self.board.get("enemies", ())
        }
        self.relics = {entry(r): r for r in self.player.get("relics", ()) if not r.get("is_used_up")}
        hand = self.board.get("hand", ())
        self.inventory = Counter(map(entry, hand))
        self.sly_available = sum(map(sly, hand))
        self.unknown_action_powers = self.has_unhandled_powers(PLAYER_ACTION_POWERS, ENEMY_ACTION_POWERS)

    def has_unhandled_powers(self, player_powers, enemy_powers):
        return not player_powers.issuperset(self.active) or any(
            not enemy_powers.issuperset(active) for _, active in self.targets.values()
        )

    def relic_var(self, name, key, default=0):
        if name not in self.relics:
            return 0
        return (self.relics[name].get("vars") or {}).get(key, default)

    def action(self, kind, bound):
        if kind == "end_turn":
            return self.end_turn()
        if kind in ("select_cards", "include_card", "skip_select"):
            source_id = self.selection_discard_source()
            if source_id in DISCARD_CARDS:
                cards = bound.get("selected", [bound["card"]] if "card" in bound else [])
                out = {}
                selected_discard(out, cards)
                if source_id == "HIDDEN_DAGGERS":
                    out["shivs"] = (self.previous_card_payload().get("stats") or {}).get("shivs", 2)
                if source_id == "CONCENTRATE":
                    out["energy_gain"] += 2
                if "energy" in self.board:
                    out["energy_after"] = self.board["energy"] + out["energy_gain"]
                out["uncertain"] = bool(
                    out.get("uncertain") or kind == "include_card" or self.unknown_action_powers
                )
                return out
        if kind == "play_card":
            return self.play(bound["card"], bound.get("target"), bound.get("damage_on_target"))
        if kind == "use_potion":
            return self.potion(bound["potion"], bound.get("target"))
        return {}

    def selection_discard_source(self):
        source = self.state.get("selection_source") or {}
        return entry(source) or self.previous_card()

    def previous_card(self):
        return entry(self.previous_card_payload())

    def previous_card_payload(self):
        previous = self.state.get("previous_choice")
        return previous[2].get("card", {}) if previous else {}

    def play(self, card, target, resolved_preview=None):
        name, up = entry(card), upgrades(card)
        stats = card.get("stats") or {}
        energy = self.board["energy"]
        cost = energy if card.get("costs_x") else max(0, card["cost"])
        out = dict(energy_spend=cost, energy_gain=0, energy_after=energy - cost)
        if name in ("ADRENALINE", "TACTICIAN"):
            out["energy_gain"] = stats.get("energy", 1 + up)
            out["energy_after"] += out["energy_gain"]
        if name == "OUTMANEUVER" and "energy" in stats:
            out["next_turn_energy_gain"] = stats["energy"]
        if name in ("REFLEX", "ADRENALINE", "BACKFLIP", "ACROBATICS", "PREPARED",
                    "DAGGER_THROW", "ESCAPE_PLAN", "EXPERTISE"):
            out["draw"] = stats.get("cards", {
                "REFLEX": 2 + up, "ADRENALINE": 2, "BACKFLIP": 2, "ACROBATICS": 3 + up,
                "PREPARED": 1 + up, "DAGGER_THROW": 1, "ESCAPE_PLAN": 1,
                "EXPERTISE": max(0, 6 + up - sum(self.inventory.values()) + 1),
            }[name])
        if name in DISCARD_CARDS:
            out["discard"] = (
                stats.get("cards", DISCARD_CARDS[name]) if name == "HIDDEN_DAGGERS"
                else DISCARD_CARDS[name] + (up if name == "PREPARED" else -up if name == "CONCENTRATE" else 0)
            )
            out["sly_available"] = self.sly_available - sly(card)
            out["uncertain"] = True
        if name in ("CALCULATED_GAMBLE", "STORM_OF_STEEL"):
            selected_discard(out, [c for c in self.board["hand"] if c["index"] != card["index"]])
            if name == "CALCULATED_GAMBLE":
                out["draw"] = out.get("draw", 0) + out["discard"]
            else:
                out["shivs"] = out["discard"]
            out["energy_after"] += out["energy_gain"]
        if name in SHIV_CARDS:
            base, upgrade, stat = SHIV_CARDS[name]
            out["shivs"] = stats.get(stat, base + up * upgrade)
        if name == "SHIV":
            out["shivs_consumed"] = 1
        if name == "ACCELERANT":
            out["accelerant_gain"] = 1 + up
            if self.targets:
                out["poison_before_attack"] = sum(
                    enemy["hp"] - before_attack(enemy["hp"], max(0, active.get("POISON", 0)),
                                               self.active.get("ACCELERANT", 0) + 1 + up, active)
                    for enemy, active in self.targets.values()
                )
        block = stats.get("block", stats.get("calculatedblock"))
        afterimage = max(0, self.active.get("AFTERIMAGE", 0))
        extra_block = afterimage
        if card.get("type") == "Attack":
            extra_block += self.relic_var("DAUGHTER_OF_THE_WIND", "Block", 1)
        if cost >= self.relic_var("INTIMIDATING_HELMET", "Energy", 2):
            extra_block += self.relic_var("INTIMIDATING_HELMET", "Block", 4)
        if block is not None or extra_block:
            out["block_gain"] = (block or 0) + extra_block * (2 ** max(0, self.active.get("SHADOWMELD", 0)))
            out["player_block_after"] = self.player["block"] + out["block_gain"]
        preview = {p["target_index"]: (p["damage"], p.get("repeat", 1))
                   for p in card.get("damage_by_target") or () if "damage" in p}
        if resolved_preview and "damage" in resolved_preview:
            preview[resolved_preview["target_index"]] = (resolved_preview["damage"], resolved_preview.get("repeat", 1))
        if name == "SKEWER":
            # The host omits repeat for both zero and one and excludes ModifyXValue.
            hits = energy + self.relic_var("CHEMICAL_X", "Increase", 2)
            preview = {idx: (damage, hits) for idx, (damage, _) in preview.items()}
        # PowerVar.PreviewValue already applies giving hooks, including Snecko Skull.
        skull = self.relic_var("SNECKO_SKULL", "PoisonPower", 1)
        poison = stats.get("poisonpower", 0)
        if name == "BOUNCING_FLASK":
            out["uncertain"] = len(self.targets) > 1
            if len(self.targets) == 1:
                # Each of the 3 + up applications can consume Artifact.
                only = next(iter(self.targets))
                active = self.targets[only][1]
                poison = max(0, stats.get("repeat", 3 + up) - active.get("ARTIFACT", 0)) * stats.get(
                    "poisonpower", 3 + skull
                )
                self.target_effect(out, [only], {only: (0, 0)}, poison, resolved_poison=True)
        elif target:
            idx = target["index"]
            if name == "BUBBLE_BUBBLE":
                poison = stats.get("poisonpower", 9 + 3 * up + skull)
                if not self.targets[idx][1].get("POISON"):
                    poison = 0
            if name in POISON_SKILLS:
                preview[idx] = (0, 0)
            self.target_effect(out, [idx], preview, poison)
            if name in POISON_SKILLS:
                out.setdefault("poison_applied", 0)
            if card.get("type") == "Attack" and idx not in preview:
                out["uncertain"] = True
        elif card.get("target_type") == "AllEnemies":
            self.target_effect(out, self.targets, preview, poison)
        elif card.get("type") == "Attack":
            out["uncertain"] = True
        out["uncertain"] = bool(
            name not in LOCAL_CARDS or self.relics.keys() & REACTIVE_RELICS or out.get("uncertain")
            or out.get("draw", 0) or self.unknown_action_powers
            or card.get("enchantment_state") or card.get("affliction_state")
        )
        if "shivs" in out and "discard" not in out:
            out["shivs_into_hand"] = min(out["shivs"], max(0, 11 - sum(self.inventory.values())))
        if out.get("draw"):
            out["draw_unknown"] = True
        if not out["uncertain"]:
            out.setdefault("player_hp_after", self.player["hp"])
            out.setdefault("player_block_after", self.player["block"])
        return out

    def potion(self, potion, target):
        name = entry(potion)
        values = {k.lower(): v for k, v in (potion.get("vars") or {}).items()}
        out = {}
        if "energy" in self.board and name == "ENERGY_POTION" and "energy" in values:
            out.update(energy_gain=values["energy"], energy_after=self.board["energy"] + values["energy"])
        if name == "BLOCK_POTION" and "block" in values:
            out.update(block_gain=values["block"], player_block_after=self.player["block"] + values["block"])
        if name in ("FIRE_POTION", "EXPLOSIVE_AMPOULE") and "damage" in values:
            ids = [target["index"]] if target else self.targets
            self.target_effect(out, ids, {i: (values["damage"], 1) for i in ids}, 0)
        if name == "CUNNING_POTION" and "cards" in values:
            out["shivs"] = values["cards"]
        out["uncertain"] = not out or self.unknown_action_powers
        return out

    def target_effect(self, out, ids, previews, applied_poison, *, resolved_poison=False, projection=None):
        totals = defaultdict(int)
        complete = True
        for idx in ids:
            enemy, active = self.targets[idx]
            hp, block = enemy["hp"], enemy["block"]
            if idx in previews:
                damage, repeat = previews[idx]
                after_hp, after_block, remaining = damage_after(hp, block, damage, repeat, active)
                totals["preview_damage"] += damage
                totals["hits"] += repeat
                totals["net_damage"] += hp - after_hp
                totals["enemy_hp_after"] += after_hp
                totals["enemy_block_after"] += after_block
                totals["lethal"] += int(not after_hp and "ADAPTABLE" not in active)
            else:
                after_hp, remaining = hp, active
                complete = False
            poison = max(0, active.get("POISON", 0))
            if applied_poison and (resolved_poison or not active.get("ARTIFACT")) and after_hp:
                poison += applied_poison
                totals["poison_applied"] += applied_poison
            poisoned_hp = before_attack(after_hp, poison, self.active.get("ACCELERANT", 0), remaining)
            totals["poison_before_attack"] += after_hp - poisoned_hp
            if projection is not None:
                direct, poisoned = projection
                direct[idx], poisoned[idx] = after_hp, poisoned_hp
        if not complete:
            # A missing attack preview cannot be interpreted as zero damage.
            totals = Counter({k: totals[k] for k in ("poison_before_attack", "poison_applied") if k in totals})
        if applied_poison:
            totals.setdefault("poison_applied", 0)
        out.update(totals)

    def retains_hand(self):
        return ("WELL_LAID_PLANS" in self.active or "RETAIN_HAND" in self.active
                or "RUNIC_PYRAMID" in self.relics)

    def end_turn(self):
        hp, block, active = self.player["hp"], self.player["block"], self.active
        hp_start = hp
        hand = self.board.get("hand", ())
        scale = 2 ** max(0, active.get("SHADOWMELD", 0))
        bonus_block = max(0, active.get("PLATING", 0))
        bonus_block += len(hand) * self.relic_var("CLOAK_CLASP", "Block", 1)
        if not block:
            bonus_block += self.relic_var("ORICHALCUM", "Block", 6)
        if self.relics.get("RIPPLE_BASIN", {}).get("status") == "Active":
            bonus_block += self.relic_var("RIPPLE_BASIN", "Block", 4)
        block += bonus_block * scale
        totals = Counter()
        attacks_this_turn = ((self.state.get("root_signals") or {}).get("counts") or {}).get("attacks_this_turn")
        uncertain = self.has_unhandled_powers(PLAYER_TURN_POWERS, ENEMY_TURN_POWERS)
        uncertain |= bool(self.relics.keys() & TURN_RELICS_WITH_HOOKS)
        uncertain |= "ART_OF_WAR" in self.relics and (attacks_this_turn is None or attacks_this_turn < 0)
        uncertain |= "SCREAMING_FLAGON" in self.relics and not hand
        uncertain |= any(c.get("type") in ("Curse", "Status") for c in hand)
        uncertain |= sum(entry(e) == "WRIGGLER" for e, _ in self.targets.values()) > 1
        for enemy, ep in self.targets.values():
            amount = max(0, ep.get("POISON", 0))
            after = before_attack(enemy["hp"], amount, active.get("ACCELERANT", 0), ep)
            totals.update(poison_before_attack=enemy["hp"] - after, enemy_hp_after=after,
                          enemy_block_after=enemy["block"] if ep.get("BURROWED") else 0,
                          lethal=int(not after and "ADAPTABLE" not in ep))
            if not after:
                continue
            attacks = [i for i in enemy.get("intents") or () if "damage" in i]
            uncertain |= bool(attacks) and entry(enemy) in UNRELIABLE_ATTACK_INTENTS
            if enemy.get("intends_attack") and not attacks:
                uncertain = True
            if any(i.get("type") not in ("Attack", "Sleep", "Stun") for i in enemy.get("intents") or ()):
                uncertain = True
            for attack in attacks:
                hits, damage = attack.get("hits", 1), attack["damage"]
                totals.update(hits=hits, incoming_damage=attack.get("total_damage", damage * hits))
                hp, block, active = damage_after(hp, block, damage, hits, active)
        continues = hp > 0 and totals["lethal"] != len(self.targets)
        if continues:
            if not active.get("BLUR") and not active.get("BARRICADE"):
                block = min(block, self.relic_var("STURDY_CLAMP", "Block", 10))
            block += max(0, active.get("BLOCK_NEXT_TURN", 0)) * scale
            round_number = self.board.get("round")
            if round_number == 1:
                block += self.relic_var("HORN_CLEAT", "Block", 14) * scale
            if round_number == 2:
                block += self.relic_var("CAPTAINS_WHEEL", "Block", 18) * scale
        totals.update(player_hp_after=hp, player_hp_loss=hp_start - hp, player_block_after=block,
                      net_damage=totals["poison_before_attack"])
        uncertain |= "CENTENNIAL_PUZZLE" in self.relics and hp < hp_start
        out = dict(totals, uncertain=bool(uncertain or not continues))
        if continues:
            out["energy_after"] = self.next_turn_energy(active)
            if attacks_this_turn == 0:
                out["energy_after"] += self.relic_var("ART_OF_WAR", "Energy", 1)
            out["shivs"] = max(0, active.get("INFINITE_BLADES", 0))
            out["draw"] = max(0, 5 + active.get("DRAW_CARDS_NEXT_TURN", 0)
                              + bool(active.get("CLARITY")) - active.get("MIND_ROT", 0))
            out["draw_unknown"] = bool(out["draw"])
        out["discard_end_turn"] = sum(
            not ({"Retain", "Ethereal"} & set(c.get("keywords") or ())) and not c.get("retain_this_turn")
            for c in hand
        ) if not self.retains_hand() else 0
        return out

    def next_turn_energy(self, active):
        energy = self.board["max_energy"] + active.get("ENERGY_NEXT_TURN", 0)
        energy += bool(active.get("RADIANCE"))
        leftover = self.board["energy"]
        round_number = self.board.get("round")
        if "ICE_CREAM" in self.relics:
            energy += leftover
        if leftover:
            energy += self.relic_var("PAELS_TEARS", "Energy", 2)
        if round_number == 1:
            energy += self.relic_var("CANDELABRA", "Energy", 2) + self.relic_var("BREAD", "GainEnergy", 1)
        if round_number == 2:
            energy += self.relic_var("CHANDELIER", "Energy", 2) + self.relic_var("PAELS_FLESH", "Energy", 1)
        flower = self.relics.get("HAPPY_FLOWER", {})
        turns = self.relic_var("HAPPY_FLOWER", "Turns", 3)
        if turns and flower.get("counter") == turns - 1:
            energy += self.relic_var("HAPPY_FLOWER", "Energy", 1)
        if self.player.get("gold", 0) >= self.relic_var("SEAL_OF_GOLD", "Gold", 3):
            energy += self.relic_var("SEAL_OF_GOLD", "Energy", 1)
        return energy
