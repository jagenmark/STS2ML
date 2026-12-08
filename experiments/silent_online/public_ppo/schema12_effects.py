"""Schema 12 action consequences from public v0.114 previews."""

import schema10_effects as base
from schema10_effects import before_attack, damage_after, entry, poison_hits, selected_discard, upgrades
from schema11_features import Effects as Effects11


def segments(enemy, active):
    return "REATTACH" in active or entry(enemy).startswith("DECIMILLIPEDE_SEGMENT")


def projected_attack_damage(intent, old_enemy, new_enemy, old_player, new_player, krane):
    vulnerable = 1.5 if new_player.get("VULNERABLE") else 1.0

    def modifiers(enemy, player):
        return enemy.get("STRENGTH", 0) + player.get("TAINTED", 0), krane if enemy.get("WEAK") else 1.0

    old_add, old_weak = modifiers(old_enemy, old_player)
    new_add, new_weak = modifiers(new_enemy, new_player)
    base_damage = intent.get("base_damage", intent["damage"] / (old_weak * vulnerable) - old_add)
    before = max(0, int((base_damage + old_add) * old_weak * vulnerable + 1e-8))
    after = max(0, int((base_damage + new_add) * new_weak * vulnerable + 1e-8))
    return max(0, intent["damage"] + after - before)


class Effects(Effects11):
    def __init__(self, state):
        super().__init__(state)
        self.reviving = {i: (enemy, active) for i, (enemy, active) in self.targets.items()
                         if enemy.get("is_reviving")}
        self.targets = {i: target for i, target in self.targets.items() if i not in self.reviving}
        self.queen_present = any(entry(enemy) in ("QUEEN", "THE_QUEEN") for enemy, _ in self.targets.values())

    def action(self, kind, bound):
        out = super().action(kind, bound)
        if kind in ("play_card", "use_potion"):
            out.setdefault("poison_lethal", False)
        return out

    def death_prevented(self, idx, projected_hp):
        enemy, active = self.targets[idx]
        return "ADAPTABLE" in active or (segments(enemy, active) and any(
            projected_hp.get(other, e["hp"]) > 0 and segments(e, p)
            for other, (e, p) in self.targets.items() if other != idx
        ))

    def target_effect(self, out, ids, previews, applied_poison, *, resolved_poison=False):
        super().target_effect(out, ids, previews, applied_poison, resolved_poison=resolved_poison)
        direct = {}
        poisoned = {}
        for idx in ids:
            enemy, active = self.targets[idx]
            hp, _, remaining = damage_after(enemy["hp"], enemy["block"], *previews.get(idx, (0, 0)), active)
            direct[idx] = hp
            poison = max(0, remaining.get("POISON", 0))
            if resolved_poison or not remaining.get("ARTIFACT"):
                poison += applied_poison
            poisoned[idx] = before_attack(hp, poison, self.active.get("ACCELERANT", 0), remaining)
        if "lethal" in out:
            out["lethal"] = sum(not hp and not self.death_prevented(i, direct) for i, hp in direct.items())
        out["poison_lethal"] = any(
            hp and not poisoned[i] and not self.death_prevented(i, poisoned) for i, hp in direct.items()
        )

    def previews(self, card, out):
        return {p["target_index"]: (p["damage"], out.get("hits", p.get("repeat", 1))
                                   if entry(card) == "SKEWER" else p.get("repeat", 1))
                for p in (card.get("damage_by_target") or ()) if "damage" in p}

    def play(self, card, target, resolved_preview=None):
        out = super().play(card, target, resolved_preview)
        name = entry(card)
        stats = card.get("stats") or {}
        skill = card.get("type") == "Skill"
        copies = 1 + bool(skill and self.active.get("BURST"))
        hand = self.board.get("hand", ())
        if name == "SHADOW_STEP":
            selected_discard(out, [c for c in hand if c["index"] != card["index"]])
            out["energy_after"] += out["energy_gain"]
            if out.get("draw"):
                out["draw_unknown"] = True
        if copies == 2:
            if "block_gain" in out:
                out["block_gain"] += (stats.get("block", stats.get("calculatedblock", 0))
                                      + max(0, self.active.get("AFTERIMAGE", 0))
                                      * 2 ** max(0, self.active.get("SHADOWMELD", 0)))
                out["player_block_after"] = self.player["block"] + out["block_gain"]
            if "draw" in out and name != "SHADOW_STEP":
                out["draw"] *= copies

        player = self.active.copy()
        enemy_updates = {}
        if name == "WRAITH_FORM":
            player["INTANGIBLE"] = max(1, player.get("INTANGIBLE", 0))
        if skill and player.get("ARTIFACT", 0) < copies:
            sparks = sum(active.get("VITAL_SPARK", 0) for _, active in self.targets.values())
            player["TAINTED"] = player.get("TAINTED", 0) + sparks * max(0, copies - player.get("ARTIFACT", 0))
        for idx, (_, active) in self.targets.items():
            enrage = active.get("ENRAGE", 0) * copies if skill else 0
            is_target = target is not None and target["index"] == idx
            if enrage or (is_target and name in ("LEG_SWEEP", "MALAISE")):
                new = active.copy()
                artifact = new.get("ARTIFACT", 0)
                strength = 0
                if name == "MALAISE" and is_target:
                    strength = self.board["energy"] + bool(upgrades(card)) + self.relic_var("CHEMICAL_X", "Increase", 2)
                weak = (stats.get("weakpower", 2 + upgrades(card)) if name == "LEG_SWEEP" and is_target else strength)
                for _ in range(copies):
                    if strength:
                        if artifact:
                            artifact -= 1
                        else:
                            new["STRENGTH"] = new.get("STRENGTH", 0) - strength
                    if weak:
                        if artifact:
                            artifact -= 1
                        else:
                            new["WEAK"] = new.get("WEAK", 0) + weak
                new["ARTIFACT"] = artifact
                new["STRENGTH"] = new.get("STRENGTH", 0) + enrage
                enemy_updates[idx] = new

        predict_incoming = self.targets and (player != self.active or enemy_updates or self.queen_present)
        if not predict_incoming and name != "OUTBREAK":
            return out
        damage = self.previews(card, out)
        if resolved_preview and "damage" in resolved_preview and name != "SKEWER":
            damage[resolved_preview["target_index"]] = (resolved_preview["damage"], resolved_preview.get("repeat", 1))
        if target is not None:
            damage = {i: hit for i, hit in damage.items() if i == target["index"]}
        elif card.get("target_type") != "AllEnemies":
            damage = {}
        if name == "OUTBREAK":
            applied = stats.get("poisonpower", 9 + 3 * upgrades(card))
            projected = self.project_enemies(damage, enemy_updates, {idx: applied for idx in self.targets}, early=True)
            after = self.after_poison(projected)
            out["poison_lethal"] = any(
                enemy["hp"] and not after[idx] and not self.death_prevented(idx, after)
                for idx, (enemy, _) in self.targets.items()
            )
        else:
            projected = self.project_enemies(damage, enemy_updates)
        if target and out.get("poison_applied") and name != "OUTBREAK":
            idx = target["index"]
            projected[idx][2]["POISON"] = projected[idx][2].get("POISON", 0) + out["poison_applied"]
        if predict_incoming:
            remaining_hand = [] if name == "SHADOW_STEP" else [c for c in hand if c["index"] != card["index"]]
            self.add_incoming(out, projected, player, remaining_hand)
        return out

    def potion(self, potion, target):
        out = super().potion(potion, target)
        name = entry(potion)
        stats = {key.lower(): value for key, value in (potion.get("vars") or {}).items()}
        poison, damage = {}, {}
        if target and name == "POISON_POTION":
            idx = target["index"]
            if not self.targets[idx][1].get("ARTIFACT"):
                poison[idx] = stats.get("poisonpower", 6) + self.relic_var("SNECKO_SKULL", "PoisonPower", 1)
        if name in ("FIRE_POTION", "EXPLOSIVE_AMPOULE") and "damage" in stats:
            damage = {i: (stats["damage"], 1) for i in ([target["index"]] if target else self.targets)}
        if poison or self.queen_present:
            projected = self.project_enemies(damage, {}, poison)
            after = self.after_poison(projected)
            if poison:
                out["poison_lethal"] = any(not after[i] and not self.death_prevented(i, after) for i in poison)
            if self.queen_present:
                self.add_incoming(out, projected, self.active, self.board.get("hand", ()))
        return out

    def project_enemies(self, previews, updates, applied=None, *, early=False):
        result = {}
        for idx, (enemy, active) in self.targets.items():
            hp, block, remaining = damage_after(enemy["hp"], enemy["block"], *previews.get(idx, (0, 0)),
                                                updates.get(idx, active))
            if applied and idx in applied and not remaining.get("ARTIFACT"):
                remaining["POISON"] = remaining.get("POISON", 0) + applied[idx]
            if early:
                poison = max(0, remaining.get("POISON", 0))
                ticks = poison_hits(poison, self.active.get("ACCELERANT", 0))
                hp, _, remaining = damage_after(hp, 0, poison, ticks, remaining, poison=True)
                remaining["POISON"] = poison - ticks
            result[idx] = (hp, block, remaining)
        return result

    def after_poison(self, projected):
        return {i: before_attack(hp, max(0, active.get("POISON", 0)), self.active.get("ACCELERANT", 0), active)
                for i, (hp, _, active) in projected.items()}

    def add_incoming(self, out, projected, active, hand, *, block=None):
        hp_start = self.player["hp"]
        hp = hp_start
        block = out.get("player_block_after", self.player["block"]) if block is None else block
        player = active.copy()
        after = self.after_poison(projected)
        queen_dead = any(entry(enemy) in ("QUEEN", "THE_QUEEN") and not after[i]
                         for i, (enemy, _) in self.targets.items())
        hits = incoming = 0
        for card in hand:
            name = entry(card)
            if name in ("WITHER", "BURN"):
                damage = (2 + 2 * bool(upgrades(card)) if name == "BURN"
                          else (card.get("stats") or {}).get("damage", 3 + 3 * bool(upgrades(card))))
                hp, block, player = damage_after(hp, block, damage, 1, player)
        for i, (enemy, old) in self.targets.items():
            if not after[i] or (queen_dead and entry(enemy) == "TORCH_HEAD_AMALGAM"):
                continue
            current = projected[i][2]
            for intent in enemy.get("intents") or ():
                if "damage" not in intent:
                    continue
                count = intent.get("hits", 1)
                damage = intent["damage"]
                if (old.get("STRENGTH") != current.get("STRENGTH") or
                        bool(old.get("WEAK")) != bool(current.get("WEAK")) or
                        active.get("TAINTED") != self.active.get("TAINTED")):
                    krane = self.relic_var("PAPER_KRANE", "DamageMultiplier", 0.6) or 0.75
                    damage = projected_attack_damage(intent, old, current, self.active, active, krane)
                if active.get("INTANGIBLE"):
                    damage = min(damage, 1)
                hits += count
                incoming += damage * count
                hp, block, player = damage_after(hp, block, damage, count, player)
        out.update(incoming_damage=incoming, player_hp_loss=hp_start - hp, player_hp_after=hp)
        return after, hp, block, player, hits

    def end_turn(self):
        active, hand = self.active, self.board.get("hand", ())
        block = self.player["block"]
        scale = 2 ** max(0, active.get("SHADOWMELD", 0))
        bonus = max(0, active.get("PLATING", 0)) + len(hand) * self.relic_var("CLOAK_CLASP", "Block", 1)
        if not block:
            bonus += self.relic_var("ORICHALCUM", "Block", 6)
        if self.relics.get("RIPPLE_BASIN", {}).get("status") == "Active":
            bonus += self.relic_var("RIPPLE_BASIN", "Block", 4)
        projected = self.project_enemies({}, {})
        out = {}
        after, hp, block, remaining, hits = self.add_incoming(out, projected, active, hand,
                                                            block=block + bonus * scale)
        lethal = sum(not value and not self.death_prevented(i, after) for i, value in after.items())
        revive = any(not segments(enemy, p) for enemy, p in self.reviving.values())
        continues = hp > 0 and (revive or lethal != len(self.targets))
        poison = sum(projected[i][0] - value for i, value in after.items())
        attacks = ((self.state.get("root_signals") or {}).get("counts") or {}).get("attacks_this_turn")
        uncertain = (self.has_unhandled_powers(base.PLAYER_TURN_POWERS, base.ENEMY_TURN_POWERS)
                     or bool(self.relics.keys() & base.TURN_RELICS_WITH_HOOKS)
                     or ("ART_OF_WAR" in self.relics and attacks is None)
                     or ("SCREAMING_FLAGON" in self.relics and not hand)
                     or ("CENTENNIAL_PUZZLE" in self.relics and bool(out["player_hp_loss"]))
                     or any(c.get("type") in ("Curse", "Status") for c in hand)
                     or sum(entry(e) == "WRIGGLER" for e, _ in self.targets.values()) > 1)
        for i, (enemy, _) in self.targets.items():
            if after[i]:
                intents = enemy.get("intents") or ()
                shown = any("damage" in intent for intent in intents)
                uncertain |= (shown and entry(enemy) in base.UNRELIABLE_ATTACK_INTENTS
                              or (enemy.get("intends_attack") and not shown)
                              or any(intent.get("type") not in ("Attack", "Sleep", "Stun") for intent in intents))
        out.update(hits=hits, lethal=lethal, poison_before_attack=poison, enemy_hp_after=sum(after.values()),
                   enemy_block_after=sum(e["block"] for e, p in self.targets.values() if p.get("BURROWED")),
                   net_damage=poison, uncertain=bool(uncertain or not continues))
        if continues:
            if not remaining.get("BLUR") and not remaining.get("BARRICADE"):
                block = min(block, self.relic_var("STURDY_CLAMP", "Block", 10))
            block += max(0, remaining.get("BLOCK_NEXT_TURN", 0)) * scale
            if self.board.get("round") == 1:
                block += self.relic_var("HORN_CLEAT", "Block", 14) * scale
            if self.board.get("round") == 2:
                block += self.relic_var("CAPTAINS_WHEEL", "Block", 18) * scale
            energy = self.next_turn_energy(remaining)
            if attacks == 0:
                energy += self.relic_var("ART_OF_WAR", "Energy", 1)
            draw = max(0, 5 + remaining.get("DRAW_CARDS_NEXT_TURN", 0)
                       + bool(remaining.get("CLARITY")) - remaining.get("MIND_ROT", 0))
            out.update(energy_after=energy, shivs=max(0, remaining.get("INFINITE_BLADES", 0)),
                       draw=draw, draw_unknown=bool(draw))
        retains = "WELL_LAID_PLANS" in active or "RUNIC_PYRAMID" in self.relics
        out.update(player_block_after=block, discard_end_turn=0 if retains else sum(
            not ({"Retain", "Ethereal"} & set(c.get("keywords") or ())) and not c.get("retain_this_turn")
            for c in hand
        ))
        return out
