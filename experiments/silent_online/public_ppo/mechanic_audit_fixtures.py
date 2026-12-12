"""Small constructed public pairs for ARCH-10. No engine state or future outcomes."""

from copy import deepcopy


def power(name, amount):
    return dict(id=f"POWER.{name}_POWER", amount=amount, visible=True, display_amount=amount)


def enemy(index, hp=44, **fields):
    ident = "MONSTER.SEAPUNK" if index == 0 else "MONSTER.DAMP_CULTIST"
    return dict(index=index, id=ident, hp=hp, max_hp=47, block=0, **fields)


def card(name, index=0, **fields):
    return dict(id=f"CARD.{name}", index=index, type="Skill", cost=1, **fields)


def state(decision, **fields):
    player = dict(hp=56, max_hp=70, block=0, gold=55, deck=[], deck_size=0,
                  relics=[], potions=[], potion_slots=[-1, -1])
    return dict(decision=decision, player=player, observed_history=None, root_signals={},
                macro_context={}, observation_version=2, **fields)


def combat(*hand, enemies=None):
    if enemies is None:
        enemies = [enemy(0, intends_attack=True, powers=[power("WEAK", 1)],
                         intents=[dict(type="Attack", damage=9, base_damage=13)])]
    return state("combat_play", hand=list(hand), enemies=enemies, energy=1, max_energy=3, player_powers=[])


def change(first, path, value):
    other = deepcopy(first)
    row = other
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] = value
    return first, other


def pairs():
    # 12 and 13 both display 9 under Weak. Losing one Strength separates them.
    defend = card("DEFEND_SILENT", stats={"block": 5}, can_play=True, target_type="Self")
    malaise = dict(card("MALAISE", costs_x=True, can_play=True, target_type="AnyEnemy"), cost=0)
    base = ("enemies", 0, "intents", 0, "base_damage")
    yield "weak_rounding", change(combat(defend), base, 12)
    yield "malaise_projection", change(combat(malaise), base, 12)
    yield "shown_damage", change(combat(defend), (*base[:-1], "damage"), 8)
    status = enemy(0, intents=[dict(type="StatusCard", status_count=2)])
    yield "status_count", change(combat(defend, enemies=[status]), (*base[:-1], "status_count"), 3)

    targets = [enemy(0, 8, intents=[dict(type="Attack", damage=12)], intends_attack=True),
               enemy(1, 8, intents=[dict(type="Buff")])]
    preview = [dict(target_index=0, damage=10), dict(target_index=1, damage=6)]
    for name, kind, playable, label in [
        ("ECHOING_SLASH", "AllEnemies", True, "area_kill_owner"),
        ("STRIKE_SILENT", "AnyEnemy", True, "targeted_damage"),
        ("STRIKE_SILENT", "AnyEnemy", False, "unplayable_damage"),
    ]:
        attack = dict(card(name, 1, stats={"damage": 6}, damage_by_target=preview,
                           can_play=playable, target_type=kind), type="Attack")
        board = combat(defend, attack, enemies=targets)
        yield label, change(board, ("hand", 1, "damage_by_target"),
                            [dict(target_index=0, damage=6), dict(target_index=1, damage=10)])

    poison = card("DEADLY_POISON", stats={"poisonpower": 5}, can_play=True, target_type="AnyEnemy")
    yield "poison_lethal", change(combat(poison, enemies=[enemy(0, 6, powers=[power("POISON", 1)])]),
                                  ("enemies", 0, "powers"), [])
    yield "player_thorns", change(combat(defend), ("player_powers",), [power("THORNS", 3)])
    yield "enemy_hp", change(combat(defend), ("enemies", 0, "hp"), 25)
    reviving = dict(enemy(-1, 0), id="MONSTER.DECIMILLIPEDE_SEGMENT_FRONT",
                    is_reviving=True, targetable=False)
    yield "reviving_identity", change(combat(defend, enemies=[targets[0], reviving]),
                                      ("enemies", 1, "id"), "MONSTER.DECIMILLIPEDE_SEGMENT_BACK")

    belt = combat(defend, enemies=targets)
    belt["player"].update(potion_slots=[-1, 0], potions=[dict(
        id="POTION.FIRE_POTION", index=0, can_use=True, vars={"Damage": 20}, target_type="AnyEnemy")])
    yield "physical_slot", change(belt, ("player", "potion_slots"), [0, -1])
    yield "potion_damage", change(belt, ("player", "potions", 0, "vars", "Damage"), 17)
    relic = combat(defend)
    relic["player"]["relics"] = [dict(id="RELIC.NUNCHAKU", counter=8, show_counter=True)]
    yield "relic_counter", change(relic, ("player", "relics", 0, "counter"), 9)

    reward = state("card_reward", cards=[card("DEFEND_SILENT", stats={"block": 5},
                                               after_upgrade={"stats": {"block": 8}})], can_skip=True)
    yield "upgrade_delta", change(deepcopy(reward), ("cards", 0, "after_upgrade", "stats", "block"), 9)
    # A synthetic +1 to one of two public Finisher variables. The delta totals agree.
    stats = dict(damage=6, calculationbase=0, calculationextra=1, calculatedhits=0)
    first = state("card_reward", cards=[dict(card("FINISHER", stats=stats), type="Attack",
                  after_upgrade={"stats": dict(stats, damage=8, calculationbase=1)})], can_skip=True)
    yield "upgrade_stat_identity", change(first, ("cards", 0, "after_upgrade", "stats"),
                                           dict(stats, damage=8, calculationextra=2))
    enchantment = dict(id="ENCHANTMENT.SHARP", amount=2, counter=2, show_counter=True, status="Normal", vars={})
    reward["player"].update(deck=[dict(id="CARD.STRIKE_SILENT", type="Attack", cost=1, upgrades=0,
                                        enchantment_state=enchantment)], deck_size=1)
    yield "deck_enchantment", change(reward, ("player", "deck", 0, "enchantment_state", "id"),
                                     "ENCHANTMENT.SPIRAL")
    selection = state("card_select", min_select=1, max_select=1, previous_choice=None,
                      cards=[card("STRIKE_SILENT"), card("DEFEND_SILENT", 1)],
                      card_selection=dict(kind="enchant", enchantment_id="ENCHANTMENT.SHARP", amount=2))
    yield "enchant_prompt", change(selection, ("card_selection", "enchantment_id"), "ENCHANTMENT.SPIRAL")

    event = state("event_choice", event_id="EVENT.WATERLOGGED_SCRIPTORIUM",
                  options=[dict(index=0, title="Bloody Ink", vars={"MaxHp": 6}, description="Gain 6 Max HP."),
                           dict(index=1, title="Leave")])
    yield "event_variable", change(event, ("options", 0, "vars", "MaxHp"), 8)
    yield "event_prose", change(event, ("options", 0, "description"), "Gain 8 Max HP.")
