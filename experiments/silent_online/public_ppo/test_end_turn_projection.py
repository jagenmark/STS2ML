"""CPU-only public observations. No host, weights or policy required."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from end_turn_projection import project_end_turn
from schema12_effects import Effects


def action(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


END = action("end_turn")


def power(name, amount=1):
    return dict(id=f"POWER.{name}_POWER", amount=amount)


def enemy(index=0, hp=20, damage=10, hits=1, powers=(), block=0):
    return dict(id="MONSTER.TEST", index=index, hp=hp, block=block, powers=powers,
                intents=[dict(type="Attack", damage=damage, base_damage=damage, hits=hits)])


def card(name, index=0, **fields):
    return {"id": "CARD." + name, "index": index, "cost": 1, "type": "Skill", **fields}


def attack(name="STRIKE_SILENT", **fields):
    return card(name, type="Attack", target_type="AnyEnemy",
                damage_by_target=[dict(target_index=0, damage=6), dict(target_index=4, damage=3)], **fields)


def state(hand=(), enemies=None, *, powers=(), block=0, hp=40, potions=(), relics=()):
    return dict(decision="combat_play", energy=3, max_energy=3, hand=hand, player_powers=powers,
                player=dict(hp=hp, max_hp=50, block=block, potions=potions, relics=relics),
                enemies=[enemy()] if enemies is None else enemies)


def play(target=None, index=0):
    return action("play_card", card_index=index, **({} if target is None else dict(target_index=target)))


def test_defend_block_potion_and_end_now_keep_their_own_timing():
    s = state([card("DEFEND_SILENT", stats={"block": 5})], block=2,
              potions=[dict(id="POTION.BLOCK_POTION", index=2, vars={"Block": 12})])
    actions = [play(), END, action("use_potion", potion_index=2)]
    board = project_end_turn(s, actions)
    defend, now, potion = board.choices
    assert now is board.end_now
    assert now.final_loss == Effects(s).end_turn()["player_hp_loss"] == 8
    assert (defend.immediate_hp, defend.immediate_block, defend.immediate_loss) == (40, 7, 0)
    assert (defend.final_hp, defend.final_loss, defend.hp_saved) == (37, 3, 5)
    assert (potion.immediate_block, potion.final_hp, potion.final_loss, potion.hp_saved) == (14, 40, 0, 8)
    assert not any(row.uncertain for row in board.choices)


def test_only_the_chosen_attacker_dies_and_block_is_shared_across_hits():
    s = state([attack()], [enemy(hp=5, block=1), enemy(4, hp=4, damage=4, hits=3)], block=5)
    first, second, now = project_end_turn(s, [play(0), play(4), END]).choices
    assert (now.final_loss, first.final_loss, second.final_loss) == (17, 7, 17)
    assert (first.hp_saved, second.hp_saved) == (10, 0)


@pytest.mark.parametrize("powers,loss", [
    ([], 14), ([power("ARTIFACT")], 20), ([power("WEAK")], 20),
])
def test_neutralize_recomputes_each_hit_only_for_new_weak(powers, loss):
    s = state([attack("NEUTRALIZE")], [enemy(hits=2, powers=powers)])
    row, now = project_end_turn(s, [play(0), END]).choices
    assert (row.final_loss, now.final_loss) == (loss, 20)
    assert row.immediate_loss == 0


@pytest.mark.parametrize("artifact,loss", [(0, 5), (1, 7), (2, 10)])
def test_malaise_does_not_count_existing_schema12_incoming_twice(artifact, loss):
    s = state([card("MALAISE", costs_x=True)], [enemy(powers=[power("ARTIFACT", artifact)])])
    row, _ = project_end_turn(s, [play(0), END]).choices
    assert (row.immediate_hp, row.final_loss) == (40, loss)
    assert Effects(s).play(s["hand"][0], s["enemies"][0])["player_hp_loss"] == loss


def test_poison_lethal_is_later_than_a_direct_kill_and_ignores_block():
    s = state([attack(), card("DEADLY_POISON", 1, stats={"poisonpower": 5}), card("BURN", 2)],
              [enemy(hp=5, block=1)])
    direct, poison, now = project_end_turn(s, [play(0), play(0, 1), END]).choices
    assert (direct.status, direct.final_loss) == ("combat_ended", 0)
    assert (poison.status, poison.immediate_loss, poison.final_loss) == ("won_during_turn", 0, 2)
    assert (direct.hp_saved, poison.hp_saved, now.final_loss) == (12, 10, 12)


def test_artifact_spent_by_first_poison_only_and_never_leaks_to_another_choice():
    s = state([card("DEADLY_POISON", stats={"poisonpower": 5})],
              [enemy(hp=5, powers=[power("ARTIFACT")])], powers=[power("BURST")],
              potions=[dict(id="POTION.POISON_POTION", index=0, vars={"PoisonPower": 6})])
    original = deepcopy(s)
    drink = action("use_potion", potion_index=0, target_index=0)
    a, b, c, _ = project_end_turn(s, [drink, play(0), drink, END]).choices
    assert a == c and a.final_loss == 10 and b.final_loss == 0
    assert s == original


def test_orichalcum_can_make_defending_worse():
    s = state([card("DEFEND_SILENT", stats={"block": 5})], relics=[dict(id="RELIC.ORICHALCUM")])
    row, now = project_end_turn(s, [play(), END]).choices
    assert (row.final_loss, now.final_loss, row.hp_saved) == (5, 4, -1)


def test_immediate_thorns_then_incoming_damage_is_capped_by_remaining_hp():
    s = state([attack()], [enemy(powers=[power("THORNS", 2)])], hp=7)
    row, _ = project_end_turn(s, [play(0), END]).choices
    assert (row.immediate_loss, row.immediate_hp, row.final_loss, row.final_hp) == (2, 5, 7, 0)
    assert row.status == "died_during_turn" and row.uncertain


def test_selection_random_target_unknown_draw_and_missing_preview_are_not_zero():
    s = state([card("SURVIVOR"), card("BOUNCING_FLASK", 1), card("ESCAPE_PLAN", 2),
               card("STRIKE_SILENT", 3, type="Attack"), card("DEFEND_SILENT", 4)],
              [enemy(), enemy(4)], potions=[dict(id="POTION.POWER_POTION", index=0)])
    actions = [play(), play(index=1), play(index=2), play(0, 3), play(index=4),
               action("use_potion", potion_index=0)]
    *rows, now = project_end_turn(s, [*actions, END]).choices
    assert [r.status for r in rows] == [
        "selection", "random_target", "unsupported", "missing_damage", "missing_block", "selection"]
    assert all(r.uncertain and r.final_loss is None and r.final_hp is None and r.hp_saved is None for r in rows)
    assert now.final_loss == 20
    assert project_end_turn(s, actions).end_now.status == "end_unavailable"
    assert project_end_turn(dict(decision="card_select", combat_state=s), [END]).end_now.final_hp is None


def test_missing_intent_blocks_the_baseline_but_not_a_known_kill():
    s = state([attack()], [dict(enemy(hp=6), intents=[dict(type="Attack")])])
    row, now = project_end_turn(s, [play(0), END]).choices
    assert now.status == "missing_intent" and now.final_loss is None
    assert row.final_loss == 0 and row.hp_saved is None


def test_haze_spends_artifact_on_poison_before_weak_for_each_enemy():
    haze = card("HAZE", target_type="AllEnemies", stats={"poisonpower": 4, "weakpower": 1})
    s = state([haze], [enemy(hp=4), enemy(4, hp=4, powers=[power("ARTIFACT")])])
    row, now = project_end_turn(s, [play(), END]).choices
    assert (row.final_loss, now.final_loss) == (7, 20)


def test_flask_with_only_one_target_and_fire_potion_before_poison():
    flask = card("BOUNCING_FLASK", stats={"repeat": 3, "poisonpower": 3})
    s = state([flask], [enemy(hp=9, powers=[power("ARTIFACT"), power("POISON", 3)])],
              potions=[dict(id="POTION.FIRE_POTION", index=2, vars={"Damage": 6})])
    a, b, now = project_end_turn(s, [play(), action("use_potion", potion_index=2, target_index=0), END]).choices
    assert a.status == b.status == "won_during_turn"
    assert (a.final_loss, b.final_loss, now.final_loss) == (0, 0, 10)


def test_burst_defend_and_enrage_both_trigger_twice():
    s = state([card("DEFEND_SILENT", stats={"block": 5})], [enemy(powers=[power("ENRAGE", 2)])],
              powers=[power("BURST")])
    row, now = project_end_turn(s, [play(), END]).choices
    assert (row.immediate_block, row.final_loss, now.final_loss) == (10, 4, 10)


def test_tainted_and_regen_from_saved_transition_patterns():
    foe = enemy(damage=15, powers=[power("VITAL_SPARK", 3), power("WEAK")])
    foe["intents"][0]["base_damage"] = 17
    s = state([card("DEADLY_POISON", stats={"poisonpower": 7}, affliction_state={"id": "AFFLICTION.TAINTED"})],
              [foe], block=11, powers=[power("TAINTED", 3)])
    row, now = project_end_turn(s, [play(0), END]).choices
    assert (row.final_loss, now.final_loss) == (6, 4)
    s = state(block=10, hp=48, potions=[dict(id="POTION.REGEN_POTION", index=0, vars={"RegenPower": 5})])
    row, _ = project_end_turn(s, [action("use_potion", potion_index=0), END]).choices
    assert (row.immediate_hp, row.final_hp, row.final_loss) == (48, 50, -2)
    assert row.uncertain


def test_ripple_basin_loses_its_trigger_only_after_an_attack():
    s = state([attack(), card("FOOTWORK", 1)], relics=[dict(id="RELIC.RIPPLE_BASIN", status="Active")],
              potions=[dict(id="POTION.FIRE_POTION", index=0, vars={"Damage": 6})])
    actions = [play(0), play(index=1), action("use_potion", potion_index=0, target_index=0), END]
    strike, skill, fire, now = project_end_turn(s, actions).choices
    assert strike.final_loss == 10 and strike.hp_saved == -4
    assert now.final_loss == skill.final_loss == fire.final_loss == 6
    s["player"]["relics"][0]["status"] = "Normal"
    assert all(r.final_loss == 10 for r in project_end_turn(s, actions).choices)


@pytest.mark.parametrize("maximum,restored", [(70, 21), (73, 21), (74, 22), (75, 22), (79, 23)])
def test_fairy_rounds_down_only_on_last_hit(maximum, restored):
    s = state(hp=5, potions=[dict(id="POTION.FAIRY_IN_A_BOTTLE")])
    s["player"]["max_hp"] = maximum
    row = project_end_turn(s, [END]).end_now
    assert row.final_hp == restored and row.uncertain and row.status == "fairy_revived"
    s["enemies"] = [enemy(hits=2)]
    row = project_end_turn(s, [END]).end_now
    assert row.final_hp is None and row.status == "revival_unresolved"
    s["player"]["hp"] = 15
    assert project_end_turn(s, [END]).end_now.final_hp == restored


def test_cloak_clasp_counts_available_backflip_draws_without_reading_hidden_cards():
    s = state([card("BACKFLIP", stats=dict(block=5, cards=2))], relics=[dict(id="RELIC.CLOAK_CLASP")])
    s.update(draw_pile_count=1, discard_pile_count=1)
    row, now = project_end_turn(s, [play(), END]).choices
    assert (row.final_loss, now.final_loss) == (3, 9) and row.uncertain
    s["discard_pile_count"] = 0
    assert project_end_turn(s, [play(), END]).choices[0].final_loss == 4
