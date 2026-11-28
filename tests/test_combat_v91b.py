"""Focused regression tests for the opt-in v91b combat fixes."""

from dataclasses import replace
from pathlib import Path
import struct
import subprocess
from types import ModuleType

import pytest

from sts2rl.combat_search_v2 import end_turn, transitions
from sts2rl.combat_search_v2.artifact import CombatValueModel
from sts2rl.combat_search_v2.encounters import STUN, after_move
from sts2rl.combat_search_v2.encounters_v91b import SEGMENTS, same_board, same_moves
from sts2rl.combat_search_v2.integration import CombatSearchV2, _board
from sts2rl.combat_search_v2.planner import Config
from sts2rl.combat_search_v2.state import Card, Enemy, Intent, Move, Relic, State, Variant, power, project
from sts2rl.combat_search_v2.transitions import _damage, advance
from sts2rl.combat_search_v2.value import leaf_value
from sts2rl.native import legal_actions, runtime_identity
from test_combat_search_v2 import STRIKE, enemy, powers, view


def monster(name, hp, intents, *, slot=0, block=0, max_hp=None, **powers):
    return Enemy(slot, name, hp, max_hp or hp, block, tuple(sorted(powers.items())), intents,
                 powers.get("STRENGTH", 0), bool(powers.get("WEAK", 0)))


def combat(*enemies, hand=(), **options):
    defaults = dict(act=2, room="Elite", block=0, energy=3, max_energy=3, hp=55, max_hp=72, round=1,
                    powers=(), next_slot=len(hand), combat_bugs_v91b=True, late=True, silent_cards_v66=True,
                    silent_cards_v67=True, resilient_v72=True, reattach_pending=False)
    return State(enemies=enemies, hand=tuple(Card(i, v) for i, v in enumerate(hand)),
                 draw=(), discard=(), exhaust=(), play=(), potions=(), relics=(),
                 **{**defaults, **options})


def next_round(state):
    assert state.outcome == "completed"
    return replace(state, outcome="", boundary=None)


def test_reattach_witness_uses_opening_ids_without_changing_target_mapping():
    formation = [enemy(name, hp=46, power=powers(REATTACH=25)) for name in SEGMENTS]
    public = view(STRIKE, enemies=formation[1:])
    opening = {"round": 2, "enemies": formation}
    public["public_combat_history"] = [opening]
    same_turn = project(public, combat_bugs_v91b=True)
    assert same_turn.enemy_indices == (0, 1)
    assert same_turn.state.enemies[0].name == SEGMENTS[1]
    dead = same_turn.state.enemies[-1]
    assert (dead.name, dead.hp, dead.reattach_due) == (SEGMENTS[0], 0, False)

    public["round"] = 3
    public["public_combat_history"].append({"round": 3, "enemies": formation[1:]})
    due = project(public, combat_bugs_v91b=True).state.enemies[-1]
    assert (due.name, due.hp, due.reattach_due) == (SEGMENTS[0], 0, True)
    public["public_combat_history"] = [opening]
    unknown = project(public, combat_bugs_v91b=True).state
    assert end_turn.resolve(unknown).boundary.reason == "unwitnessed segment knockout"


def test_segment_dead_move_heal_move_and_terminal_clear():
    front = monster(SEGMENTS[0], 1, (Intent("Attack", 6, 2),), max_hp=46, REATTACH=25, STRENGTH=3)
    back = monster(SEGMENTS[2], 25, (Intent("Attack", 9), Intent("Debuff")), slot=1, REATTACH=25)
    knocked_out = _damage(combat(front, back), 0, 1)
    assert not knocked_out.enemies[0].reattach_due
    assert knocked_out.enemies[0].powers == (("REATTACH", 25),)
    dead_move = end_turn.resolve(knocked_out)
    assert dead_move.hp == 46 and dead_move.enemies[0].reattach_due
    heal_move = end_turn.resolve(next_round(dead_move))
    assert heal_move.enemies[0].hp == 25 and not heal_move.enemies[0].reattach_due
    assert heal_move.hp == 39
    assert _damage(knocked_out, 1, 25).outcome == "victory"


@pytest.mark.parametrize("hive,gain,updated", [(0, 2, 0), (1, 1, 2), (2, 1, 3), (3, 2, 3), (4, 2, 4)])
def test_entomancer_spit_handles_all_native_hive_branches(hive, gain, updated):
    bug = monster("ENTOMANCER", 165, (Intent("Buff"),), **({"PERSONAL_HIVE": hive} if hive else {}))
    projection = end_turn.resolve(combat(bug))
    assert projection.outcome == "completed"
    assert power(projection.enemies[0].powers, "STRENGTH") == gain
    assert power(projection.enemies[0].powers, "PERSONAL_HIVE") == updated


def test_prism_pulsate_stacks_spark_and_updates_tainted_cards():
    prism = monster("INFESTED_PRISM", 171, (Intent("Attack", 10), Intent("Buff"), Intent("Defend")), VITAL_SPARK=3)
    skill = Variant("DEFEND_SILENT", "Skill", 1, "Self", modifier=(("affliction_state", "TAINTED", 3),))
    state = replace(combat(prism, hand=(skill,)), draw=(skill,), exhaust=(skill,))
    result = after_move(state, prism)
    assert result.enemies[0].block == 22
    assert power(result.enemies[0].powers, "VITAL_SPARK") == 6
    assert all(v.modifier == (("affliction_state", "TAINTED", 6),)
               for v in (result.hand[0].variant, *result.draw, *result.exhaust))
    assert end_turn.resolve(state).discard[0].modifier == result.draw[0].modifier
    radiate = replace(prism, intents=(Intent("Attack", 13), Intent("Defend")))
    result = end_turn.resolve(combat(radiate))
    assert (result.enemies[0].block, power(result.enemies[0].powers, "VITAL_SPARK")) == (13, 3)


@pytest.mark.parametrize("hp,outcome,remaining", [(5, "dead", 0), (6, "victory", 1)])
def test_enemy_thorns_fires_before_the_lethal_shiv(hp, outcome, remaining):
    toad = monster("SPINY_TOAD", 4, (Intent("Attack", 25),), THORNS=5)
    shiv = Variant("SHIV", "Attack", 0, "AnyEnemy", keywords=("Exhaust",))
    result = advance(combat(toad, hp=hp, hand=(shiv,)), Move("play_card", 0, 0))
    assert (result.outcome, result.hp) == (outcome, remaining)


def test_enemy_thorns_once_per_attempted_hit_and_poison_does_not_trigger_it():
    toad = monster("SPINY_TOAD", 125, (Intent("Attack", 25),), block=40, THORNS=5)
    best = _damage(combat(toad), 0, 4, attacker_powers=())
    assert best.hp == 50 and best.enemies[0].hp == 125
    spray = Variant("DAGGER_SPRAY", "Attack", 1, "AllEnemies")
    assert advance(combat(toad, hand=(spray,)), Move("play_card", 0)).hp == 45
    poisoned = replace(toad, hp=4, powers=(("POISON", 4), ("THORNS", 5)))
    result = end_turn.resolve(combat(poisoned))
    assert (result.outcome, result.hp) == ("victory", 55)


def test_subject_native_revives_growth_growl_and_nemesis():
    one = monster("TEST_SUBJECT", 1, (Intent("Attack", 22),), max_hp=111, ADAPTABLE=1, ENRAGE=3, STRENGTH=9)
    state = combat(one, act=3, room="Boss", hp=200, max_hp=200)
    revived = end_turn.resolve(_damage(state, 0, 1))
    two = revived.enemies[0]
    assert (two.hp, two.powers, two.intents) == (212, (("ADAPTABLE", 1), ("PAINFUL_STABS", 1)), (Intent("Attack", 11, 3),))
    assert revived.hp == state.hp
    attack = end_turn.resolve(next_round(revived))
    assert attack.enemies[0].intents == (Intent("Attack", 11, 4),)
    assert attack.hp == state.hp - 33
    assert [v.name for v in attack.discard] == ["WOUND"] * 3

    revived = end_turn.resolve(_damage(next_round(attack), 0, 212))
    three = revived.enemies[0]
    assert (three.hp, three.intents) == (313, (Intent("Attack", 11, 3),))
    assert power(three.powers, "NEMESIS") == power(three.powers, "INTANGIBLE") == 1
    pounce = end_turn.resolve(next_round(revived))
    assert pounce.enemies[0].intents == (Intent("Attack", 45),)
    assert not power(pounce.enemies[0].powers, "INTANGIBLE")
    growl = end_turn.resolve(next_round(pounce))
    assert growl.enemies[0].intents == (Intent("StatusCard"), Intent("Buff"))
    assert power(growl.enemies[0].powers, "INTANGIBLE") == 1
    lacerate = end_turn.resolve(next_round(growl))
    assert lacerate.hp == growl.hp
    assert sum(v.name == "BURN" for v in lacerate.discard) == 5
    assert lacerate.enemies[0].intents == (Intent("Attack", 14, 3),)


def test_slumbering_beetle_early_and_natural_wake_order():
    beetle = monster("SLUMBERING_BEETLE", 89, (Intent("Sleep"),), block=1, PLATING=17, SLUMBER=1)
    state = combat(beetle, round=3)
    waking = _damage(state, 0, 2, attacker_powers=())
    assert waking.enemies[0].intents == STUN
    assert power(waking.enemies[0].powers, "PLATING") == 17
    result = end_turn.resolve(waking)
    assert result.enemies[0].intents == (Intent("Attack", 18), Intent("Buff"))
    assert not power(result.enemies[0].powers, "PLATING") and not result.enemies[0].block
    result = end_turn.resolve(state)
    assert result.enemies[0].block == 16 and not result.enemies[0].powers


def test_ovicopter_eggs_sit_out_then_hatch_and_keep_only_minion():
    ovicopter = monster("OVICOPTER", 131, (Intent("Summon"),))
    laid = end_turn.resolve(combat(ovicopter))
    assert laid.hp == 55 and len(laid.enemies) == 4
    assert laid.enemies[0].intents == (Intent("Attack", 17),)
    assert all(e.intents == (Intent("Summon"),) and power(e.powers, "HATCH") == 1 for e in laid.enemies[1:])
    expected = _board(laid)[8]
    native = (("TOUGH_EGG", 17, 17, 0, laid.enemies[1].powers), *expected[2:], expected[0])
    assert same_board(laid, expected, native)
    assert not same_board(laid, expected, (("TOUGH_EGG", 14, 14, 0, laid.enemies[1].powers), *native[1:]))
    assert same_moves(laid, replace(laid, enemies=tuple(reversed(laid.enemies))))
    stale = replace(laid, enemies=(ovicopter, *laid.enemies[1:]))
    assert not same_moves(laid, stale)
    wrong_egg = replace(laid.enemies[1], intents=(Intent("Attack", 5),))
    assert not same_moves(laid, replace(laid, enemies=(laid.enemies[0], wrong_egg, *laid.enemies[2:])))
    egg = monster("TOUGH_EGG", 9, (Intent("Summon"),), slot=1, max_hp=17, HATCH=1, MINION=1, WEAK=2)
    smashed = end_turn.resolve(combat(replace(ovicopter, intents=(Intent("Attack", 17),)), egg))
    hatched = smashed.enemies[1]
    assert (hatched.hp, hatched.spawn_hp_min, hatched.powers, hatched.intents) == (
        23, 20, (("MINION", 1),), (Intent("Attack", 5),))
    assert smashed.hp == 38
    assert smashed.enemies[0].intents == (Intent("Attack", 8), Intent("Debuff"))
    tenderized = end_turn.resolve(next_round(smashed))
    assert tenderized.enemies[0].intents == (Intent("Summon"),)
    assert tenderized.enemies[1].intents == (Intent("Attack", 7),)
    full = end_turn.resolve(next_round(end_turn.resolve(next_round(laid))))
    assert full.enemies[0].intents == (Intent("Buff"),)
    buffed = end_turn.resolve(combat(replace(ovicopter, intents=(Intent("Buff"),)), combat_ascension=0))
    assert power(buffed.enemies[0].powers, "STRENGTH") == 3
    assert buffed.enemies[0].intents[0].damage == 19
    assert _damage(next_round(smashed), 0, 131).outcome == "victory"
    stone = Relic("PHILOSOPHERS_STONE", None, False, ())
    laid_with_stone = end_turn.resolve(replace(combat(ovicopter), relics=(stone,)))
    assert all(power(e.powers, "STRENGTH") == 1 for e in laid_with_stone.enemies[1:])


def test_frost_orb_end_turn_bypasses_strict_oracle_without_toy_box():
    before = {**view(hp=10), "runtime_identity": runtime_identity(10), "orbs": [{"id": "ORB.FROST"}]}
    after = {**before, "round": 3, "player": {**before["player"], "hp": 2}}
    config = Config(resilient_search_v72=True, silent_cards_v67=True, combat_bugs_v91b=True)
    bridge = CombatSearchV2(config, record=True)
    end_turn_action, = legal_actions(before)
    assert bridge.choose(before, end_turn_action, legal_actions) == end_turn_action
    assert bridge._decision is not None and bridge._skip_strict_oracle
    bridge.observe(end_turn_action, after, legal_actions)
    assert "oracle" not in bridge.records[-1]

    without_orb = {**before, "orbs": []}
    bridge.choose(without_orb, end_turn_action, legal_actions)
    bridge.observe(end_turn_action, after, legal_actions)
    assert bridge.records[-1]["oracle"] == ["end_turn", "mismatch", "outcome"]


def test_bullet_time_restores_played_discarded_and_retained_cards_without_touching_x_costs():
    target = monster("ENTOMANCER", 165, (Intent("Buff"),), PERSONAL_HIVE=1)
    bullet = Variant("BULLET_TIME", "Skill", 3, "Self")
    attack = Variant("STRIKE_SILENT", "Attack", 1, "AnyEnemy")
    retain = Variant("DEFEND_SILENT", "Skill", 1, "Self", keywords=("Retain",))
    skewer = Variant("SKEWER", "Attack", 0, "AnyEnemy", flags=("costs_x",))
    state = advance(combat(target, hand=(bullet, attack, retain, skewer)), Move("play_card", 0))
    assert [(c.variant.cost, c.variant.free_skill_cost) for c in state.hand] == [(0, 1), (0, 1), (0, -1)]
    used = advance(state, Move("play_card", 1, 0))
    assert next(v for v in used.discard if v.name == attack.name).cost == 1
    discarded = end_turn.resolve(state)
    assert next(v for v in discarded.discard if v.name == attack.name).cost == 1
    assert discarded.hand[0].variant == retain


@pytest.fixture(scope="module")
def neural():
    return CombatValueModel.load(Path(__file__).resolve().parents[1] / "docs/combat-search-v2/models/combat_value_v5e_bal.npz")


@pytest.mark.parametrize("name", SEGMENTS)
def test_segment_knockout_scores_above_matched_one_hp_delay(name, neural):
    focus = monster(name, 1, (Intent("Attack", 11),), max_hp=46, REATTACH=25)
    other = next(segment for segment in SEGMENTS if segment != name)
    state = combat(focus, monster(other, 46, (Intent("Attack", 9),), slot=1, REATTACH=25))
    delay = end_turn.resolve(state)
    finish = replace(end_turn.resolve(_damage(state, 0, 1)), hp=delay.hp)
    args = dict(boss_safe=True, power_leaf_v62=True, value_v68=True)
    assert leaf_value(finish, 7, neural, 15, **args) > leaf_value(delay, 7, neural, 15, **args)


@pytest.mark.parametrize("hp,max_hp", [(1, 111), (79, 111), (150, 212)])
def test_subject_completed_leaf_keeps_uncapped_evaluation(hp, max_hp, neural):
    enemy = monster("TEST_SUBJECT", hp, (Intent("Attack", 22),), max_hp=max_hp, ADAPTABLE=1)
    state = combat(enemy, act=3, room="Boss", hp=40, outcome="completed")
    args = dict(boss_safe=True, power_leaf_v62=True, value_v68=True)
    for model in (None, neural):
        assert leaf_value(state, 7, model, 15, **args) == leaf_value(
            replace(state, combat_bugs_v91b=False), 7, model, 15, **args)


@pytest.mark.parametrize("commit,v91a", [("5312afd", False), ("48478a7", True)])
def test_flag_off_leaf_score_matches_frozen_revisions_bit_for_bit(commit, v91a, neural):
    assert not Config().combat_bugs_v91b
    src = subprocess.check_output(["git", "show", f"{commit}:src/sts2rl/combat_search_v2/value.py"])
    frozen = ModuleType(f"frozen_{commit}")
    frozen.__package__ = "sts2rl.combat_search_v2"
    exec(compile(src, commit, "exec"), frozen.__dict__)
    for state in (combat(monster("ENTOMANCER", 165, (Intent("Buff"),), PERSONAL_HIVE=3)),
                  combat(monster("TEST_SUBJECT", 1, (Intent("Attack", 22),), max_hp=111, ADAPTABLE=1)),
                  combat(monster("GREMLIN_MERC", 1, (Intent("Attack", 6),), SURPRISE=1))):
        for outcome in ("", "completed", "dead", "victory"):
            board = replace(state, combat_bugs_v91b=False, encounters_complete_v91=v91a, outcome=outcome)
            args = dict(boss_safe=True, power_leaf_v62=True, value_v68=True)
            assert struct.pack("!id", *leaf_value(board, 7, neural, 15, **args)) == struct.pack(
                "!id", *frozen.leaf_value(board, 7, neural, 15, **args))


def test_kernel_state_updates_keep_both_new_combat_fields():
    state = combat(monster("SPINY_TOAD", 6, (Intent("Attack", 25),), THORNS=5), combat_ascension=9)
    assert transitions.with_queue(state, queue=()) == state
    assert transitions.with_state(state, hp=12) == replace(state, hp=12)
