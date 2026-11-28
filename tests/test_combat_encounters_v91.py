from dataclasses import replace
from pathlib import Path
import struct
import subprocess
from types import ModuleType

import pytest

from sts2rl.combat_search_v2 import encounters_v91 as rules
from sts2rl.combat_search_v2 import _kernels, _state_kernels, end_turn, transitions
from sts2rl.combat_search_v2.artifact import CombatValueModel
from sts2rl.combat_search_v2.end_turn import resolve
from sts2rl.combat_search_v2.encounters import STUN, encounter_reason
from sts2rl.combat_search_v2.planner import Config
from sts2rl.combat_search_v2.state import Card, Enemy, Move, Potion, Relic, State, Variant, power
from sts2rl.combat_search_v2.transitions import _damage, advance, boundary, legal
from sts2rl.combat_search_v2.value import _surprise_continuation, leaf_value


def enemy(name, move, hp=80, powers=(), slot=0, **kwargs):
    return Enemy(slot, name, hp, hp, 0, tuple(sorted(powers)), rules.RULES[name][move].intents, 0, False,
                 v91_moves=(move,), **kwargs)


def combat(*enemies, hand=(), powers=(), block=0, seal_gold=0):
    return State(100, 100, block, 3, 3, 1, 1, "Monster", powers, enemies,
                 tuple(Card(i, v) for i, v in enumerate(hand)), next_slot=len(hand),
                 encounters_complete_v91=True, seal_gold=seal_gold, silent_cards_v67=True)


STRIKE = Variant("STRIKE_SILENT", "Attack", 1, "AnyEnemy")
SPRAY = Variant("DAGGER_SPRAY", "Attack", 1, "AllEnemies")
DEFEND = Variant("DEFEND_SILENT", "Skill", 1, "Self")


def test_opt_in_keeps_frozen_generic_transition():
    eel = enemy("TERROR_EEL", "CRASH_MOVE", hp=76, powers=(("SHRIEK", 75),))
    enabled = combat(eel)
    frozen = replace(enabled, encounters_complete_v91=False, resilient_v72=True)
    assert Config().encounters_complete_v91 is False
    assert encounter_reason(replace(frozen, resilient_v72=False)) == "profile/TERROR_EEL"
    assert _damage(frozen, 0, 1).enemies[0].intents == eel.intents
    assert _damage(enabled, 0, 1).enemies[0].intents == STUN


def test_effigy_slow_counts_every_card_and_resets_before_enemy_side():
    state = combat(enemy("BYGONE_EFFIGY", "SLEEP_MOVE", powers=(("SLOW", 1),)),
                   hand=(DEFEND, DEFEND, STRIKE))
    for slot, target in ((0, -1), (1, -1), (2, 0)):
        state = advance(state, Move("play_card", slot, target))
    assert state.enemies[0].hp == 73
    assert state.enemies[0].slow_plays == 3
    state = resolve(state)
    assert state.enemies[0].v91_moves == ("WAKE_MOVE",)
    assert state.enemies[0].slow_plays == 0
    waking = resolve(combat(enemy("BYGONE_EFFIGY", "WAKE_MOVE")))
    assert power(waking.enemies[0].powers, "STRENGTH") == 10
    assert waking.enemies[0].intents[0].damage == 25


def test_effigy_censors_unobserved_distilled_chaos_plays():
    state = combat(enemy("BYGONE_EFFIGY", "SLEEP_MOVE", powers=(("SLOW", 1),)))
    state = replace(state, potions=(Potion(0, "DISTILLED_CHAOS", "Self", True),))
    suspended = boundary(state, "potion/DISTILLED_CHAOS")
    previous = rules.observe_counters(state, suspended, Move("use_potion", 0), {"round": 1, "enemies": []})
    state = rules.carry_counters(state, previous)
    assert state.enemies[0].slow_plays == -1
    assert _damage(state, 0, 6, attacker_powers=()).boundary.reason == "unwitnessed slow count"
    assert resolve(state).enemies[0].slow_plays == 0


def test_eel_shriek_threshold_and_vigor_survives_stun_until_attack():
    eel = enemy("TERROR_EEL", "THRASH_MOVE", hp=100, powers=(("SHRIEK", 75),))
    after_thrash = resolve(combat(eel))
    assert after_thrash.hp == 88
    assert power(after_thrash.enemies[0].powers, "VIGOR") == 6
    assert after_thrash.enemies[0].intents[0].damage == 24
    state = replace(after_thrash, outcome="", boundary=None)
    state = _damage(state, 0, 24)
    assert state.enemies[0].hp == 76
    assert power(state.enemies[0].powers, "SHRIEK") == 75
    state = _damage(state, 0, 1)
    assert state.enemies[0].v91_moves == ("STUN_MOVE",)
    assert state.enemies[0].intents == STUN
    assert not power(state.enemies[0].powers, "SHRIEK")
    stun = resolve(state)
    assert stun.hp == 88 and stun.enemies[0].v91_moves == ("TERROR_MOVE",)
    terror = resolve(replace(stun, outcome="", boundary=None))
    assert power(terror.powers, "VULNERABLE") == 99
    crash = resolve(replace(terror, outcome="", boundary=None))
    assert crash.hp == 52
    assert not power(crash.enemies[0].powers, "VIGOR")


def test_eel_thrash_completes_before_shriek_stun_from_thorns():
    eel = enemy("TERROR_EEL", "THRASH_MOVE", hp=77, powers=(("SHRIEK", 75),))
    state = resolve(combat(eel, powers=(("THORNS", 2),)))
    assert state.hp == 88 and state.enemies[0].hp == 71
    assert power(state.enemies[0].powers, "VIGOR") == 6
    assert state.enemies[0].intents == STUN
    assert state.enemies[0].v91_moves == ("STUN_MOVE",)


def test_colony_shell_caps_unblocked_hp_loss_and_resets():
    e = replace(enemy("SKULKING_COLONY", "INERTIA_MOVE", powers=(("HARDENED_SHELL", 20),)), block=5)
    state = _damage(combat(e), 0, 20)
    assert state.enemies[0].hp == 65 and state.enemies[0].block == 0
    state = _damage(state, 0, 20)
    assert state.enemies[0].hp == 60 and state.enemies[0].shell_damage == 20
    assert _damage(state, 0, 20) == state
    state = resolve(state)
    assert state.enemies[0].shell_damage == 0
    assert state.enemies[0].intents[0].damage == 12
    assert state.enemies[0].intents[0].hits == 2


def test_soul_nexus_drains_and_excludes_current_move():
    e = enemy("SOUL_NEXUS", "DRAIN_LIFE_MOVE")
    state = resolve(combat(e))
    assert state.hp == 81
    assert set(state.powers) == {("WEAK", 2), ("VULNERABLE", 2)}
    assert state.enemies[0].v91_moves == ("SOUL_BURN_MOVE", "MAELSTROM_MOVE")


def test_dagger_throw_pen_nib_counter_has_advanced_before_native_prompt():
    dagger = Variant("DAGGER_THROW", "Attack", 1, "AnyEnemy")
    state = combat(enemy("SOUL_NEXUS", "SOUL_BURN_MOVE"), hand=(dagger, STRIKE, DEFEND))
    state = replace(state, relics=(Relic("PEN_NIB", 6, False),))
    move = Move("play_card", 0, 0)
    assert advance(state, move).boundary.reason == "pen nib before dagger throw discard"
    assert advance(replace(state, resilient_v72=True), move).prompt.operation == "DAGGER_THROW"


def test_gardener_skittish_checks_first_hit_after_whole_command():
    gardener = enemy("PHANTASMAL_GARDENER", "ENLARGE_MOVE", powers=(("SKITTISH", 7),))
    state = combat(gardener, hand=(SPRAY, STRIKE, STRIKE))
    state = advance(state, Move("play_card", 0))
    assert (state.enemies[0].hp, state.enemies[0].block) == (72, 7)
    state = advance(state, Move("play_card", 1, 0))
    state = advance(state, Move("play_card", 2, 0))
    assert state.enemies[0].block == 0
    assert state.enemies[0].skittish_used
    assert power(state.enemies[0].powers, "SKITTISH") == 7
    state = resolve(state)
    assert not state.enemies[0].skittish_used
    assert state.enemies[0].intents[0].damage == 8
    blocked = combat(replace(gardener, block=4), hand=(SPRAY,))
    blocked = advance(blocked, Move("play_card", 0))
    assert blocked.enemies[0].hp == 76
    assert not blocked.enemies[0].skittish_used
    neutralize = Variant("NEUTRALIZE", "Attack", 0, "AnyEnemy")
    frozen_host = advance(combat(gardener, hand=(neutralize,)), Move("play_card", 0, 0))
    assert frozen_host.enemies[0].hp == 77
    assert frozen_host.enemies[0].block == 0
    assert not frozen_host.enemies[0].skittish_used


def test_fossil_suck_counts_unblocked_hits_and_limits_repeats():
    e = enemy("FOSSIL_STALKER", "LASH_MOVE", powers=(("SUCK", 3),), v91_previous=("LASH_MOVE",))
    state = resolve(combat(e, block=4))
    assert state.hp == 96
    assert power(state.enemies[0].powers, "STRENGTH") == 3
    assert state.enemies[0].v91_moves == ("LATCH_MOVE", "TACKLE_MOVE")
    state = resolve(combat(enemy("FOSSIL_STALKER", "TACKLE_MOVE")))
    assert power(state.powers, "FRAIL") == 1


def test_merc_gold_and_surprise_with_both_spawned_gremlins():
    merc = enemy("GREMLIN_MERC", "DOUBLE_SMASH_MOVE", hp=20, powers=(("SURPRISE", 1), ("THIEVERY", 20)))
    state = resolve(combat(merc, block=20, seal_gold=19))
    assert state.hp == 100 and state.seal_gold == 0
    assert power(state.powers, "WEAK") == 2
    state = _damage(replace(state, outcome="", boundary=None), 0, 20)
    sneaky, fat = state.enemies[1:]
    assert (sneaky.name, fat.name) == ("SNEAKY_GREMLIN", "FAT_GREMLIN")
    assert (sneaky.spawn_hp_min, sneaky.max_hp, fat.spawn_hp_min, fat.max_hp) == (11, 15, 14, 18)
    assert power(fat.powers, "HEIST") == 19
    state = resolve(state)
    assert state.enemies[1].v91_moves == ("TACKLE_MOVE",)
    assert state.enemies[2].v91_moves == ("FLEE_MOVE",)
    state = resolve(replace(state, outcome="", boundary=None))
    assert state.hp == 90 and state.enemies[2].hp == 0


def test_merc_poison_kill_summons_after_the_enemy_side_switch():
    merc = enemy("GREMLIN_MERC", "GIMME_MOVE", hp=6, powers=(("POISON", 6), ("SURPRISE", 1)))
    state = resolve(combat(merc))
    assert state.hp == 100
    assert [e.v91_moves for e in state.enemies if e.hp > 0] == [("SPAWNED_MOVE",), ("SPAWNED_MOVE",)]


@pytest.fixture(scope="module", params=("heuristic", "v5e_bal"))
def surprise_evaluator(request):
    if request.param == "heuristic":
        return None
    root = Path(__file__).resolve().parents[1]
    return CombatValueModel.load(root / "docs/combat-search-v2/models/combat_value_v5e_bal.npz")


def test_surprise_leaf_values_knockout_and_respects_survival(surprise_evaluator):
    merc = replace(enemy("GREMLIN_MERC", "GIMME_MOVE", hp=1,
                         powers=(("SURPRISE", 1), ("THIEVERY", 20))), max_hp=52)
    state = replace(combat(merc, block=12), hp=55, max_hp=70, resilient_v72=True, draw=(STRIKE, DEFEND),
                    discard=(DEFEND, STRIKE))
    # The Gremlins spend the enemy turn stunned once the Merc dies in the player phase.
    spawned = resolve(_damage(state, 0, 1))
    alive = replace(spawned, enemies=(merc,))
    assert [(e.name, e.v91_moves) for e in spawned.enemies if e.hp] == [
        ("SNEAKY_GREMLIN", ("TACKLE_MOVE",)), ("FAT_GREMLIN", ("FLEE_MOVE",)),
    ]

    def score(board):
        return leaf_value(board, 7, surprise_evaluator, 15, power_leaf_v62=True, value_v68=True)

    assert score(spawned) > score(alive)
    assert score(alive) > score(replace(spawned, hp=0, outcome="dead"))
    assert score(alive) > score(replace(spawned, hp=1))
    assert score(replace(alive, enemies=(replace(merc, hp=5),))) < score(alive)


def test_surprise_continuation_keeps_summons_stunned_for_next_poison_kill():
    merc = enemy("GREMLIN_MERC", "GIMME_MOVE", hp=6, powers=(("POISON", 6), ("SURPRISE", 1)))
    state = replace(combat(merc), outcome="completed")
    spawned, damage_left = _surprise_continuation(state)
    assert damage_left == 0
    assert all(e.v91_moves == ("SPAWNED_MOVE",) for e in spawned.enemies if e.hp)


def test_echoing_slash_repeat_crosses_gremlin_hp_reveal():
    merc = enemy("GREMLIN_MERC", "GIMME_MOVE", hp=4, powers=(("SURPRISE", 1),))
    slash = Variant("ECHOING_SLASH", "Attack", 1, "AllEnemies")
    state = replace(combat(merc, hand=(slash,)), silent_cards_v66=True)
    result = advance(state, Move("play_card", 0))
    assert result.boundary.reason == "unrevealed gremlin summon HP"
    assert {e.name for e in result.enemies if e.hp} == {"FAT_GREMLIN", "SNEAKY_GREMLIN"}


def test_surprise_disabled_leaf_is_bit_identical_to_frozen_v85(surprise_evaluator):
    root = Path(__file__).resolve().parents[1]
    frozen_source = subprocess.check_output(
        ["git", "show", "5312afd:src/sts2rl/combat_search_v2/value.py"], cwd=root
    )
    frozen = ModuleType("frozen_v85_value")
    frozen.__package__ = "sts2rl.combat_search_v2"
    exec(compile(frozen_source, "5312afd:value.py", "exec"), frozen.__dict__)
    merc = enemy("GREMLIN_MERC", "GIMME_MOVE", hp=1, powers=(("SURPRISE", 1),))
    state = replace(combat(merc, block=12), encounters_complete_v91=False, hp=55, max_hp=70,
                    resilient_v72=True, draw=(STRIKE, DEFEND), discard=(DEFEND, STRIKE))
    for outcome in ("completed", "victory", "dead", ""):
        board = replace(state, outcome=outcome)
        options = dict(power_leaf_v62=True, value_v68=True)
        expected = frozen.leaf_value(board, 7, surprise_evaluator, 15, **options)
        actual = leaf_value(board, 7, surprise_evaluator, 15, **options)
        assert struct.pack("!id", *actual) == struct.pack("!id", *expected)


def test_living_fog_smog_then_bomb_acting_and_exploding():
    fog = enemy("LIVING_FOG", "ADVANCED_GAS_MOVE")
    state = resolve(combat(fog))
    assert state.hp == 91 and power(state.powers, "SMOGGY") == 1
    state = replace(state, outcome="", boundary=None, hand=(Card(0, DEFEND), Card(1, DEFEND)))
    state = advance(state, Move("play_card", 0))
    assert rules.SMOG in state.hand[0].variant.modifier
    assert Move("play_card", 1) not in legal(state)
    state = resolve(state)
    bomb, fog = state.enemies
    assert (bomb.name, bomb.hp, bomb.intents[0].damage) == ("GAS_BOMB", 8, 9)
    assert fog.v91_moves == ("SUPER_GAS_BLAST_MOVE",)
    assert state.hp == 90
    assert all(rules.SMOG not in v.modifier for v in state.discard)
    state = resolve(replace(state, outcome="", boundary=None))
    assert state.hp == 72 and state.enemies[0].hp == 0


@pytest.mark.parametrize("name,hp", zip(sorted(rules.DUMMIES), (75, 150, 300)))
def test_dummy_has_no_move_and_escapes_after_third_enemy_turn(name, hp):
    state = combat(enemy(name, "NOTHING_MOVE", hp=hp, powers=(("BATTLEWORN_DUMMY_TIME_LIMIT", 3),)))
    for remaining in (2, 1):
        state = resolve(state)
        assert state.outcome == "completed"
        assert power(state.enemies[0].powers, "BATTLEWORN_DUMMY_TIME_LIMIT") == remaining
        state = replace(state, outcome="", boundary=None)
    assert resolve(state).outcome == "escaped"


def test_knight_plating_and_inherited_flail_knight_moves():
    e = enemy("MYSTERIOUS_KNIGHT", "WAR_CHANT", hp=108, powers=(("PLATING", 6), ("STRENGTH", 6)))
    state = resolve(combat(e))
    assert state.enemies[0].block == 6
    assert power(state.enemies[0].powers, "STRENGTH") == 9
    assert state.enemies[0].v91_moves == ("FLAIL_MOVE", "RAM_MOVE")
    state = resolve(replace(combat(e), round=2))
    assert state.enemies[0].block == 5
    assert power(state.enemies[0].powers, "PLATING") == 5


def test_fake_merchant_throws_frail_then_attack_only_branch():
    state = resolve(combat(enemy("FAKE_MERCHANT_MONSTER", "THROW_RELIC_MOVE")))
    assert state.hp == 90 and power(state.powers, "FRAIL") == 1
    assert state.enemies[0].v91_moves == ("SWIPE_MOVE", "SPEW_COINS_MOVE")
    state = resolve(combat(enemy("FAKE_MERCHANT_MONSTER", "SPEW_COINS_MOVE", powers=(("STRENGTH", 2),))))
    assert state.hp == 68
    assert [(w, [i.kind for i in intents]) for w, intents in rules.next_intents(state, state.enemies[0])] == [
        (1, ["Attack"]), (1, ["Attack", "Debuff"]), (3, ["Buff"]),
    ]


def test_v91_native_kernel_and_python_successors_match(monkeypatch):
    roots = (
        combat(enemy("PHANTASMAL_GARDENER", "FLAIL_MOVE", powers=(("SKITTISH", 7),)), hand=(SPRAY, STRIKE)),
        combat(enemy("TERROR_EEL", "THRASH_MOVE", hp=81, powers=(("SHRIEK", 75), ("VIGOR", 6))),
               hand=(STRIKE, DEFEND)),
        combat(enemy("LIVING_FOG", "BLOAT_MOVE"), powers=(("SMOGGY", 1),), hand=(DEFEND, DEFEND)),
        combat(enemy("GREMLIN_MERC", "GIMME_MOVE", hp=6, powers=(("SURPRISE", 1), ("THIEVERY", 20))),
               hand=(STRIKE,), seal_gold=25),
    )

    def successors():
        return tuple(tuple((child, tuple(advance(child, move) for move in legal(child)))
                           for action in legal(root) if (child := advance(root, action)))
                     for root in roots)

    assert transitions.with_state is _kernels.with_state
    expected = successors()
    monkeypatch.setattr(transitions, "with_queue", _state_kernels.with_queue)
    monkeypatch.setattr(transitions, "with_state", _state_kernels.with_state)
    monkeypatch.setattr(end_turn, "with_state", _state_kernels.with_state)
    assert successors() == expected
