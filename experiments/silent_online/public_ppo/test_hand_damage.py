"""CPU-only tests for the standalone hand estimate. No host or model imports."""

from copy import deepcopy
import gzip
from itertools import combinations
import json
from pathlib import Path
from random import Random

import pytest

from hand_damage import Play, estimate_hand


def power(name, amount=1, **extra):
    return dict(id=f"POWER.{name}_POWER", amount=amount, **extra)


def enemy(hp=30, block=0, *powers, index=0, **extra):
    return dict(id="MONSTER.TEST", index=index, hp=hp, block=block, powers=powers, **extra)


def attack(i, damage=6, cost=1, repeat=1, name="STRIKE_SILENT", **extra):
    card = dict(index=i, id="CARD." + name, type="Attack", target_type="AnyEnemy",
                cost=cost, can_play=True, star_cost=-1,
                damage_by_target=[dict(target_index=0, damage=damage, repeat=repeat)])
    return dict(card, **extra)


def poison(i, amount):
    return dict(index=i, id="CARD.DEADLY_POISON", type="Skill", target_type="AnyEnemy",
                cost=1, can_play=True, stats=dict(poisonpower=amount))


def board(hand, *enemies, energy=3, stars=0, player_powers=()):
    return dict(decision="combat_play", energy=energy, stars=stars, hand=hand, player={},
                enemies=enemies or (enemy(),), player_powers=player_powers)


def test_against_independent_exhaustive_subsets():
    # No production preview, resource, damage or search helpers in the oracle.
    rng = Random(2471)
    for _ in range(120):
        cards = [(rng.randrange(4), rng.randrange(3), rng.randrange(1, 13), rng.randrange(1, 4))
                 for _ in range(rng.randrange(9))]
        e, s, armor = rng.randrange(6), rng.randrange(5), rng.randrange(22)
        best = max(sum(d * h for _, _, d, h in subset)
                   for k in range(len(cards) + 1) for subset in combinations(cards, k)
                   if sum(c for c, *_ in subset) <= e and sum(t for _, t, *_ in subset) <= s)
        hand = [attack(i, d, c, h, star_cost=t) for i, (c, t, d, h) in enumerate(cards)]
        row = estimate_hand(board(hand, enemy(500, armor), energy=e, stars=s))[0]
        assert row.max_direct_preview == row.preview_damage == best
        assert row.direct_hp_loss == max(0, best - armor)
        assert row.damage_gap == 500 + armor - best
        assert row.energy_spent <= e and row.stars_spent <= s
        assert len({p.card_index for p in row.plays}) == len(row.plays)


def test_raw_capacity_survives_overkill_and_passive_finish():
    hand = [attack(0, 6, 0), attack(1, 7, 0), attack(2, 12, 1)]
    row = estimate_hand(board(hand, enemy(3, 0, power("POISON", 4))))[0]
    assert row.max_direct_preview == 25 and row.preview_damage == 0
    assert not row.plays and row.estimated_lethal
    row = estimate_hand(board(hand, enemy(3), player_powers=[power("VIGOR", 2)]))[0]
    assert row.max_direct_preview == 12 and len(row.plays) == 1


def test_buffer_consumed_by_attack_before_poison():
    target = enemy(6, 0, power("BUFFER"), power("POISON", 6))
    row = estimate_hand(board([attack(0, 2)], target))[0]
    assert row.direct_hp_loss == row.passive_hp_loss == 0
    assert row.poison_hp_loss == 6 and row.estimated_lethal


def test_conditional_attack_does_not_displace_a_simple_finish():
    hand = [attack(0, 15, 0, name="MOMENTUM_STRIKE"), attack(1, 6, 1)]
    row = estimate_hand(board(hand, enemy(6)))[0]
    assert row.estimated_lethal and row.plays == (Play(1, 0),)
    dubious = estimate_hand(board(hand, enemy(12)))[0]
    assert not dubious.estimated_lethal and "risky_play" in dubious.warnings


def test_independent_targets_vs_one_shared_aoe_play():
    previews = [dict(target_index=7, damage=9), dict(target_index=2, damage=6)]
    foes = (enemy(6, index=2), enemy(9, index=7), enemy(0, index=-1, is_reviving=True),
            enemy(15, index=1, targetable=False))
    card = attack(4, damage_by_target=previews)
    rows = estimate_hand(board([card], *foes, energy=1))
    assert set(rows) == {2, 7}
    assert all(r.estimated_lethal for r in rows.values())
    assert rows[2].plays == (Play(4, 2),) and rows[7].plays == (Play(4, 7),)
    aoe = dict(card, target_type="AllEnemies", id="CARD.DAGGER_SPRAY")
    rows = estimate_hand(board([aoe], *foes, energy=1))
    assert rows[2].plays == rows[7].plays == (Play(4, None),)
    assert rows[2].preview_damage == 6 and rows[7].preview_damage == 9


def test_block_and_passive_poison_are_not_double_counted():
    row = estimate_hand(board([attack(0, 7)], enemy(10, 4, power("POISON", 4)),
                              player_powers=[power("ACCELERANT")]))[0]
    assert (row.passive_hp_loss, row.damage_needed) == (7, 7)
    assert (row.direct_hp_loss, row.poison_hp_loss, row.damage_gap) == (3, 7, 0)
    assert row.estimated_lethal
    row = estimate_hand(board([], enemy(5, 40, power("POISON", 6))))[0]
    assert row.estimated_lethal and not row.plays and row.damage_needed == row.damage_gap == 0


def test_poison_competes_for_energy_and_consumes_artifact():
    hand = [attack(0, 20, 2), poison(1, 5), poison(2, 7)]
    row = estimate_hand(board(hand, enemy(7, 18, power("ARTIFACT")), energy=2))[0]
    assert row.plays == (Play(1, 0), Play(2, 0))
    assert row.estimated_lethal and row.poison_hp_loss == 7 and row.passive_hp_loss == 0
    assert row.block_left == 18 and row.damage_gap == 0


def test_assassinate_changes_only_following_attacks_and_orders_the_witness():
    opening = attack(2, 10, cost=0, name="ASSASSINATE", stats={"vulnerablepower": 1})
    hand = [attack(0), attack(1, 3, cost=0), opening]
    row = estimate_hand(board(hand))[0]
    assert row.plays == (Play(2, 0), Play(0, 0), Play(1, 0))
    assert row.max_direct_preview == row.preview_damage == row.direct_hp_loss == 10 + 9 + 4
    for modifier in ("ARTIFACT", "VULNERABLE"):
        row = estimate_hand(board(hand, enemy(50, 0, power(modifier))))[0]
        assert row.direct_hp_loss == row.max_direct_preview == 19
    row = estimate_hand(board([opening, attack(1, 4, name="DISMANTLE")]))[0]
    assert row.direct_hp_loss == row.max_direct_preview == 22


def test_active_pen_nib_is_spent_once_and_never_on_a_skill():
    s = board([poison(0, 2), attack(1, 34, 0), attack(2, 18), attack(3, 12), attack(4, 12)],
              enemy(535), energy=4)
    s["player"]["relics"] = [dict(id="RELIC.PEN_NIB", status="Active", counter=9)]
    row = estimate_hand(s)[0]
    assert row.max_direct_preview == row.direct_hp_loss == 34 + 9 + 6 + 6
    assert row.poison_hp_loss == 2 and "relic_hook" in row.warnings
    s["player"]["relics"][0]["status"] = "Normal"
    assert estimate_hand(s)[0].direct_hp_loss == 34 + 18 + 12 + 12


def test_shell_current_allowance_then_fresh_poison_cap():
    for remaining in (0, 3):
        target = enemy(24, 2, power("HARDENED_SHELL", 20, display_amount=remaining),
                       power("POISON", 28))
        row = estimate_hand(board([attack(0, 12, repeat=2), attack(1)], target))[0]
        assert (row.direct_hp_loss, row.poison_hp_loss) == (remaining, 20)
        assert row.damage_gap == 4 - remaining and not row.estimated_lethal


@pytest.mark.parametrize("effects, expected", [
    ([power("INTANGIBLE")], 2),
    ([power("HARD_TO_KILL", 4)], 12),
    ([power("BUFFER"), power("SLIPPERY")], 10),
])
def test_three_hits_against_one_block_and_hit_defenses(effects, expected):
    target = enemy(30, 1, *effects)
    row = estimate_hand(board([attack(0, 9, repeat=3)], target))[0]
    assert row.direct_hp_loss == expected and row.block_left == 0


def test_dismantle_and_zero_hits_follow_corrected_previews():
    hand = [attack(0, 8, repeat=2, name="DISMANTLE"), attack(1, 90, repeat=0)]
    assert estimate_hand(board(hand))[0].preview_damage == 8
    assert estimate_hand(board(hand, enemy(30, 0, power("VULNERABLE"))))[0].preview_damage == 16


def test_no_extrapolation_from_scalar_stats_or_future_draws():
    hand = [attack(0, 99, costs_x=True), attack(1, 99, stars_x=True),
            attack(2, 99, cost=-1), attack(3, 99, target_type="RandomEnemy"),
            attack(4, 99, can_play=False), attack(5, damage_by_target=[], stats=dict(damage=99)),
            attack(6, 8, name="DAGGER_THROW"), attack(7, 99, star_cost=1)]
    row = estimate_hand(board(hand, enemy(8)))[0]
    assert row.plays == (Play(6, 0),) and row.hp_left == 0 and not row.estimated_lethal
    assert {"x_cost", "draw", "random", "unknown_cost", "missing_preview"} <= set(row.warnings)


def test_vigor_only_credited_once_and_death_prevention_suppresses_lethal():
    row = estimate_hand(board([attack(0, 14), attack(1, 17)], enemy(22),
                              player_powers=[power("VIGOR", 8)]))[0]
    assert row.preview_damage == 17 and "one_attack_only" in row.warnings
    for name in ("ADAPTABLE", "REATTACH", "SKITTISH"):
        row = estimate_hand(board([attack(0)], enemy(6, 0, power(name))))[0]
        assert row.hp_left == 0 and not row.estimated_lethal


def test_real_public_snapshot_is_immutable_and_hidden_inputs_do_not_matter():
    with gzip.open(Path(__file__).with_name("test_speed_step1_observations.json.gz")) as stream:
        state = next(x["state"] for x in json.load(stream) if x["label"] == "combat")
    original = deepcopy(state)
    result = estimate_hand(state)
    assert result[0].preview_damage > 0 and state == original
    state["draw_pile"].reverse()
    state.update(rng_state={"next": 42}, seed="different", hidden_draw_order=[12, 4],
                 player_powers=[power("VIGOR", 8, visible=False)])
    state["enemies"][0]["powers"] = [power("POISON", 100, visible=False)]
    assert estimate_hand(state) == result
    with pytest.raises(ValueError, match="combat_play"):
        estimate_hand(dict(decision="card_select", combat_state=state))
