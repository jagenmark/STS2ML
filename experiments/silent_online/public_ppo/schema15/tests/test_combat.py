"""Small independent oracles plus pinned v5 damage and ordering counterexamples."""

from dataclasses import replace
from itertools import product, permutations

import pytest

from ..calc import Facts, values
from ..calc_combat import (
    Body,
    Fight,
    Hit,
    Play,
    Unknown,
    additive_dp,
    coupled_search,
    damage,
    end_turn,
    play,
    poison_tick,
    post_osty,
    remaining_cap,
)
from .fixtures import view


def encounter(player, *amounts, energy=1, foe=None):
    return Fight(player, (foe or Body(30),), (tuple(map(Hit, amounts)),), energy)


def test_pipeline():
    player = Body(30, 8, wuppy=5)
    assert damage(player, 12) == (Body(30, 1), 12, 0)
    player = replace(player, intangible=1)
    for n, stage in ((12, "raw"), (1, "capped")):
        assert damage(player, n, stage=stage) == (replace(player, wuppy=4), 1, 0)
    with pytest.raises(Unknown, match="stage"):
        damage(player, 12, stage="unspecified")
    assert post_osty(player, 5)[0].hp == 29
    # Block and both redirects are bypassed by poison.
    p = Body(10, 9, osty=Body(4), wuppy=5, buffer=1, poison=4)
    assert poison_tick(p, 2) == replace(p, hp=5, buffer=0, poison=1)
    p = Body(20, 1, osty=Body(3, buffer=1), buffer=1)
    p = damage(p, 9)[0]
    assert p.osty == Body(3) and p.buffer == 1
    p = damage(p, 9)[0]
    assert p.osty.hp == 0 and p.buffer == 0 and p.hp == 20
    assert damage(Body(20, osty=Body(3, intangible=1)), 10)[0].osty.hp == 2
    assert damage(Body(20, hard=4, osty=Body(3)), 10)[0].hp == 19
    assert damage(Body(20, hooks=("rod",), buffer=1), 1)[0].buffer == 1


def test_remnant_history_order_and_reset():
    for hooks, loss in ((("rod", "remnant"), 20), (("remnant", "rod"), 19)):
        body = Body(30, hooks=hooks, remnant=20)
        assert damage(body, 25)[0].hp == 30 - loss
    assert remaining_cap((2, 0, 4), complete=True) == 14
    assert remaining_cap((), complete=False) is None
    with pytest.raises(Unknown, match="remnant_history"):
        damage(Body(30, hooks=("remnant",)), 25)
    p = Body(30, hooks=("remnant",), remnant=3, poison=4)
    assert end_turn(encounter(p, 25, 10)).player.hp == 23


def test_phase_order_retaliation_doom_and_buffer():
    p = Body(12, maximum=20, regen=3, plating=2, orichalcum=True, doom=13)
    assert end_turn(encounter(p, 10)).player.hp == 13
    assert end_turn(encounter(replace(p, doom=15), 10)).incoming_hits == 0
    for attr in ("thorns", "flame"):
        result = end_turn(encounter(Body(20, **{attr: 3}), 4, 4, 4, foe=Body(3, block=9)))
        assert result.incoming_hits == 1 and result.player.hp == 16 and result.enemies[0].hp == 0
    result = end_turn(encounter(Body(20, poison=5), 5, foe=Body(7, doom=7)))
    assert result.player.hp == 15 and result.enemies[0].hp == 0
    with pytest.raises(Unknown, match="revival"):
        end_turn(encounter(Body(20), 5, foe=Body(2, poison=3, revives=True)))
    assert end_turn(encounter(Body(20, 5, buffer=1), 5, 10)).player.hp == 20
    assert end_turn(encounter(Body(20, 5, buffer=1), 10, 5)).player.hp == 15
    p = Body(20, buffer=1)
    fight = encounter(p, 10)
    assert end_turn(play(fight, Play(1, 0, block=8))[0]).player.hp == end_turn(fight).player.hp


def test_card_resolution_and_replay():
    f = encounter(Body(20), 8, energy=2, foe=Body(25, block=5, artifact=1, strangle=1))
    v = Play(
        2,
        1,
        block=3,
        targets=(0,),
        amounts=(4,),
        hits=2,
        repeats=2,
        statuses=(("weak", 2), ("poison", 3)),
    )
    after, d = play(f, v)
    assert after.energy == 0 and after.player.block == 6
    assert after.enemies[0].hp == 12 and after.enemies[0].poison == 6
    assert d["artifact_spent"] == 1 and d["weak"] == 2
    assert end_turn(after).incoming_damage == 6
    capped = replace(f, intents=((Hit(8, "capped"),),))
    with pytest.raises(Unknown, match="changed_preview"):
        end_turn(play(capped, v)[0])
    after, d = play(replace(f, free=(2, 0, 0), burst=1), Play(0, 0, block=5))
    assert after.free == (0, 0, 0) and after.player.block == 10 and d["charges_consumed"] == 2
    after, d = play(f, Play(0, 0, x="malaise", bonus=1, targets=(0,)))
    assert after.energy == 0 and d["weak"] == 3 and d["artifact_spent"] == 1
    after, d = play(replace(f, energy=0), Play(0, 1, x="skewer", targets=(0,), amounts=(8,)))
    assert d["damage"] == 0 and after.energy == 0
    after, d = play(
        replace(f, vigor=8, nib=1, nunchaku=1), Play(1, 1, targets=(0,), amounts=(2,), repeats=2)
    )
    assert d["damage"] == 22 and after.nib == after.nunchaku == 9 and after.energy == 2
    assert play(replace(f, stars=1), Play(0, 2, stars=2)) is None
    assert play(replace(f, plays_left=0), Play(0, 2)) is None
    after, d = play(f, Play(1, 0, next_energy=2))
    assert after.energy == 1 and after.next_energy == 2


def test_aoe_kills_and_joint_witnesses():
    f = Fight(Body(5), (Body(25), Body(4), Body(10)), ((Hit(8),), (), ()), 1)
    aoe = Play(1, 1, targets=(0, 1, 2), amounts=(10, 10, 10))
    result = coupled_search(f, [(aoe,), (Play(1, 0, block=9),)])
    assert result.fields["hand_max_damage"] == 30 and result.fields["hand_max_block"] == 9
    assert result.fields["hand_max_kills"] == 2 and not result.fields["hand_can_kill_all"]
    assert result.witnesses["hand_can_survive"] != result.witnesses["hand_max_damage"]
    assert not result.fields["hand_can_kill_and_survive"]
    f = encounter(Body(5), 7, foe=Body(2))
    result = coupled_search(f, [(Play(1, 1, targets=(0,), amounts=(3,)),), (Play(1, 0, block=7),)])
    assert result.fields["hand_can_kill_and_survive"] and result.fields["hand_can_full_block"]
    assert not result.fields["hand_can_block_and_kill"]
    partial = coupled_search(
        f, [(Play(1, 0, block=7),), (Play(1, 1, targets=(0,), amounts=(3,)),)], cap=2
    )
    assert partial.nodes == 2 and partial.reasons == ("search_cap",)
    assert "hand_max_damage" not in partial.fields and partial.fields["hand_can_survive"]
    assert all(partial.fields.values())


def oracle(cards, energy, free):
    """Enumerate physical play sequences, assigning mandatory charges in order."""
    best_block = best_damage = 0
    for order in permutations(range(len(cards))):
        for choices in product(*(cards[i] for i in order)):
            e, w, b, d = energy, list(free), 0, 0
            for v in choices:
                if w[v.axis]:
                    w[v.axis] -= 1
                else:
                    e -= v.cost
                if e < 0:
                    break
                e += v.energy
                w = [a + g for a, g in zip(w, v.grant)]
                b += v.block
                d += sum(v.amounts) * v.hits
                best_block = max(best_block, b)
                best_damage = max(best_damage, d)
    return best_block, best_damage


def test_exhaustive_waiver_frontier():
    for pairs, e, expected in ((((2, 5), (1, 12)), 0, 12), (((2, 6), (1, 10), (1, 10)), 1, 20)):
        assert additive_dp([(Play(c, 0, b),) for c, b in pairs], e, (1, 0, 0))[0] == expected
    variants = [
        (Play(c, t, block=2 + c, amounts=(5 - c,)), Play(c, t, block=1, amounts=(8,)))
        for c, t in product(range(3), range(3))
    ]
    for cards in product(variants, repeat=2):
        for w in product(range(2), repeat=3):
            for energy in range(3):
                assert additive_dp(cards, energy, w) == oracle(cards, energy, w)
    assert additive_dp([(Play(5, 1, 1),)] * 6, 0, (0, 6, 0)) == (6, 0)


def test_exhaustive_coupled():
    options = [
        Play(1, 0, block=3),
        Play(2, 1, targets=(0,), amounts=(7,)),
        Play(0, 2, grant=(1, 1, 0)),
        Play(0, 0, energy=1),
    ]
    for hand in product(options, repeat=3):
        cards = [(v,) for v in hand]
        for energy, free in product(range(2), [(0, 0, 0), (1, 0, 1)]):
            f = replace(encounter(Body(4), 5, energy=energy), free=free)
            b, d = oracle(cards, energy, free)
            result = coupled_search(f, cards)
            assert not result.reasons
            assert result.fields["hand_max_block"] == b and result.fields["hand_max_damage"] == d
            assert result.fields["hand_can_survive"] == (b >= 2)
            assert result.fields["hand_min_hp_loss"] == min(4, max(0, 5 - b))
            assert result.fields["hand_can_full_block"] == (b >= 5)


def foe(idx, hp, amount=0, hits=1, **kwargs):
    return dict(
        id="MONSTER.AXEBOT",
        index=idx,
        hp=hp,
        block=0,
        intents=[dict(type="Attack", damage=amount, hits=hits)] if amount else [dict(type="Buff")],
        **kwargs,
    )


def state(*foes):
    return dict(
        decision="combat_play", energy=2, player=dict(hp=20, block=5), hand=[], enemies=list(foes)
    )


def power(k, n):
    return dict(id="POWER." + k + "_POWER", amount=n)


def test_legacy_three_enemies_and_actual_order():
    s = state(
        dict(foe(10, 10, 6, 2, powers=[power("POISON", 10)]), block=2),
        foe(11, 18, 5, 3, powers=[power("POISON", 4), dict(power("POISON", 99), visible=False)]),
        foe(12, 8, powers=[power("INTANGIBLE", 1), power("POISON", 10)]),
        foe(13, 5, 99, is_reviving=True),
        foe(14, 0, 50),
    )
    s["hand"] = [
        dict(
            id="CARD.STRIKE_SILENT",
            cost=1,
            target_type="AnyEnemy",
            can_play=True,
            damage_by_target=[
                dict(target_index=i, damage=n) for i, n in ((10, 12), (11, 10), (12, 1))
            ],
        )
    ]
    d = view(s, calculate=True)
    assert d.board[3].fields["hp_after_poison"] == 7
    end = values(d.menu[-1])
    assert [
        end["calc." + k]
        for k in ("incoming_damage", "incoming_hits", "hp_loss", "hp_after", "lethal")
    ] == [15, 3, 10, 10, 0]
    assert values(d.menu[0])["calc.action_stops_damage"] == 0
    s = state(foe(1, 12, 5), foe(2, 12, 10))
    s["player_powers"] = [power("BUFFER", 1)]
    for order, loss in (((1, 2), 0), ((2, 1), 5)):
        for _ in range(2):
            assert (
                values(view(s, calculate=True, facts=Facts(attack_order=order)).menu[0])[
                    "calc.hp_loss"
                ]
                == loss
            )
            s["enemies"].reverse()
    unknown = view(s, calculate=True, facts=Facts(attack_order=None)).menu[0]
    assert "calc.hp_loss" not in values(unknown) and "attack_order" in unknown.reasons


def test_hidden_cap_and_preview_errors():
    s = state(foe(1, 30, 25))
    s["player"] = dict(
        hp=30, relics=[dict(id="RELIC.TUNGSTEN_ROD"), dict(id="RELIC.BEATING_REMNANT")]
    )
    assert view(s, calculate=True).menu[0].reasons == ("hook_order",)
    facts = Facts(hp_hooks=("remnant", "rod"))
    assert view(s, calculate=True, facts=facts).menu[0].reasons == ("remnant_history",)
    assert (
        values(view(s, calculate=True, facts=replace(facts, hp_losses=())).menu[0])["calc.hp_loss"]
        == 19
    )
    s["enemies"][0]["intents"][0]["total_damage"] = 26
    with pytest.raises(ValueError, match="total"):
        view(s, calculate=True, facts=facts)


def test_projection_hooks_precision_and_timeline():
    s = state(foe(1, 50, 12))
    s["player"].update(block=8, relics=[dict(id="RELIC.WUPPY", counter=5)])
    s["player_powers"] = [power("INTANGIBLE", 1)]
    for amount, stage in [(12, "raw"), (1, "capped")]:
        s["enemies"][0]["intents"][0]["damage"] = amount
        end = values(view(s, calculate=True, facts=Facts(intent_stage=stage)).menu[-1])
        assert end["calc.incoming_damage"] == 1 and end["calc.hp_loss"] == 0
    s["player"]["relics"] = [dict(id="RELIC.LIZARD_TAIL")]
    end = view(s, calculate=True).menu[-1]
    assert "end_hook.RELIC.LIZARD_TAIL" in end.reasons and "calc.hp_loss" not in values(end)
    s = state(foe(1, 30, 10, powers=[power("POISON", 50)]))
    s["player"]["hp"] = 1
    s["player"]["block"] = 0
    s["hand"] = [dict(id="CARD.BURN", can_play=False)]
    d = view(s, calculate=True)
    assert "hp_after_poison" not in values(d.board[1])
    assert values(d.menu[-1])["calc.lethal"] and d.board[1].reasons == ("terminal_before_poison",)
    s = state(foe(1, 100, 14))
    levels = (999_999_998, 999_999_999)
    s["hand"] = [
        dict(id="CARD.DINGY_DAGGER", target_type="AnyEnemy", can_play=True, cost=1, upgrades=x)
        for x in levels
    ]
    d = view(s, calculate=True)
    assert [values(r)["calc.damage"] for r in d.menu[:-1]] == [
        7 + 3 * x + x * (x + 1) // 2 for x in levels
    ]
    assert [d.board[a].prior.level for a, _ in d.refs[:-1]] == list(levels)


def test_coupled_action_projection_and_trigger_order():
    s = state(foe(1, 100, 14))
    s["hand"] = [
        dict(id="CARD.POUNCE", can_play=True, target_type="AnyEnemy", cost=2),
        dict(id="CARD.DEFEND_SILENT", can_play=True, target_type="Self", cost=1),
    ]
    d = view(s, calculate=True)
    assert (
        values(d.menu[0])["calc.charges_granted"]
        == values(d.menu[0])["calc.eligible_followups"]
        == 1
    )
    assert values(d.menu[1])["calc.action_saves_hp"] == 5
    s["hand"][0] = dict(id="CARD.FOOTWORK", can_play=True, target_type="Self", cost=1)
    assert values(view(s, calculate=True).board[0])["calc.hand_max_block"] == 7
    s["hand"][0] = dict(
        id="CARD.DAGGER_SPRAY",
        can_play=True,
        target_type="AllEnemies",
        cost=1,
        sequence=dict(play_count=2),
        damage_by_target=[dict(target_index=1, damage=4, total_damage=8, hits=2)],
    )
    d = view(s, calculate=True)
    assert values(d.menu[0])["calc.damage"] == 16
    f = encounter(Body(30), 5, energy=2)
    v = Play(1, 1, targets=(0,), amounts=(8,), statuses=(("strangle", 2),))
    after, _ = play(f, v)
    assert after.enemies[0].hp == 22 and play(after, v)[0].enemies[0].hp == 12
    after, delta = play(replace(f, hand_size=10), Play(1, 0, shivs=3))
    assert delta["shivs_created"] == 1 and after.hand_size == 10
    after, delta = play(
        replace(f, free=(0, 1, 0)), Play(0, 1, x="skewer", targets=(0,), amounts=(2,), bonus=2)
    )
    assert after.energy == 0 and delta["damage"] == 8 and delta["charges_consumed"] == 1


def test_status_order_and_raw_attack_modifiers():
    s = state(foe(1, 20))
    s["hand"] = [
        dict(id="CARD.TOXIC", index=3, can_play=False),
        dict(id="CARD.BECKON", index=1, can_play=False),
    ]
    s["player"]["block"] = 2
    s["player_powers"] = [power("BUFFER", 1)]
    assert view(s, calculate=True).menu[-1].reasons == ("status_order",)
    for order, loss in [((3, 1), 6), ((1, 3), 3)]:
        end = view(s, calculate=True, facts=Facts(status_order=order)).menu[-1]
        assert values(end)["calc.hp_loss"] == loss
        s["hand"].reverse()
    f = encounter(Body(30, vulnerable=1), 10, foe=Body(30, strength=2, weak=1))
    assert end_turn(f).incoming_damage == 13
    assert end_turn(replace(f, player=replace(f.player, paper_krane=True))).incoming_damage == 10
    assert (
        end_turn(replace(f, enemies=(replace(f.enemies[0], paper_phrog=True),))).incoming_damage
        == 15
    )
    assert end_turn(replace(f, intents=((Hit(13, "capped"),),))).incoming_damage == 13


@pytest.mark.parametrize("minion", [dict(is_secondary=True), dict(powers=[power("MINION", 1)])])
def test_last_primary_cascades_and_native_defers(minion):
    from ..accelerated import FastRows, kernels
    from ..fast_search import Native
    import json

    s = state(foe(0, 4), foe(1, 50, 25, **minion))
    s["hand"] = [dict(id="CARD.SHIV", cost=0, target_type="AnyEnemy", can_play=True)]
    native = Native(solve=kernels().solve)
    d = view(s, calculate=True)
    compiled = view(s, calculate=True, facts=Facts(search=native), cache=FastRows(json.dumps))
    assert d.board == compiled.board and d.menu == compiled.menu
    assert native.fallback == 1
    assert values(d.menu[0])["calc.aoe_kills_count"] == 2
    assert values(d.menu[0])["calc.incoming_damage"] == 0
    assert values(d.board[0])["calc.hand_can_kill_all"]
    assert values(d.board[0])["calc.hand_max_kills"] == 2


def test_cascade_at_poison_retaliation_doom_and_strangle():
    minion = Body(50, is_secondary=True)
    f = Fight(Body(5), (Body(2, poison=2), minion), ((), (Hit(9),)))
    assert end_turn(f).after_poison[1].hp == 0 and not end_turn(f).incoming_hits
    f = replace(
        f, player=Body(5, thorns=2), enemies=(Body(2), minion), intents=((Hit(1),), (Hit(9),))
    )
    assert end_turn(f).incoming_hits == 1 and end_turn(f).player.hp == 4
    f = replace(f, enemies=(Body(2, doom=2), minion), intents=((), ()))
    assert end_turn(f).enemies[1].hp == 0
    f = replace(f, enemies=(Body(2, strangle=2), minion))
    assert play(f, Play(0, 0))[0].over
    f = replace(f, enemies=(*f.enemies, Body(3)), intents=((), (), ()))
    assert play(f, Play(0, 0))[0].enemies[1].hp == 50


def test_refund_unlocks_defend():
    s = state(foe(0, 20, 5))
    s.update(
        energy=0,
        player=dict(hp=5, relics=[dict(id="RELIC.NUNCHAKU", counter=9)]),
        hand=[
            dict(id="CARD.SHIV", cost=0, target_type="AnyEnemy", can_play=True),
            dict(id="CARD.DEFEND_SILENT", cost=1, target_type="Self", can_play=False),
        ],
    )
    d = view(s, calculate=True)
    assert values(d.menu[0])["calc.energy_now"] == 1
    assert "future_legality" in d.board[0].reasons
    assert not {"calc.hand_can_survive", "calc.hand_max_block"} & values(d.board[0]).keys()
    f = Fight(Body(5), (Body(20),), ((Hit(5),),), nunchaku=1)
    result = coupled_search(f, [(Play(0, 1, targets=(0,), amounts=(4,)),), (Play(1, 0, block=5),)])
    assert result.fields["hand_can_survive"] and result.fields["hand_max_block"] == 5


def test_dagger_spray_snapshots_each_hit_before_thorns():
    s = state(foe(0, 20, powers=[power("THORNS", 2)]), foe(1, 4))
    s.update(
        player=dict(hp=2),
        hand=[dict(id="CARD.DAGGER_SPRAY", cost=1, target_type="AllEnemies", can_play=True)],
    )
    result = values(view(s, calculate=True).menu[0])
    assert result["calc.lethal"] and result["calc.aoe_kills_count"] == 1
    assert result["calc.damage"] == 8
    s["player"]["hp"] = 3
    assert values(view(s, calculate=True).menu[0])["calc.damage"] == 12


def test_lethal_player_doom_requires_revival_proof():
    with pytest.raises(Unknown, match="revival"):
        end_turn(encounter(Body(5, doom=5, revives=True), 4))


@pytest.mark.parametrize("enemy", [foe(0, 2), foe(0, 100, powers=[power("INTANGIBLE", 1)])])
def test_dp_block_survives_damage_guard(enemy):
    s = state(enemy)
    s["hand"] = [
        dict(
            id="CARD.STRIKE_SILENT",
            cost=1,
            target_type="AnyEnemy",
            can_play=True,
            damage_by_target=[dict(target_index=0, damage=6)],
        ),
        dict(id="CARD.DEFEND_SILENT", cost=1, target_type="Self", can_play=True),
    ]

    def limited(*args, **kwargs):
        return coupled_search(*args, **kwargs, cap=1)

    ctx = view(s, calculate=True, facts=Facts(search=limited)).board[0]
    assert "search_cap" in ctx.reasons and values(ctx)["calc.hand_max_block"] == 5
    assert "calc.hand_max_damage" not in values(ctx)


def test_burst_in_hand_unlocks_nunchaku_with_blade_dance():
    s = state(foe(0, 60, 10))
    s.update(
        energy=2,
        player=dict(hp=5, relics=[dict(id="RELIC.NUNCHAKU", counter=5)]),
        hand=[
            dict(id="CARD.BURST", cost=1, target_type="Self", can_play=True),
            dict(id="CARD.BLADE_DANCE", cost=1, target_type="Self", can_play=True),
            dict(id="CARD.DEFEND_SILENT", cost=3, target_type="Self", can_play=False),
        ],
    )
    d = view(s, calculate=True)
    assert "future_legality" in d.board[0].reasons
    assert "calc.hand_max_block" not in values(d.board[0])
    s["hand"].pop(0)
    assert "future_legality" not in view(s, calculate=True).board[0].reasons
