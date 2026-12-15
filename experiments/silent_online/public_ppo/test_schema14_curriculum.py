import json
import random
from collections import Counter

import pytest

import schema14_curriculum as c
from schema14_save import MapSave, SaveCache


def populated():
    r = c.Report()
    for act in c.ACTS:
        for room in ("Elite", "Monster", "Boss"):
            n = int(act == 3 and room == "Boss")
            state = json.dumps(dict(current_act_index=act-1, ascension=10, players=[dict(max_hp=70)]))
            key = str(act)+room
            cmd = dict(cmd="go")
            entry = dict(seed=key, digest=key, group=[act, room, n, "test", 2],
                         boss=room == "Boss", prefix=[cmd])
            r.offer(entry, MapSave(state, (), key, cmd, 0))
    bank = c.Bank(None, 0)
    bank.finish({0:r.export()}, {})
    return bank


def test_migration_and_accounting():
    bank = populated()
    legacy = c.old.Bank.checkpoint(bank)
    assert c.Bank(legacy, 1).plan() == bank.plan()
    with pytest.raises(ValueError):
        c.Bank(dict(legacy, version="foreign"), 1)
    plans = bank.plan()
    assert len(plans) == 6 and all(len(p)==128 for p in plans.values())
    reports = {}
    for i in range(8):
        r = c.Report()
        r.reset_batch(plans.get(i, []))
        for _ in range(len(r.plan)):
            entry = r.take(SaveCache())
            if entry["group"][:3] == [3,"Boss",1]:
                assert entry["chain"]
        reports[i] = r.export()
    bank.finish(reports, plans)
    restored = c.Bank(json.loads(json.dumps(bank.checkpoint())), 2)
    assert len(restored.shells) == 9
    assert restored.plan() == bank.plan()
    assert all(e["uses"] <= 6 for e in bank.items.values())
    bank.items.clear()
    assert all(r[0].startswith("mix/") for p in bank.plan().values() for r in p)
    with pytest.raises(ValueError):
        bank.finish({7:dict(used=["mix/invalid"])}, {})


def test_relic_dependent_route():
    bank = populated()
    original = bank.checkpoint()
    key, record = original["entries"][0]
    entry, save = c.old.unpack(record["payload"])
    record["payload"] = c.old.pack(entry, c.replace(save, relics=(("RELIC.WINGED_BOOTS", "Normal"),)))
    restored = c.Bank(original, 1)
    assert restored.items[key] == record
    assert all(c.valid_shell(c.old.unpack(p)[1]) for p in restored.shells.values())
    assert all(c.valid_shell(c.old.unpack(row[2])[1]) for plan in restored.plan().values()
               for row in plan if row[0].startswith("mix/"))


def test_targets():
    rng = random.Random(765)
    counts = Counter(c.slot(rng) for _ in range(50000))
    for act, share in enumerate((.06,.12,.34), 1):
        assert sum(n for ((a,r,_),_),n in counts.items() if a==act and r=="Boss")/50000 == pytest.approx(share, abs=.008)
    assert sum(n for ((_,r,_),mix),n in counts.items() if r!="Boss" and mix)/50000 == pytest.approx(.15,abs=.008)


def test_loadouts():
    assert not {"FADE","CONCOCT","SNEAKY","FLANKING","BLADE_SYMPHONY"}.intersection(sum(c.pools()["Card"].values(), []))
    for act in c.ACTS:
        for i in range(100):
            deck, relics, pots, hp = c.loadout(act, random.Random(i))
            assert 13-act+5+6*(act-1) <= len(deck) <= 13+9+7*(act-1)
            assert len(relics) == len(set(relics))
            assert len(pots)<=2 and .5<=hp<=1.
            assert dict(id="CARD.ASCENDERS_BANE",floor_added_to_deck=1) in deck


def test_pair_reward():
    assert c.chain_reward(True, True, 0) == 1.5
    assert c.chain_reward(False, False, 1) == c.chain_reward(False, True, 0) == -.75
    assert c.chain_reward(False, True, .5) == -.625


@pytest.mark.parametrize("outcome", ["victory", "map_select", "defeat", "no_skip", "missing_proof"])
def test_second_boss_pending_rewards(outcome):
    from types import SimpleNamespace
    from schema14_env import Action, Frame, _Progress

    ctx = dict(act=3, room_type="Boss", floor=17)
    skip = Action("skip_card_reward", {})
    reward = Frame(dict(decision="card_reward", context=ctx), (skip,), 0., False, False, False, 8)
    before = c.replace(reward, state=dict(decision="combat_play", context=ctx))
    progress = _Progress()
    progress.act = 3
    progress.paid_first = True
    progress.bosses = {(3, 16)} if outcome == "missing_proof" else {(3, 16), (3, 17)}
    calls = []

    def step(command):
        calls.append(command)
        if len(calls) == 1:
            return reward.state
        if outcome == "map_select":
            return dict(decision="map_select", context=ctx)
        return dict(decision="game_over", context=ctx, victory=outcome != "defeat")

    def publish(state):
        _, won = progress.observe(state)
        return c.replace(reward, state=state, done=state["decision"] == "game_over", won=won)

    cls = c.bank_practice()
    practice = cls.__new__(cls)
    practice.active = dict(chain=True, group=[3, "Boss", 1])
    practice.second = {"boss": [[100, 100]]}
    practice.selection = SimpleNamespace(metrics=Counter())
    practice.rows = 0
    practice.c = SimpleNamespace(env=SimpleNamespace(_progress=progress, _host=SimpleNamespace(step=step),
                                                     _decision=lambda state: state, _publish=publish))
    if outcome != "victory":
        with pytest.raises(ValueError):
            practice.transition(before, c.replace(reward, actions=()) if outcome == "no_skip" else reward)
        assert practice.active and len(calls) == (0 if outcome == "no_skip" else 2)
        return
    final = practice.transition(before, reward)
    assert final.done and final.won and final.reward == 1.5 and final.steps == 8
    assert practice.rows == 1 and practice.active is None and calls == [skip.command()] * 2
