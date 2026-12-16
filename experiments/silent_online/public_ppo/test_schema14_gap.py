"""Lightweight solver allocation, FIFO and full-run restart contracts."""
from collections import Counter, deque
from types import SimpleNamespace
import pytest

import schema14_curriculum as c
import schema14_gap as g
from schema14_save import SaveCache

SEED = "S14_TRAIN_145_4_234"


def ticket(key, kind, seed=None):
    return (key, 3, None, "uniform", None, 0, 0, 0, kind, seed)


def test_fifo():
    plan = [ticket("x","target"), ticket("y","seed",SEED), ticket("z","target")]
    assert g.consumed(plan, ["y","x"]) == [plan[1],plan[0]]
    for bad in [["z"],["x","x"],["foreign"]]:
        with pytest.raises(ValueError):
            g.consumed(plan,bad)


def test_decisions_not_episodes():
    debt = dict.fromkeys(g.SHARES, 0)
    counts = Counter()
    costs = dict(target=44, elite=32, seed=507, human=31, explore=24)
    plan = [ticket(k,k) for k in costs]
    while counts.total() < 50000:
        kind = g.next_ticket(deque(plan),debt)[8]
        counts[kind] += costs[kind]
        for _ in range(costs[kind]):
            g.charge(debt,kind)
    for k in costs:
        assert abs(counts[k]/counts.total()-g.SHARES[k]/g.TOTAL)<.012


def test_elite_and_migration():
    for act,enemy in g.ELITES:
        entry = dict(group=[act,"Elite",0,enemy,2],seed=SEED)
        def assigned():
            return g.label({i:[ticket("x","unused")[:8]] for i in range(6)},{"x":entry},[],0)[0][0][8]
        assert assigned()=="elite"
        entry["seed"]="S14_EVAL_0000000"
        assert assigned()=="explore"
        entry["seed"]=SEED
        entry["group"][1]="Monster"
        assert assigned()=="explore"
    old = dict(target=-13,seed=8,human=2,explore=3)
    new = g.restore_debt(g.PREVIOUS,old)
    assert new["target"]+new["elite"]==-26 and new["seed"]==16
    assert g.restore_debt(g.VERSION,new)==new
    with pytest.raises(ValueError):
        g.restore_debt(g.VERSION,old)
    with pytest.raises(ValueError):
        g.restore_debt(g.PREVIOUS,new)


def test_source_and_reuse(monkeypatch):
    monkeypatch.setenv("STS2_S14_GAP",g.VERSION)
    assert not g.training("S14_EVAL_0000000")
    assert not g.training("S14_TRAIN_145_5_234")
    assert g.training(SEED)
    item = dict(group=[3,"Boss",1,"MONSTER.TEST_SUBJECT",0], seed=SEED)
    def plans(recent):
        return g.label({i:[ticket("x","seed")[:8]] for i in range(6)},{"x":item},recent,1)
    assert sum(p[0][8]=="seed" for p in plans([]).values()) == 1
    assert all(p[0][8]=="explore" for p in plans([SEED]).values())
    item["group"][4]=3
    assert all(p[0][8]!="seed" for p in plans([]).values())
    b=c.Bank(None,0)
    b.recent=[SEED]
    state=b.checkpoint()
    assert c.Bank(state,0).recent==[SEED]
    monkeypatch.delenv("STS2_S14_GAP")
    with pytest.raises(ValueError):
        c.Bank(state,0)


def test_seed_cut_and_resume(monkeypatch):
    from test_schema14_collect import Fixture, _example, _frame, build_vocab, Collector
    monkeypatch.setenv("STS2_S14_GAP",g.VERSION)
    vocab=build_vocab([_example(_frame(i)) for i in (0,1)])

    class Env(Fixture):
        def step(self, action):
            f=super().step(action)
            f.won=False
            return f

    def make():
        obj=Collector(Env(),lane=0,seed=141,vocab=vocab,manifest="s14",
                      private_vocab=("ENCOUNTER.A","ENCOUNTER.B"),capture_private=True)
        obj.practice=c.bank_practice()(obj,[],c.Report(),cache=SaveCache(),openings=True)
        obj.overlap_restore=True
        return obj

    a=make()
    act=SimpleNamespace(vocab=len(vocab),forward=lambda batch:dict(logits=[0.]*len(a._frame.actions)))
    behavior=SimpleNamespace(actor=act,version=4,manifest="s14",vocab_hash=a._identity["vocab_hash"])
    from schema14_bank import pack
    data = pack(dict(seed=SEED, digest="x", group=[3,"Boss",1,"MONSTER.TEST_SUBJECT",0]),None)
    t = ticket("x","seed",SEED)
    a.practice.selection.reset_batch([(*t[:2],data,*t[3:])])
    first,=a.collect(1,behavior)
    assert first.observation.public["mode"]==1 and a.env.seed==SEED
    state=a.checkpoint()
    assert state["practice"]["gap"]["seed"]==SEED
    b=make()
    b.restore(state)
    assert b.checkpoint()==state
    for obj in (a,b):
        act.forward=lambda batch:dict(logits=[0.]*len(obj._frame.actions))
        last,=obj.collect(1,behavior)
        assert last.reward==-1 and last.terminal and last.observation.public["mode"]==1
        assert obj.episodes[0]["seed_replay"] and not obj.practice.rows
        assert not obj.practice.selection.results
        assert obj.checkpoint()["practice"]["gap"]["seed"] is None
    assert a.checkpoint()==b.checkpoint()
    with pytest.raises(ValueError):
        make().practice.restore(state["practice"], dict(seed="S14_EVAL_1"))
