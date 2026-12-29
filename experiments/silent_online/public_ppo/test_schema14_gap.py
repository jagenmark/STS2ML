"""Lightweight solver allocation, FIFO and full-run restart contracts."""
from collections import Counter, deque
import json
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


@pytest.mark.parametrize("version,resume,enemy", [
    (g.VERSION, g.VERSION, "MONSTER.TEST_SUBJECT"),
    (g.VERSION, g.V3_VERSION, "MONSTER.CRUSHER|MONSTER.ROCKET"),
    (g.V3_VERSION, g.V3_VERSION, "MONSTER.AEONGLASS"),
])
def test_seed_cut_and_resume(monkeypatch, version, resume, enemy):
    from test_schema14_collect import Fixture, _example, _frame, build_vocab, Collector
    monkeypatch.setenv("STS2_S14_GAP",version)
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
    data = pack(dict(seed=SEED, digest="x", group=[3,"Boss",1,enemy,0]),None)
    t = ticket("x","seed",SEED)
    a.practice.selection.reset_batch([(*t[:2],data,*t[3:])])
    first,=a.collect(1,behavior)
    assert first.observation.public["mode"]==1 and a.env.seed==SEED
    state=a.checkpoint()
    assert state["practice"]["gap"]["seed"]==SEED
    assert state["practice"]["gap"]["version"] == version
    assert a.practice.selection.metrics["gap_seed_rows"] == 1
    monkeypatch.setenv("STS2_S14_GAP", resume)
    b=make()
    b.restore(state)
    assert b.checkpoint()["practice"]["gap"] == dict(state["practice"]["gap"], version=resume)
    assert b.checkpoint() == a.checkpoint()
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


def test_opt_in_and_migration(monkeypatch):
    monkeypatch.delenv("STS2_S14_GAP", raising=False)
    assert not g.enabled() and g.current_version() == g.VERSION == "gap16080-v2"
    monkeypatch.setenv("STS2_S14_GAP", g.VERSION)
    bank = c.Bank(None, 0)
    bank.recent = [SEED]
    state = bank.checkpoint()
    assert state["gap"] == g.VERSION
    monkeypatch.setenv("STS2_S14_GAP", g.V3_VERSION)
    migrated = c.Bank(state, 0).checkpoint()
    assert migrated == dict(state, gap=g.V3_VERSION)
    debt = dict(target=-13, elite=3, seed=8, human=2, explore=0)
    for version in (g.VERSION, g.V3_VERSION):
        restored = g.restore_debt(version, debt)
        assert restored == debt and restored is not debt
        for bad in (True, 1.5, g.LIMIT + 1):
            with pytest.raises(ValueError):
                g.restore_debt(version, dict(debt, seed=bad))
    assert g.restore_debt(g.PREVIOUS, dict(target=-13, seed=8, human=2, explore=3)) == dict(
        target=-19, elite=-7, seed=16, human=4, explore=6)
    monkeypatch.setenv("STS2_S14_GAP", g.VERSION)
    with pytest.raises(ValueError):
        c.Bank(migrated, 0)
    with pytest.raises(ValueError):
        g.restore_debt(g.V3_VERSION, debt)


def reservations(items, generation=0, recent=(), lanes=1):
    plans = {i: [ticket(k, "")[:8] for k in items] if i < lanes else [] for i in range(6)}
    return g.label(plans, items, recent, generation)


def test_weighted_draws(monkeypatch):
    monkeypatch.setenv("STS2_S14_GAP", g.V3_VERSION)
    # Twice as many Test Subject tickets. Each encounter still gets one weight.
    items = {str(i): dict(group=[3, "Boss", 1, "MONSTER." + enemy, 3],
                          seed=f"S14_TRAIN_141_0_{i}")
             for i, enemy in enumerate(["TEST_SUBJECT"] * 16 + ["AEONGLASS"] * 8)}
    counts = Counter()
    for generation in range(1500):
        plan = reservations(items, generation)[0]
        for kind in ("seed", "target"):
            first = next(t for t in plan if t[8] == kind)
            counts[kind] += items[first[0]]["group"][3] == "MONSTER.AEONGLASS"
    assert counts["seed"]/1500 == pytest.approx(.25, abs=.04)
    assert counts["target"]/1500 == pytest.approx(.607, abs=.04)
    assert reservations(items, 5) == reservations(items, 5)


def test_weighted_fifo_and_sources(monkeypatch):
    monkeypatch.setenv("STS2_S14_GAP", g.V3_VERSION)
    items = {str(i): dict(group=[3, "Boss", 1, "MONSTER.AEONGLASS", 2],
                          seed=f"S14_TRAIN_141_0_{i//2}") for i in range(42)}
    recent = [items["0"]["seed"]]
    plans = reservations(items, 2, recent, 6)
    seeds = []
    for plan in plans.values():
        assert sorted(t[0] for t in plan) == sorted(items)
        replay = [t for t in plan if t[8] == "seed"]
        assert len(replay) == 3
        seeds.extend(t[9] for t in replay)
        target = next(t for t in plan if t[8] == "target")
        used = [target, *replay[:2]]
        assert g.consumed(plan, [t[0] for t in used]) == used
        with pytest.raises(ValueError):
            g.consumed(plan, [replay[1][0]])
        with pytest.raises(ValueError):
            g.consumed(plan + [target], [])
    assert len(set(seeds)) == 18 and not set(seeds).intersection(recent)
    for bad in ("S14_EVAL_0000000", "S14_TRAIN_145_5_1", "S14_TRAIN_165_24_1"):
        items["0"]["seed"] = bad
        with pytest.raises(ValueError, match="Non-training"):
            reservations(items)


def test_v3_encounters_and_v2_order(monkeypatch):
    groups = [[3, "Boss", 1, "MONSTER.AEONGLASS", 3],
              [2, "Boss", 0, "MONSTER.THE_INSATIABLE", 3],
              [2, "Boss", 0, "MONSTER.CRUSHER|MONSTER.ROCKET", 3],
              [3, "Monster", 0, "MONSTER.FLAIL_KNIGHT|MONSTER.MAGI_KNIGHT|MONSTER.SPECTRAL_KNIGHT", 3],
              *[[act, "Elite", 0, enemy, 3] for act, enemy in g.ELITES]]
    items = {str(i): dict(group=group, seed=SEED) for i, group in enumerate(groups)}
    monkeypatch.setenv("STS2_S14_GAP", g.VERSION)
    plan = reservations(items)[0]
    assert [t[0] for t in plan] == list(items)
    assert [t[8] for t in plan] == ["explore", "explore", "seed", "explore"] + ["elite"]*4
    monkeypatch.setenv("STS2_S14_GAP", g.V3_VERSION)
    plan = reservations(items, recent=[SEED])[0]
    assert dict((t[0], t[8]) for t in plan) == {
        str(i): "explore" if i == 0 else "target" if i < 4 else "elite" for i in range(8)}
    assert all(g._valid_target(entry, g.V3_VERSION) for entry in items.values())
    assert not g._valid_target(dict(items["1"], seed="S14_EVAL_1"), g.V3_VERSION)
    assert not g._valid_target(items["1"], g.VERSION)


def test_v3_dispatch_and_accounting(monkeypatch):
    from schema14_bank import pack

    monkeypatch.setenv("STS2_S14_GAP", g.V3_VERSION)

    class Base:
        reserved = True
        cache = None

        def transition(self, before, frame):
            return frame

    worker = g.practice(Base)()
    report = worker.selection = c.Report()
    frame = SimpleNamespace(done=False, state={})
    for kind, room, enemy in [("target", "Monster", "MONSTER.PHROG_PARASITE"),
                              ("elite", "Elite", "MONSTER.MECHA_KNIGHT"),
                              ("seed", "Boss", "MONSTER.AEONGLASS")]:
        entry = dict(group=[3, room, int(room == "Boss"), enemy, 2],
                     seed=SEED, digest=kind, boss=room == "Boss")
        def dispatch(source):
            payload = pack(dict(entry, seed=source), None)
            report.plan.append((kind, 3 if entry["boss"] else 0, payload,
                                "uniform", None, 0, 0, 0, kind, SEED if kind == "seed" else None))
            return worker.take()

        worker.active = dispatch(SEED)
        assert worker.active == (False if kind == "seed" else entry)
        worker.transition(frame, frame)
        with pytest.raises(ValueError):
            dispatch("S14_EVAL_1")
    worker.active = {"human_source": "human"}
    worker.transition(frame, frame)
    worker.active = None
    worker.transition(frame, frame)
    assert [report.metrics[f"gap_{kind}_rows"] for kind in g.SHARES] == [1]*5
    assert report.metrics["gap_opening_MECHA_KNIGHT"] == 1
    assert report.metrics["gap_opening_PHROG_PARASITE"] == 1
    assert report.metrics["gap_seed_from_AEONGLASS"] == 1


def test_recommendation(tmp_path):
    path = tmp_path / "recommendation-v22592.json"
    rows = [dict(encounter=k, combat_practice_share=m, seed_replay_share=s)
            for k, (m, s) in g.WEIGHTS.items()]
    def read(data):
        path.write_text(json.dumps(dict(per_encounter_recommendations=data)))
        return g.from_recommendation(path)
    assert read(rows) == g.WEIGHTS
    for bad in ([], None, [None], [{}], rows + rows[:1], rows[1:],
                [dict(rows[0], encounter="")]+rows[1:]):
        with pytest.raises(ValueError):
            read(bad)
    for field in ("combat_practice_share", "seed_replay_share"):
        for value in (True, None, "0.5", -1, 2, float("nan"), float("inf"), .99):
            with pytest.raises(ValueError):
                read([dict(rows[0], **{field: value})] + rows[1:])


def test_gap_v4_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V4_VERSION)
    assert g.enabled() and g.current_version() == g.V4_VERSION
    assert g.compatible(g.V3_VERSION) and g.compatible(g.V4_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V4.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V4.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V3_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.KIN_FOLLOWER|MONSTER.KIN_FOLLOWER|MONSTER.KIN_PRIEST")
    assert g._weights((2, "Elite", 1, "MONSTER.INFESTED_PRISM", 1))[0] > 0.03


def test_gap_v5_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V5_VERSION)
    assert g.enabled() and g.current_version() == g.V5_VERSION
    assert g.compatible(g.V4_VERSION) and g.compatible(g.V5_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V5.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V5.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V4_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.TEST_SUBJECT")
    assert g._weights((2, "Boss", 0, "MONSTER.CRUSHER|MONSTER.ROCKET", 2))[0] > 0.15
    assert g._weights((2, "Elite", 0, "MONSTER.DECIMILLIPEDE_SEGMENT_BACK|MONSTER.DECIMILLIPEDE_SEGMENT_FRONT|MONSTER.DECIMILLIPEDE_SEGMENT_MIDDLE", 2))[0] > 0.10


def test_gap_v6_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V6_VERSION)
    assert g.enabled() and g.current_version() == g.V6_VERSION
    assert g.compatible(g.V5_VERSION) and g.compatible(g.V6_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V6.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V6.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V5_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.TEST_SUBJECT")
    assert g._weights((2, "Boss", 0, "MONSTER.CRUSHER|MONSTER.ROCKET", 2))[0] > 0.16
    assert g._weights((3, "Boss", 1, "MONSTER.AEONGLASS", 2))[0] > 0.06
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[1] > 0.25


def test_gap_v7_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V7_VERSION)
    assert g.enabled() and g.current_version() == g.V7_VERSION
    assert g.compatible(g.V6_VERSION) and g.compatible(g.V7_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V7.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V7.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V6_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.TEST_SUBJECT")
    assert g._weights((3, "Boss", 1, "MONSTER.AEONGLASS", 2))[0] > 0.18
    assert g._weights((3, "Boss", 1, "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM", 2))[0] > 0.13
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[1] > 0.43
    assert g._weights((2, "Boss", 0, "MONSTER.CRUSHER|MONSTER.ROCKET", 2))[0] < 0.10


def test_gap_v8_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V8_VERSION)
    assert g.enabled() and g.current_version() == g.V8_VERSION
    assert g.compatible(g.V7_VERSION) and g.compatible(g.V8_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V8.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V8.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V7_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.TEST_SUBJECT")
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[0] > 0.19
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[1] > 0.32
    assert g._weights((3, "Boss", 1, "MONSTER.AEONGLASS", 2))[0] > 0.14
    assert g._weights((3, "Elite", 0, "MONSTER.MECHA_KNIGHT", 2))[0] > 0.08


def test_gap_v9_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V9_VERSION)
    assert g.enabled() and g.current_version() == g.V9_VERSION
    assert g.compatible(g.V8_VERSION) and g.compatible(g.V9_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V9.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V9.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V8_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.TEST_SUBJECT")
    assert g._weights((3, "Boss", 1, "MONSTER.AEONGLASS", 2))[0] > 0.21
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[1] > 0.35
    assert g._weights((1, "Monster", 0, "MONSTER.PHROG_PARASITE", 1))[1] > 0.15
    assert g._weights((1, "Monster", 0, "MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER|MONSTER.PHANTASMAL_GARDENER", 1))[0] > 0.07


def test_gap_v10_weights_and_compat(monkeypatch):
    import math
    monkeypatch.setenv("STS2_S14_GAP", g.V10_VERSION)
    assert g.enabled() and g.current_version() == g.V10_VERSION
    assert g.compatible(g.V9_VERSION) and g.compatible(g.V10_VERSION)
    assert math.isclose(sum(m for m, _ in g.WEIGHTS_V10.values()), 1.0, abs_tol=1e-8)
    assert math.isclose(sum(s for _, s in g.WEIGHTS_V10.values()), 1.0, abs_tol=1e-8)
    assert g.restore_debt(g.V9_VERSION, dict.fromkeys(g.SHARES, 10)) == dict.fromkeys(g.SHARES, 10)
    assert g._replay_group("MONSTER.TEST_SUBJECT")
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[0] > 0.22
    assert g._weights((3, "Boss", 1, "MONSTER.TEST_SUBJECT", 2))[1] > 0.29
    assert g._weights((3, "Boss", 1, "MONSTER.AEONGLASS", 2))[0] > 0.14
    assert g._weights((3, "Elite", 0, "MONSTER.SOUL_NEXUS", 2)) == (0, 0)
