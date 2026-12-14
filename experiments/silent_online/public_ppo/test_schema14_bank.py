from collections import Counter
import json
from types import SimpleNamespace
import pytest
from schema14_bank import Bank, Report, VERSION, LANES, MAX_USES, from_run, unpack
from schema14_save import SaveCache, MapSave


def ticket(i, kind):
    return dict(seed=str(i), digest=str(i), group=[kind or 1, "Boss" if kind else "Monster",
                int(kind == 3), "test", 2], boss=bool(kind), prefix=[dict(cmd="go")])


def filled():
    bank = Bank(None, 0)
    reports = {}
    for lane in range(8):
        r = Report()
        for i in range(10):
            for kind in range(4):
                t = ticket(100*lane+4*i+kind, kind)
                r.offer(t, MapSave("{}", (), t["seed"], t["prefix"][0], 0))
                r.observe(t["seed"], t["group"], i%2, 0)
        reports[lane] = r.export()
    bank.finish(reports, {})
    return bank


def test_replay_roundtrip():
    b = filled()
    plans = b.plan()
    other = Bank(json.loads(json.dumps(b.checkpoint())), 1)
    assert other.plan() == plans
    assert set(plans) == set(LANES)
    uses = Counter()
    reports = {}
    for lane, plan in plans.items():
        r = Report()
        r.reset_batch(plan)
        cache = SaveCache()
        for _ in range(40):
            entry = r.take(cache)
            assert cache.take(entry).seed == entry["seed"]
        assert len(set(r.used)) == len(r.used)
        uses.update(r.used)
        reports[lane] = r.export()
    assert max(uses.values()) > 1
    assert all(n <= MAX_USES[b.items[key]["kind"]] for key,n in uses.items())
    b.finish(reports, plans)
    assert all(e["uses"] == uses[k] for k,e in b.items.items())
    assert b.generation == 2


def test_legacy_and_missing_bank():
    entry = ticket(12, 3)
    run = SimpleNamespace(queues={}, streams={0:dict(practice=dict(queue=[entry]))}, version=12)
    bank = from_run(run)
    assert unpack(bank.plan()[0][0][2]) == (entry,None)
    run.streams[0]["practice"]["bank"] = VERSION
    with pytest.raises(ValueError):
        from_run(run)


def test_determinism_and_expiry():
    b = filled()
    p = b.plan()
    with pytest.raises(ValueError):
        b.finish({0:dict(used=["bad"])}, p)
    b.generation += 127
    b.finish({}, {})
    assert not b.items


def test_independent_worker_reservations_and_boss_targets():
    b = filled()
    plans = b.plan()
    assert all(len(q) >= 70 for q in plans.values())
    counts = Counter(item[1] for q in plans.values() for item in q[:70])
    assert 115 <= counts[3] <= 170
    assert counts[3] > counts[2] > counts[1]
    assert all(item[7] == 0 for q in plans.values() for item in q[:70])


def test_checkpoint_requires_complete_matching_streams():
    b = filled()
    run = SimpleNamespace(queues={"combat_bank": b.checkpoint()}, version=1,
                          streams={i: {"practice": {"bank": VERSION}} for i in range(24)})
    assert from_run(run).plan() == b.plan()
    del run.streams[18]
    with pytest.raises(ValueError, match="Incomplete"):
        from_run(run)
    with pytest.raises(ValueError, match="Incompatible"):
        Bank(b.checkpoint(), 2)
