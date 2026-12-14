import json
from types import SimpleNamespace
import pytest
from schema14_selection import Selection
from schema14_practice import Practice


def ticket(enemy, band=2):
    return dict(seed="source", group=[2, "Elite", 0, enemy, band], boss=False)


def test_support_excludes_source_and_pools_hp():
    s = Selection()
    item = ticket("x")
    for i in range(8):
        s.observe("source", item["group"], False, 0)
    assert s.estimate(item) is None
    for i in range(8):
        s.observe(str(i), ticket("x", i % 2)["group"], i < 6, 2500 if i < 6 else 0)
    assert s.estimate(item) == (.7, .25)
    for i in range(4096):
        s.observe(str(i), ticket("z")["group"], True, 0)
    assert s.estimate(item) is None
    assert len(s.history) == 4096


def test_draws_resume_and_hp_preference():
    s = Selection()
    queue = [ticket("easy"), ticket("hard"), ticket("costly")]
    for j, t in enumerate(queue):
        for i in range(100):
            won = not j or i < 50
            s.observe(str(i), t["group"], won, 7000 if j == 2 and won else 0)
    def lane(selection):
        c = SimpleNamespace(env=SimpleNamespace(), lane=0, seed=141, _trajectory=0)
        return Practice(c, list(queue), selection)
    a, b = lane(s), lane(Selection())
    assert not b.restore(json.loads(json.dumps(a.checkpoint())), None)
    assert a.checkpoint() == b.checkpoint()
    assert a.take() == b.take()
    counts = [0]*3
    for i in range(4000):
        counts[s.choose(queue, 141, 0, i)] += 1
    assert counts[2] > counts[1] > 3*counts[0]
    assert .23 < s.metrics["uniform"]/4001 < .27
    assert s.metrics["predicted_wins"] < s.metrics["pool_expected"]
    with pytest.raises(ValueError):
        lane(None).restore(a.checkpoint(), None)


def test_old_ticket_is_uniform_until_supported():
    s = Selection()
    assert s.choose([dict(boss=True)], 141, 0, 3) == 0
    assert not s.metrics["weighted"]
