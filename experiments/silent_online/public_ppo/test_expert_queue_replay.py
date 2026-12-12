"""Small engine-free checks for the EI-01 timing model."""

from concurrent.futures import wait
import json

import numpy as np
import pytest

from expert_bridge import Bridge, Waiting, policy, priority, select, student_gate
from expert_bridge_shadow import CASES, VERSION, FixtureTeacher
from expert_queue_replay import Request, simulate, summarize, timeline
from expert_stream import MAX_LABEL_AGE, MAX_QUEUE_AGE


def request(seconds=.2, *, confirmed=False):
    p = np.array([.51, .49], dtype=np.float32)
    return Request(p, p, "uncertain", seconds, "ready" if confirmed else "screen",
                   0. if confirmed else None)


def test_timeline_uses_all_actors_and_read_clock():
    row = dict(version=100, behavior_version=99, shared_shards=8, horizon=1024, unique=24576,
               dispatch=7., barrier=11., learner_start=13., learner_end=18.)
    events = timeline([row])
    assert len(events) == 9 and events == timeline([row])
    assert events[-1] == (13., "poll", 100, 1)
    assert sorted(i for t, kind, _, i in events if kind == "offer" and 7 <= t < 11) == list(range(8))
    for changes in (dict(version=102), dict(behavior_version=100), dict(learner_start=10.),
                    dict(shared_shards=6), dict(horizon=512)):
        with pytest.raises(ValueError):
            timeline([dict(row, **changes)])
    with pytest.raises(ValueError):
        timeline([row, dict(row, version=101, behavior_version=100)])


def test_fresh_ranks_only_waiting_public_queries_with_stable_ties():
    p = np.array([.55, .45])
    q = Waiting(4, "fresh")
    uncertain = priority(8, p, p, "uncertain")
    disagreement = priority(8, p[::-1], p, "disagreement")
    drift = priority(8, np.array([.1, .9]), p, "disagreement")
    assert q.put(drift, 0, busy=True) == "queued"
    assert q.put(uncertain, 1, busy=True) == "queued"
    assert q.put(uncertain, 2, busy=True) == "queued"
    assert q.put(disagreement, 3, busy=True) == "replaced"
    assert q.put(uncertain, 4, busy=True) == "full"
    assert q.put(priority(9, p, p, "uncertain"), 5, busy=True) == "replaced"
    assert [q.pop(), q.pop(), q.pop()] == [5, 3, 1]


@pytest.mark.parametrize("scheduling", ["fifo", "fresh"])
def test_simulated_slots_match_real_bridge_including_safety_vetoes(scheduling):
    teacher = FixtureTeacher(json.loads(CASES.read_bytes()))
    events, requests = [], []
    # Two bursts fill the same slots. Each completed call is polled once.
    bursts = ((0, 1, 2, 3, 5), (4, 6, 7, 8), (), (), (), (), (), (), ())
    with Bridge(teacher, mode="shadow", scheduling=scheduling, train=teacher.train) as bridge:
        for i, burst in enumerate(bursts):
            gen = VERSION + i
            for index in burst:
                job, row, case = list(teacher.inputs.values())[index]
                ema = np.array(case["ema"], np.float32)
                logits, student = policy(row, row[2])
                outcome, _, tv = student_gate(logits, student, ema, 1)
                if "confirmation" in case:
                    outcome, tv = "reversed", None
                events.append((i * 3., "offer", gen, len(requests)))
                requests.append(Request(student, ema, select(student, ema), .1, outcome, tv))
                bridge.offer(dict(job, generation=gen), row, ema, row[2], generation=gen)
            events.append((i * 3. + 2, "poll", gen, i + 1))
            if bridge.future:
                assert wait([bridge.future], timeout=5).done
            assert not bridge.take(gen, lambda row: row[2])
        counts, samples = simulate(events, requests, scheduling)
        for key in ("offered", "dispatched", "full", "replaced", "filtered", "expired"):
            assert counts[key] == bridge.counts[key]
        assert counts["confirmed"] == bridge.counts["proposed"]
        assert counts["ready"] == bridge.counts["original"] + bridge.counts["third"]
        assert len(samples["tv"]) == counts["confirmed"]
        assert counts["review_slot"] > bridge.counts["usable"]
        assert summarize([(counts, samples)])["verified_usable"] is None
        assert bridge.report()["pending"] == 0


def test_slow_worker_ages_the_active_result_and_expires_waiters():
    end = MAX_LABEL_AGE + 1
    events = [(0., "offer", 0, 0), (1., "offer", 1, 1), (2., "poll", 1, 1),
              (40., "poll", end, 2)]
    counts, samples = simulate(events, [request(30., confirmed=True), request()], "fresh")
    assert counts["unfinished_poll"] == counts["expired"] == counts["stale"] == 1
    assert counts["dispatched"] == 1 and not counts["ready"]
    assert samples["source_age"] == [end] and samples["finished_to_poll_s"] == [10.]


def test_stale_review_and_queue_age_boundary():
    events = [(0., "offer", 0, 0), (1., "offer", 0, 1), (2., "poll", MAX_QUEUE_AGE, 1),
              (3., "poll", MAX_QUEUE_AGE + 1, 2), (45., "poll", MAX_LABEL_AGE + 1, 3)]
    counts, samples = simulate(events, [request(), request(confirmed=True)], "fifo")
    assert samples["wait_s"] == [0., 1.] and counts["expired"] == 0
    assert counts["ready"] == counts["review_slot"] == counts["review_stale"] == 1


def test_missing_polls_and_answers_do_not_create_fake_labels_or_extend_window():
    events = []
    for i in range(7):
        events.extend([(2*i, "offer", i, i), (2*i + 1, "poll", i, i+1)])
    counts, samples = simulate(events, [request()] * 7, "fresh", impaired=True)
    assert counts["lost"] == counts["missed_poll"] == 1
    assert counts["answered"] == 5 and counts["unpolled"] == 1
    assert counts["waiting"] == counts["review_slot"] == counts["ready"] == 0
    assert max(samples["finished_to_poll_s"]) == pytest.approx(2.8)
    report = summarize([(counts, samples)])
    assert report["ready_per_confirmation"] is None and report["ready_per_offer"] == 0
