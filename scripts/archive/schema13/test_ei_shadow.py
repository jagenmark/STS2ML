"""Offline EI-01 queue oracles. No saved game, checkpoint, host or worker needed."""

from dataclasses import replace

import numpy as np
import pytest

import ei_shadow as shadow
from ei_shadow_queue import (
    ARMS, RESERVE, Call, Event, Pending, Replay, Snapshots, draw, matched_prefix, passes_screen, schedule, summary,
)


MISS = Call(.5, 6, 8, None)
HIT = Call(.5, 8, 12, 1)


def prediction(p):
    p = np.asarray(p, np.float32)
    return np.log(p), p


def snapshots(n, p=(.55, .45), answers=True):
    logits, p = prediction(p)
    raw = {v: [(logits, p)] * n for v in range(7)}
    return Snapshots(raw, {1: [p]*n, 5: [p]*n}, {str(v): f"sha{v}" for v in raw}, 1, answers)


def offer(i, at=0., v=1):
    return Event(at, v, i, at)


def replay(calls, events, arm="fifo", models=None, lottery=(), impaired=False, cap=224):
    r = Replay(models or snapshots(len(calls)), calls, arm, list(range(len(calls))), lottery, impaired, cap)
    r.block(events)
    return r.finish()


def test_prefetched_offers_wait_for_snapshots_even_at_a_block_reset():
    clock = [dict(version=i+10, dispatch=i*5., learner_start=i*5.+5, learner_end=i*5.+8) for i in range(3)]

    def timeline(rows):
        return [(r["dispatch"] + j/4, "offer", r["version"], i*8+j)
                for i, r in enumerate(rows) for j in range(8)]

    first, second = schedule(clock, timeline, 101, 2, True, 2.)
    offers = [e for batch in (first, second) for e in batch if e.slot is not None]
    assert [e.slot for e in offers] == list(range(24))
    assert [(e.at, e.version) for e in offers] == [(2, 101)]*8 + [(8, 102)]*8 + [(13, 101)]*8
    assert offers[16].produced == 10
    assert [e.version for e in first if e.slot is None] == [101]*7 + [102]*3
    assert first[-1] == Event(10, 102) and second[-1] == Event(15, 101)
    with pytest.raises(ValueError, match="release"):
        schedule(clock, timeline, 101, 2, True, 6.)


@pytest.mark.parametrize("arm,started", [("fresh", [0, 4, 1, 2]), ("fifo", [0, 1, 2, 3])])
def test_wait_capacity_and_order_reproduce_original_simulator(arm, started):
    # No rechecks or cost pressure. Both models must agree, including equal-rank order.
    events = [offer(i) for i in range(4)] + [offer(4, .25, 2)] + [Event(i, 2) for i in range(1, 5)]
    r = replay([MISS]*5, events, arm)
    assert r.started == started
    assert r.c["replaced"] + r.c["full"] == 1
    old_events = [(e.at, "offer" if e.slot is not None else "poll", e.version, e.slot) for e in events]
    p = np.array([.55, .45])
    counts, samples = shadow.old.simulate(old_events, [shadow.old.Request(p, p, "uncertain", .5, "screen")]*5, arm)
    for k in ("offered", "dispatched", "full", "replaced", "answered", "waiting"):
        assert counts[k] == r.c[k]
    assert samples["wait_s"] == r.samples["wait"]
    assert samples["finished_to_poll_s"] == r.samples["poll_delay"]


def test_recheck_needs_a_later_version_and_nonpreemptible_slot():
    events = [offer(0), offer(1, .1), Event(.25, 1), Event(.5, 1), Event(1, 1), Event(2, 2), Event(3, 2)]
    r = replay([HIT, MISS], events)
    assert r.c["unfinished"] == 1 and r.c["review_demand"] == 16
    assert r.samples["wait"] == [0, 1.9] and r.samples["poll_delay"] == [0, .5]
    assert r.samples["locked_age"] == [1] and r.samples["locked_seconds"] == [2]
    assert r.passed == {0} and r.c["trees"] == 20
    assert summary([r])["verified_usable"] is summary([r])["lost_training_seconds"] is None
    blocked = replay([HIT, MISS], events[:-2])
    assert blocked.c["pending_review"] == blocked.c["waiting"] == 1
    assert not blocked.passed and blocked.c["ticks"] == HIT.ticks


@pytest.mark.parametrize("later,reason", [
    ((.26, .33, .41), "already_top"),
    ((.38, .42, .20), "changed_top"),
    ((.92, .04, .04), "drift"),
    ((.43, .37, .20), "ready"),
])
def test_locked_checks_use_current_policy_and_keep_first_comparator(later, reason):
    models = snapshots(1, (.42, .38, .20))
    models.raw[2][0] = prediction(later)
    r = replay([replace(HIT, winner=2)], [offer(0), Event(1, 1), Event(2, 2)], models=models)
    assert r.c["proposal_ready"] == r.c["recheck_"+reason] == 1
    assert len(r.passed) == int(reason == "ready")


def test_third_action_needs_more_review_and_stale_results_cannot_pass():
    models = snapshots(1, (.42, .38, .20))
    models.raw[1][0] = prediction((.38, .42, .20))
    calls = [replace(HIT, winner=2)]
    r = replay(calls, [offer(0), Event(1, 1), Event(4, 34)], models=models)
    assert r.c["review_demand"] == 24 and r.c["third"] == r.c["recheck_stale"] == 1
    assert not r.passed
    r = replay(calls, [offer(0), Event(4, 34)], models=models)
    assert r.c["proposal_stale"] == 1 and not r.c["review_demand"]


def test_rotation_retires_waiters_and_never_credits_an_unrelated_teacher():
    models = snapshots(2, answers=False)
    r = replay([MISS]*2, [offer(0, 0, 4), offer(1, .1, 4), Event(1, 5), Event(2, 5)], models=models)
    assert r.c["retired"] == r.c["old_pin_at_poll"] == 1
    assert r.samples["answer_age"] == [1] and r.samples["answer_teacher_age"] == [4]
    assert r.started == [0] and not r.passed and summary([r])["locked_per_cpu_s"] is None
    r = replay([MISS]*2, [offer(0), offer(1), Event(1, 5), Event(2, 5)], models=models)
    assert r.c["expired"] == 1
    with pytest.raises(ValueError, match="different teacher"):
        replay([HIT], [offer(0), Event(1, 1)], models=snapshots(1, answers=False))
    with pytest.raises(ValueError, match="different teacher"):
        replay([HIT], [offer(0, 0, 5), Event(1, 5)])


def test_hash_change_cannot_validate_itself():
    models = snapshots(1)
    pending = Pending(0, 1, 1, models.hashes["1"], 0.)
    models.hashes["1"] = "foreign"
    assert models.status(pending, 2) == "foreign"


def test_lottery_is_fixed_before_service_and_can_admit_confident_offers():
    order, lottery = draw(12, 280)
    assert (order, lottery) == draw(12, 280) and len(lottery) == 90
    assert set(order[:90]) != lottery and sorted(order) == list(range(280))
    models = snapshots(2)
    models.raw[0] = [prediction((.85, .15))]*2
    events = [offer(0), offer(1), Event(1, 1), Event(2, 2)]
    assert not replay([HIT]*2, events, models=models).started
    for calls in ([MISS, HIT], [HIT, MISS]):
        r = replay(calls, events, "random", models, lottery={1})
        assert r.started == [1] and r.c["locked_confident"] == (calls[1] == HIT)


def test_missed_polls_lost_and_unpolled_answers_are_charged_once():
    events = [event for i in range(7) for event in (offer(i, 2*i), Event(2*i+1, 1))]
    before = replay([MISS]*7, events, impaired=True)
    assert before.c["waiting"] == 1 and before.c["unpolled"] == 0  # No dispatch at cutoff.
    r = replay([MISS]*7, events + [Event(14, 1)], impaired=True)
    assert r.c["missed"] == 2 and r.c["lost"] == r.c["unpolled"] == 1
    assert r.c["answered"] == 5 and r.c["ticks"] == 42 and r.c["trees"] == 56
    assert max(r.samples["poll_delay"]) == 2.5


def test_reserve_before_dispatch_refund_after_poll_and_charge_cutoff():
    calls = [MISS, replace(MISS, ticks=0, trees=0)]
    events = [offer(0), Event(1, 1), offer(1, 1.1), Event(1.2, 1)]
    cheap = replay(calls, events, cap=RESERVE+6)
    assert cheap.started == [0, 1] and cheap.c["unpolled"] == cheap.c["no_search"] == 1
    small = replay(calls, events, cap=RESERVE+5)
    assert small.started == [0] and small.c["ticks"] == 6 and small.c["budget"] == 1
    with pytest.raises(ValueError, match="invalid cost"):
        replay([replace(MISS, ticks=RESERVE+1)], [offer(0), Event(1, 1)])


def test_cpu_matching_cannot_skip_partial_work_to_credit_later_jobs():
    events = [offer(0), Event(1, 1), offer(1, 1.5), Event(2, 1), Event(3, 2)]
    runs = {a: [replay([replace(MISS, ticks=t), HIT], events)] for a, t in zip(ARMS, (2, 3, 5))}
    m = matched_prefix(runs)
    assert m == {"mean_cpu_s": 10/64, "mean_locked": {"fifo": 1, "fresh": 0, "random": 0}}
    assert runs["random"][0].credit_at(4) == 0
    runs["fresh"][0].c["ticks"] += 1
    with pytest.raises(ValueError, match="ledger"):
        runs["fresh"][0].finish()


def test_faster_service_alone_cannot_win_with_fewer_or_costlier_passes():
    result = {arm: {"locked_per_cpu_s": .5} for arm in ARMS}
    result.update(wait_reduction=.25, against_fifo={"mean_delta": 0}, against_random={"mean_delta": 0})
    assert passes_screen(result)
    assert not passes_screen(dict(result, wait_reduction=.249))
    assert not passes_screen(dict(result, against_random={"mean_delta": -.01}))
    assert not passes_screen(dict(result, fifo={"locked_per_cpu_s": .501}))
    assert not passes_screen(dict(result, random={"locked_per_cpu_s": .501}))


def test_duplicate_time_and_action_guards():
    with pytest.raises(ValueError, match="Duplicate"):
        replay([MISS], [offer(0), offer(0), Event(1, 1)])
    with pytest.raises(ValueError, match="reversed"):
        replay([MISS], [offer(0, 1), Event(0, 2)])
    with pytest.raises(ValueError, match="Unbound"):
        replay([replace(HIT, winner=0)], [offer(0), Event(1, 1)])


def test_archived_cost_tree_and_clock_validation():
    record = dict(time=.5, t0=3., t1=3.5, cpu_s=.125, host_s=.125, python_s=0,
                  jobs=12, gate="confirmed", action=1)
    assert shadow.service(record, 2) == HIT
    for bad in (dict(jobs=10), dict(t1=4.), dict(cpu_s=.12, host_s=.12), dict(python_s=.5)):
        with pytest.raises(ValueError):
            shadow.service(dict(record, **bad), 2)


def test_historical_veto_checks_both_comparators_and_never_certifies_safety():
    def fight(hp=1, used=0):
        return dict(complete=True, dead=hp == 0, hp=hp, used=used)

    pairs = [dict(original=fight(), proposed=fight(2), current=fight()) for _ in range(16)]
    assert shadow.fight_veto(pairs, "current") == "no_veto_seen"
    pairs[0]["current"] = fight(22)
    assert shadow.fight_veto(pairs, "current") == "hp"
    pairs[0]["current"] = fight()
    pairs[0]["proposed"] = fight(2, 1)
    assert shadow.fight_veto(pairs, "current") == "potions"
    pairs[0]["proposed"] = fight(0)
    assert shadow.fight_veto(pairs, "current") == "death"
    pairs[0]["current"]["censored"] = True
    with pytest.raises(ValueError):
        shadow.fight_veto(pairs, "current")


@pytest.mark.parametrize("event", ["subprocess.Popen", "os.spawn", "os.system", "socket.connect"])
def test_worker_guard(event):
    with pytest.raises(RuntimeError):
        shadow.no_workers(event, ())
