"""Small, engine-free EI-02 safety, delivery and CPU policy checks."""

from concurrent.futures import Future, wait
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from expert_bridge import Bridge, owners
from expert_bridge_shadow import CASES, VERSION, FixtureTeacher, drain, fixture, probe, replay
from expert_bridge_teacher import PimcTeacher, harm, panels
from expert_search import budget
from expert_stream import MAX_LABEL_AGE, MAX_QUEUE_AGE, canonical, publish
import pimc_v2 as pimc


CASES_DATA = json.loads(CASES.read_bytes())


@pytest.fixture
def teacher():
    return FixtureTeacher(deepcopy(CASES_DATA))


def submit(bridge, index=0, **changes):
    teacher = bridge.teacher
    job, row, case = list(teacher.inputs.values())[index]
    return bridge.offer(dict(job, **changes), row, case["ema"], row[2], generation=VERSION)


def tick(bridge, current, generation=VERSION):
    assert wait([bridge.future], timeout=5).done
    return bridge.take(generation, current)


def test_fixture_accounting_deduplicates_cost_and_keeps_shadow_private(teacher, monkeypatch):
    monkeypatch.setattr("expert_bridge.perf_counter", lambda: 10.)
    data, items = replay(teacher)
    assert items == [] and data["pending"] == 0
    counts = data["counts"]
    assert counts["usable"] == 2 and "emitted" not in counts
    assert counts["review_trees"] == counts["search_trees"] == 112
    assert data["usable_per_100_trees"] == pytest.approx(200 / 224)
    assert data["offers"]["received"] == counts["offered"] == 9
    for reason in ("usable_disagreement", "usable_uncertain", "harm_death", "harm_potions", "filtered",
                   "drift", "already_top", "third_wins", "reversed"):
        assert counts[reason] == 1
    control, _ = replay(teacher, selector="all")
    assert control["counts"]["usable"] == 2 and control["charged_trees"] == 254
    assert control["counts"]["deep_rejected"] == 1
    again, _ = replay(teacher)
    assert data == again
    fresh, items = replay(teacher, scheduling="fresh")
    assert not items and fresh == dict(data, scheduling="fresh")
    assert fresh["usable_per_offer"] == 2/9 and fresh["usable_per_proposal"] == 2/7
    encoded = canonical(data)
    assert all(s.encode() not in encoded for s in teacher.train)
    assert not any(key in encoded for key in (b'"save"', b'"worlds"', b'"actions"', b'"hp"', b'"prefix"'))


def test_off_never_reads_or_starts_a_worker():
    with Bridge() as bridge:
        assert not bridge.ingest(None, 0, None)
        assert not bridge.offer(None, None, None, None, generation=0)
        assert bridge.take(0, None) == [] and bridge.pool is None
        assert bridge.report()["usable_per_100_trees"] is None
    with pytest.raises(ValueError, match="synthetic"):
        Bridge(object(), mode="probe")


def test_original_vs_current_is_decided_after_proposal_and_rechecked(teacher):
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        assert submit(bridge, 1)
        # Disagreement arose after dispatch. The new comparison must include action 2.
        current = lambda _: np.log([.33, .30, .37])
        assert tick(bridge, current) == []
        assert bridge.active.checked == 2
        item, = tick(bridge, current)
        assert len(item) == 4 and item[2] == (1, 2)
        assert item[3] == pytest.approx(.08 - .01)  # Weakest margin is against action 2.
        assert bridge.spent == 14 + 24 and bridge.counts["emitted"] == 1
        assert bridge.take(VERSION, current) == []
        assert not submit(bridge, 1)
        assert not submit(bridge, 1, digest="f" * 64)
        assert not submit(bridge, 2, digest=list(teacher.inputs)[1])
        assert bridge.counts["duplicate"] == 3


@pytest.mark.parametrize(("updated", "reason"), [
    ([.42, .32, .26], "changed_top"), ([.20, .50, .30], "already_top"),
    ([.10, .03, .87], "drift"), ([np.nan, 0, 0], "invalid_student"), ([.6, .4], "invalid_student"),
])
def test_final_student_vetoes(teacher, updated, reason):
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        assert submit(bridge)
        assert tick(bridge, lambda row: row[2]) == []
        assert tick(bridge, lambda _: np.log(updated) if min(updated) > 0 else updated) == []
        assert bridge.counts[reason] == 1 and not bridge.counts["usable"]


def test_pair_that_already_moved_one_nat_is_suppressed():
    teacher = FixtureTeacher([dict(CASES_DATA[0], ema=[.80, .02, .18], student=[.70, .10, .20])])
    with Bridge(teacher, mode="probe", train=teacher.train, selector="all") as bridge:
        assert submit(bridge)
        assert drain(bridge, VERSION, lambda row: row[2]) == []
        assert bridge.counts["satisfied"] == 1 and bridge.spent == 14


def test_bounded_queue_does_not_wait_and_expires_before_dispatch(teacher):
    entered, release = Event(), Event()
    propose = teacher.propose

    def blocked(job):
        entered.set()
        assert release.wait(5)
        return propose(job)

    teacher.propose = blocked
    with Bridge(teacher, mode="shadow", train=teacher.train, capacity=2) as bridge:
        try:
            assert submit(bridge) and entered.wait(5)
            assert bridge.take(VERSION, None) == []
            assert submit(bridge, 1) and not submit(bridge, 2)
            assert bridge.counts["full"] == 1
        finally:
            release.set()
        assert drain(bridge, VERSION + MAX_QUEUE_AGE + 1, lambda row: row[2]) == []
        assert bridge.counts["expired"] == bridge.counts["usable"] == 1
        assert bridge.spent == 38


def test_priority_is_shadow_only_and_capacity_one_protects_active(teacher):
    for mode in ("off", "probe"):
        with pytest.raises(ValueError):
            Bridge(teacher, mode=mode, train=teacher.train, scheduling="fresh")
    with Bridge(teacher, mode="shadow", train=teacher.train, scheduling="fresh", capacity=1) as bridge:
        assert submit(bridge, 1)
        assert not submit(bridge, 0)
        assert not drain(bridge, VERSION, lambda row: row[2])
        assert bridge.report()["peak"] == bridge.counts["full"] == 1
        assert bridge.spent == 30


def test_priority_displaces_only_waiting_jobs_and_measures_actual_delivery(teacher, monkeypatch):
    now = [100.]
    monkeypatch.setattr("expert_bridge.perf_counter", lambda: now[0])

    def offer(i, gen):
        job, row, case = list(teacher.inputs.values())[i]
        return bridge.offer(dict(job, generation=gen), row, case["ema"], row[2], generation=gen)

    with Bridge(teacher, mode="shadow", train=teacher.train, scheduling="fresh", capacity=3) as bridge:
        assert offer(8, VERSION)  # Active reversal.
        assert offer(5, VERSION) and offer(1, VERSION)  # High drift, then uncertain.
        assert offer(2, VERSION)  # Disagreement displaces high drift.
        assert not offer(5, VERSION) and bridge.counts["duplicate"] == 1
        now[0] += 3
        assert offer(0, VERSION + 1)  # Newest first.
        assert bridge.counts["replaced"] == 2 and bridge.report()["peak"] == 3
        now[0] += 4
        assert not tick(bridge, None, VERSION + 2)
        assert bridge.active.job["generation"] == VERSION + 1
        now[0] += 7
        assert not tick(bridge, lambda row: row[2], VERSION + 3)
        now[0] += 5
        assert not tick(bridge, lambda row: row[2], VERSION + 4)
        report = bridge.report()
        assert report["pending"] == 0 and bridge.counts["expired"] == 1
        assert bridge.counts["dispatched"] == 2 and report["usable_per_proposal"] == 1
        metrics = report["metrics"]
        assert metrics["wait_seconds"] == dict(n=2, mean=2., maximum=4.)
        assert metrics["wait_generations"]["maximum"] == 1
        assert metrics["usable_source_age"]["mean"] == 3
        assert metrics["usable_teacher_age"]["mean"] == 4
        assert metrics["usable_seconds"]["mean"] == 16.
        assert metrics["usable_tv"]["mean"] == pytest.approx(.11)
        assert report["max_age"] == 4 and "emitted" not in bridge.counts


def test_failed_answer_advances_queue_and_unpolled_review_is_charged(teacher):
    first = next(iter(teacher.inputs))
    propose = teacher.propose

    def broken(job):
        if job["digest"] == first:
            raise TimeoutError("private")
        return propose(job)

    teacher.propose = broken
    with Bridge(teacher, mode="shadow", train=teacher.train, scheduling="fresh") as bridge:
        assert submit(bridge, 0) and submit(bridge, 2) and submit(bridge, 1)
        assert not tick(bridge, None) and bridge.counts["failed"] == 1
        assert not tick(bridge, lambda row: row[2])
    assert bridge.counts["unpolled"] == bridge.counts["abandoned"] == 1
    assert bridge.spent == 16 + 14 + 24 and not bridge.report()["pending"]
    assert bridge.report()["usable_per_proposal"] == 0 and "private" not in repr(bridge.report())


def test_fresh_measures_poll_delay_and_never_uses_late_review(teacher, monkeypatch):
    now = [0.]
    monkeypatch.setattr("expert_bridge.perf_counter", lambda: now[0])
    with Bridge(teacher, mode="shadow", train=teacher.train, scheduling="fresh") as bridge:
        assert submit(bridge)
        assert wait([bridge.future], timeout=5).done
        now[0] = 4.
        assert not tick(bridge, lambda row: row[2])
        assert wait([bridge.future], timeout=5).done
        now[0] = 350.
        assert not tick(bridge, None, VERSION + MAX_LABEL_AGE + 1)
        data = bridge.report()
        assert data["metrics"]["proposal_finished_to_poll_seconds"]["mean"] == 4.
        assert data["metrics"]["review_finished_to_poll_seconds"]["mean"] == 346.
        assert data["metrics"]["review_source_age"]["mean"] == MAX_LABEL_AGE + 1
        assert data["counts"]["stale"] == 1 and data["usable_per_offer"] == 0
        assert "usable_tv" not in data["metrics"]


@pytest.mark.parametrize(("limit", "cost", "reason"), [
    (0, 0, "budget"), (37, 14, "review_budget"), (38, 38, "usable"),
])
def test_no_overdraft(teacher, limit, cost, reason):
    with Bridge(teacher, mode="shadow", train=teacher.train, trees=limit) as bridge:
        submit(bridge)
        assert drain(bridge, VERSION, lambda row: row[2]) == []
        assert bridge.spent == cost and bridge.counts[reason] == 1


@pytest.mark.parametrize("when", ["before", "after"])
def test_ttl_checked_at_both_async_boundaries(teacher, when):
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        assert not submit(bridge, generation=VERSION + 1)
        assert not submit(bridge, generation=VERSION - MAX_QUEUE_AGE - 1)
        assert submit(bridge)
        if when == "after":
            assert not tick(bridge, lambda row: row[2])
        assert tick(bridge, None, VERSION + MAX_LABEL_AGE + 1) == []
        assert bridge.counts["future"] == bridge.counts["stale"] == bridge.counts["expired"] == 1
        assert bridge.spent == (14 if when == "before" else 38)


def test_split_is_bound_to_the_actual_save_and_bad_wire_skipped(teacher, tmp_path):
    with pytest.raises(ValueError):
        owners(teacher.train, [teacher.train[1]])
    for namespace in ("TIME1129_EVAL", "PPO1129_EVAL", "PPO1129_VALIDATION"):
        with pytest.raises(ValueError):
            owners([namespace + "_0000001"], [])
    with Bridge(teacher, mode="shadow", train=teacher.train[:1], excluded=teacher.train[1:]) as bridge:
        assert not submit(bridge, 1, seed=teacher.train[0])
        assert not submit(bridge, save="private invalid")
        assert not submit(bridge, row_digest="0" * 64)
        assert not submit(bridge, actions=[["end_turn", {}]] * 3)
        (tmp_path / "offer-01.z").write_bytes(b"bad")
        assert not bridge.ingest(tmp_path, VERSION, None)
        assert bridge.offers.counts["invalid"] == 1 and bridge.spent == 0
        assert bridge.counts["split"] == bridge.counts["invalid_offer"] == 1
        assert bridge.counts["binding"] == 2


@pytest.mark.parametrize("damage", ["leak", "sha", "row", "order", "evidence", "root", "ema", "throw"])
def test_corrupt_target_fails_closed_without_exposing_private_details(teacher, damage):
    propose = teacher.propose

    def corrupt(job):
        stats, target = propose(job)
        if damage == "leak":
            target["evidence"]["save"] = job["save"]
        elif damage == "sha":
            target["teacher_sha"] = "b" * 64
        elif damage == "row":
            target["board"] = "AA=="
        elif damage == "order":
            target["choices"].reverse()
        elif damage == "evidence":
            target["evidence"]["worlds"][0] = float("nan")
        elif damage == "root":
            target["digest"] = "c" * 64
        elif damage == "ema":
            target["probabilities"] = [.50, .30, .20]
        else:
            raise TimeoutError("PRIVATE")
        return stats, target

    teacher.propose = corrupt
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        assert submit(bridge)
        assert not drain(bridge, VERSION, None)
        assert bridge.counts["failed"] == 1 and bridge.spent == 16
        assert "PRIVATE" not in json.dumps(bridge.report())


@pytest.mark.parametrize(("issue", "reason"), [
    ("missing", "failed"), ("censored", "failed"), ("invalid", "failed"),
    ("hp", "harm_hp"), ("tie", "no_benefit"),
])
def test_incomplete_or_unhelpful_checks_never_reach_student(teacher, issue, reason):
    compare = teacher.compare

    def altered(*args):
        scores, games = compare(*args)
        if issue == "missing":
            scores.popitem()
        elif issue == "censored":
            next(iter(games.values()))["censored"] = True
        elif issue == "invalid":
            next(iter(games.values()))["dead"] = True
        else:
            for (a, _), game in games.items():
                if a == 1:
                    game["hp"] = 20 if issue == "hp" else 21
        return scores, games

    teacher.compare = altered
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        assert submit(bridge)
        assert drain(bridge, VERSION, lambda row: row[2]) == []
        assert bridge.counts[reason] == 1 and bridge.spent == 38


def test_collision_and_archived_vantom_loss(monkeypatch):
    deep, fight = panels("example")
    assert set(deep).isdisjoint(fight)
    monkeypatch.setattr(pimc, "world_seed", lambda *_: 1)
    with pytest.raises(ValueError, match="Overlapping"):
        panels("example")
    path = Path(__file__).resolve().parents[3] / "docs/evidence/pimc-horizon-v19328-69.json"
    archived = json.loads(path.read_bytes())
    for arm in ("top", "student"):
        data = archived["winner_vs"][str(archived["settings"][arm])]
        assert data["survival"]["negative"] == 9
        assert harm(data["survival"]["negative"], data["hp"]["mean"], data["potions"]["mean"]) == "death"


def test_current_callback_and_pair_receive_only_retained_public_values(teacher):
    observed = []
    job, row, case = next(iter(teacher.inputs.values()))
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        question = dict(job, prefix=["PRIVATE"], observation={"hidden": "PRIVATE"})
        assert bridge.offer(question, row, case["ema"], row[2], generation=VERSION)
        question["save"] = "changed after enqueue"

        def current(public):
            observed.append(public)
            assert len(public) == 3 and not public[2].flags.writeable
            return public[2]

        item, = drain(bridge, VERSION, current)
        assert len(observed) == 2 and all(r is item[0] for r in observed)
        assert item[0][0] == row[0] and list(item[0][1]) == row[1]
        np.testing.assert_array_equal(item[1], np.asarray(case["ema"], np.float32))
        assert item[2] == (1, 2) and item[3] > 0
        assert "PRIVATE" not in repr(item) + repr(bridge.report())


def test_legal_mask_and_frozen_ema_version_are_pinned(teacher):
    job, row, case = next(iter(teacher.inputs.values()))
    with Bridge(teacher, mode="probe", train=teacher.train) as bridge:
        assert not bridge.offer(job, row, case["ema"], [-1e6, -.2, -.3], generation=VERSION)
        assert bridge.counts["invalid_offer"] == 1
        assert submit(bridge)
        assert not tick(bridge, lambda public: public[2])
        teacher.sha = "b" * 64
        assert not tick(bridge, lambda public: public[2])
        assert bridge.counts["foreign"] == 1 and not bridge.counts["usable"]


def test_pimc_adapter_uses_actual_search_restore_checks_and_separate_worlds(tmp_path, monkeypatch):
    """Stub the host and evaluator, keep bind, teach, search, drive, Panel and finish."""
    seed, job, row = fixture(CASES_DATA[0])
    actions = [SimpleNamespace(kind=k, args=v) for k, v in job["actions"]]
    obs = dict(context=dict(act=1, room_type="Monster"), player=dict(hp=30),
               pile_order="unordered", draw_pile_count=0, draw_pile=[])
    job.update(relics=[], prefix=[], observation=obs, episode=dict(bosses=[]), memory={},
               digest=sha256(canonical([obs, job["actions"], {}])).hexdigest())
    game = SimpleNamespace(phase="combat_play", _game=SimpleNamespace(history=[]),
                           progress=lambda: (1, 0, "Monster", False, False),
                           features=lambda include_teacher: (None, row))

    def install(game, observation, memory):
        game._public_input = game._state = observation
        game._pending = None, actions
        game.phase = "combat_play"

    monkeypatch.setattr(pimc, "install", install)
    monkeypatch.setattr("expert_bridge_teacher.memory_pressure", lambda _: None)
    monkeypatch.setitem(sys.modules, "numeric", SimpleNamespace(public_board=lambda state: state, candidate=None))
    monkeypatch.setitem(sys.modules, "rollout", SimpleNamespace(MELTED_TURN_RELICS=(), PATCH_RUNTIME=None,
                                                               snapshot_memory=lambda game: {}))
    ema = np.array(CASES_DATA[0]["ema"])
    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(
        Episode=lambda *_: SimpleNamespace(), MAX_EPISODE=3000, combat_active=lambda _: False,
        distribution=lambda logits: np.exp(logits)))
    calls = []

    def rollout(root, action, world, settings, *args, **kwargs):
        calls.append((settings.rollout_turns, action, world))
        game.phase = "card_reward"
        game._state = dict(player=dict(hp=22 + int(action == 1)))
        yield from ()
        return float(action == 1)

    class Inline:
        def submit(self, func, *args):
            task = Future()
            task.set_result(func(*args))
            return task

    lane = SimpleNamespace(game=game, rollout=rollout)
    checkpoint = tmp_path / "synthetic"
    checkpoint.write_bytes(b"fixture")
    inference = SimpleNamespace(run=lambda _: [(np.log(ema), 0., 0.)], batch_size=1)
    worker = SimpleNamespace(budget=budget(), directory=tmp_path, priority="below_normal", checkpoint=checkpoint,
                             profile=pimc.Profile(), lane_processes=1, lanes=[lane], search_lanes=lambda: [lane],
                             executor=Inline(), inference=inference, close_lanes=lambda: None)
    teacher = PimcTeacher(worker, VERSION, sha256(b"fixture").hexdigest())
    with Bridge(teacher, mode="shadow", train=[seed]) as bridge:
        publish(tmp_path / "offer-00.z", job)
        assert bridge.ingest(tmp_path, VERSION, lambda key: (row, ema, row[2]))
        assert not drain(bridge, VERSION, lambda current: current[2])
        assert bridge.counts["usable"] == 1 and len(calls) == bridge.spent == 38
        assert len({world for _, _, world in calls}) == 14
        assert {a for depth, a, _ in calls if depth == 100} == {0, 1, 2}
    worker.inference = None
    with pytest.raises(RuntimeError, match="unavailable"):
        teacher.propose(job)


def test_cpu_policy_step_control_parity_and_effect(teacher):
    pytest.importorskip("torch")
    result = probe(teacher)
    assert result["control_equal"] == {"off": True, "shadow": True}
    assert result["first_pair"] == [1, 2] and result["gap_gain_vs_control"] > 0
    assert result["counts"]["emitted"] == 2
