"""Public input, provenance and paired-holdout contracts. No running host needed."""

import base64
import json
from random import getstate
import sys
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from expert_learning import Inbox, MAX_PER_UPDATE, REFRESH, USES, eligible_version
from expert_search import budget, confirm, search_observation
from expert_service import Offers, Session, enable_at_boundary, protocol
from expert_stream import (
    FORMAT, MAX_LABEL_AGE, Offer, canonical, checkpoint_body, decode_target, encode_target, publish,
    read_slot, room_prefix, row_digest,
)
import pimc_v2 as pimc
from policy_pilot import MAIN, digest, read, write


SHA = "a" * 64


def test_schedules_share_rollouts_and_reserve_fresh_confirmation_worlds():
    from expert_budget import proposals, verify, SCHEDULES
    from pimc_budget_probe import Panel

    class Fake(Panel):
        def simulate(self, jobs, cfg):
            self.batches.append(jobs)
            return [dict(score=[1, 0, .9, .8][a], steps=a+1) for a, _ in jobs]

    for stage in ("other", "act3_boss2"):
        root = SimpleNamespace(row=[None, None, [0.]*4], digest="root", stage=stage)
        panel = Fake(SimpleNamespace(budget=budget()), root)
        panel.batches = []
        plans = proposals(panel, [.4, .45, .1, .05], 1)
        assert set(plans) == set(SCHEDULES)
        before = {s for jobs in panel.batches for _, s in jobs}
        assert len(before) == (2 if stage == "act3_boss2" else 4)
        assert all(r["action"] == 1 for r in plans.values())
        verify(panel, plans, 1)
        held = {s for _, s in panel.batches[-1]}
        assert len(held) == 4 and held.isdisjoint(before)
        assert len(panel.batches[-1]) == 8  # a single locked pair across four plans
        assert all(r["reason"] == "confirmed" and r["action"] == 0 for r in plans.values())
        assert plans["standard"]["jobs"] == 16
        assert plans["short"]["jobs"] == (16 if stage == "act3_boss2" else 12)


def test_teacher_budget_clusters_both_questions_from_the_same_run():
    from expert_budget_report import clustered, contrast
    row = dict(outcomes={"0": [dict(dead=True, hp=0, used=0)], "1": [dict(dead=False, hp=4, used=1)]})
    a = contrast(row, 0, 1, 1)
    b = contrast(row, 1, 0, 1)
    z = contrast({}, 0, 0, 1)
    out = clustered([dict(a, owner=7), dict(b, owner=7), dict(z, owner=9)], 1, samples=400)
    assert out["owners"] == 2 and out["roots"] == 3
    assert out["survival"]["bootstrap95"] == out["hp"]["bootstrap95"] == [0, 0]
    with pytest.raises(ValueError, match="holdout"):
        contrast(row, 0, 1, 2)


def test_unresolved_combat_preserves_step_limit_and_retains_the_original_episode(monkeypatch):
    from dataclasses import make_dataclass
    import expert_budget
    from types import ModuleType
    actor = ModuleType("ppo_actor")
    actor.MAX_EPISODE = 3000
    monkeypatch.setitem(sys.modules, "ppo_actor", actor)
    calls = []

    def finish(lane, action, seed, root, horizon):
        calls.append((root.episode.steps, action, seed))
        yield from ()
        return dict(complete=root.episode.steps == 0, dead=False)

    monkeypatch.setattr(expert_budget, "finish", finish)
    root = make_dataclass("TestRoot", ["episode"])(SimpleNamespace(steps=2911))
    with pytest.raises(StopIteration) as done:
        next(expert_budget.complete_fight(None, 1, 42, root, SimpleNamespace(max_rollout_decisions=512)))
    assert done.value.value == dict(complete=True, censored=True, dead=False)
    assert calls == [(2911, 1, 42), (0, 1, 42)] and root.episode.steps == 2911
    root.episode.steps = 500
    with pytest.raises(ValueError, match="before the episode cap"):
        next(expert_budget.complete_fight(None, 1, 42, root, SimpleNamespace(max_rollout_decisions=512)))


@pytest.mark.parametrize("top", [None, 0, 1, 2])
def test_current_policy_can_choose_a_third_move_on_matched_worlds(top):
    from expert_outcomes import compare_actions
    from expert_freshness import contrasts

    def simulate(jobs):
        assert len(jobs) == len(set(jobs)) == (6 if top == 2 else 4)
        return [dict(complete=True, dead=False, hp=seed+a, potions=1, used=0, win=False)
                for a, seed in jobs]

    pairs = compare_actions((1, 0), top, [21, 22], simulate)
    assert contrasts(8, pairs, "original")["hp"] == 2
    if top is None:
        assert "current" not in pairs[0]
    else:
        assert contrasts(8, pairs, "current")["hp"] == 2 * (1 - top)
    with pytest.raises(ValueError, match="incomplete"):
        compare_actions((1, 0), top, [21, 22], lambda jobs: [dict(complete=False) for _ in jobs])


def evidence(differences=(.05,) * 4):
    return confirm([dict(candidates=[0, 1, 2], world_indices=[0, 1], extra_turns=0,
                         paired_deltas={1: [.03, .04], 2: [.01, .01]}),
                    dict(candidates=[1, 0], world_indices=[2, 3, 4, 5], extra_turns=0,
                         paired_deltas={1: differences})], 0, .005)


def label(generation=10, marker=b"one"):
    row = (b"\x01" + marker, [b"strike", b"defend", b"end"], np.array([1., 1., -1.], "f"))
    job = dict(generation=generation, row_digest=row_digest(row), digest="b" * 64,
               prefix=["SECRET"], seed="SECRET", save="SECRET", episode={"hidden": "SECRET"})
    return encode_target(job, row, [.55, .4, .05], dict(evidence(), extra="SECRET"), generation, SHA)


def test_separate_proposal_and_confirmation():
    # A runner-up passing confirmation must not replace the frozen challenger.
    def score(jobs, extra_turns):
        first = {pimc.world_seed("S13-feedback-1", "frozen", i) for i in [0, 1]}
        return [([0., .09, .08, .03] if world in first else [0., -.1, .9, .06])[a] for a, world in jobs]

    _, _, rounds, _ = pimc.sequential_halving([0, 1, 2, 3], budget(), "frozen", score, baseline=0)
    pair = confirm(rounds, 0, .005)
    assert (pair["winner"], pair["reason"]) == (1, "reversed")
    rounds[1]["world_indices"][0] = 1
    with pytest.raises(ValueError):
        confirm(rounds, 0, .005)
    assert evidence([.05, .05, -.2, .15])["reason"] == "weak"


@pytest.mark.parametrize("lead,expected,trees", [(0., "screen", 6), (.01, "confirmed", 14)])
def test_pruned_search_only_confirms_the_frozen_positive_pair(monkeypatch, lead, expected, trees):
    import expert_search as search
    probs = np.array([.6, .3, .1])
    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(distribution=lambda x: probs))
    row = (b"\x01", [b"a", b"b", b"c"], np.zeros(3))
    root = SimpleNamespace(row=row, digest="root", stage="act1",
                           observation={"context": {"act": 1, "room_type": "Monster"}})
    worker = SimpleNamespace(inference=SimpleNamespace(run=lambda rows: [(probs, .5, None)]),
                             budget=budget(), lanes=[SimpleNamespace(game=None)], search_lanes=lambda: [],
                             executor=None, profile=None)
    calls = []

    def first(root, p, value, settings, *args, baseline):
        assert baseline == 0 and settings.halving_schedule == ((4, 2),)
        return None, None, [dict(world_indices=[0, 1], extra_turns=0, candidates=[0, 1, 2],
                                 paired_deltas={1: [lead] * 2, 2: [-.01] * 2})], None

    def paired(worker, root, winner, baseline, indices):
        calls.append((winner, baseline, list(indices)))
        return [.06] * len(indices)

    monkeypatch.setattr(search, "bind", lambda *args: root)
    monkeypatch.setattr(search, "paired_worlds", paired)
    monkeypatch.setattr(pimc, "eligible", lambda *args: True)
    monkeypatch.setattr(pimc, "search", first)
    job = dict(generation=10, row_digest=row_digest(row), digest="b" * 64)
    result, target = search.teach(worker, job, 10, SHA, prune=True, verify=True)
    assert (result["reason"], result["trees"]) == (expected, trees)
    if lead == 0.:
        assert target is None and not calls
    else:
        assert calls == [(1, 0, [2, 3, 4, 5]), (1, 0, [6, 7, 8, 9])]
        assert decode_target(target)[2] == (1, 0) and "unseen" not in target["evidence"]
    assert worker.budget.halving_schedule == ((4, 2), (2, 4))


def test_public_pair_roundtrip():
    data = label()
    assert b"SECRET" not in canonical(data)
    row, probs, pair, margin = decode_target(data)
    assert row_digest(row) == data["row_digest"] and pair == (1, 0)
    assert margin == .05 and np.allclose(probs, [.55, .4, .05])
    assert len(row) == 3
    state = dict(player=dict(hp=31, schema12_enemy_hp_loss=5, schema12_end_combat_hp=31))
    assert search_observation(state)["player"] == {"hp": 31}
    assert len(state["player"]) == 3


@pytest.mark.parametrize("change", [
    lambda d: d["choices"].reverse(), lambda d: d["prior"].reverse(),
    lambda d: d["evidence"].update(winner=0), lambda d: d["evidence"].update(baseline=2),
    lambda d: d["evidence"].update(winner=-1), lambda d: d["evidence"].update(winner=1.),
    lambda d: d["evidence"].update(gain=.2), lambda d: d["evidence"].update(worlds=[.05] * 2),
    lambda d: d["evidence"].update(screen=0.), lambda d: d["evidence"].update(margin=float("nan")),
    lambda d: d["evidence"].update(reason="weak"), lambda d: d.update(probabilities=[.45, .55, 0.]),
    lambda d: d.update(probabilities=[1., 0., 0.]), lambda d: d.update(probabilities=[.8, .2, .1]),
    lambda d: d.update(probabilities=[.55, float("nan"), .45]),
])
def test_corrupt_pair_rejected(change):
    data = label()
    change(data)
    with pytest.raises(ValueError):
        decode_target(data)


def test_room_prefix_never_crosses_another_map_or_reorders_commands():
    enter = dict(action="select_map_node", args=dict(row=2, col=4))
    combat = [enter, dict(action="choose_option"), dict(action="play_card")]
    save = dict(commands=combat[:2])
    assert room_prefix(save, [enter, *combat]) == combat
    with pytest.raises(ValueError):
        room_prefix(save, [*combat, enter])
    with pytest.raises(ValueError):
        room_prefix(save, [enter, *combat[:0:-1]])
    raw = json.dumps(dict(map="room"))
    encoded = base64.b64encode(zlib.compress(raw.encode("utf-8-sig")))
    body = checkpoint_body(dict(save=encoded, relics=[["RELIC.RING", "Active"]]))
    assert body == dict(Save=raw, Relics=[[dict(Id="RELIC.RING", Status=1)]])


def test_offer_has_private_randomness_and_excludes_replays(tmp_path):
    before = getstate()
    a, b = [Offer(tmp_path, 3, 4, 1024, 17) for _ in range(2)]
    assert (a.lane, a.start) == (b.lane, b.start) and getstate() == before
    enter = dict(action="select_map_node")
    ep = SimpleNamespace(replayed=True, replay_candidate={"game": dict(continue_save="", commands=[enter])})
    game = SimpleNamespace(phase="combat_play", _game=SimpleNamespace(history=[enter]))
    a.observe(a.lane, a.start, game, (b"\x01", [1, 2]), ep)
    assert a.status == "none" and not a.path.exists()


def test_bounded_latest_per_actor_and_no_duplicate_delivery(tmp_path):
    q = Offers()
    for i, g in enumerate((5, 11, 10)):
        publish(tmp_path / f"offer-{i:02d}.z", dict(format=FORMAT, generation=g, digest=str(i)))
    assert q.next(tmp_path, 10)["generation"] == 10
    assert q.counts["expired"] == 1 and q.next(tmp_path, 10) is None
    publish(tmp_path / "offer-01.z", dict(format=FORMAT, generation=12, digest="updated"))
    assert q.next(tmp_path, 12)["digest"] == "updated"
    assert q.counts["superseded"] == 1 and q.next(tmp_path, 12) is None


def test_inbox_rejects_stale_unknown_or_corrupted_targets(tmp_path):
    data = label()
    sha = {"10": SHA}
    assert eligible_version(data, sha, 9) == "future"
    assert eligible_version(data, sha, 10 + MAX_LABEL_AGE) == "ready"
    assert eligible_version(data, sha, 11 + MAX_LABEL_AGE) == "stale"
    assert eligible_version(dict(data, generation=4), sha, 11) == "stale"
    assert eligible_version(data, {}, 10) == "foreign"
    assert eligible_version(dict(data, teacher_sha=None), {}, 10) == "foreign"
    write(tmp_path / "weights.json", dict(versions=sha))
    q = Inbox(tmp_path)
    for i in range(2):
        publish(tmp_path / f"target-{i:02d}.z", data)
    (tmp_path / "target-02.z").write_bytes(b"partial")
    assert not q.take(9)
    assert len(q.take(10)) == 1 and q.counts["duplicate"] == 1
    assert all(len(q.take(g)) == 1 for g in range(11, 10 + USES))
    assert not q.take(10 + USES)
    publish(tmp_path / "target-00.z", label(marker=b"second"))
    assert q.take(15, shadow=True) == [] and q.counts["accepted"] == 1
    assert q.take(10 + MAX_LABEL_AGE + 1) == []
    assert not q.pending and not q.last


def test_no_worker_can_attach_to_main():
    with pytest.raises(ValueError):
        protocol(MAIN, "train", schema=13, gamma=1., save_backed=True, act_list="seeded", options={})
    with pytest.raises(ValueError):
        with Session(MAIN, {}, 0):
            pytest.fail("entered active folder")


def test_inbox_caps_batches_and_consumes_shadow_rows(tmp_path):
    write(tmp_path / "weights.json", dict(versions={"10": SHA}))
    count = MAX_PER_UPDATE + 2
    for i in range(count):
        publish(tmp_path / f"target-{i:02d}.z", label(marker=str(i).encode()))
    q = Inbox(tmp_path)
    assert not q.take(10, shadow=True) and q.counts["accepted"] == count
    assert sum(uses for _, uses in q.pending.values()) == MAX_PER_UPDATE
    assert len(q.take(11)) == MAX_PER_UPDATE
    assert min(uses for _, uses in q.pending.values()) == 1
    assert not q.take(10 + MAX_LABEL_AGE + 1) and not q.pending


def test_slot_cannot_contain_a_second_stream_or_trailer(tmp_path):
    path = tmp_path / "slot.z"
    publish(path, label())
    with path.open("ab") as stream:
        stream.write(zlib.compress(b"{}"))
    with pytest.raises(ValueError):
        read_slot(path)


def test_session_owns_its_checkpoint_links_and_expires_old_weights(tmp_path, monkeypatch):
    import expert_service as service
    proc = SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0)
    monkeypatch.setattr(service.subprocess, "Popen", lambda *args, **kwargs: proc)
    with Session(tmp_path, {"mode": "train"}, 0) as session:
        for gen in range(MAX_LABEL_AGE + REFRESH + 1):
            source = tmp_path / f"v{gen:03d}.npz"
            source.write_bytes(str(gen).encode())
            session.advance(gen, source, digest(source))
            source.unlink()
            marker = read(session.path / "weights.json")
            anchor = gen - gen % REFRESH
            assert marker["generation"] == gen and marker["teacher"] == anchor
            assert (session.path / f"v{anchor:03d}.npz").read_bytes() == str(anchor).encode()
            assert len(list(session.path.glob("v*.npz"))) <= 2
        assert "0" not in marker["versions"]
    assert not session.path.exists() and read(tmp_path / "feedback-0.json")["io_errors"] == 0


@pytest.mark.parametrize("override", [dict(mode="on"), dict(schema=12), dict(gamma=.995),
                                      dict(save_backed=False), dict(act_list="default"),
                                      dict(options={"no_type_prior": True}), dict(options={"mode": "half"}),
                                      dict(options={"commit_smith": True, "map_context": True})])
def test_feedback_fails_closed_outside_compatible_experiment(tmp_path, override):
    cfg = dict(mode="train", schema=13, gamma=1., save_backed=True, act_list="seeded", options={})
    with pytest.raises(ValueError):
        protocol(tmp_path, **{**cfg, **override})


def test_combat_teacher_can_attach_to_an_existing_smith_pilot(tmp_path, monkeypatch):
    import settings
    host = tmp_path / "host"
    host.write_bytes(b"engine")
    (tmp_path / "schema13_actor.dll").write_bytes(b"actor")
    write(tmp_path / "runtime.json", {"pimc_map_odds": 1})
    monkeypatch.setattr(settings, "runtime_host", lambda path: host)
    cfg = dict(mode="shadow", schema=13, gamma=1., save_backed=True, act_list="seeded", runtime=tmp_path)
    teacher = protocol(tmp_path, options={"commit_smith": True}, **cfg)
    assert protocol(tmp_path, options={}, **cfg) == teacher
    original = dict(schema=13, commit_smith=True)
    monkeypatch.setenv("PUBLIC_PIMC_FEEDBACK_FROM", "32")
    assert enable_at_boundary(original, dict(original, pimc_feedback=teacher), 32)
    with pytest.raises(ValueError):
        enable_at_boundary(original, dict(schema=13, pimc_feedback=teacher), 32)


def test_attach_only_at_an_explicit_matching_boundary(monkeypatch):
    current = dict(schema=13, host="host", topology=[12, 2])
    train = dict(current, pimc_feedback=dict(mode="train"))
    shadow = dict(current, pimc_feedback=dict(mode="shadow"))
    monkeypatch.delenv("PUBLIC_PIMC_FEEDBACK_FROM", raising=False)
    assert not enable_at_boundary(current, train, 100)
    monkeypatch.setenv("PUBLIC_PIMC_FEEDBACK_FROM", "100")
    assert enable_at_boundary(current, train, 100)
    assert enable_at_boundary(current, shadow, 100)
    assert not enable_at_boundary(train, train, 120)
    for copied, expected, generation in (
        (current, train, 101), (current, dict(train, host="other"), 100),
        (train, shadow, 100), (shadow, train, 100), (current, train, 0)
    ):
        with pytest.raises(ValueError, match="only adds feedback"):
            enable_at_boundary(copied, expected, generation)


def test_teacher_reports_low_memory_even_before_first_job(tmp_path, monkeypatch):
    import expert_service as service
    import pimc_eval
    import psutil
    cfg = {"mode": "train", "runtime": str(tmp_path)}
    write(tmp_path / "config.json", cfg)
    write(tmp_path / "runtime.json", {"settled_combat": 1})
    monkeypatch.setenv("PUBLIC_PATCH_RUNTIME", str(tmp_path))
    monkeypatch.setattr(pimc_eval, "lower_priority", lambda: None)
    monkeypatch.setattr(service, "protocol", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=5 * 2**30))
    parent = iter((True, True, False))
    monkeypatch.setattr(psutil, "pid_exists", lambda _: next(parent))
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)
    service.serve(tmp_path, 42)
    stats = read(tmp_path / "stats.json")
    assert stats["memory_paused"] and stats["memory_pauses"] == 1
    assert stats["teacher"] is None and not stats.get("received")
