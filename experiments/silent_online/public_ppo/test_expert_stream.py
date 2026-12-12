"""Public input, provenance and paired-holdout contracts. No running host needed."""

import base64
import json
from pathlib import Path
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
    FORMAT, MAX_LABEL_AGE, Offer, UnsupportedCounter, canonical, checkpoint_body, decode_target, encode_target,
    owner_digest, publish, read_slot, room_prefix, row_digest, valid_relic,
)
import pimc_v2 as pimc
from policy_pilot import MAIN, digest, read, write


SHA = "a" * 64


def test_cadence_replays_overlapping_actors_without_waiting_for_a_search(tmp_path):
    from expert_cadence import counts, timeline
    fields = dict(unique=24576, shared_shards=6, horizon=1024)
    rows = [dict(fields, version=42, behavior_version=41, dispatch=5, barrier=13, learner_start=13, learner_end=19),
            dict(fields, version=43, behavior_version=42, dispatch=13, barrier=20, learner_start=20, learner_end=26)]
    events = timeline(rows, tmp_path)
    assert events == sorted(events)
    markers = [(t, key, g) for t, key, g, _ in events if key != "question"]
    assert markers == [(8, "read", 42), (14, "advance", 43), (15, "read", 43), (21, "advance", 44)]
    for version, start, stop in ((42, 0, 8), (43, 8, 15)):
        assert sorted(i for t, k, g, i in events if k == "question" and g == version and start <= t < stop) == list(range(6))
    with pytest.raises(ValueError):
        timeline([dict(rows[0], shared_shards=1)], tmp_path)
    result = counts([dict(accepted=2, pairs=2, max_age=1), dict(pairs=2, max_age=2, foreign=1)])
    assert result["accepted"] == 2 and result["uses"] == 4 and result["max_age"] == 2
    assert result["rejected"]["foreign"] == 1


def test_variant_search_preserves_copies_and_does_not_change_action_weights():
    from expert_budget import variant_order

    def play(i, target=0):
        return SimpleNamespace(kind="play_card", args={"card_index": i, "target_index": target})

    # Group only by visible properties. One cheaper copy remains distinct.
    public = dict(hand=[dict(index=slot, id=name, cost=cost) for slot, name, cost in
                        [(0, "C", 1), (1, "D", 1), (2, "D", 1), (3, "D", 0), (4, "E", 1)]],
                  player=dict(potions=[dict(index=2, id="P")]))
    actions = [play(0, i) for i in range(3)] + [play(1), play(2), play(3), play(4),
               SimpleNamespace(kind="use_potion", args=dict(potion_index=2))]
    probs = [.25, .24, .20, .061, .06, .08, .069, .04]
    raw = sorted(range(8), key=lambda k: -probs[k])
    root = SimpleNamespace(public=public, actions=actions)
    order = variant_order(root, probs, raw)
    assert order == [0, 3, 5, 6, 7, 1, 2, 4]
    assert raw == [0, 1, 2, 5, 6, 3, 4, 7]
    assert public["hand"][1]["index"] == 1
    assert actions[2].args["target_index"] == 2
    assert probs[2] == .20
    # Another variant may have the highest mass but the baseline stays first.
    assert variant_order(root, [.2, .01, .01, .19, .18, .16, .15, .10], [0, 3, 4, 5, 6, 7, 1, 2])[:2] == [0, 3]


@pytest.mark.parametrize("final", [True, False])
def test_variant_comparison_same_width_and_protected_last_boss(final):
    from expert_budget import proposals, verify, VARIANTS
    from expert_budget_report import verify as verify_results
    from pimc_budget_probe import Panel

    class Fake(Panel):
        def simulate(self, jobs, cfg):
            return [dict(score=float(a == 4), steps=2) for a, _ in jobs]

    public = dict(hand=[dict(index=0, id="A"), dict(index=1, id="B")], player={})
    actions = [SimpleNamespace(kind="play_card", args=dict(card_index=i // 4, target_index=i % 4))
               for i in range(8)]
    root = SimpleNamespace(row=[None, None, [0.]*8], digest="root", public=public, actions=actions,
                           stage="act3_boss2" if final else "other")
    panel = Fake(SimpleNamespace(budget=budget()), root)
    probs = [.45, .35, .1, .05, .02, .014, .009, .007]
    plans = proposals(panel, probs, 0, variants=True)
    verify(panel, plans, 0)
    assert set(plans) == set(VARIANTS)
    assert plans["short"]["action"] == 0
    assert plans["variants4"]["action"] == (0 if final else 4)
    if final:
        assert all(r == plans["standard"] for r in plans.values())
    else:
        assert plans["variants4"]["proposed"] == [0, 4, 1, 2]
    observed = dict(dead=False, hp=40, used=0, censored=False)
    row = dict(probabilities=probs, choices=plans, stage=root.stage, moves=8, top=0,
               outcomes={"4": [observed], "0": [observed]})
    verify_results(row, 1, VARIANTS)
    plans["variants4"]["proposed"] = [0, 1, 1, 2]
    with pytest.raises(ValueError):
        verify_results(row, 1, VARIANTS)


@pytest.mark.parametrize("final,short,deep", [
    (False, .1, -.1), (False, -.1, .1), (False, .1, .2), (False, -.1, -.2), (True, .1, -.1)
])
def test_confirmation_horizons_freeze_one_challenger_and_charge_only_reached_checks(final, short, deep):
    from expert_budget import DEPTHS, proposals, verify_depths
    from expert_budget_report import verify
    from pimc_budget_probe import Panel

    calls = []
    cfg = budget()
    root = SimpleNamespace(row=[None, None, [0.]*7], digest="frozen",
                           stage="act3_boss2" if final else "other")
    seeds = [pimc.world_seed(cfg.experiment_salt, root.digest, i) for i in range(6)]

    class Fake(Panel):
        def simulate(self, jobs, settings):
            depth = settings.rollout_turns
            calls.append((depth, jobs))
            return [dict(score=(.2 if s in seeds[:2] else short if depth == 2 else deep) if a == 1 else 0.,
                         steps=depth) for a, s in jobs]

    panel = Fake(SimpleNamespace(budget=cfg), root)
    probs = [.4, .25, .15, .1, .05, .03, .02]
    plans = proposals(panel, probs, 0, depths=True)
    verify_depths(panel, plans, 0)
    pairs = [(a, s) for s in seeds[2:] for a in (0, 1)]
    assert [c for c in calls if c[1] == pairs] == ([(2, pairs)] if final else [(2, pairs), (4, pairs)])
    observed = dict(dead=False, hp=40, used=0, censored=False)
    row = dict(probabilities=probs, choices=plans, stage=root.stage, moves=7, top=0,
               outcomes={"1": [observed], "0": [observed]})
    verify(row, 1, DEPTHS)
    if final:
        assert all(r == plans["standard"] for r in plans.values())
        assert plans["both"]["steps"] == 32
    else:
        assert plans["six"]["action"] == int(short > 0)
        assert plans["deep"]["action"] == int(deep > 0)
        assert plans["both"]["action"] == int(short > 0 and deep > 0)
        assert plans["both"]["steps"] == (60 if short > 0 else 28)
        plans["both"]["candidate"] = 2
        with pytest.raises(ValueError, match="horizon"):
            verify(row, 1, DEPTHS)


def test_late_continuations_are_paired_and_cannot_override_the_original_fight(monkeypatch):
    from types import ModuleType
    from expert_continuation import check_fight, summarize

    actor = ModuleType("ppo_actor")
    actor.combat_active = lambda g: g.phase == "combat_play"
    monkeypatch.setitem(sys.modules, "ppo_actor", actor)
    game = SimpleNamespace(phase="card_reward", _state=dict(player=dict(hp=11)),
                           _game=SimpleNamespace(history=[dict(action="use_potion")]))
    result = dict(dead=False, hp=11, used=1, decisions=1, censored=False)
    check_fight(game, result)
    for k in ("dead", "hp", "used", "decisions", "censored"):
        with pytest.raises(ValueError):
            check_fight(game, dict(result, **{k: 2}))
    game.phase = "combat_play"
    with pytest.raises(ValueError):
        check_fight(game, result)
    won = dict(win=True, steps=32, fight_end=23, floor=49, capped=False)
    capped = dict(win=False, steps=3000, fight_end=2996, floor=48, capped=True)
    rows = [{"0": won, "1": capped}, {"0": capped, "1": won}]
    assert summarize(rows, "0")["1"] == dict(wins=1, gained=1, lost=1, caps=1, floors=97, remaining=13)
    with pytest.raises(ValueError):
        summarize(rows + [{"0": won}], "0")


def test_student_check_never_selects_another_challenger_or_another_world():
    from expert_budget import CONFIRM
    from expert_student import compare_third
    cfg = budget()
    root = SimpleNamespace(digest="fixed")
    seeds = [pimc.world_seed(cfg.experiment_salt, root.digest, i) for i in CONFIRM]

    def simulate(jobs, settings):
        assert jobs == [(a, s) for s in seeds for a in (2, 0, 1)]
        assert settings == cfg
        return [dict(score=[0., .5, .25][a], steps=a+1) for a, _ in jobs]

    panel = SimpleNamespace(worker=SimpleNamespace(budget=cfg), root=root, simulate=simulate)
    original = dict(action=2, screen=.25, margin=.25, reason="confirmed")
    result = compare_third(panel, 0, original, 1, .005)
    assert result == dict(margin=-.25, reason="reversed", deltas=[-.25]*4, extra_steps=8)
    with pytest.raises(ValueError, match="original confirmation"):
        compare_third(panel, 0, dict(original, margin=.5), 1, .005)
    with pytest.raises(ValueError, match="distinct"):
        compare_third(panel, 0, original, 0, .005)


def test_third_action_replay_checks_both_old_arms_and_keeps_all_roots_in_estimate():
    from expert_student import heldout, summary
    trial = dict(dead=False, used=0, hp=4, censored=False, decisions=7)
    games = {"0": [trial], "1": [dict(trial, hp=7)], "2": [dict(trial, hp=6)]}
    row = dict(top=0, choices={"standard": {"action": 2}}, outcomes={a: games[a] for a in ("0", "2")})
    for changed in ("0", "2"):
        with pytest.raises(ValueError, match="continuation"):
            heldout(row, 1, 1, {**games, changed: [dict(trial, decisions=8)]})
    with pytest.raises(ValueError, match="Incomplete"):
        heldout(row, 1, 1, {**games, "1": [dict(trial, censored=True)]})
    other = dict(owner="first", role="other", check=dict(reason="weak", extra_steps=10),
                 **heldout(row, 1, 1, games))
    original = dict(owner="second", role="original", check=None, **heldout(row, 0, 1))
    matched = dict(owner="first", role="advice", check=None, **heldout(row, 2, 1))
    goal = dict(target_ahead=False, drift=False, satisfied=False, actionable=True)
    report = summary([dict(r, pair_goal=goal) for r in (other, original, matched)], 1)
    assert report["objective"]["actionable"] == 3 and not report["objective"]["target_ahead"]
    assert report["vs_teacher"]["totals"]["hp"] == 6 and report["extra_steps"] == 10
    assert report["vs_student"]["totals"]["hp"] == 1
    assert report["checked_vs_student"]["hp"]["mean"] == pytest.approx(2/3)
    assert report["checked_vs_student"]["owners"] == 2


def test_new_continuation_does_not_replace_the_locked_first_moves():
    from expert_horizon import compare_policies
    original = np.array([.7, .2, .1, 0.])
    current = np.array([.1, .2, .5, .2])
    raw = np.array([.1, .1, .1, .7])
    arms, info = compare_policies(2, 0, original, current, raw)
    assert arms == [2, 0, 3]
    assert info["continuation"]["advice_rank"] == 1 and info["original"]["advice_rank"] == 3
    assert info["raw"]["advice_rank"] == 4 and info["raw"]["top"] == 3
    assert compare_policies(1, 0, original, current, raw)[0] == [1, 0, 2, 3]
    with pytest.raises(ValueError, match="probability"):
        compare_policies(2, 0, original, current, raw[:-1])
    with pytest.raises(ValueError, match="original action"):
        compare_policies(2, 1, original, current, raw)


def test_conditional_horizon_pairs_keep_greedy_values_separate_from_survival():
    from expert_horizon import summary, world_ids, SALT

    def game(score, dead):
        return {"2": dict(score=score), "fight": dict(dead=dead, hp=0 if dead else 10, used=0, decisions=7)}

    rows = [{"1": game(.9, True), "2": game(.2, False)}, {"1": game(.8, False), "2": game(.3, False)}]
    stats = summary(rows, [1, 2], 1, [2])
    assert stats["totals"]["1"]["alive"] == 1
    result = stats["winner_vs"]["2"]
    assert result["survival"]["mean"] == -.5
    assert result["score"]["2"]["mean"] == pytest.approx(.6)
    with pytest.raises(ValueError):
        summary(rows, [1, 2, 3], 1, [2])
    cfg = dict(worlds=4)
    manifest = dict(worlds=2, holdout="old", budget=dict(experiment_salt="pick"), confirm=[4, 5, 6, 7])
    root = SimpleNamespace(digest="original-public-decision")
    assert len(set(world_ids(manifest, cfg, root))) == 4
    with pytest.raises(ValueError, match="disjoint"):
        world_ids(dict(manifest, holdout=SALT), cfg, root)


def test_repeated_teacher_shares_worlds_and_locks_extra_actions_before_outcomes(tmp_path, monkeypatch):
    import expert_horizon as horizon

    calls = []
    root = SimpleNamespace(digest="original-public-decision")
    base = budget()
    worker = SimpleNamespace(budget=base, profile=SimpleNamespace(samples={}))
    cfg = dict(repeat_search=2, version=100, continuation=SHA, policies={"continuation": {"top": 1}})

    def answer(w, job, teacher, sha, *, prune, proposal):
        assert prune and teacher == 100 and sha == SHA
        calls.append((w.budget.experiment_salt, proposal))
        # The reference salt alone recommends 3, the first new draw recommends 2.
        index = (len(calls) - 1) // 2
        winner = (3, 2, 0)[index]
        reason = "confirmed" if index == 0 or index == 1 and proposal == "6x1" else "screen"
        row = dict(reason=reason, winner=winner, search_digest=root.digest, baseline=1)
        return row, {} if reason == "confirmed" else None

    monkeypatch.setattr(horizon, "teach", answer)
    # A pause after the reference and the first fresh pair must not redo them.
    memory = iter((True, True, False))
    monkeypatch.setattr(horizon, "ready", lambda *args: next(memory))
    assert horizon.repeat_teacher(worker, {}, root, cfg, tmp_path, 6.) is None
    assert len(calls) == 4 and worker.budget is base
    monkeypatch.setattr(horizon, "ready", lambda *args: True)
    data = horizon.repeat_teacher(worker, {}, root, cfg, tmp_path, 6.)
    assert worker.budget is base
    assert calls == [(salt, mode) for salt in (base.experiment_salt, f"{horizon.REPEAT_SALT}/0",
                                               f"{horizon.REPEAT_SALT}/1") for mode in ("4x2", "6x1")]
    actions = [0, 1]
    stats = horizon.search_summary(data, 2, actions, 4)
    assert stats["6x1"]["confirmed"] == {"2": 1} and stats["4x2"]["confirmed"] == {}
    assert stats["4x2"]["reference"]["winner"] == 3 and actions == [0, 1, 3, 2]
    with pytest.raises(ValueError, match="Incomplete"):
        horizon.search_summary(data, 3, [0, 1], 4)
    with pytest.raises(ValueError, match="Invalid teacher action"):
        horizon.search_summary(data, 2, [0, 1], 3)
    monkeypatch.setattr(horizon, "ready", lambda *args: False)
    assert horizon.repeat_teacher(worker, {}, root, cfg, tmp_path, 6.) == data
    with pytest.raises(ValueError, match="another experiment"):
        horizon.repeat_teacher(worker, {}, root, dict(cfg, version=101), tmp_path, 6.)
    trace = read(tmp_path / "teacher.json")
    trace["trials"]["4x2"].pop()
    write(tmp_path / "teacher.json", trace)
    with pytest.raises(ValueError, match="Unpaired"):
        horizon.repeat_teacher(worker, {}, root, cfg, tmp_path, 6.)
    assert worker.budget is base and len(calls) == 6


def test_repeated_teacher_effect_counts_abstentions_against_current_ema():
    from expert_horizon import advice_effect
    totals = {"0": dict(alive=4, hp=44, used=2), "1": dict(alive=2, hp=20, used=0),
              "2": dict(alive=1, hp=8, used=0)}
    assert advice_effect({}, totals, 1, 4, 4) == dict(alive=0., hp=0., used=0.)
    # Two good recommendations, one bad, one abstention. Each on the same four worlds.
    assert advice_effect({"0": 2, "2": 1}, totals, 1, 4, 4) == dict(alive=3/16, hp=36/16, used=.25)
    for counts in ({"1": 1}, {"0": 5}):
        with pytest.raises(ValueError, match="counts"):
            advice_effect(counts, totals, 1, 4, 4)


def test_repeated_teacher_rejects_reuse_of_worlds_or_different_roots(tmp_path, monkeypatch):
    import expert_horizon as horizon

    base = budget()
    root = SimpleNamespace(digest="fixed")
    worker = SimpleNamespace(budget=base, profile=SimpleNamespace(samples={}))
    cfg = dict(repeat_search=2, version=100, worlds=3, continuation=SHA, policies={"continuation": {"top": 1}})
    manifest = dict(worlds=4, holdout="old", budget=dict(experiment_salt=base.experiment_salt), confirm=[2, 3, 4, 5])
    assert len(horizon.world_ids(manifest, cfg, root)) == 3
    with pytest.raises(ValueError, match="overlap"):
        horizon.world_ids(dict(manifest, holdout=f"{horizon.REPEAT_SALT}/1"), cfg, root)
    monkeypatch.setattr(horizon, "ready", lambda *args: True)
    monkeypatch.setattr(horizon, "teach", lambda *args, **kwargs: (dict(search_digest="changed"), None))
    with pytest.raises(ValueError, match="reproduce"):
        horizon.repeat_teacher(worker, {}, root, cfg, tmp_path, 6.)
    assert worker.budget is base


def test_common_budget_compares_holdouts_and_plan_costs_without_counting_private_arms(tmp_path):
    from expert_budget_report import check_common
    from policy_pilot import write

    left, right = tmp_path / "left", tmp_path / "right"
    cfg = dict(budget={}, sha="sha", worlds=1, holdout="tag", confirm=[4], files={"f": "x"},
               sources="source", runtime="before", actor="cpu", schedules={"a": [[4, 1]]})
    row = dict(file="f", owner="A", digest="b", room="Monster", stage="other", moves=3, top=0, steps=1,
               eligible=True, choices={"a": dict(action=1, steps=30)}, outcomes={"0": [False], "1": [True]})
    left.mkdir()
    right.mkdir()
    write(left / "manifest.json", cfg)
    write(left / "result-0000.json", row)
    write(right / "manifest.json", dict(cfg, runtime="later", schedules=dict(cfg["schedules"], b=[[3, 1]])))
    row["choices"]["a"]["proposed"] = [0, 1, 2]
    row["choices"]["b"] = dict(action=2)
    row["outcomes"]["2"] = [True]
    file = right / "result-0000.json"
    write(file, row)
    audit = check_common(right, left)
    assert audit["decisions"] == 1 and audit["fight_outcomes"] == 2
    row["outcomes"]["1"] = [False]
    write(file, row)
    with pytest.raises(ValueError, match="continuation"):
        check_common(right, left)
    row["choices"]["a"]["steps"] += 1
    write(file, row)
    with pytest.raises(ValueError, match="decision"):
        check_common(right, left)


def test_identical_first_pass_may_change_outcome_only_after_other_confirmation_worlds(tmp_path):
    from expert_budget import VARIANTS, DEPTHS, CONFIRM, TEACHER_CONFIRM
    from expert_budget_report import check_common
    left, right = tmp_path / "candidates", tmp_path / "depths"
    cfg = dict(budget={}, sha="sha", worlds=1, holdout="tag", files={"f": "x"},
               sources="source", runtime="engine", actor="cpu")
    plan = dict(proposed=[0, 1], candidate=1, action=1, screen=.1)
    row = dict(file="f", owner="A", digest="b", room="Monster", stage="other", moves=2, top=0, steps=1,
               eligible=True, choices=dict(standard=plan, six=plan), probabilities=[.75, .25],
               outcomes={"0": [False], "1": [True]})
    for folder, schedules, indices in ((left, VARIANTS, CONFIRM), (right, DEPTHS, TEACHER_CONFIRM)):
        folder.mkdir()
        write(folder / "manifest.json", dict(cfg, schedules=schedules, confirm=indices))
    write(left / "result-0000.json", row)
    out = right / "result-0000.json"
    row["choices"]["six"] = dict(plan, action=0)
    write(out, row)
    with pytest.raises(ValueError, match="same positions"):
        check_common(right, left)
    audit = check_common(right, left, first_pass=True)
    assert audit["changed_after_confirmation"] == {"standard": [], "six": [0]}
    assert audit["decisions"] == 2 and audit["fight_outcomes"] == 2
    row["choices"]["six"]["screen"] = .11
    write(out, row)
    with pytest.raises(ValueError, match="proposal"):
        check_common(right, left, first_pass=True)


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


def test_potion_guard_only_depends_on_public_first_choice_and_boss_stage():
    from expert_guard import protect
    for kind in ("play_card", "use_potion", "end_turn"):
        assert protect("act3_boss2", kind)
        assert protect("act3_boss1", kind) == (kind == "use_potion")
        assert protect("other", kind) == (kind == "use_potion")
    assert not protect("other", "discard_potion")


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


def test_archived_cadence_pairs_never_reenter_feedback(tmp_path):
    from expert_cadence import save_fixtures
    ready, extra = label(), label(marker=b"late")
    key = ready["row_digest"]
    slots = tmp_path / "slots"
    slots.mkdir()
    publish(slots / "target-00.z", ready)
    publish(slots / "target-01.z", extra)
    log = [dict(rows=[key]), dict(rows=[key]), dict(rows=[])]
    saved = save_fixtures(tmp_path, slots, log, SHA)
    dest = tmp_path / f"fixture-{key}.z"
    assert saved == {key: digest(dest)}
    assert canonical(read_slot(dest)) == canonical(ready) and not list(tmp_path.glob("target-*.z"))
    assert b"SECRET" not in canonical(read_slot(dest))
    with pytest.raises(ValueError, match="different teacher"):
        save_fixtures(tmp_path, slots, log, "0" * 64)
    with pytest.raises(ValueError, match="answer ring"):
        save_fixtures(tmp_path, slots, [dict(rows=["x"])], SHA)


def test_cadence_transfer_requires_pinned_host_and_matching_holdouts(tmp_path):
    from expert_budget import DEEP_TURNS, DEPTHS, HOLDOUT, TEACHER_CONFIRM
    from expert_budget_report import check_cadence

    runtime, study = tmp_path / "host", tmp_path / "study"
    study.mkdir()
    relative = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    host = runtime / relative
    host.parent.mkdir(parents=True)
    host.write_bytes(b"engine")
    write(runtime / "runtime.json", dict(files={relative: digest(host)}, pimc_v2=1))
    dll = runtime / "schema13_actor.dll"
    dll.write_bytes(b"native")
    pins = dict(actor=digest(dll), manifest=digest(runtime / "runtime.json"), host=digest(host))
    ready = label()
    key = ready["row_digest"]
    file = tmp_path / f"fixture-{key}.z"
    publish(file, ready)
    name = f"root-10-entry-{ready['digest']}.z"
    ref = dict(sha=SHA, budget={}, sources="inputs", runtime="old", actor="cpu", files={name: "file"},
               schedules=DEPTHS, confirm=TEACHER_CONFIRM, worlds=1, deep_turns=DEEP_TURNS, holdout=HOLDOUT)
    write(study / "manifest.json", ref)
    arm = dict(candidate=1, action=1, screen=ready["evidence"]["screen"], margin=ready["evidence"]["margin"],
               jobs=14, steps=30, proposed=[0, 1, 2], reason="confirmed")
    control = dict(dead=True, hp=0, used=0, censored=False)
    win = dict(dead=False, hp=7, used=1, censored=False)
    row = dict(file=name, digest=ready["digest"], probabilities=ready["probabilities"], top=0,
               choices={k: arm for k in DEPTHS}, stage="act3_boss2", moves=3, outcomes={"0": [control], "1": [win]})
    output = study / "result-0000.json"
    write(output, row)
    meta = dict(proposal="4x2", checkpoint=SHA, frozen=True, runtime=pins, inputs="inputs",
                schedule={}, questions={name: "file"}, policy_options=dict(commit_smith=True))
    write(tmp_path / "manifest.json", meta)
    run = dict(meta, manifest=digest(tmp_path / "manifest.json"), fixtures={key: digest(file)}, uses=2, accepted=1,
               trace=[dict(rows=[key]), dict(rows=[key])])
    write(tmp_path / "cadence.json", run)
    with pytest.raises(ValueError, match="Mismatched"):
        check_cadence(study, tmp_path)
    checked = check_cadence(study, tmp_path, cadence_runtime=runtime)
    pair, = checked["pairs"]
    assert checked["delivery_runtime"] == pins
    assert (pair["uses"], pair["saved"], pair["lost"], pair["hp"], pair["potions"]) == (2, 1, 0, 7, 1)
    win["censored"] = True
    write(output, row)
    with pytest.raises(ValueError, match="complete paired"):
        check_cadence(study, tmp_path, cadence_runtime=runtime)
    win["censored"] = False
    write(output, row)
    write(tmp_path / "cadence.json", dict(run, uses=1))
    with pytest.raises(ValueError, match="use counts"):
        check_cadence(study, tmp_path, cadence_runtime=runtime)
    write(tmp_path / "cadence.json", run)
    dll.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        check_cadence(study, tmp_path, cadence_runtime=runtime)


def test_cadence_checks_frozen_first_pass_even_if_later_confirmation_differs(tmp_path):
    from expert_budget import DEPTHS, TEACHER_CONFIRM, VARIANTS
    from expert_budget_report import check_cadence
    ready = label()
    key = ready["row_digest"]
    name = f"root-10-entry-{ready['digest']}.z"
    study = tmp_path / "study"
    study.mkdir()
    ref = dict(sha=SHA, budget={}, sources="inputs", runtime="host", actor="cpu",
               files={name: "file"}, schedules=VARIANTS)
    write(study / "manifest.json", ref)
    arm = dict(candidate=1, action=0, screen=ready["evidence"]["screen"])
    row = dict(file=name, digest=ready["digest"], probabilities=ready["probabilities"], top=0,
               choices=dict(six=arm, standard=dict(arm, candidate=2)))
    output = study / "result-0000.json"
    write(output, row)
    meta = dict(proposal="6x1", checkpoint=SHA, frozen=True, runtime=dict(manifest="host", actor="cpu"),
                inputs="inputs", schedule={}, questions={name: "file"})
    write(tmp_path / "manifest.json", meta)
    file = tmp_path / f"fixture-{key}.z"
    publish(file, ready)
    run = dict(meta, manifest=digest(tmp_path / "manifest.json"), fixtures={key: digest(file)}, trace=[dict(rows=[key])])
    write(tmp_path / "cadence.json", run)
    check = check_cadence(study, tmp_path)
    assert check["checked"] == 1 and check["confirmed_in_study"] == 0
    write(study / "manifest.json", dict(ref, schedules=DEPTHS, confirm=TEACHER_CONFIRM))
    with pytest.raises(ValueError, match="paired confirmation"):
        check_cadence(study, tmp_path)
    arm.update(action=1, margin=ready["evidence"]["margin"])
    write(output, row)
    assert check_cadence(study, tmp_path)["confirmed_in_study"] == 1
    arm["margin"] += .001
    write(output, row)
    with pytest.raises(ValueError, match="paired confirmation"):
        check_cadence(study, tmp_path)
    write(study / "manifest.json", ref)
    arm["screen"] += .001
    write(output, row)
    with pytest.raises(ValueError, match="first pass"):
        check_cadence(study, tmp_path)
    write(tmp_path / "cadence.json", dict(run, fixtures={}))
    with pytest.raises(ValueError, match="every used pair"):
        check_cadence(study, tmp_path)
    write(study / "manifest.json", dict(ref, actor="another"))
    with pytest.raises(ValueError, match="Mismatched"):
        check_cadence(study, tmp_path)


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


@pytest.mark.parametrize("stage,n,worlds,expected", [
    ("other", 6, 1, 5), ("act3_boss1", 6, 1, 5), ("act3_boss2", 4, 2, 1)
])
def test_six_way_proposal_keeps_boss_two_and_disjoint_confirmation(monkeypatch, stage, n, worlds, expected):
    import expert_search as search
    probs = np.array([.50, .20, .10, .08, .06, .04, .02])
    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(distribution=lambda x: probs))
    row = (b"\x01", [bytes([a+1]) for a in range(7)], np.zeros(7))
    root = SimpleNamespace(row=row, digest="frozen", stage=stage,
                           observation={"context": {"act": 3, "room_type": "Boss"}})
    worker = SimpleNamespace(inference=SimpleNamespace(run=lambda rows: [(probs, .5, None)]),
                             budget=budget(), lanes=[SimpleNamespace(game=None)], search_lanes=lambda: [],
                             executor=None, profile=pimc.Profile())
    calls = []

    def drive(lanes, jobs, *args, **kwargs):
        calls.append(jobs)
        return [{0: 0., 1: .08, 5: .1}.get(a, -.2) for a, _ in jobs]

    monkeypatch.setattr(search, "bind", lambda *args: root)
    monkeypatch.setattr(pimc, "eligible", lambda *args: True)
    monkeypatch.setattr(pimc, "beam_search", lambda *args: list(range(7)))
    monkeypatch.setattr(pimc, "drive", drive)
    job = dict(generation=10, row_digest=row_digest(row), digest="b" * 64)
    result, target = search.teach(worker, job, 10, SHA, prune=True, verify=True, proposal="6x1")
    seeds = [pimc.world_seed(worker.budget.experiment_salt, root.digest, i) for i in range(10)]
    assert calls == [[(a, s) for s in seeds[:worlds] for a in range(n)],
                     [(a, s) for s in seeds[2:6] for a in (expected, 0)],
                     [(a, s) for s in seeds[6:] for a in (expected, 0)]]
    assert result["trees"] == n * worlds + 8
    assert decode_target(target)[2] == (expected, 0)
    assert worker.budget == budget()
    with pytest.raises(ValueError, match="pruned"):
        search.teach(worker, job, 10, SHA, proposal="6x1")
    with pytest.raises(ValueError, match="consume"):
        search.challenger_from({}, 0, 3)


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


def test_frozen_counters_are_ordered_host_metadata_only(tmp_path, monkeypatch):
    fan, opener = "RELIC.ORNAMENTAL_FAN", "RELIC.LETTER_OPENER"
    ids = {fan, opener}
    memory = dict(history=[], macro={}, cursor=None, selected=None, previous=None)
    monkeypatch.setitem(sys.modules, "rollout",
                        SimpleNamespace(MELTED_TURN_RELICS=ids, snapshot_memory=lambda game: memory))
    enter = dict(action="select_map_node")
    raw = json.dumps(dict(rng=dict(seed="PRIVATE")))
    saved = dict(continue_save=base64.b64encode(zlib.compress(raw.encode("utf-8-sig"))).decode(),
                 commands=[enter], specification=dict(seed="PRIVATE"),
                 map_relics=[[opener, "Active", 0], [fan, "Normal", 7], [fan, "Disabled"]])
    ep = SimpleNamespace(seed="PRIVATE", steps=20, act=1, floors=[4], act1_name="ACT",
                         bosses=[], act3_boss1_paid=False, act3_boss1_pending=False,
                         replayed=False, replay_candidate={"game": saved})
    actions = [SimpleNamespace(kind=name, args={}) for name in ("play_card", "end_turn", "use_potion")]
    state = dict(player=dict(relics=[dict(id=fan, counter=1)]))
    game = SimpleNamespace(phase="combat_play", _game=SimpleNamespace(history=[enter]),
                           _pending=(None, actions), _public_input=state, _state=state)
    row = (b"\x01board", [b"strike", b"end", b"potion"], np.ones(3, dtype="f"))
    offer = Offer(tmp_path, 1, 4, 1024, 19)
    offer.observe(offer.lane, offer.start, game, row, ep)
    job = read_slot(offer.path)
    assert offer.status == "offered" and job["relics"] == saved["map_relics"]
    assert owner_digest(job) == owner_digest(dict(job, relics=[]))
    config = tmp_path / "runtime.json"
    for manifest in ({"pimc_v2": 1}, {"melted_turn_counters": 1}, {"pimc_v2": 1, "melted_turn_counters": 0}):
        config.write_bytes(canonical(manifest))
        with pytest.raises(UnsupportedCounter):
            checkpoint_body(job, runtime=tmp_path, counter_ids=ids)
    config.write_bytes(canonical(dict(pimc_v2=1, melted_turn_counters=1)))
    body = checkpoint_body(job, runtime=tmp_path, counter_ids=ids)
    assert body == dict(Save=raw, Relics=[[dict(Id=opener, Status=1, MeltedTurnCounter=0),
                                          dict(Id=fan, Status=0, MeltedTurnCounter=7),
                                          dict(Id=fan, Status=2)]])
    args = row, [.55, .4, .05], evidence(), 19, SHA
    target = encode_target(job, *args)
    assert target == encode_target(dict(job, save=None, relics=[]), *args)
    assert b"PRIVATE" not in canonical(target) and b"MeltedTurnCounter" not in canonical(target)
    assert state["player"]["relics"][0]["counter"] == 1


@pytest.mark.parametrize("entry", [
    ["fan", "Normal", True], ["fan", "Normal", -1], ["fan", "Active", 2**31], ["fan", "Active", 1.],
    ["other", "Normal", 0], ["fan", "Unknown"], ["fan", "Normal", 1, 2], ["fan"], None, "ab",
])
def test_invalid_relic_metadata_is_not_restored(entry):
    assert not valid_relic(entry, {"fan"})
    with pytest.raises(ValueError, match="Invalid map relic"):
        checkpoint_body(dict(relics=[entry]), counter_ids={"fan"})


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


def test_offline_teacher_records_the_campfire_menu_and_rejects_other_changes(tmp_path, monkeypatch):
    from expert_search import setup
    import policy_options

    host = tmp_path / "runtime.json"
    host.write_bytes(b"engine")
    actor = tmp_path / "actor.dll"
    actor.write_bytes(b"actor")
    ck = tmp_path / "v1.npz"
    monkeypatch.setattr(pimc, "configure_runtime", lambda checkpoint, runtime: (13, actor))
    monkeypatch.setattr(pimc, "checkpoint_gamma", lambda checkpoint, schema: 1.)
    monkeypatch.setattr(policy_options, "ACTIVE", {})
    original = setup(ck, tmp_path)
    assert "policy_options" not in original
    policy_options.ACTIVE["commit_smith"] = True
    current = setup(ck, tmp_path)
    policy_options.ACTIVE["map_context"] = True
    assert current == dict(original, policy_options={"commit_smith": True})
    with pytest.raises(ValueError, match="standard inputs"):
        setup(ck, tmp_path)
    monkeypatch.setattr(policy_options, "ACTIVE", {"direct_smith": True})
    with pytest.raises(ValueError, match="standard inputs"):
        setup(ck, tmp_path)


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
    assert "proposal" not in teacher
    monkeypatch.setenv("PUBLIC_PIMC_TEACHER_PROPOSAL", "6x1")
    assert protocol(tmp_path, options={}, **cfg) == dict(teacher, proposal="6x1")
    assert protocol(tmp_path, options={}, proposal="4x2", **cfg) == teacher
    with pytest.raises(ValueError, match="proposal"):
        protocol(tmp_path, options={}, proposal="unknown", **cfg)
    original = dict(schema=13, commit_smith=True)
    monkeypatch.setenv("PUBLIC_PIMC_FEEDBACK_FROM", "32")
    assert enable_at_boundary(original, dict(original, pimc_feedback=teacher), 32)
    with pytest.raises(ValueError):
        enable_at_boundary(dict(original, pimc_feedback=teacher),
                           dict(original, pimc_feedback=dict(teacher, proposal="6x1")), 32)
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


def test_busy_marker_retries_only_transient_windows_locks(tmp_path, monkeypatch):
    from expert_service import replace_marker
    replace = Path.replace
    calls = []
    delays = []
    monkeypatch.setattr("expert_service.time.sleep", delays.append)

    def locked(path, dest):
        calls.append(dest)
        if len(calls) != 2:
            raise PermissionError("busy")
        return replace(path, dest)

    marker = tmp_path / "weights.json"
    monkeypatch.setattr(Path, "replace", locked)
    replace_marker(marker, {"generation": 1})
    assert read(marker)["generation"] == 1 and len(calls) == 2
    with pytest.raises(PermissionError):
        replace_marker(marker, {"generation": 2})
    assert read(marker)["generation"] == 1 and len(calls) == 5
    assert not delays


def test_status_snapshot_never_overwrites_a_reader_or_goes_backwards(tmp_path, monkeypatch):
    from expert_service import latest_status, StatusWriter
    assert latest_status(tmp_path) == {}
    writer = StatusWriter(tmp_path)
    writer.publish(dict(confirmed=0))
    writer.publish(dict(confirmed=1))
    locked = {writer.published[0]}
    unlink = Path.unlink

    def blocked(path, **kw):
        if path in locked:
            raise PermissionError("held by reader")
        return unlink(path, **kw)

    monkeypatch.setattr(Path, "unlink", blocked)
    monkeypatch.setattr("expert_service.time.sleep", lambda dt: pytest.fail("A reader must not stall a writer"))
    writer.publish(dict(confirmed=2))
    current = latest_status(tmp_path)
    assert current == dict(confirmed=2, status_sequence=2)
    assert len(writer.published) == 3 and read(writer.published[0])["confirmed"] == 0
    writer.published[-1].write_bytes(b"partial")
    assert latest_status(tmp_path, current) == current
    assert latest_status(tmp_path)["confirmed"] == 1
    locked.clear()
    writer.publish(dict(confirmed=3))
    assert latest_status(tmp_path, current)["confirmed"] == 3
    assert len(list(tmp_path.glob("stats*.json"))) == 2


def test_status_reader_can_hold_original_file_across_multiple_updates(tmp_path):
    from expert_service import latest_status, StatusWriter

    writer = StatusWriter(tmp_path)
    writer.publish(dict(confirmed=0))
    with writer.published[0].open("rb") as reader:
        for i in range(1, 21):
            writer.publish(dict(confirmed=i))
            assert latest_status(tmp_path)["confirmed"] == i
        assert json.load(reader)["confirmed"] == 0
    writer.publish(dict(confirmed=21))
    assert len(list(tmp_path.glob("stats*"))) == len(writer.published) == 2


@pytest.mark.parametrize("reason", ["ram", "commit"])
def test_teacher_reports_low_memory_even_before_first_job(tmp_path, monkeypatch, reason):
    import expert_service as service
    import pimc_eval
    import psutil
    cfg = {"mode": "train", "runtime": str(tmp_path)}
    write(tmp_path / "config.json", cfg)
    write(tmp_path / "runtime.json", {"settled_combat": 1})
    monkeypatch.setenv("PUBLIC_PATCH_RUNTIME", str(tmp_path))
    monkeypatch.setattr(pimc_eval, "lower_priority", lambda: None)
    monkeypatch.setattr(service, "protocol", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(service, "memory_pressure", lambda gib: reason)
    parent = iter((True, True, False))
    monkeypatch.setattr(psutil, "pid_exists", lambda _: next(parent))
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)
    service.serve(tmp_path, 42)
    stats = service.latest_status(tmp_path)
    assert stats["memory_paused"] and stats["memory_pauses"] == 1
    assert stats[f"memory_pauses_{reason}"] == 1
    assert stats["teacher"] is None and not stats.get("received")


def test_teacher_waits_for_stable_recovery_without_restart_churn(tmp_path, monkeypatch):
    import expert_service as service
    import pimc_eval
    import psutil
    cfg = {"mode": "train", "runtime": str(tmp_path)}
    write(tmp_path / "config.json", cfg)
    write(tmp_path / "runtime.json", {"settled_combat": 1})
    monkeypatch.setenv("PUBLIC_PATCH_RUNTIME", str(tmp_path))
    monkeypatch.setattr(pimc_eval, "lower_priority", lambda: None)
    monkeypatch.setattr(service, "protocol", lambda *args, **kwargs: cfg)
    limits = iter(("commit", None, "ram", None, None))
    monkeypatch.setattr(service, "memory_pressure", lambda gib: next(limits))
    parent = iter((True,) * 5 + (False,))
    monkeypatch.setattr(psutil, "pid_exists", lambda _: next(parent))
    delays = []
    monkeypatch.setattr(service.time, "sleep", delays.append)
    service.serve(tmp_path, 42)
    stats = service.latest_status(tmp_path)
    assert not stats["memory_paused"] and stats["memory_pauses_commit"] == stats["memory_pauses"] == 1
    # No weights are available on the first iteration after stable recovery.
    assert delays == [2., 2., 2., 2., .1]
