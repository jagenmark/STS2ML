"""Tiny RL-01 fixtures. Use production actor, masks and restore with a scripted transport."""

from base64 import b64decode, b64encode
from collections import Counter
from copy import deepcopy
import json
from random import Random
import zlib

import numpy as np
import pytest

import ppo_actor
import ppo_timed
import test_encounter_replay as fixtures
from combat_practice import (
    Allocation, AuditedBackfill, Calibration, DedicatedDraw, PracticeManager, PracticePool,
    candidate_suffix, practice_actor, validate_actor, validate_boundary,
)
from encounter_replay import EncounterPool, ReplayConfig, ReplayManager, SeedReplayConfig
from pipeline_state import LANES
from schema10_credit import split_advantages
from test_encounter_replay import decision, double_boss_states, make_actor, map_before


def fixture_save(source, **fields):
    raw = json.dumps(dict(fields, rng=dict(seed=source))).encode()
    return b64encode(zlib.compress(raw)).decode()


@pytest.fixture
def trial(make_actor, monkeypatch):
    monkeypatch.setattr(ppo_timed, "TRAIN_SEED", None)
    for name in ("SILENT_NIGHT_TARGET", "SILENT_REPLICA", "PUBLIC_POISON_MASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("online_prefight.ENABLED", False)
    monkeypatch.setattr(fixtures, "OneLaneActor", practice_actor(fixtures.OneLaneActor))
    monkeypatch.setattr(ppo_actor, "EncounterPool", PracticePool)

    def capture_with_rng(game, path):
        # The scripted transport normally stores only seed and position.
        encoded = fixtures.rollout.capture_continue_save(game, path)
        saved = json.loads(zlib.decompress(b64decode(encoded)))
        return fixture_save(saved["seed"], **saved)

    monkeypatch.setattr(ppo_actor, "capture_continue_save", capture_with_rng)

    def build(states, *, count=3, selection="uniform", fraction=.12, uses=3, minimum=35, seed_replay=None,
              min_act=1):
        config = dict(lanes=count, selection=selection)
        monkeypatch.setenv("COMBAT_PRACTICE_ALLOCATION", json.dumps(config))
        replay = ReplayConfig(fraction=fraction, min_act=min_act, min_hp_loss=minimum, max_uses=uses, save_backed=True)
        actor = make_actor(states, replay, schema=13, seed_replay=seed_replay or SeedReplayConfig())
        original = actor.games[0].features

        def features(**kwargs):
            ticket, (doc, actions, prior) = original(**kwargs)
            data = bytes([int(doc[0])])
            return ticket, (data, [data] * len(actions), prior)

        actor.games[0].features = features

        def infer(_, rows, **kwargs):
            return np.zeros((len(rows), 1)), np.full(len(rows), .3), np.full(len(rows), .7)

        monkeypatch.setattr(ppo_actor, "infer_np", infer)
        return actor

    return build


def sample(seed, ident="TEST", boss=0):
    return dict(game=dict(continue_save=fixture_save(seed), specification=dict(seed=seed)),
                practice_key=(3, "Boss" if boss else "Monster", boss, ident, 2))


def seed(i):
    return f"TIME1129_TRAIN_{i:07d}"


def fight_states(room="Monster", death=False):
    first = decision("combat_play", 70, room=room)
    first.update(round=1, enemies=[dict(id="MONSTER.ONE")])
    final = decision("game_over" if death else "card_reward", 0 if death else 29, room=room)
    final["player"]["schema12_end_combat_hp"] = 0. if death else .29
    return [map_before(room), first, final]


def shard(actor, version):
    with np.load(actor.folder / f"g{version:03d}-actor00.npz", allow_pickle=False) as data:
        return dict(data)


def logs(actor):
    return [json.loads(line)["lanes"][0] for line in
            (actor.folder / "combat_practice-0.jsonl").read_text().splitlines()]


def capture(actor):
    actor.collect(0, {})
    actor.collect(1, {})
    assert len(actor.replay_pool.entries) == 1
    return deepcopy(actor.replay_pool.entries[0][0])


def test_global_reservation_and_manager_isolation():
    assert Allocation().reserved == ()
    assert Allocation(3).reserved == (0, 8, 16)
    for size in (2, 3, 4):
        assert [i * size + j for i in range(LANES // size) for j in range(size)
                if i * size + j in Allocation(3).reserved] == [0, 8, 16]
    for count in (-1, 24, 1.5, True):
        with pytest.raises(ValueError):
            Allocation(count)
    with pytest.raises(ValueError):
        Allocation(0, "uncertainty")
    assert ReplayManager._registry["EncounterPool"][0] is EncounterPool
    assert PracticeManager._registry["EncounterPool"][0] is PracticePool


@pytest.mark.parametrize("count", [0, 3])
def test_volume_keeps_uniform_index_and_policy_rng(trial, count):
    actor = trial(fight_states(death=True), count=count, fraction=1)
    first = capture(actor)
    second = deepcopy(first)
    second["game"]["specification"]["seed"] = seed(77)
    second["game"]["continue_save"] = fixture_save(seed(77), seed=seed(77), position=0)
    actor.replay_pool.add(second)
    rng = Random(seed(LANES))
    rng.random()
    index = int(2 * rng.random())
    actor.reset(0, "TRAIN", LANES)
    ep = actor.episodes[0]
    assert ep.source == (seed(0), seed(77))[index] and ep.seed == seed(LANES)
    assert ep.rng.bit_generator.state == np.random.default_rng(
        np.random.SeedSequence([21129, 1, LANES])).bit_generator.state
    assert actor.games[0].save_restores[-1]["prefix"] == first["game"]["commands"]
    assert actor.games[0].macro.snapshot() == first["game"]["macro"]
    assert actor.games[0].observed_history.export() == first["game"]["history"]
    assert actor.stats[0]["resets"]["restored"] == int(count != 0)


def test_zero_reservation_keeps_ordinary_fresh_and_seed_draws(trial):
    actor = trial(fight_states(death=True), count=0, seed_replay=SeedReplayConfig(fraction=.5))
    capture(actor)
    index = next(i for i in range(24, 5000, 24) if Random(seed(i)).random() >= .62)
    actor.reset(0, "TRAIN", index)
    assert not actor.episodes[0].replayed
    calls = []
    actor.seed_pool.take = lambda *draws: calls.append(draws)
    index = next(i for i in range(24, 5000, 24) if .12 <= Random(seed(i)).random() < .62)
    actor.reset(0, "TRAIN", index)
    assert len(calls) == 1 and not actor.episodes[0].replayed
    assert actor.replay_pool.entries[0][1] == 0


@pytest.mark.parametrize("room,death", [("Monster", False), ("Elite", True), ("Boss", True)])
def test_masks_bootstraps_and_no_recursive_admission(trial, room, death):
    actor = trial(fight_states(room, death), uses=1)
    root = capture(actor)
    actor.reset(0, "TRAIN", LANES)
    assert actor.episodes[0].replayed and root["practice_key"][3] == "MONSTER.ONE"
    receipt, = actor.collect(2, {})
    data = shard(actor, 2)
    assert receipt["status"] == ("terminal" if death else "truncated")
    assert data["origin"].item() == "encounter" and data["cut"].item()
    assert data["done"].item() == death and data["reward"].item() == 0.
    assert data["next_v"].item() == (0. if death else .3)
    assert data["next_macro_v"].item() == (0. if death else .7)
    assert data["aux_mask"][0].tolist() == [True, False, False, False, room == "Boss", False]
    assert not any(key.startswith("backfill") for key in data)
    adv, _ = split_advantages(*(data[k] for k in (
        "reward", "value", "next_v", "done", "cut", "combat", "next_combat", "macro_v", "next_macro_v"
    )), gamma=1., lam=.95)
    assert adv.item() == pytest.approx(-.3 if death else .4)
    assert not actor.replay_pool.entries and len(actor.replay_pool.calibration.history) == 1
    assert not any(k.startswith("practice") for k in data)
    row = logs(actor)[-1]
    assert row["draws"] == {"uniform": 1}
    assert row["origins"]["encounter"]["decisions"] == 1
    assert row["fights"][0]["result"] == ("died" if death else "survived")


def test_empty_pool_corrupt_save_and_evaluation_do_not_redraw(trial):
    actor = trial(fight_states(death=True), seed_replay=SeedReplayConfig(fraction=.88))
    actor.seed_pool.take = lambda *_: pytest.fail("unexpected seed draw")
    capture(actor)
    assert logs(actor)[0]["draws"] == {"empty": 1}
    actor.reset(0, "EVAL", 0)
    assert not actor.episodes[0].replayed and not actor.games[0].save_restores
    actor.replay_pool.entries[0][0]["game"]["expected_digest"] = "tampered"
    actor.reset(0, "TRAIN", LANES)
    assert not actor.episodes[0].replayed and not actor.replay_pool.entries
    assert actor.episodes[0].seed == actor.episodes[0].source == seed(LANES)
    assert actor.save_replay_failures[0]["restore"] == 1
    assert actor.stats[0]["resets"]["fallback"] == 1


@pytest.fixture
def late_boss_states(double_boss_states):
    states = double_boss_states
    states[3] = map_before("Boss", act=3, floor=15)
    states[6]["choices"] = [dict(row=16, col=3, type="Boss")]
    for pos in (4, 5, 7, 8):
        states[pos].update(encounter_id="TWIN", round=1)
    return states


@pytest.mark.parametrize("boss", (1, 2))
def test_late_boss_restore_horizon_and_reward_once(trial, late_boss_states, boss):
    states = late_boss_states
    actor = trial(states, minimum=0, min_act=3)
    for v in range(9):
        actor.collect(v, {})
    pool = actor.replay_pool
    assert [item[0]["practice_key"][2] for item in pool.entries] == [1, 2]
    del pool.entries[2 - boss]
    actor.collect(9, {})
    boundary = json.loads(json.dumps(actor.snapshot()))
    saved, = boundary["lanes"]
    assert "continue_save" in saved and saved["ep"]["replay_boss2"] == (boss == 2)
    resumed = trial(states, minimum=0, min_act=3)
    resumed.recover(boundary)
    assert resumed.episodes[0].rng.bit_generator.state == saved["ep"]["rng"]
    assert resumed.games[0].save_restores[0]["prefix"] == saved["commands"]
    rewards = []
    for version in range(10, 14 if boss == 1 else 11):
        receipts = resumed.collect(version, {})
        data = shard(resumed, version)
        rewards.append(data["reward"].item())
    assert rewards == ([1.5, .02, 0., 4.] if boss == 1 else [4.])
    assert data["done"].item() and data["aux_mask"][0, 3:].all()
    assert receipts[0]["win"] and len(resumed.games[0].save_restores) == 1
    outcomes = [f for row in logs(actor) for f in row["fights"] if f["origin"] == "encounter"]
    assert [f["boss"] for f in outcomes] == ([1, 2] if boss == 1 else [2])
    assert all(f["enemy"] == "TWIN" and f["result"] == "survived" for f in outcomes)


@pytest.mark.parametrize("start,death", [(1, 1), (1, 2), (2, 2)])
def test_boss_death_counts_only_completed_fights(trial, late_boss_states, monkeypatch, start, death):
    actor = trial(late_boss_states, minimum=0, min_act=3, uses=1)
    monkeypatch.setattr(ppo_actor, "HORIZON", 9)
    actor.collect(0, {})
    del actor.replay_pool.entries[2 - start]
    late_boss_states[3 + 3 * death] = decision("game_over", 0, act=3, room="Boss", floor=15 + death)
    monkeypatch.setattr(ppo_actor, "HORIZON", 2 + 3 * (death - start))
    receipt, = actor.collect(1, {})
    data = shard(actor, 1)
    assert receipt["status"] == "terminal" and not receipt["win"]
    assert data["done"].sum() == data["cut"].sum() == 1 and data["done"][-1]
    assert data["next_v"][-1] == data["next_macro_v"][-1] == 0.
    assert data["reward"].sum() == pytest.approx(1.52 if start < death else 0.)
    assert data["aux_mask"][:, 3:].all() and not data["aux_target"][:, 5].any()
    assert bool(data["aux_target"][0, 4]) == (start < death)
    assert not data["aux_target"][-1, 4]
    outcomes = [(f["boss"], f["result"]) for f in logs(actor)[-1]["fights"]]
    assert outcomes == ([(1, "survived")] if start < death else []) + [(death, "died")]
    assert not actor.replay_pool.entries and len(actor.replay_pool.calibration.history) == 2


def test_full_eval_cannot_sample_or_contribute_training_rows(trial, monkeypatch):
    actor = trial(fight_states(death=True))
    capture(actor)
    before = deepcopy(actor.replay_pool.entries)
    monkeypatch.setattr(ppo_actor, "infer_np", lambda _, rows: np.zeros((len(rows), 1)))
    receipt, = actor.evaluate({}, seed_indices=[0])
    assert receipt["status"] == "terminal" and receipt["source"] == "TIME1129_EVAL_0000000"
    assert actor.replay_pool.entries == before and not actor.replay_pool.drain(0)
    assert len(actor.replay_pool.calibration.history) == 1 and not actor.games[0].save_restores
    assert len(logs(actor)) == 2 and not actor.stats[0]["origins"]


def test_training_only_sources_and_boundary_checks(trial):
    actor = trial(fight_states(death=True))
    root = capture(actor)
    actor.reset(0, "TRAIN", LANES)
    snapshot = actor.snapshot()
    validate_actor(snapshot)
    invalid = "TIME1129_EVAL_0000000"
    snapshot["lanes"][0]["ep"]["source"] = invalid
    with pytest.raises(ValueError):
        actor.recover(snapshot)
    with pytest.raises(ValueError):
        validate_boundary(dict(seed_replay_state=dict(entries=[dict(source=invalid)]), actors=[]))
    for other in (invalid, "TIME1129_TRAIN_0000000_EVAL", "", "HOLDOUT"):
        with pytest.raises(ValueError):
            actor.replay_pool.add(sample(other))
        with pytest.raises(ValueError):
            actor.replay_pool.observe(other, tuple(root["practice_key"]), True)
    with pytest.raises(ValueError):
        actor.replay_pool.add(dict(game=dict(fork={})))
    assert len(actor.replay_pool.entries) == 1


def test_boundary_checks_actual_saves_and_last_map_entry():
    first = dict(action="select_map_node", args=dict(row=1, col=3))
    last = dict(action="select_map_node", args=dict(row=15, col=3))
    tail = [dict(action="play_card")]
    spec = dict(seed=seed(0))
    game = dict(specification=spec, continue_save=fixture_save(seed(0)), commands=[last], expected_digest="start")
    candidate = dict(game=game, act=3, room="Boss", act3_boss1_paid=True)
    ep = dict(seed=seed(0), replay_candidate=candidate)
    lane = dict(ep=ep, fork=dict(specification=spec, history=[first, last, *tail], expected_digest="end"))
    boundary = dict(actors=[dict(lanes=[lane] + [None] * (LANES - 1))], seed_replay_state=dict(entries=[]))
    assert candidate_suffix(lane) == tail
    assert validate_boundary(boundary)["act3_bosses"] == [
        dict(lane=0, boss=2, remaining_commands=1, start_digest="start", boundary_digest="end")]
    game["commands"] = [first]
    with pytest.raises(ValueError, match="prefix"):
        validate_boundary(boundary)
    game["commands"] = [last]
    pool = PracticePool(2, 1, Allocation(3))
    for bad in (fixture_save("TIME1129_EVAL_0000000"), fixture_save(seed(1)), "corrupt"):
        game["continue_save"] = bad
        with pytest.raises(ValueError):
            validate_boundary(boundary)
        with pytest.raises(ValueError):
            pool.add(candidate)
    assert not pool.entries
    del ep["replay_candidate"]
    ep["replay_map_save"] = [dict(continue_save=fixture_save(seed(1))), 3, "Unknown"]
    with pytest.raises(ValueError, match="source mismatch"):
        validate_boundary(boundary)


def test_calibration_excludes_source_expires_and_separates_boss_order():
    key = sample(seed(1), boss=1)["practice_key"]
    second = sample(seed(1), boss=2)["practice_key"]
    c = Calibration(window=3, minimum=2)
    for i, win in enumerate((True, False, True)):
        c.update(seed(i), key, win)
    assert c.predict(seed(0), key) == .5
    assert c.predict(seed(1), key) == .75
    assert c.predict(seed(1), second) is None
    c.update(seed(3), second, False)
    assert c.predict(seed(1), key) is None and len(c.history) == 3


def test_uncertainty_sampler_retains_uniform_component_and_use_limits():
    pool = PracticePool(3, 2, Allocation(3, "uncertainty"))
    for boss in (1, 2):
        root = sample(seed(boss), boss=boss)
        pool.add(root)
        for i in range(100):
            pool.observe(seed(100 + i), root["practice_key"], boss == 1 or i % 2 == 0)
    # First boss is almost certain. Second is uncertain. Ordinary draws remain uniform.
    assert pool.take((0, .30))["practice_key"][2] == 2
    assert pool.take((0, .01))["practice_key"][2] == 1
    assert pool.take(.1)["practice_key"][2] == 1
    assert len(pool.entries) == 1
    pool.take((0, .5))
    assert pool.take((0, .5)) is None
    assert pool.drain(0) == {"empty": 1, "uniform": 1, "weighted": 2}
    assert not pool.drain(0)


def test_uncalibrated_fallback_and_audit_tripwire():
    pool = PracticePool(1, 1, Allocation(3, "uncertainty"))
    pool.add(sample(seed(0)))
    assert pool.take((0, .9)) and pool.drain(0) == {"uncalibrated": 1}
    audit = AuditedBackfill(None, {})
    with pytest.raises(ValueError, match="BUG-03"):
        audit.collect([dict(isolated_encounter=True)], [[False] * 5 + [True]])


def test_plan_only_and_private_import(tmp_path, monkeypatch):
    import combat_practice_run as run

    monkeypatch.setattr(run, "BASE", tmp_path / "arena")
    monkeypatch.setattr(run.subprocess, "Popen", lambda *a, **kw: pytest.fail("launched a process"))
    a, b = run.plan("volume", 3, "fixture")["jobs"]
    assert all(not job["reserved"] for job in run.plan("volume", 0, "aa")["jobs"])
    with pytest.raises(ValueError):
        run.plan("selection", 0, "bad")
    assert a["allocation"] == dict(lanes=0, selection="uniform")
    assert b["allocation"] == dict(lanes=3, selection="uniform")
    assert a["argv"][5:] == b["argv"][5:] and "--continue" not in a["argv"]
    assert [k for k in a["env"] if a["env"][k] != b["env"][k]] == ["COMBAT_PRACTICE_ALLOCATION"]
    c, d = run.plan("selection", 3, "fixture")["jobs"]
    assert c == dict(a, allocation=b["allocation"], reserved=b["reserved"], env=b["env"])
    assert d["allocation"] == dict(lanes=3, selection="uncertainty")
    assert not run.BASE.exists()
    for name in (r"..\artifacts", "C:/bad", ".", "run/other"):
        with pytest.raises(ValueError):
            run.plan("volume", 3, name)
    text = (run.CODE / "ppo_timed.py").read_text(encoding="utf-8")
    isolated = {"__name__": "combat_practice_fixture"}
    exec(compile(run.instrument(text), "private/ppo_timed.py", "exec"), isolated)
    assert isolated["worker"].__globals__["TimedActor"] is isolated["TimedActor"]
    assert isolated["TimedActor"].__mro__[1].__name__ == "TimedActor"
    assert isolated["run"].__globals__["ReplayManager"] is PracticeManager
    assert ppo_timed.ReplayManager is ReplayManager
    with pytest.raises(ValueError):
        run.instrument(text.replace("def worker(", "def renamed("))


def test_verified_dry_run_cannot_execute(tmp_path, monkeypatch, capsys):
    import combat_practice_run as run

    monkeypatch.setattr(run, "BASE", tmp_path / "arena")
    monkeypatch.setattr(run, "execute", lambda *_: pytest.fail("launched a trial"))
    monkeypatch.setattr(run, "verify_plan", lambda plan: plan.update(boundary=dict(checked=True)))
    args = ["combat_practice_run.py", "volume", "--lanes", "3", "--name", "fixture", "--verify-inputs"]
    monkeypatch.setattr(run.sys, "argv", args)
    run.main()
    result = json.loads(capsys.readouterr().out)
    assert result["boundary"]["checked"] and [job["reserved"] for job in result["jobs"]] == [[], [0, 8, 16]]
    monkeypatch.setattr(run.sys, "argv", args + ["--execute"])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2 and not run.BASE.exists()


def test_private_commands_parse_without_supervising(tmp_path, monkeypatch):
    import combat_practice_run as run
    if run.os.name != "nt":
        pytest.skip("The supervisor imports Windows APIs")
    import ppo_long

    parsed = []
    monkeypatch.setattr(run, "BASE", tmp_path / "arena")
    monkeypatch.setattr(ppo_long, "supervise", parsed.append)
    monkeypatch.setattr(run.subprocess, "Popen", lambda *a, **kw: pytest.fail("launched a process"))
    plan = run.plan("volume", 3, "fixture")
    for job in plan["jobs"]:
        monkeypatch.setattr(run.sys, "argv", job["argv"][3:])
        ppo_long.main()
    assert len(parsed) == 2 and not run.BASE.exists()
    for args, job in zip(parsed, plan["jobs"], strict=True):
        assert args.generations == args.checkpoint_every == run.START + run.UPDATES
        assert args.resume_generation == run.START and args.resume_from == run.MAIN / "train"
        assert not args.continue_run and args.runtime == run.HOST
        assert args.output == run.destination("fixture") / job["arm"]
        assert args.private_gib == 16 and args.available_gib == 3 and args.max_restarts == 0


def panel(reserved):
    lanes = []
    for lane in range(LANES):
        active = lane in reserved
        origins = (dict(encounter=dict(decisions=1024, inherited=0)) if active
                   else dict(fresh=dict(decisions=1024, macro=200, macro_choice=190)))
        fights = [dict(origin="encounter", act=3, room="Boss", boss=2, enemy="TWIN", result="survived",
                       hp_loss=17, prior=None, partial=False, steps=23)] if active else []
        lanes.append(dict(lane=lane, reserved=active, origins=origins, fights=fights,
                          draws={"uniform": 2} if active else {}, resets={"restored": 2} if active else {}))
    share = len(reserved) / LANES
    metric = dict(rollout_id=0, unique=24576, macro_decisions=200 * (24 - len(reserved)),
                  encounter_decision_fraction=share, fresh_decision_fraction=1 - share, seed_decision_fraction=0,
                  encounter_macro_decision_fraction=0, fresh_macro_decision_fraction=1, seed_macro_decision_fraction=0,
                  horizon=1024, minibatch=1024, learner_fast_packed=True, learning_rate=.00005, gamma=1.,
                  gae_lambda=.95, segment_restore_resets=0, replay_save_capture_failures=0, replay_save_restore_failures=0)
    return lanes, metric


def test_report_reconciles_every_rollout_and_excludes_warmup(tmp_path):
    from combat_practice_report import audit, compare, read_arm

    def write(path, items):
        path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")

    def read(allocation):
        lanes, metric = panel(allocation.reserved)
        write(tmp_path / "metrics-trial.jsonl", [dict(metric, rollout_id=i, seconds=100 + i * 6) for i in range(4)])
        write(tmp_path / "episodes-trial.jsonl", [])
        for i in range(8):
            write(tmp_path / f"combat_practice-{i}.jsonl",
                  [dict(rollout=v, lanes=lanes[i * 3:i * 3 + 3]) for v in range(4)])
        return read_arm(tmp_path, allocation, 0, 4)

    control = read(Allocation())
    treatment = read(Allocation(3))
    report = compare(control, treatment, "volume")
    assert treatment["decisions"] == 2 * 24576 and treatment["seconds"] == 12
    assert treatment["dedicated"] == 6 * 1024 and treatment["utilization"] == 1
    assert treatment["enemies"][0]["n"] == 6 and treatment["enemies"][0]["mean_hp_loss"] == 17
    assert report["macro_lost"]["fresh_macro"] == dict(rows=1200, per_second=100., fraction=.125)
    assert report["encounter_change_pp"] == 12.5 and report["exposure_gate"] == "pass"
    assert compare(treatment, treatment, "selection")["exposure_gate"] == "hold"
    assert compare(control, control, "volume")["exposure_gate"] == "hold"
    lanes, metric = panel((0, 8, 16))
    for bad in (lanes[1:], lanes + lanes[:1], [dict(lanes[0], reserved=False), *lanes[1:]]):
        with pytest.raises(ValueError):
            audit(bad, metric, Allocation(3))
    with pytest.raises(ValueError, match="exposure"):
        audit(lanes, dict(metric, fresh_decision_fraction=.91), Allocation(3))
    with pytest.raises(ValueError, match="restore failure"):
        audit([dict(lanes[0], resets={"fallback": 2}), *lanes[1:]], metric, Allocation(3))
    for changed in (dict(macro_choice=201), dict(macro_choice=-1), dict(inherited=1025)):
        lanes, metric = panel((0, 8, 16))
        lanes[1]["origins"]["fresh"].update(changed)
        with pytest.raises(ValueError, match="macro or inherited"):
            audit(lanes, metric, Allocation(3))


def test_multiple_episodes_per_shard_cannot_leak_targets(trial, monkeypatch):
    states = fight_states(death=True)
    states[0]["choices"].append(dict(row=4, col=4, type="Monster"))
    actor = trial(states, uses=1)
    capture(actor)
    monkeypatch.setattr(ppo_actor, "HORIZON", 3)
    actor.collect(2, {})
    data = shard(actor, 2)
    assert data["origin"].tolist() == ["encounter", "fresh", "fresh"]
    assert data["cut"].tolist() == [True, False, True]
    assert data["aux_mask"][:, 3:].tolist() == [[False] * 3, [True] * 3, [True] * 3]
    assert not actor.aux_backfill[0].snapshot()
    last = logs(actor)[-1]
    assert last["origins"]["fresh"]["macro"] == last["origins"]["fresh"]["macro_choice"] == 1
    assert np.diff(data["offsets"]).tolist() == [1, 2, 1]
    assert last["draws"] == {"uniform": 1, "empty": 1}


def test_ordinary_distribution_and_fresh_only_calibration(trial):
    states = fight_states(death=False)
    states[-1]["player"]["hp"] = 68
    actor = trial(states, selection="uncertainty")
    actor.collect(0, {})
    actor.collect(1, {})
    assert not actor.replay_pool.entries
    assert len(actor.replay_pool.calibration.history) == 1
    actor.reset(0, "EVAL", 0)
    assert not actor.episodes[0].replayed and len(actor.replay_pool.calibration.history) == 1


def test_fresh_recovery_keeps_live_episode_until_next_reset(trial):
    states = fight_states(death=True)
    control = trial(states, count=0)
    control.collect(0, {})
    pending = json.loads(json.dumps(control.snapshot()))
    treatment = trial(states)
    treatment.recover(pending)
    assert not treatment.episodes[0].replayed
    treatment.collect(1, {})
    assert logs(treatment)[-1]["origins"]["fresh"]["inherited"] == 1
    treatment.collect(2, {})
    assert shard(treatment, 2)["origin"].item() == "encounter"
    assert logs(treatment)[-1]["origins"]["encounter"].get("inherited", 0) == 0


def test_step_limit_censors_unfinished_practice(trial, monkeypatch):
    states = fight_states(death=True)
    actor = trial(states)
    capture(actor)
    states.insert(2, deepcopy(states[1]))
    monkeypatch.setattr(ppo_actor, "MAX_EPISODE", 1)
    receipt, = actor.collect(2, {})
    row = shard(actor, 2)
    assert receipt["status"] == "step_limit"
    assert row["done"].item() and row["step_limit"].item() and row["reward"].item() == -1.
    assert row["next_v"].item() == row["next_macro_v"].item() == 0.
    assert not row["aux_mask"][0, 3:].any() and not logs(actor)[-1]["fights"]


def test_early_boss_survival_masks_only_unobserved_targets(trial):
    states = fight_states("Boss")
    states[-1] = map_before("RestSite", act=2, floor=0)
    actor = trial(states, minimum=0)
    capture(actor)
    actor.reset(0, "TRAIN", LANES)
    receipt, = actor.collect(2, {})
    data = shard(actor, 2)
    assert receipt["status"] == "truncated" and not data["done"].item()
    assert data["reward"].item() == pytest.approx(.1)
    assert data["next_v"].item() == .3 and data["next_macro_v"].item() == .7
    assert data["aux_mask"][0, 3:].tolist() == [False, True, False]
    assert data["aux_target"][0, 4] == 1.


def test_pair_stop_addresses_only_the_private_supervisor(tmp_path, monkeypatch):
    import combat_practice_run as run

    evidence = run.read(run.REPO / "docs/evidence/ppo-cost-v21618.json")
    assert run.PAUSE_SHA == evidence["frozen"]["source"]["STOP"]
    monkeypatch.setattr(run, "MAIN", tmp_path / "source")
    run.MAIN.mkdir()
    assert not run.paused()
    marker = run.MAIN / "STOP"
    marker.write_text("Test manual pause with full note", encoding="utf-8")
    monkeypatch.setattr(run, "PAUSE_SHA", run.sha(marker))
    assert run.paused()
    marker.write_text("Changed marker", encoding="utf-8")
    assert not run.paused()

    class Process:
        returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            if (tmp_path / "candidate/STOP").exists():
                return self.returncode
            (tmp_path / "STOP").touch()
            return None

    monkeypatch.setattr(run, "paused", lambda: True)
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    monkeypatch.setattr(run.subprocess, "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(RuntimeError, match="Interrupted"):
        run.run_job(tmp_path, {"arm": "candidate", "env": {}, "argv": ["private"]})
    assert (tmp_path / "candidate/STOP").exists()
    with pytest.raises(ValueError):
        run.run_job(tmp_path, {"arm": "control"})
    assert not (tmp_path / "control").exists()


def test_calibration_report_and_unfinished_fights():
    from combat_practice_report import summarize

    lanes, _ = panel(())
    f = dict(origin="fresh", act=3, room="Boss", boss=1, enemy="TWIN", result="survived",
             hp_loss=5, prior=.25, partial=False, steps=7)
    lanes[0]["fights"] = [f, dict(f, result="died", hp_loss=None), dict(f, partial=True),
                          dict(f, result="unknown"), dict(f, boss=2, prior=None)]
    first, second = summarize(lanes, 7)["enemies"]
    assert first["boss"] == 1 and first["n"] == first["unscored"] == 2
    assert first["forecasts"] == 2 and first["predicted"] == .25 and first["observed"] == .5
    assert first["brier"] == .3125 and first["mean_hp_loss"] == 5 and first["hp_count"] == 1
    assert second["boss"] == 2 and second["brier"] is None


def record_boss_path(game, monkeypatch, starts, path):
    """Keep the original public inputs and transitions up to the first win."""
    features, step = game.features, game.step
    latest = None

    def observe(**kwargs):
        nonlocal latest
        ticket, latest = features(**kwargs)
        return ticket, latest

    def advance(ticket, index):
        at_map = game.phase == "map_select" and game.progress()[0] == 3
        command, digest = step(ticket, index)
        if starts:
            path.append((latest, index, command.decode(), digest))
        if at_map:
            starts.append(len(path))
        if game.phase == "game_over":
            # The stock fixture continues with ordinary replays after its win.
            game.features, game.step = features, step
        return command, digest

    monkeypatch.setattr(game, "features", observe)
    monkeypatch.setattr(game, "step", advance)


def verify_reserved_bosses(actor, roots, starts, path, monkeypatch):
    """Replay each suffix through collect and check the actual learner shard."""
    assert len(roots) == len(starts) == 2 and starts[0] == 0 < starts[1] < len(path)
    pool, game = actor.replay_pool, actor.games[0]
    monkeypatch.setattr("online_prefight.ENABLED", True)
    for boss, (root, start) in enumerate(zip(roots, starts, strict=True), 1):
        reference = path[start:]
        actions = iter(reference)

        def fixed_actions(_, rows, **kwargs):
            # Compare before selecting the recorded action. Only logits and
            # value predictions are scripted. No model or optimizer is loaded.
            row, = rows
            expected, action, _, _ = next(actions)
            assert row[:2] == expected[:2]
            np.testing.assert_array_equal(row[2], expected[2])
            logits = np.full((1, len(row[1])), -np.inf)
            logits[0, action] = 0.
            return logits, [.3], [.7]

        monkeypatch.setattr(ppo_actor, "HORIZON", len(reference))
        monkeypatch.setattr(ppo_actor, "infer_np", fixed_actions)
        pool.add(json.loads(json.dumps(root)))
        actor.reset(0, "TRAIN", boss * LANES)
        ep = actor.episodes[0]
        assert ep.replayed and ep.replay_boss2 == (boss == 2) and ep.act3_boss1_paid == (boss == 2)
        assert ep.source == seed(0) and ep.seed == seed(boss * LANES)
        digest = game._game._observation_digest()
        assert digest == root["game"]["expected_digest"]
        receipt, = actor.collect(boss, {})
        data = shard(actor, boss)
        assert receipt["status"] == "terminal" and receipt["win"] and receipt["steps"] == len(reference)
        assert actor.games[0] is game and actor.episodes[0] is None
        assert data["command"].tolist() == [step[2] for step in reference]
        assert data["digest"].tolist() == [step[3] for step in reference]
        rewards = data["reward"][data["reward"] != 0].tolist()
        assert rewards == ([1.5, .02, 4.] if boss == 1 else [4.])
        assert data["done"].tolist() == data["cut"].tolist() == [False] * (len(reference) - 1) + [True]
        assert not data["step_limit"].any() and data["next_v"][-1] == data["next_macro_v"][-1] == 0.
        assert data["aux_mask"][:, 3:].all() and (data["aux_target"][:, 5] == 1).all()
        assert (data["origin"] == "encounter").all() and (data["seed"] == ep.seed).all()
        assert not any(k.startswith(("practice", "pf_", "backfill")) for k in data)
        assert not pool.entries and not pool.calibration.history and not actor.seed_pool.entries
        assert not actor.aux_backfill[0].snapshot() and not actor.save_replay_failures[0]
        report = logs(actor)[-1]
        assert report["reserved"] and report["draws"] == {"uniform": 1} and report["resets"] == {"restored": 1}
        assert [(f["boss"], f["result"]) for f in report["fights"]] == [
            (i, "survived") for i in range(boss, 3)]
        macro = ~data["combat"]
        choices = macro & (np.diff(data["offsets"]) > 1)
        counts = Counter(decisions=len(reference), macro=int(macro.sum()), macro_choice=int(choices.sum()))
        assert set(report["origins"]) == {"encounter"} and Counter(report["origins"]["encounter"]) == counts
        assert counts["macro"] == sum(not row[0][0] for row, *_ in reference)
        print(json.dumps(dict(boss=boss, digest=digest, counts=counts, rewards=rewards,
                              status=receipt["status"], fights=report["fights"])))


def test_reserved_boss_shards_against_original_path(trial, late_boss_states, monkeypatch):
    states = late_boss_states
    original = trial(states, count=0, minimum=0, min_act=3)
    starts, path = [], []
    record_boss_path(original.games[0], monkeypatch, starts, path)
    monkeypatch.setattr(ppo_actor, "HORIZON", 9)
    original.collect(0, {})
    roots = [item for item, _ in original.replay_pool.entries]
    actor = trial(states, uses=1)
    verify_reserved_bosses(actor, roots, starts, path, monkeypatch)


def verify_saved_boss_starts(actor, summary):
    """Use the same dedicated host for two independent live-lane prefixes."""
    from combat_practice_run import MAIN, START, read

    saved = read(MAIN / "train" / f"boundary-{START}.json")
    lanes = [lane for group in saved["actors"] for lane in group["lanes"]]
    assert [row["boss"] for row in summary["act3_bosses"]] == [1, 2]
    game = actor.games[0]
    for row in summary["act3_bosses"]:
        lane = lanes[row["lane"]]
        actor.replay_pool.add(lane["ep"]["replay_candidate"])
        actor.reset(0, "TRAIN", (2 + row["boss"]) * LANES)
        ep = actor.episodes[0]
        assert ep.replayed and ep.source == lane["ep"]["seed"] and ep.replay_boss2 == (row["boss"] == 2)
        assert game._game._observation_digest() == row["start_digest"]
        for command in candidate_suffix(lane):
            game.features(include_teacher=False, native_menu=True)
            if game.phase == "card_select":
                indices = [int(i) for i in command["args"].get("indices", "").split(",") if i]
                action = ppo_timed.selected_cards(game._state, indices, game._game._observation_digest())
            else:
                action, = [a for a in game._pending[1] if a.command() == command]
            actual, _ = game.dispatch(action)
            assert json.loads(actual) == command
        assert game._game._observation_digest() == row["boundary_digest"]
        print(json.dumps(dict(saved_lane=row["lane"], matched_commands=row["remaining_commands"],
                              matched_start=True, matched_boundary=True)))
    assert not actor.save_replay_failures[0] and not actor.replay_pool.entries


def test_native_dedicated_boss_restore(tmp_path, monkeypatch):
    """Separate, explicitly scheduled engine gate. Never run in the offline test command."""
    import os
    if os.getenv("COMBAT_PRACTICE_NATIVE_FIXTURE") != "1":
        pytest.skip("Set COMBAT_PRACTICE_NATIVE_FIXTURE=1 only in a reserved CPU host window")
    from combat_practice_run import HOST, verify_inputs
    if ppo_timed.SCHEMA != 13 or ppo_timed.PATCH_RUNTIME != HOST or os.getenv("PUBLIC_COMMIT_SMITH") != "1":
        pytest.fail("Use Schema 13, committed upgrades and the pinned training host")
    _, summary = verify_inputs()

    roots = []
    hosts = []
    starts, path = [], []
    original = fixtures.OneLaneActor

    class Capture(EncounterPool):
        def add(self, snapshot):
            roots.append(deepcopy(snapshot))
            super().add(snapshot)

    class Collector(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            hosts.append(self.save_replay_host)
            record_boss_path(self.games[0], scoped, starts, path)

    # Reuse the v0.114 host fixture's actual map saves, ordered relic checks,
    # digest comparisons and full command replays. Only the setup save is edited.
    with monkeypatch.context() as scoped:
        scoped.setattr(fixtures, "OneLaneActor", Collector)
        scoped.setattr(ppo_actor, "EncounterPool", Capture)
        fixtures.test_native_save_backed_replay_of_both_act3_bosses(tmp_path, scoped)
    assert len(roots) == 2 and len(hosts) == 1
    monkeypatch.setenv("PUBLIC_ACT_LIST", "seeded")
    monkeypatch.setenv("COMBAT_PRACTICE_ALLOCATION", '{"lanes":3}')
    pool = PracticePool(2, 1)
    directory = tmp_path / "dedicated"
    directory.mkdir()
    actor = practice_actor(original)(0, directory, directory, replay=ReplayConfig(fraction=.12, save_backed=True),
                                     replay_pool=pool, save_replay_host=hosts[0])
    try:
        verify_reserved_bosses(actor, roots, starts, path, monkeypatch)
        verify_saved_boss_starts(actor, summary)
    finally:
        actor.close()
