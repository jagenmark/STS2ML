"""CPU coverage of encounter replay through the public PPO actor and logs."""

import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import BoundedSemaphore
from pathlib import Path
from statistics import median
from threading import Barrier
from unittest.mock import Mock, patch
import json

import numpy as np
import pytest

import ppo_actor
import rollout
from encounter_replay import (
    ReplayConfig, ReplayManager, SAVE_REPLAY_KIND, SeedReplayConfig, SeedReplayPool, add_replay_arguments,
)
from pipeline_state import EpisodeSteps, LANES, REWARD_WEIGHTS
from ppo_timed import MAX_SEGMENT_RESTORE_FAILURES, TimedActor, checkpoint_snapshot, write_episode_receipts
from schema10_credit import split_advantages


class OneLaneActor(TimedActor):
    lanes = 1
    panel = []


class FakeMemory:
    def __init__(self, _):
        self.visited = []

    def snapshot(self):
        return {"visited": self.visited}

    def restore(self, saved):
        self.visited = saved["visited"]


def decision(phase, hp, *, act=1, floor=5, room="Monster", in_combat=None):
    if in_combat is None:
        in_combat = phase == "combat_play"
    return dict(decision=phase, player=dict(hp=hp), in_combat=in_combat,
                context=dict(act=act, floor=floor, room_type=room), victory=False)


@pytest.fixture
def make_actor(tmp_path, monkeypatch):
    actors = []

    def create(states, replay=ReplayConfig(), *, restore_error=False, seed_replay=None, seed_pool=None, schema=10):
        class FakeGame:
            phase = rollout.Rollout.phase
            progress = rollout.Rollout.progress
            act3_boss1_cleared = rollout.Rollout.act3_boss1_cleared
            act_name = "Overgrowth"

            def __init__(self, _):
                self._game = self
                self.forks = []
                self.restores = []
                self.resets = []
                self.actions = []
                self.save_requests = []
                self.save_restores = []
                self.identity = {"ascension": 10}
                self.act_list = "default"
                self.closed = False

            def reset(self, seed):
                self.seed = seed
                self.position = 0
                self.specification = dict(seed=seed, ascension=10)
                self.history = []
                self.save_replay_origin = None
                self._pending = None
                self.resets.append(seed)
                self._state = states[0]
                self.observed_history = rollout.PublicHistory()
                self.macro = FakeMemory(self._state)
                self.selected, self.cursor, self.previous_choice = [], 0, None

            def _observation_digest(self):
                return json.dumps(self._state, sort_keys=True)

            def fork(self):
                self.forks.append(self.position)
                return rollout.native.ReplayFork(self.specification, tuple(self.history), str(self.position))

            def restore(self, fork):
                self.restores.append(fork)
                if restore_error:
                    self.close()
                    raise rollout.native.NativeError("Replay diverged from expected public state")
                self.seed = fork.specification["seed"]
                self.specification = fork.specification
                self.history = list(fork.history)
                self.position = int(fork.expected_digest)
                return states[self.position]

            def _request(self, command):
                assert command["cmd"] == "write_continue_save" and self.phase == "map_select"
                path = Path(command["path"])
                self.save_requests.append(path)
                path.write_text(json.dumps(dict(seed=self.seed, position=self.position)), encoding="utf-8")
                return {"success": True}

            def _request_observation(self, command):
                assert command["cmd"] == "save_restore" and command["load"]["cmd"] == "load_save"
                self.save_restores.append(command)
                save = json.loads(command["load"]["json"])
                self.position = save["position"] + len(command["prefix"])
                self.seed = save["seed"]
                state = states[self.position]
                return state, json.dumps(state, sort_keys=True)

            def _install_observation(self, state, fingerprint):
                self._state = state

            def features(self, **_):
                doc = np.array([self._state["in_combat"]], dtype=np.int16)
                actions = [Mock(args=dict(col=n["col"], row=n["row"]))
                           for n in self._state.get("choices", [])]
                self._pending = (None, actions)
                return None, (doc, [doc] * max(1, len(actions)), np.zeros(max(1, len(actions))))

            def step(self, ticket, action):
                self.actions.append(self.phase)
                self.macro.visited.append(self.position)
                choices = self._pending[1] if self._pending else []
                command = (dict(cmd="action", action="select_map_node", args=choices[action].args)
                           if choices else dict(cmd="action", action="end_turn", args={}))
                self._pending = None
                self.history.append(command)
                self.observed_history.observe(self._state, command)
                self.previous_choice = command
                self.position += 1
                self._state = states[self.position]
                return b"action", str(self.position)

            def close(self):
                self.closed = True

        def inference(weights, rows, **kwargs):
            return np.zeros((len(rows), max(len(row[1]) for row in rows))), np.zeros(len(rows)), np.zeros(len(rows))

        monkeypatch.setattr(ppo_actor, "Rollout", FakeGame)
        # Actor construction and TimedActor snapshot/restore must use the same schema.
        monkeypatch.setattr(ppo_actor, "SCHEMA", schema)
        monkeypatch.setattr("ppo_timed.SCHEMA", schema)
        monkeypatch.setattr(ppo_actor, "HORIZON", 1)
        monkeypatch.setattr(ppo_actor, "infer_np", inference)
        monkeypatch.setattr(rollout, "MacroMemory", FakeMemory)
        actor = OneLaneActor(0, tmp_path, tmp_path, replay=replay, seed_replay=seed_replay, seed_pool=seed_pool)
        actors.append(actor)
        return actor

    yield create
    for actor in actors:
        actor.close()


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_segment_restore_resets_only_failed_lanes_and_shares_budget(make_actor, monkeypatch, capsys, failures):
    states = [decision("event_choice", 70, floor=1, room="Event"),
              decision("map_select", 58, floor=9, room="Map")]
    errors = [
        rollout.native.NativeError("Combat ended without a completed room: Monster"),
        rollout.native.NativeError("Replay diverged from expected public state"),
        TimeoutError("Host restore timed out"),
    ]
    budget = BoundedSemaphore(MAX_SEGMENT_RESTORE_FAILURES)
    for lane in range(4):
        actor = make_actor(states)
        actor.i = lane
        actor.reset(0, "TRAIN", lane)
        actor.ordinal[0] = 1
        game = actor.games[0]
        game.step(None, 0)
        actor.episodes[0].observe(game)
        game.selected, game.cursor = [1], 2
        boundary = actor.snapshot()
        if lane == 2:
            boundary["lanes"][0]["ep"].update(replayed=True, replay_act=1, replay_floor=9)

        actor.replace(0)
        failed_game = actor.games[0]
        actor.replay = ReplayConfig(fraction=1)
        actor.panel = ["practice must be skipped on a fresh reset"]
        replay = Mock(side_effect=AssertionError("replay attempted during fresh reset"))
        monkeypatch.setattr(actor, "start_replay", replay)
        if lane < failures:
            def fail(_):
                failed_game.close()
                raise errors[lane]

            monkeypatch.setattr(failed_game, "restore", fail)
            if lane == MAX_SEGMENT_RESTORE_FAILURES:
                with pytest.raises(RuntimeError, match="Segment restore limit exceeded at lane 2") as exc:
                    actor.recover(boundary, budget)
                assert exc.value.__cause__ is errors[lane]
                assert actor.games[0] is failed_game and actor.episodes[0] is None
                continue

        actor.recover(boundary, budget)
        game, ep = actor.games[0], actor.episodes[0]
        replay.assert_not_called()
        if lane < failures:
            assert failed_game.closed and game is not failed_game
            assert ep.seed == ep.source and ep.seed.endswith(f"_{LANES + lane:07d}")
            assert ep.floors == [1, 0, 0] and ep.start_floor == 1 and ep.steps == 0
            assert not ep.replayed and ep.replay_candidate is None
            assert game.selected == [] and game.cursor == 0 and game.macro.visited == []
            assert actor.ordinal == [2] and boundary["ordinal"] == [1]
            row, = actor.recovery_receipts
            assert (row["status"], row["phase"], row["lane"], row["error"]) == (
                "host_error", "segment_restore", lane, str(errors[lane]))
        else:
            assert game is failed_game and ep.floors == [9, 0, 0]
            assert game.selected == [1] and game.cursor == 2 and game.macro.visited == [0]
            assert actor.ordinal == [1] and not actor.recovery_receipts
    assert capsys.readouterr().err.count("to fresh F1 seed") == min(failures, MAX_SEGMENT_RESTORE_FAILURES)


def test_segment_restore_validation_and_fresh_reset_failures_propagate(make_actor, monkeypatch):
    actor = make_actor([decision("event_choice", 70, floor=1, room="Event")])
    actor.reset(0, "TRAIN", 0)
    boundary = actor.snapshot()
    actor.replace(0)
    budget = BoundedSemaphore(1)
    invalid = rollout.native.NativeError("Replay act list does not match the native session")
    game = actor.games[0]
    monkeypatch.setattr(game, "restore", Mock(side_effect=invalid))
    with pytest.raises(rollout.native.NativeError, match="Replay act list"):
        actor.recover(boundary, budget)
    assert actor.games[0] is game

    def fail(_):
        game.close()
        raise rollout.native.NativeError("Combat ended without a completed room: Monster")

    monkeypatch.setattr(game, "restore", fail)
    reset = Mock(side_effect=rollout.native.NativeError("Fresh reset failed"))
    monkeypatch.setattr(actor, "reset", reset)
    with pytest.raises(rollout.native.NativeError, match="Fresh reset failed"):
        actor.recover(boundary, budget)
    reset.assert_called_once_with(0, "TRAIN", 0, fresh=True)
    assert not actor.recovery_receipts


@pytest.fixture
def double_boss_states():
    cleared = decision("map_select", 70, act=3, floor=16, room="Map")
    cleared["act3_boss1_cleared"] = True
    victory = decision("game_over", 35, act=3, floor=17, room="Boss")
    victory["victory"] = True
    return [
        decision("combat_play", 70, floor=16, room="Boss"),
        decision("map_select", 70, act=2, floor=0, room="Map"),
        decision("combat_play", 70, act=2, floor=16, room="Boss"),
        decision("map_select", 70, act=3, floor=0, room="Map"),
        decision("combat_play", 70, act=3, floor=16, room="Boss"),
        decision("combat_play", 70, act=3, floor=16, room="Boss"),
        cleared,
        decision("combat_play", 70, act=3, floor=17, room="Boss"),
        decision("combat_play", 35, act=3, floor=17, room="Boss"),
        victory,
    ]


def collect_reward(actor, version):
    actor.collect(version, {})
    with np.load(actor.folder / f"g{version:03d}-actor00.npz") as shard:
        assert np.issubdtype(shard["parts"].dtype, np.integer)
        return tuple(shard["parts"][0]), shard["reward"].item()


def test_double_boss_bonus_is_awarded_once(make_actor, double_boss_states):
    actor = make_actor(double_boss_states)
    steps = [collect_reward(actor, version) for version in range(len(double_boss_states) - 1)]
    parts, rewards = zip(*steps, strict=True)
    assert parts == (
        (0, 2, 0, 0), (16, 0, 0, 0), (0, 10, 0, 0), (16, 0, 0, 0),
        (0, 0, 0, 0), (0, 30, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0),
    )
    assert rewards == pytest.approx((0.10, 0.32, 0.50, 0.32, 0.0, 1.50, 0.02, 0.0, 4.0))


def test_boss_one_combat_action_gets_direct_advantage(make_actor, double_boss_states, monkeypatch):
    actor = make_actor(double_boss_states)
    for version in range(5):
        actor.collect(version, {})
    monkeypatch.setattr(ppo_actor, "HORIZON", 2)
    actor.collect(5, {})
    with np.load(actor.folder / "g005-actor00.npz") as shard:
        assert shard["combat"].tolist() == [True, False]
        assert shard["next_combat"].tolist() == [False, True]
        assert shard["parts"][:, 1].tolist() == [30, 0]
        advantage, _ = split_advantages(
            shard["reward"], shard["value"], shard["next_v"], shard["done"], shard["cut"],
            shard["combat"], shard["next_combat"], shard["macro_v"], shard["next_macro_v"],
            gamma=0.99, lam=0.95,
        )
    assert advantage == pytest.approx([1.50, 0.02])


@pytest.mark.parametrize("kind,act,room,isolated", [
    (SAVE_REPLAY_KIND, 1, "Monster", True),
    (SAVE_REPLAY_KIND, 2, "Boss", True),
    (SAVE_REPLAY_KIND, 3, "Elite", True),
    (SAVE_REPLAY_KIND, 3, "Boss", False),
    ("seed", 3, "Monster", False),
    ("encounter", 1, "Monster", False),  # legacy replay continues beyond combat
])
def test_encounter_death_run_targets(make_actor, kind, act, room, isolated):
    start = decision("combat_play", 5, room=room)
    start.update(round=1)
    final = decision("game_over", 0, act=act, room=room)
    final["player"]["schema12_end_combat_hp"] = 0.0
    actor = make_actor([start, final], schema=12)
    actor.reset(0, "TRAIN", 0)
    ep = actor.episodes[0]
    start["context"]["act"] = ep.act = act
    ep.replay_kind, ep.replay_act, ep.replay_room = kind, act, room
    ep.replay_floor, ep.replay_boss2 = 5, True
    actor.collect(0, {})
    with np.load(actor.folder / "g000-actor00.npz") as shard:
        assert shard["done"].item() and shard["next_v"].item() == 0
        assert shard["aux_mask"][0].tolist() == [
            True, False, False, not isolated, not isolated or room == "Boss", not isolated
        ]


@pytest.mark.parametrize("outcome,reward", [("terminal", 0.0), ("step_limit", -1.0), ("truncated", 0.0)])
def test_episode_end_reward_and_bootstrap(make_actor, monkeypatch, outcome, reward):
    final = decision("game_over", 0) if outcome == "terminal" else decision("card_reward", 70)
    actor = make_actor([decision("combat_play", 70), final])
    actor.reset(0, "TRAIN", 0)
    ep = actor.episodes[0]
    if outcome == "truncated":
        ep.replay_kind = SAVE_REPLAY_KIND
        ep.replay_act, ep.replay_floor, ep.replay_room = 1, 5, "Monster"
    monkeypatch.setattr(ppo_actor, "MAX_EPISODE", 1)
    monkeypatch.setattr(ppo_actor, "infer_np", lambda _, rows, **kw: (
        np.zeros((len(rows), 1)), np.full(len(rows), 0.3), np.full(len(rows), 0.7)))

    receipt, = actor.collect(0, {})
    terminal = outcome != "truncated"
    assert receipt["status"] == outcome
    with np.load(actor.folder / "g000-actor00.npz") as shard:
        assert shard["parts"][0].tolist() == [0, 0, 0, int(outcome == "terminal")]
        assert shard["reward"].item() == reward
        assert shard["step_limit"].item() == (outcome == "step_limit")
        assert shard["done"].item() == terminal and shard["cut"].item()
        assert shard["next_v"].item() == (0.0 if terminal else 0.3)
        assert shard["next_macro_v"].item() == (0.0 if terminal else 0.7)


def test_host_failure_before_successor_inference_zeroes_bootstrap(make_actor, monkeypatch):
    states = [decision("combat_play", 70), decision("combat_play", 50), decision("combat_play", 40)]
    actor = make_actor(states)
    monkeypatch.setattr(ppo_actor, "HORIZON", 2)
    monkeypatch.setattr(ppo_actor, "infer_np", lambda _, rows, **kw: (
        np.zeros((len(rows), 1)), np.full(len(rows), 0.3), np.full(len(rows), 0.7)))
    game = actor.games[0]
    original = game.features

    def features(**kwargs):
        if game.position == 1:
            raise rollout.native.NativeError("successor observation lost")
        return original(**kwargs)

    monkeypatch.setattr(game, "features", features)
    receipt, = actor.collect(0, {})
    assert receipt["status"] == "host_error"
    with np.load(actor.folder / "g000-actor00.npz") as shard:
        assert shard["seed"][0] != shard["seed"][1]
        assert shard["done"][0] and shard["cut"][0] and not shard["next_combat"][0]
        assert shard["value"][0] == 0.3 and shard["macro_v"][0] == 0.7
        assert shard["next_v"][0] == shard["next_macro_v"][0] == shard["reward"][0] == 0


def test_double_boss_bonus_is_not_repeated_in_encounter_replay(make_actor, double_boss_states):
    actor = make_actor(double_boss_states, ReplayConfig(fraction=1, min_act=3, max_uses=1))
    for version in range(len(double_boss_states) - 1):
        actor.collect(version, {})

    assert collect_reward(actor, 9) == ((0, 0, 0, 0), 0.0)
    ep = actor.episodes[0]
    assert ep.replayed and (ep.replay_act, ep.replay_floor) == (3, 17)
    assert ep.bosses >= {(3, 16), (3, 17)}
    assert ep.act3_boss1_paid
    assert collect_reward(actor, 10) == ((0, 0, 1, 0), 4.0)


def test_double_boss_bonus_is_paid_once_in_seed_replay(make_actor, double_boss_states):
    config = SeedReplayConfig(fraction=1, min_act=3, min_visits=1)
    actor = make_actor(double_boss_states, seed_replay=config)
    actor.games[0].reset("previous-seed")
    actor.seed_pool.observe(
        dict(act=3, floor=17, room="Boss", encounter="BOSS_TWO"),
        "previous-seed", actor.games[0]._observation_digest(),
    )
    actor.reset(0, "TRAIN", LANES)
    assert actor.episodes[0].replayed and actor.episodes[0].replay_kind == "seed"
    assert [collect_reward(actor, version)[0][1] for version in range(len(double_boss_states) - 1)] == [
        2, 0, 10, 0, 0, 30, 0, 0, 0,
    ]


def test_boss_one_reward_screen_and_map_confirmation_do_not_pay_twice(make_actor, double_boss_states):
    reward = decision("card_reward", 70, act=3, floor=16, room="Boss")
    reward["act3_boss1_cleared"] = True
    states = double_boss_states[:6] + [reward] + double_boss_states[6:]
    actor = make_actor(states)
    for version in range(5):
        actor.collect(version, {})
    assert collect_reward(actor, 5) == ((0, 30, 0, 0), 1.50)
    boundary = json.loads(json.dumps(actor.snapshot()))
    resumed = make_actor(states)
    resumed.recover(boundary)
    assert collect_reward(resumed, 6) == ((0, 0, 0, 0), 0.0)
    assert collect_reward(resumed, 7) == ((1, 0, 0, 0), pytest.approx(0.02))


@pytest.mark.parametrize(
    "steps,boss_floors,legacy,expected_reward",
    [
        (5, {16}, False, ((0, 30, 0, 0), 1.50)),
        (6, {16}, False, ((1, 0, 0, 0), pytest.approx(0.02))),
        (7, {16, 17}, False, ((0, 0, 0, 0), 0.0)),
        (6, {16}, True, ((1, 30, 0, 0), pytest.approx(1.52))),
        (7, {16, 17}, True, ((0, 0, 0, 0), 0.0)),
    ],
    ids=["before-kill", "between-bosses", "in-boss-two", "legacy-between-bosses", "legacy-boss-two"],
)
def test_double_boss_bonus_across_checkpoint_resume(make_actor, double_boss_states, steps, boss_floors, legacy,
                                                   expected_reward):
    actor = make_actor(double_boss_states)
    for version in range(steps):
        actor.collect(version, {})
    lanes, _ = json.loads(json.dumps(checkpoint_snapshot(lambda _: [actor.snapshot()], actor.seed_pool)))
    assert {floor for act, floor in lanes[0]["lanes"][0]["ep"]["bosses"] if act == 3} == boss_floors
    if legacy:
        saved_episode = lanes[0]["lanes"][0]["ep"]
        del saved_episode["act3_boss1_paid"]
        del saved_episode["act3_boss1_pending"]

    resumed = make_actor(double_boss_states)
    resumed.recover(lanes[0])
    assert collect_reward(resumed, steps) == expected_reward
    for version in range(steps + 1, len(double_boss_states) - 1):
        assert collect_reward(resumed, version)[0][1] == 0


def test_zero_fraction_skips_snapshots_pool_and_restore(make_actor, monkeypatch):
    def unexpected(*args):
        pytest.fail("inactive replay invoked replay machinery")

    monkeypatch.setattr(ppo_actor, "EncounterPool", unexpected)
    monkeypatch.setattr(ppo_actor, "snapshot_game", unexpected)
    monkeypatch.setattr(ppo_actor, "Random", unexpected)
    states = [decision("combat_play", 70), decision("game_over", 0)]
    actor = make_actor(states, ReplayConfig(fraction=0))
    receipts = [actor.collect(version, {})[0] for version in (0, 1)]
    assert actor.replay_pool is None
    assert actor.games[0].forks == actor.games[0].restores == []
    assert actor.games[0].actions == ["combat_play", "combat_play"]
    assert [row["seed"] for row in receipts] == actor.games[0].resets
    assert [row["status"] for row in receipts] == ["terminal", "terminal"]
    assert all("replayed" not in row and row["steps"] == 1 for row in receipts)


@pytest.mark.parametrize(
    "phase,hp,on_death,min_act,qualifies,expected_forks",
    [
        ("game_over", 0, True, 1, True, [0]),
        ("game_over", 0, False, 1, False, [0]),
        ("card_reward", 35, False, 1, True, [0]),
        ("card_reward", 36, False, 1, False, [0]),
        ("card_reward", 35, True, 2, False, []),
    ],
)
def test_encounter_qualification(make_actor, phase, hp, on_death, min_act, qualifies, expected_forks):
    states = [decision("combat_play", 70), decision(phase, hp)]
    config = ReplayConfig(fraction=1, min_hp_loss=71 if phase == "game_over" else 35,
                          on_death=on_death, min_act=min_act)
    actor = make_actor(states, config)
    actor.collect(0, {})
    assert actor.games[0].forks == expected_forks
    assert (actor.replay_pool.take(0) is not None) == qualifies


def test_replay_continues_after_combat_keeps_new_episode_id_and_writes_jsonl(make_actor, tmp_path):
    states = [decision("map_select", 70, floor=4, room="Map"), decision("combat_play", 70),
              decision("card_select", 50, in_combat=True), decision("card_reward", 35),
              decision("shop", 35, floor=6, room="Shop"), decision("game_over", 0, floor=6)]
    actor = make_actor(states, ReplayConfig(fraction=1, max_uses=1))
    for version in range(5):
        normal = actor.collect(version, {})
    game = actor.games[0]
    assert game.forks == [1]
    assert normal[0]["floor"] == 6 and "replayed" not in normal[0]

    seen = EpisodeSteps()
    for version in range(5, 9):
        replayed = actor.collect(version, {})
        with np.load(tmp_path / f"g{version:03d}-actor00.npz") as shard:
            seed = shard["seed"].item()
            seen.record(0, seed, shard["episode_step"].item())
            assert seed.endswith(f"_{LANES:07d}")
        if version == 5:
            assert game.macro.visited == [0, 1]
    assert game.actions[-4:] == ["combat_play", "card_select", "card_reward", "shop"]
    assert game.forks == [1]
    assert actor.replay_pool.take(0) is None
    assert replayed[0]["source"] == normal[0]["seed"] != replayed[0]["seed"]

    path = tmp_path / "episodes-0.jsonl"
    with path.open("w") as stream:
        write_episode_receipts(stream, 8, [{"episodes": replayed}])
    row = json.loads(path.read_text())
    assert (row["replayed"], row["replay_act"], row["replay_floor"]) == (True, 1, 5)
    assert (row["floor"], row["steps"], row["status"]) == (6, 4, "terminal")


def test_fifo_and_use_limit_shared_by_actors():
    with ReplayManager() as manager:
        pool = manager.EncounterPool(2, 2)
        pool.add("old")
        pool.add("middle")
        assert pool.take(0) == "old"
        pool.add("new")
        assert pool.take(0) == pool.take(0) == "middle"
        assert pool.take(0) == pool.take(0) == "new"
        assert pool.take(0) is None


def test_replay_restore_error_starts_clean_normal_episode(make_actor):
    states = [decision("combat_play", 70), decision("game_over", 0)]
    actor = make_actor(states, ReplayConfig(fraction=1, max_uses=1), restore_error=True)
    actor.collect(0, {})
    failed_game = actor.games[0]
    rows = actor.collect(1, {})
    assert len(failed_game.restores) == 1 and failed_game.closed
    assert actor.generations == [2] and len(rows) == 1
    assert rows[0]["status"] == "terminal" and "replayed" not in rows[0]
    assert rows[0]["seed"] == actor.games[0].resets[0]


def test_boundary_preserves_candidate_and_active_replayed_flag(make_actor):
    states = [decision("combat_play", 70), decision("card_select", 50, in_combat=True),
              decision("game_over", 0)]
    config = ReplayConfig(fraction=1, max_uses=1)
    actor = make_actor(states, config)
    actor.collect(0, {})
    start = json.loads(json.dumps(actor.snapshot()))
    saved = make_actor(states, config)
    saved.recover(start)
    assert saved.collect(1, {})[0]["status"] == "terminal"
    saved.collect(2, {})
    boundary = json.loads(json.dumps(saved.snapshot()))
    resumed = make_actor(states, config)
    resumed.recover(boundary)
    row, = resumed.collect(3, {})
    assert row["replayed"] is True and row["steps"] == 2
    assert resumed.replay_pool.take(0) is None


def test_boundary_drops_a_replay_when_native_restore_fails(make_actor):
    states = [decision("combat_play", 70), decision("card_select", 50, in_combat=True),
              decision("game_over", 0)]
    config = ReplayConfig(fraction=1, max_uses=1)
    actor = make_actor(states, config)
    for version in range(3):
        actor.collect(version, {})
    boundary = json.loads(json.dumps(actor.snapshot()))
    resumed = make_actor(states, config, restore_error=True)
    resumed.recover(boundary)
    assert resumed.episodes == [None] and resumed.generations == [2]
    resumed.collect(3, {})
    assert resumed.episodes[0].replayed is False
    assert resumed.episodes[0].seed.endswith(f"_{LANES * 2:07d}")


@pytest.mark.parametrize("enabled_at_boundary", [True, False])
def test_boundary_respects_first_combat_decision(make_actor, enabled_at_boundary):
    states = [decision("card_select", 70, in_combat=True), decision("combat_play", 70),
              decision("game_over", 0)]
    actor = make_actor(states, ReplayConfig(fraction=float(enabled_at_boundary)))
    actor.reset(0, "TRAIN", 0)
    boundary = json.loads(json.dumps(actor.snapshot()))
    resumed = make_actor(states, ReplayConfig(fraction=1))
    resumed.recover(boundary)
    resumed.collect(0, {})
    resumed.collect(1, {})
    assert resumed.games[0].forks == ([1] if enabled_at_boundary else [])
    assert (resumed.replay_pool.take(0) is not None) == enabled_at_boundary


def test_evaluation_never_draws_from_replay_pool(make_actor):
    states = [decision("combat_play", 70), decision("game_over", 0)]
    actor = make_actor(states, ReplayConfig(fraction=1, max_uses=1))
    actor.collect(0, {})
    actor.reset(0, "EVAL", 0)
    assert actor.games[0].restores == []
    assert actor.replay_pool.take(0) is not None


def test_missing_terminal_combat_hp_is_normalized_before_digest(monkeypatch):
    monkeypatch.setattr(rollout.numeric, "SCHEMA", 13)
    session = object.__new__(rollout.PrivateSession)
    def receive(state):
        digest = rollout.native.digest(state)
        monkeypatch.setattr(rollout.native.NativeSession, "_request_observation",
                            lambda self, command: (state, digest))
        return session._request_observation({})
    player = dict(hp=0, schema12_enemy_hp_loss=56)
    lost = dict(decision="game_over", victory=False, player=player)
    complete = dict(lost, player=dict(player, schema12_end_combat_hp=0))
    assert receive(lost) == receive(complete) == (complete, rollout.native.digest(complete))
    assert "schema12_end_combat_hp" not in player
    for other in (dict(lost, victory=True), dict(lost, decision="combat_play"),
                  dict(lost, player={"hp": 0}), dict(lost, player=dict(player, hp=1)),
                  dict(lost, player=dict(player, schema12_end_combat_hp=.12))):
        assert receive(other) == (other, rollout.native.digest(other))
    monkeypatch.setattr(rollout.numeric, "SCHEMA", 12)
    assert receive(lost) == (lost, rollout.native.digest(lost))


def test_native_replay_restores_exact_combat_start(tmp_path):
    if rollout.PATCH_RUNTIME is None:
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to test the CPU game host")
    actor = OneLaneActor(0, tmp_path, tmp_path, replay=ReplayConfig(fraction=1, max_uses=1))
    try:
        actor.reset(0, "TRAIN", 0)
        game, ep = actor.games[0], actor.episodes[0]
        for _ in range(12):
            if game.phase == "combat_play":
                break
            ticket, _ = game.features(include_teacher=False)
            index = 0
            if game.phase == "map_select":
                node = next(n for n in game._state["choices"] if n["type"] == "Monster")
                index = next(i for i, action in enumerate(game._pending[1])
                             if all(action.args[key] == node[key] for key in ("row", "col")))
            game.step(ticket, index)
            ep.observe(game)
            actor.observe_encounter(game, ep)
        assert game.phase == "combat_play"
        assert ep.replay_candidate is not None
        prefix = ep.replay_candidate["game"]["fork"]
        assert isinstance(prefix, rollout.ReplayPrefix)
        expected_fork = prefix.materialize()
        assert tuple(expected_fork["history"]) == game._game.fork().history
        assert expected_fork["expected_digest"] == game._game._observation_digest()
        observation = game._state
        _, before = game.features(include_teacher=False)
        commands = []
        for _ in range(60):
            terminal = game.phase == "game_over"
            if terminal:
                break
            ticket, _ = game.features(include_teacher=False)
            index = next(i for i, action in enumerate(game._pending[1]) if action.kind == "end_turn")
            commands.append(game.step(ticket, index))
            _, _, won, died = ep.observe(game)
            assert not won
            actor.observe_encounter(game, ep, terminal=game.phase == "game_over", died=bool(died))
        assert game.phase == "game_over"
        assert len(prefix.commands) > prefix.length
        assert prefix.materialize() == expected_fork
        actor.finish(0, "terminal")
        actor.reset(0, "TRAIN", LANES)
        assert actor.episodes[0].replayed is True
        assert game._state == observation
        _, after = game.features(include_teacher=False)
        assert before[0] == after[0] and before[1] == after[1]
        np.testing.assert_array_equal(before[2], after[2])
        for expected in commands:
            ticket, _ = game.features(include_teacher=False)
            index = next(i for i, action in enumerate(game._pending[1]) if action.kind == "end_turn")
            assert game.step(ticket, index) == expected
    finally:
        actor.close()


def test_configuration_defaults_env_cli_and_resume(monkeypatch):
    parser = argparse.ArgumentParser()
    add_replay_arguments(parser)
    for name in ReplayConfig().environment():
        monkeypatch.delenv(name, raising=False)
    assert ReplayConfig.resolve(parser.parse_args([])) == ReplayConfig(0, 35, True, 1, 3, 256)
    assert ReplayConfig().metadata() == {}
    for name, value in ReplayConfig(0.25, 28, False, 2, 4, 10).environment().items():
        monkeypatch.setenv(name, value)
    args = parser.parse_args(["--replay-fraction", "0.5", "--replay-on-death", "--replay-pool-size", "16"])
    assert ReplayConfig.resolve(args) == ReplayConfig(0.5, 28, True, 2, 4, 16)
    args = parser.parse_args(["--no-replay-on-death", "--replay-min-act", "3"])
    assert ReplayConfig.resolve(args) == ReplayConfig(0.25, 28, False, 3, 4, 10)
    for name in ReplayConfig().environment():
        monkeypatch.delenv(name)
    saved = ReplayConfig(0.5, 28, False, 3, 4, 10)
    assert ReplayConfig.resolve(saved=saved.metadata()["encounter_replay"]) == saved
    monkeypatch.setenv("PUBLIC_REPLAY_FRACTION", "nan")
    with pytest.raises(ValueError, match="between 0 and 1"):
        ReplayConfig.resolve()

def fight(*ids, phase="combat_play", floor=5):
    state = decision(phase, 40, floor=floor)
    board = state if phase == "combat_play" else state.setdefault("combat_state", {})
    board["enemies"] = [dict(id="MONSTER." + ident) for ident in ids]
    return state


def test_frozen_identity_survival_and_later_event_death(make_actor):
    states = [fight("B", "A", "A", phase="card_select"), fight("reinforcement"),
              decision("card_reward", 5), decision("event_choice", 5, floor=6, room="Event"),
              decision("game_over", 0, floor=6, room="Event")]
    actor = make_actor(states)
    for version in range(4):
        actor.collect(version, {})
    entry, = actor.seed_pool.snapshot()["entries"]
    assert entry["encounter"] == "MONSTER.A+MONSTER.A+MONSTER.B" and entry["source"] is None
    states[0] = fight("A", "B", "A")
    states[1] = decision("game_over", 0)
    actor.collect(5, {})
    death = actor.seed_pool.snapshot()["entries"][-1]
    assert death["encounter"] == entry["encounter"] and death["source"]
    actor.reset(0, "EVAL", 0)
    assert actor.episodes[0].start_digest is None
    actor.panel = [{"fork": {}}]
    with patch("ppo_timed.replay_public", lambda game, _: game.reset("practice")):
        actor.panel[0]["fork"]["specification"] = {"seed": "practice"}
        actor.reset(0, "TRAIN", LANES * 2)
        actor.collect(6, {})
    assert len(actor.seed_pool.snapshot()["entries"]) == 2


def test_seed_pool_two_stage_probabilities_window_and_atomic_last_use():
    config = SeedReplayConfig(min_act=1, window=32)
    a = dict(act=1, floor=5, room="Monster", encounter="A")
    b = dict(a, encounter="B")
    with ReplayManager() as manager:
        pool = manager.SeedReplayPool(config)
        pool.observe(a, "a", "digest")
        assert pool.take(0., 0.) is None  # 1/1 is not enough evidence
        for _ in range(7):
            pool.observe(a)
        for i in range(3):
            pool.observe(b, f"b{i}", "digest")
        for _ in range(5):
            pool.observe(b)
        # A:B = (2/18)^2 : (4/18)^2 = 1:4. Then uniform among B seeds.
        assert pool.take(.201, .99)["source"] == "b2"
        race = Barrier(2)
        def take(_):
            race.wait()
            return pool.take(0., 0.)["source"]
        with ThreadPoolExecutor(2) as lanes:
            assert sorted(lanes.map(take, range(2))) == ["a", "b0"]
        race.reset()
        def last(_):
            race.wait()
            return pool.take(0., 0.)
        with ThreadPoolExecutor(2) as lanes:
            draws = list(lanes.map(last, range(2)))
        assert [x["source"] for x in draws if x] == ["b1"]
        pool.observe(b, "unspent", "digest")
        for _ in range(config.window):
            pool.observe(a)
        assert not any(e["source"] for e in pool.snapshot()["entries"])
        assert pool.take(.5, .5) is None


def test_seed_f1_reset_prefix_rng_steps_and_consumed_pool(make_actor, tmp_path):
    states = [decision("map_select", 40, floor=1), fight("A"), decision("game_over", 0)]
    config = SeedReplayConfig(fraction=1, min_act=1, min_visits=1)
    actor = make_actor(states, seed_replay=config)
    actor.collect(0, {})  # empty selected pool falls back to fresh
    original = actor.episodes[0]
    source, digest = original.seed, original.start_digest
    actor.collect(1, {})
    actor.reset(0, "TRAIN", LANES)
    ep, game = actor.episodes[0], actor.games[0]
    assert ep.seed != game.seed == ep.source == source
    assert game._observation_digest() == digest and ep.replay_floor == 1
    fresh = make_actor(states)
    fresh.reset(0, "TRAIN", LANES)
    assert ep.rng.bit_generator.state == fresh.episodes[0].rng.bit_generator.state
    fresh.reset(0, "TRAIN", 0)
    assert ep.rng.bit_generator.state != fresh.episodes[0].rng.bit_generator.state
    steps = EpisodeSteps()
    for version in (2, 3):
        receipt = actor.collect(version, {})
        fresh.collect(version + 10, {})
        assert game._observation_digest() == fresh.games[0]._observation_digest()
        with np.load(tmp_path / f"g{version:03d}-actor00.npz") as shard:
            assert shard["origin"].item() == "seed"
            steps.record(0, shard["seed"].item(), shard["episode_step"].item())
    row, = receipt
    assert (row["replay_kind"], row["target_outcome"], row["target_floor"], row["target_encounter"]) == (
        "seed", "died", 5, "MONSTER.A")
    assert len(actor.seed_pool.snapshot()["entries"]) == 1
    assert actor.seed_pool.take(0, 0) is None


def test_digest_mismatch_and_interrupted_seed_receipts(make_actor, monkeypatch):
    cfg = SeedReplayConfig(fraction=1, min_act=1, min_visits=1, max_uses=4)
    states = [fight("A"), decision("game_over", 0)]
    actor = make_actor(states, seed_replay=cfg)
    actor.collect(0, {})
    states[0] = fight("changed")
    actor.reset(0, "TRAIN", LANES)
    assert not actor.episodes[0].replayed and actor.games[0].seed == actor.episodes[0].seed
    assert actor.seed_pool.take(0, 0) is None
    actor.collect(1, {})
    states[1] = decision("event_choice", 20, floor=6, room="Event")
    monkeypatch.setattr(ppo_actor, "MAX_EPISODE", 1)
    row, = actor.collect(2, {})
    assert (row["status"], row["replay_kind"], row["target_outcome"]) == ("step_limit", "seed", "survived")
    actor.reset(0, "TRAIN", LANES * 3)
    def fail(*args):
        raise TimeoutError("interrupted")
    monkeypatch.setattr(actor.games[0], "step", fail)
    row = actor.collect(3, {})[0]
    assert (row["status"], row["replayed"], row["replay_kind"], row["target_outcome"]) == (
        "host_error", True, "seed", "unseen")


def test_overlap_snapshot_recovers_window_active_fight_and_policy_rng(make_actor):
    config = SeedReplayConfig(min_act=1, min_visits=1, max_uses=2)
    states = [fight("A"), fight("reinforcement"), decision("game_over", 0)]
    actor = make_actor(states, seed_replay=config)
    actor.collect(0, {})
    actor.collect(1, {})
    actor.seed_pool.take(0, 0)
    actor.collect(2, {})
    def request(mode):
        assert mode == "snapshot"
        return [actor.snapshot()]
    lanes, pool = json.loads(json.dumps(checkpoint_snapshot(request, actor.seed_pool)))
    actor.collect(3, {})  # the already-dispatched rollout advances the live window
    assert len(actor.seed_pool.snapshot()["entries"]) == 2 and len(pool["entries"]) == 1
    restore_pool = SeedReplayPool(config, state=pool)
    restored = make_actor(states, seed_replay=config, seed_pool=restore_pool)
    restored.recover(lanes[0])
    assert restored.episodes[0].active_fight["encounter"] == "MONSTER.A"
    assert restored.episodes[0].rng.bit_generator.state == lanes[0]["lanes"][0]["ep"]["rng"]
    restored.collect(3, {})
    assert restore_pool.snapshot() == actor.seed_pool.snapshot()
    assert restore_pool.snapshot()["entries"][0]["uses"] == 1
    assert not SeedReplayPool(config, runtime="different", state=pool).snapshot()["entries"]

    old = lanes[0]
    del old["lanes"][0]["ep"]["active_fight"], old["lanes"][0]["ep"]["start_digest"]
    legacy = make_actor(states, seed_replay=config)
    legacy.recover(old)
    legacy.collect(3, {})
    assert not legacy.seed_pool.snapshot()["entries"]
    legacy.collect(4, {})
    legacy.collect(5, {})
    assert len(legacy.seed_pool.snapshot()["entries"]) == 1


def test_seed_config_precedence_and_combined_limit(monkeypatch):
    parser = argparse.ArgumentParser()
    add_replay_arguments(parser)
    for key in SeedReplayConfig().environment():
        monkeypatch.delenv(key, raising=False)
    assert SeedReplayConfig.resolve() == SeedReplayConfig(0, 2, 1, 8192, 8)
    monkeypatch.setenv("PUBLIC_SEED_REPLAY_FRACTION", ".25")
    monkeypatch.setenv("PUBLIC_SEED_REPLAY_WINDOW", "48")
    args = parser.parse_args(["--seed-replay-fraction", ".5"])
    result = SeedReplayConfig.resolve(args, {"fraction": .8, "window": 72, "min_visits": 9})
    assert result == SeedReplayConfig(.5, 2, 1, 48, 9)
    with pytest.raises(ValueError, match="Combined"):
        result.validate_mix(ReplayConfig(.51))


def test_native_seed_replay_reproduces_f1_and_fixed_public_prefix(tmp_path):
    if rollout.PATCH_RUNTIME is None:
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to test the CPU game host")
    cfg = SeedReplayConfig(fraction=1, min_act=1, min_visits=1)
    actor = OneLaneActor(0, tmp_path, tmp_path, replay=ReplayConfig(), seed_replay=cfg)
    try:
        actor.reset(0, "TRAIN", 0)
        game, ep = actor.games[0], actor.episodes[0]
        digest = ep.start_digest
        prefix = []
        while len(prefix) < 80:
            ticket, _ = game.features(include_teacher=False)
            choices = game._pending[1]
            action = 0
            if game.phase == "map_select":
                node = next(n for n in game._state["choices"] if n["type"] == "Monster")
                action = next(i for i, a in enumerate(choices)
                              if all(a.args[k] == node[k] for k in ("row", "col")))
            elif game.phase == "combat_play":
                action = next(i for i, a in enumerate(choices) if a.kind == "end_turn")
            prefix.append((action, game.step(ticket, action)))
            _, _, _, death = ep.observe(game)
            actor.observe_seed_fight(game, ep, terminal=game.phase == "game_over", died=bool(death))
            if death:
                break
        assert game.phase == "game_over"
        actor.reset(0, "TRAIN", LANES)
        attempt = actor.episodes[0]
        assert attempt.replay_kind == "seed" and attempt.source == ep.seed != attempt.seed
        assert attempt.rng.bit_generator.state != ep.rng.bit_generator.state
        assert game._game._observation_digest() == digest
        seen = EpisodeSteps()
        for step, (index, expected) in enumerate(prefix, 1):
            ticket, _ = game.features(include_teacher=False)
            assert game.step(ticket, index) == expected
            seen.record(0, attempt.seed, step)
    finally:
        actor.close()

def test_seed_replay_active_target_survives_boundary(make_actor):
    cfg = SeedReplayConfig(fraction=1, min_act=1, min_visits=1)
    states = [decision("map_select", 40, floor=1), fight("A"), decision("game_over", 0)]
    actor = make_actor(states, seed_replay=cfg)
    for version in range(3):
        actor.collect(version, {})
    lanes, state = checkpoint_snapshot(lambda _: [actor.snapshot()], actor.seed_pool)
    lane = json.loads(json.dumps(lanes))[0]
    resumed = make_actor(states, seed_replay=cfg, seed_pool=SeedReplayPool(cfg, state=state))
    resumed.recover(lane)
    ep = resumed.episodes[0]
    assert ep.target == ep.active_fight and ep.rng.bit_generator.state == lane["lanes"][0]["ep"]["rng"]
    row, = resumed.collect(3, {})
    assert (row["replay_kind"], row["target_outcome"], row["replay_floor"]) == ("seed", "died", 1)
    assert resumed.seed_pool.snapshot() == state


def test_empty_selected_encounter_pool_does_not_fall_through_to_seed(make_actor, monkeypatch):
    cfg = SeedReplayConfig(fraction=.5, min_act=1, min_visits=1)
    actor = make_actor([fight("A"), decision("game_over", 0)], ReplayConfig(fraction=.5), seed_replay=cfg)
    actor.seed_pool.observe(dict(act=1, floor=5, room="Monster", encounter="MONSTER.A"), "saved", "digest")
    rng = Mock()
    rng.random.side_effect = [.25, .0]  # category, encounter index
    monkeypatch.setattr(ppo_actor, "Random", lambda _: rng)
    actor.reset(0, "TRAIN", 0)
    assert not actor.episodes[0].replayed
    assert actor.seed_pool.take(0., 0.)["uses"] == 1


def map_before(room, *, act=1, floor=4):
    state = decision("map_select", 70, act=act, floor=floor, room="Map")
    return dict(state, choices=[dict(row=floor, col=3, type=room)])


@pytest.mark.parametrize(
    "config,room,captures",
    [
        (ReplayConfig(), "Boss", False),
        (ReplayConfig(save_backed=True, boss_only=True), "Boss", False),
        (ReplayConfig(fraction=1, boss_only=True), "Boss", False),
        (ReplayConfig(fraction=1, save_backed=True, boss_only=True), "Monster", False),
        (ReplayConfig(fraction=1, save_backed=True, min_act=2), "Boss", False),
        (ReplayConfig(fraction=1, save_backed=True), "Elite", True),
        (ReplayConfig(fraction=1, save_backed=True, boss_only=True), "Boss", True),
    ],
)
def test_save_capture_filters_selected_rooms_and_cleans_scratch(make_actor, config, room, captures):
    actor = make_actor([map_before(room), decision("combat_play", 70, room=room),
                        decision("game_over", 0, room=room)], config)
    actor.collect(0, {})
    game = actor.games[0]
    assert len(game.save_requests) == int(captures)
    assert all(not path.exists() for path in game.save_requests)
    actor.collect(1, {})
    if captures:
        candidate = actor.replay_pool.take(0)
        assert candidate["game"]["commands"] == [dict(cmd="action", action="select_map_node",
                                                      args=dict(row=4, col=3))]
        assert "continue_save" in candidate["game"] and "fork" not in candidate["game"]
        assert game.forks == []
    actor.reset(0, "EVAL", 0)
    ticket, _ = game.features()
    game.step(ticket, 0)
    assert len(game.save_requests) == int(captures)


def test_map_relics_survive_pending_capture_and_replay_checkpoint(make_actor):
    start = map_before("Monster")
    start["player"]["relics"] = [dict(id="RELIC.LAVA_ROCK", status="Disabled")]
    combat = decision("combat_play", 70)
    combat["player"]["relics"] = [dict(id="RELIC.LAVA_ROCK", status="Normal")]
    actor = make_actor([start, combat], ReplayConfig(fraction=1, save_backed=True))
    actor.reset(0, "TRAIN", 0)
    game = actor.games[0]
    ticket, _ = game.features()
    captured = actor.capture_encounter(0, game, actor.episodes[0], 0)
    save, start_index, _ = json.loads(json.dumps(captured))
    game.step(ticket, 0)
    saved = rollout.snapshot_saved_encounter(game, save, start_index)
    expected = [["RELIC.LAVA_ROCK", "Disabled"]]
    assert saved["map_relics"] == expected
    rollout.restore_game(game, saved)
    assert game.save_restores[-1]["map_relics"] == expected
    assert rollout.snapshot_game(game)["map_relics"] == expected

    # A pending capture in a pre-fix boundary was just a base64 string.
    legacy = rollout.snapshot_saved_encounter(game, save["continue_save"], start_index)
    assert "map_relics" not in legacy
    rollout.restore_game(game, {k: v for k, v in saved.items() if k != "map_relics"})
    assert "map_relics" not in game.save_restores[-1]
    assert "map_relics" not in rollout.snapshot_game(game)


def test_inline_checkpoint_preserves_utf8_bytes_and_relic_metadata_without_touching_path(tmp_path):
    game = Mock()
    game._state = map_before("Elite")
    game._state["player"]["relics"] = [dict(id="RELIC.ORNAMENTAL_FAN", status="Normal", counter=None)]
    before = deepcopy(game._state)
    text = json.dumps({"seed": "A10 Åäö 🃏", "special": '\\n"\\t'}, ensure_ascii=False)
    path = tmp_path / "capture.json"
    path.write_bytes(text.encode())
    game._game._request.return_value = dict(success=True, melted_counters=[1])
    disk = rollout.capture_continue_save(game, path)
    assert not path.exists()
    path.write_bytes(b"untouched")
    game._game.inline_save = True
    game._game._request.return_value = dict(success=True, save_json=text, melted_counters=[1])
    assert rollout.capture_continue_save(game, path) == disk
    game._game._request.assert_called_with(
        {"cmd": "write_continue_save", "inline_save": True, "capture_melted_counters": True})
    for bad in (None, {}, "", 0):
        game._game._request.return_value = dict(success=True, save_json=bad, melted_counters=[1])
        with pytest.raises(rollout.native.NativeError, match="serialized checkpoint"):
            rollout.capture_continue_save(game, path)
    assert game._state == before and path.read_bytes() == b"untouched"


def test_melted_letter_counter_is_replay_metadata_only(tmp_path):
    game = Mock()
    game._state = map_before("Boss")
    game._state["player"]["relics"] = [
        dict(id="RELIC.TOY_BOX", status="Normal"),
        dict(id="RELIC.LETTER_OPENER", status="Normal", counter=None),
    ]
    before = deepcopy(game._state)
    path = tmp_path / "capture.json"
    path.write_text("{}")
    game._game._request.return_value = dict(success=True, letter_counters=[None, 5])
    saved = rollout.capture_continue_save(game, path)
    game._game._request.assert_called_once()
    assert saved["map_relics"] == [["RELIC.TOY_BOX", "Normal"], ["RELIC.LETTER_OPENER", "Normal", 5]]
    assert game._state == before and not path.exists()
    for counters in ([5, None], [None, -1], [None, True], [None], None):
        path.write_text("{}")
        game._game._request.return_value = dict(success=True, letter_counters=counters)
        with pytest.raises(rollout.native.NativeError, match="counter|count mismatch"):
            rollout.capture_continue_save(game, path)
        assert not path.exists()


def test_melted_turn_counters_are_ordered_private_metadata(tmp_path):
    game = Mock()
    game._state = map_before("Boss")
    ids = ["RELIC.TOY_BOX", *sorted(rollout.MELTED_TURN_RELICS), "RELIC.ORNAMENTAL_FAN"]
    game._state["player"]["relics"] = [dict(id=k, status="Normal", counter=None) for k in ids]
    original = deepcopy(game._state)
    counters = [None, *range(len(ids) - 2), None]
    path = tmp_path / "capture.json"
    path.write_text("{}")
    game._game._request.return_value = dict(success=True, melted_counters=counters)
    saved = rollout.capture_continue_save(game, path)
    assert game._game._request.call_args.args[0]["capture_melted_counters"]
    assert saved["map_relics"] == [[k, "Normal"] + ([] if n is None else [n])
                                  for k, n in zip(ids, counters, strict=True)]
    assert game._state == original and not path.exists()
    for bad in ([1, *counters[1:]], [*counters[:-1], 2**31], [*counters[:-1], False], counters[:-1]):
        path.write_text("{}")
        game._game._request.return_value = dict(success=True, melted_counters=bad)
        with pytest.raises(rollout.native.NativeError, match="counter|count mismatch"):
            rollout.capture_continue_save(game, path)
        assert not path.exists()


def test_save_capture_checks_the_chosen_node_and_handles_a_failed_write(make_actor, monkeypatch, capsys):
    start = map_before("Monster")
    start["choices"].append(dict(row=4, col=4, type="Boss"))
    cfg = ReplayConfig(fraction=1, save_backed=True, boss_only=True)
    actor = make_actor([start, decision("combat_play", 70, room="Boss")], cfg)
    actor.reset(0, "TRAIN", 0)
    game, ep = actor.games[0], actor.episodes[0]
    game.features()
    assert actor.capture_encounter(0, game, ep, 0) is None
    rpc = game._request

    def failed_save(command):
        rpc(command)  # Simulate the host leaving a partial file.
        return dict(success=False, message="write failed")

    monkeypatch.setattr(game, "_request", failed_save)
    assert actor.capture_encounter(0, game, ep, 1) is None
    assert actor.save_replay_failures[0]["capture"] == 1
    assert "write failed" in capsys.readouterr().err and not game.closed
    assert len(game.save_requests) == 1 and not game.save_requests[0].exists()


def test_capture_write_failure_keeps_fresh_boss_attempt(make_actor, monkeypatch):
    cfg = ReplayConfig(fraction=1, save_backed=True, boss_only=True)
    actor = make_actor([map_before("Boss"), decision("combat_play", 70, room="Boss"),
                        decision("game_over", 0, room="Boss")], cfg)
    game = actor.games[0]
    monkeypatch.setattr(game, "_request", Mock(return_value=dict(success=False, message="write failed")))
    assert actor.collect(0, {}) == []
    row, = actor.collect(1, {})
    assert row["status"] == "terminal" and not row.get("replayed")
    assert row["seed"] == game.resets[0] and len(game.resets) == 1
    assert game.actions == ["map_select", "combat_play"]
    assert actor.save_replay_failures[0]["capture"] == 1
    assert actor.replay_pool.take(0) is None


def test_capture_timeout_on_closed_host_uses_generation_fault_budget(make_actor, monkeypatch):
    import pipeline_state

    cfg = ReplayConfig(fraction=1, save_backed=True, boss_only=True)
    actor = make_actor([map_before("Boss"), decision("combat_play", 70, room="Boss")], cfg)
    game = actor.games[0]

    def timeout(_):
        game.close()
        raise TimeoutError("capture deadline exceeded")

    monkeypatch.setattr(game, "_request", timeout)
    monkeypatch.setattr(pipeline_state, "GENERATION_FAULT_LIMIT", 0)
    with pytest.raises(TimeoutError, match="capture deadline exceeded"):
        actor.collect(0, {})
    row, = actor.receipts
    assert row["status"] == "host_error" and row["seed"] == game.resets[0] and row["steps"] == 0
    assert game.actions == []
    assert actor.save_replay_failures[0]["capture"] == 1


def test_save_pool_eviction_only_keeps_the_latest_ram_entry(make_actor):
    states = [map_before("Boss"), decision("combat_play", 70, room="Boss"),
              decision("game_over", 0, room="Boss")]
    actor = make_actor(states, ReplayConfig(fraction=1, pool_size=1, save_backed=True))
    for version in range(2):
        actor.collect(version, {})
    actor.reset(0, "TRAIN", LANES, fresh=True)
    for version in range(2, 4):
        actor.collect(version, {})
    game = actor.games[0]
    assert game.save_requests[0] == game.save_requests[1]
    assert not game.save_requests[0].exists()
    assert actor.replay_pool.take(0)["game"]["specification"]["seed"] == game.resets[-1]


def test_save_pending_event_fight_keeps_only_the_room_prefix_across_checkpoint(make_actor):
    states = [decision("event_choice", 70, floor=1, room="Event"),
              map_before("Unknown"), decision("event_choice", 70, room="Event"),
              decision("combat_play", 70), decision("game_over", 0)]
    cfg = ReplayConfig(fraction=1, save_backed=True)
    actor = make_actor(states, cfg)
    actor.collect(0, {})
    actor.collect(1, {})
    assert actor.episodes[0].replay_candidate is None
    boundary = json.loads(json.dumps(actor.snapshot()))
    resumed = make_actor(states, cfg)
    resumed.recover(boundary)
    resumed.collect(2, {})
    battle = json.loads(json.dumps(resumed.snapshot()))
    restarted = make_actor(states, cfg)
    restarted.recover(battle)
    restarted.collect(3, {})
    candidate = restarted.replay_pool.take(0)
    assert [cmd["action"] for cmd in candidate["game"]["commands"]] == ["select_map_node", "end_turn"]
    assert restarted.games[0].save_requests == []


@pytest.fixture
def saved_boss_actor(make_actor, double_boss_states):
    states = deepcopy(double_boss_states)
    states[4]["enemies"] = [dict(id="MONSTER.FIRST")]
    states[5]["enemies"] = [dict(id="MONSTER.REINFORCEMENT")]
    states[7]["encounter_id"] = "SECOND_BOSS"
    states[3] = map_before("Boss", act=3, floor=15)
    states[6]["choices"] = [dict(row=16, col=3, type="Boss")]
    cfg = ReplayConfig(fraction=1, min_act=3, min_hp_loss=0, max_uses=2, save_backed=True, boss_only=True)
    actor = make_actor(states, cfg)
    for version in range(len(states) - 1):
        actor.collect(version, {})
    assert len(actor.games[0].save_requests) == 2
    return actor, states


@pytest.mark.parametrize("boss,death_at", [(1, None), (2, None), (1, 1), (2, 2), (1, 2)])
def test_save_replay_boss_rewards_and_bootstrap(saved_boss_actor, monkeypatch, boss, death_at):
    actor, states = saved_boss_actor
    draw = 0.1 if boss == 1 else 0.9
    root = actor.replay_pool.take(draw)
    game = actor.games[0]
    if death_at is not None:
        states[6 if death_at == 1 else 9] = decision("game_over", 0, act=3, floor=15 + death_at, room="Boss")
    replay_rng = Mock()
    replay_rng.random.side_effect = [0.0, draw]
    monkeypatch.setattr(ppo_actor, "Random", lambda _: replay_rng)
    actor.reset(0, "TRAIN", LANES)
    ep = actor.episodes[0]
    assert ep.source == root["game"]["specification"]["seed"] != ep.seed
    assert ep.steps == 0 and ep.act3_boss1_paid == (boss == 2)
    assert game.macro.snapshot() == root["game"]["macro"]
    assert game.observed_history.export() == root["game"]["history"]
    assert game.previous_choice == root["game"]["previous"]
    assert game.save_restores[0]["prefix"] == root["game"]["commands"]
    assert len(game.save_restores[0]["prefix"]) == 1
    assert all(not path.exists() for path in game.save_requests)

    def inference(_, rows, **kwargs):
        return np.zeros((len(rows), 1)), np.full(len(rows), 0.3), np.full(len(rows), 0.7)

    monkeypatch.setattr(ppo_actor, "infer_np", inference)
    assert collect_reward(actor, 10) == ((0, 0, 0, 0), 0.0)
    receipts = actor.collect(11, {})
    continues = boss == 1 and death_at != 1
    reward = 0.0 if death_at == boss else 1.50 if continues else 4.0
    with np.load(actor.folder / "g011-actor00.npz") as shard:
        assert (shard["reward"].item(), shard["done"].item(), shard["cut"].item()) == (
            reward, not continues, True)
        assert shard["origin"].item() == "encounter"
        assert shard["next_v"].item() == pytest.approx(0.3 if continues else 0.0)
        assert shard["next_macro_v"].item() == pytest.approx(0.7 if continues else 0.0)
        assert not shard["next_combat"].item()
        adv, _ = split_advantages(
            shard["reward"], shard["value"], shard["next_v"], shard["done"], shard["cut"],
            shard["combat"], shard["next_combat"], shard["macro_v"], shard["next_macro_v"],
            gamma=0.99, lam=0.95,
        )
        assert adv.item() == pytest.approx(reward - 0.3 + (0.99 * 0.7 if continues else 0))
    if continues:
        assert receipts == [] and actor.episodes[0] is ep
        assert collect_reward(actor, 12) == ((1, 0, 0, 0), 0.02)
        assert actor.games[0] is game and actor.episodes[0] is ep and len(game.save_restores) == 1
        assert game._state["player"] == states[6]["player"]
        assert actor.collect(13, {}) == []
        receipts = actor.collect(14, {})
        with np.load(actor.folder / "g014-actor00.npz") as shard:
            assert shard["reward"].item() == (0.0 if death_at else 4.0) and shard["done"].item()
    row, = receipts
    assert row["replayed"] and row["replay_kind"] == "encounter_replay"
    expected = ["MONSTER.FIRST"] if boss == 1 else ["SECOND_BOSS"]
    if continues:
        expected.append("SECOND_BOSS")
    assert row["encounter_id"] == expected[0]
    assert [f["encounter_id"] for f in row["replay_fights"]] == expected
    assert row["steps"] == (5 if continues else 2)
    assert row["status"] == "terminal" and row["win"] == (death_at is None)
    assert actor.episodes[0] is None


@pytest.mark.parametrize("closed", [False, True])
def test_bad_save_restore_is_discarded_and_falls_back_to_fresh(saved_boss_actor, monkeypatch, closed, capsys):
    actor, _ = saved_boss_actor
    old_game = actor.games[0]

    def fail(_):
        if closed:
            old_game.close()
            raise TimeoutError("load timed out")
        return {}, "different observation digest"

    monkeypatch.setattr(old_game, "_request_observation", fail)
    rng = Mock()
    rng.random.side_effect = [0.0, 0.0]
    monkeypatch.setattr(ppo_actor, "Random", lambda _: rng)
    actor.reset(0, "TRAIN", LANES)
    ep = actor.episodes[0]
    assert not ep.replayed and ep.seed == ep.source and ep.start_digest
    assert actor.save_replay_failures[0]["restore"] == 1
    assert (actor.games[0] is not old_game) == closed
    if not closed:
        message = capsys.readouterr().err
        assert "expected_digest=" in message and "actual_digest=different observation digest" in message
        assert f"seed={ep.seed}" in message and "source=" in message and "room=Boss" in message
    assert actor.replay_pool.take(0)["floor"] == 17  # Only Boss 2's save remains.


@pytest.mark.parametrize("field", ["continue_save", "commands", "macro", "cursor", "expected_digest"])
@pytest.mark.parametrize("missing", [True, False])
def test_malformed_save_restore_falls_back_before_or_after_rpc(saved_boss_actor, make_actor, monkeypatch,
                                                               field, missing):
    actor, states = saved_boss_actor
    rng = Mock(random=lambda: 0.0)
    monkeypatch.setattr(ppo_actor, "Random", lambda _: rng)
    actor.reset(0, "TRAIN", LANES)
    boundary = json.loads(json.dumps(actor.snapshot()))
    lane, = boundary["lanes"]
    snapshot, _ = actor.replay_pool.entries[0]
    for saved in (lane, snapshot["game"]):
        if missing:
            del saved[field]
        else:
            saved[field] = {"macro": {}}.get(field)

    actor.reset(0, "TRAIN", 2 * LANES)
    ep = actor.episodes[0]
    assert not ep.replayed and ep.seed == ep.source and ep.start_digest
    assert actor.games[0].phase == states[0]["decision"]
    assert actor.save_replay_failures[0]["restore"] == 1
    assert actor.replay_pool.take(0)["floor"] == 17

    resumed = make_actor(states, actor.replay)
    resumed.recover(boundary)
    ep = resumed.episodes[0]
    assert not ep.replayed and ep.seed == ep.source and ep.start_digest
    assert resumed.games[0].phase == states[0]["decision"]
    assert resumed.save_replay_failures[0]["restore"] == 1


def test_checkpoint_round_trips_active_save_replay_and_can_disable_it(saved_boss_actor, make_actor, monkeypatch):
    actor, states = saved_boss_actor
    rng = Mock()
    rng.random.side_effect = [0.0, 0.0]
    monkeypatch.setattr(ppo_actor, "Random", lambda _: rng)
    actor.reset(0, "TRAIN", LANES)
    actor.collect(10, {})
    actor.ordinal[0] = 2
    boundary = json.loads(json.dumps(actor.snapshot()))
    lane, = boundary["lanes"]
    assert len(lane["commands"]) == 2 and "fork" not in lane
    resumed = make_actor(states, actor.replay)
    resumed.recover(boundary)
    assert resumed.games[0].save_restores[0]["prefix"] == lane["commands"]
    assert resumed.episodes[0].rng.bit_generator.state == lane["ep"]["rng"]
    assert collect_reward(resumed, 11) == ((0, 30, 0, 0), 1.50)
    assert resumed.episodes[0].receipt("in_progress")["encounter_id"] == "MONSTER.FIRST"

    disabled = make_actor(states)
    disabled.recover(boundary)
    assert disabled.episodes == [None] and disabled.games[0].save_restores == []

    failed = make_actor(states, actor.replay)
    monkeypatch.setattr(failed.games[0], "_request_observation", Mock(side_effect=TimeoutError("load timed out")))
    exhausted = Mock()
    exhausted.acquire.return_value = False
    failed.recover(boundary, exhausted)
    exhausted.acquire.assert_not_called()
    interrupted, = failed.recovery_receipts
    assert interrupted["replayed"] and interrupted["replay_kind"] == "encounter_replay"
    assert failed.save_replay_failures[0]["restore"] == 1
    fresh = failed.episodes[0]
    assert fresh.seed == fresh.source and fresh.seed.endswith(f"_{LANES * 2:07d}") and not fresh.replayed


@pytest.mark.parametrize("boss", [1, 2])
def test_save_replay_waits_for_boss_result_through_post_combat_choice(saved_boss_actor, monkeypatch, boss):
    actor, states = saved_boss_actor
    states.insert(6 if boss == 1 else 9, decision("card_reward", 35, act=3, floor=15 + boss, room="Boss"))
    rng = Mock()
    rng.random.side_effect = [0.0, 0.1 if boss == 1 else 0.9]
    monkeypatch.setattr(ppo_actor, "Random", lambda _: rng)
    actor.reset(0, "TRAIN", LANES)
    assert collect_reward(actor, 10) == ((0, 0, 0, 0), 0.0)
    assert collect_reward(actor, 11) == (((0, 30, 0, 0), 1.50) if boss == 1 else ((0, 0, 0, 0), 0.0))
    assert actor.episodes[0].replayed and actor.games[0].phase == "card_reward"
    with np.load(actor.folder / "g011-actor00.npz") as shard:
        assert shard["combat"].item() and not shard["done"].item() and not shard["next_combat"].item()
    receipts = actor.collect(12, {})
    if boss == 1:
        assert receipts == [] and actor.games[0].phase == "map_select"
    else:
        row, = receipts
        assert row["status"] == "terminal"
    with np.load(actor.folder / "g012-actor00.npz") as shard:
        assert shard["reward"].item() == (0 if boss == 1 else 4)


def test_save_replay_does_not_finish_on_unmarked_room_change(saved_boss_actor, monkeypatch):
    actor, states = saved_boss_actor
    unmarked_map = {key: value for key, value in states[6].items() if key != "act3_boss1_cleared"}
    states[6:6] = [decision("card_reward", 35, act=3, floor=16, room="Boss"), unmarked_map]
    rng = Mock(random=lambda: 0.0)
    monkeypatch.setattr(ppo_actor, "Random", lambda _: rng)
    actor.reset(0, "TRAIN", LANES)
    assert actor.collect(10, {}) == []
    assert collect_reward(actor, 11) == ((0, 30, 0, 0), 1.50)
    assert actor.collect(12, {}) == []
    assert actor.games[0].phase == "map_select" and actor.episodes[0].replayed
    assert actor.collect(13, {}) == []
    with np.load(actor.folder / "g013-actor00.npz") as shard:
        assert shard["reward"].item() == 0.0


def test_save_config_flags_round_trip_through_cli_env_and_metadata(monkeypatch):
    parser = argparse.ArgumentParser()
    add_replay_arguments(parser)
    old = dict(fraction=0.1, min_act=3)
    assert "save_backed" not in ReplayConfig.resolve(saved=old).metadata()["encounter_replay"]
    enabled = ReplayConfig.resolve(parser.parse_args(["--replay-save-backed", "--replay-boss-only"]), old)
    assert enabled.save_backed and enabled.boss_only
    assert ReplayConfig.resolve(saved=enabled.metadata()["encounter_replay"]) == enabled
    for name, value in enabled.environment().items():
        monkeypatch.setenv(name, value)
    assert ReplayConfig.resolve() == enabled
    disabled = ReplayConfig.resolve(parser.parse_args(["--no-replay-save-backed", "--no-replay-boss-only"]))
    assert not disabled.save_backed and not disabled.boss_only
    assert ReplayConfig(save_backed=True).metadata()["encounter_replay"]["save_backed"]


def test_native_save_backed_replay_of_both_act3_bosses(tmp_path, monkeypatch):
    if rollout.PATCH_RUNTIME is None:
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to test the CPU game host")
    from pimc_eval import build_clone_host

    monkeypatch.setenv("PUBLIC_ACT_LIST", "seeded")
    helper_dir = tmp_path / "helper"
    helper_dir.mkdir()
    helper = build_clone_host(helper_dir, rollout.host, runtime=rollout.PATCH_RUNTIME)
    config = ReplayConfig(fraction=1, min_act=3, min_hp_loss=0, save_backed=True, boss_only=True, max_uses=6)
    actor = OneLaneActor(0, tmp_path, tmp_path, replay=config, save_replay_host=helper)
    try:
        game = actor.games[0]
        seed = "TIME1129_TRAIN_0000000"
        game.reset(seed)
        ep = ppo_actor.Episode(seed, np.random.default_rng(42))
        checkpoint = tmp_path / "fixture.json"
        game._game._request(dict(cmd="write_continue_save", path=str(checkpoint)))
        fixture = json.loads(checkpoint.read_text(encoding="utf-8"))
        checkpoint.unlink()
        fixture["current_act_index"] = 2

        def place_at_map(save):
            state, fingerprint = game._game._request_observation(
                dict(cmd="save_restore", load=dict(cmd="load_save", json=json.dumps(save)),
                     prefix=[], act_list="seeded"))
            game._game._install_observation(state, fingerprint)
            game._state, game.macro = state, rollout.MacroMemory(state)

        # Set up a real Act 3 map one move before Boss 1 using the stock
        # late-act fixture technique. The replay saves are all unmodified.
        place_at_map(fixture)
        last_node = game.public_map_layout()["rows"][-1][0]
        fixture["visited_map_coords"] = [{key: last_node[key] for key in ("col", "row")}]
        place_at_map(fixture)
        game._game._request(dict(cmd="set_player", hp=3000, max_hp=3000,
                                 deck=["NOXIOUS_FUMES"] * 3 + ["HYPERBEAM"] * 5))
        ep.act, ep.floors = 3, [17, 16, 0]
        ep.observe(game)

        roots = []
        for boss, reward in ((1, 1.50), (2, 4.0)):
            ticket, _ = game.features(include_teacher=False)
            captured = actor.capture_encounter(0, game, ep, 0)
            assert captured is not None
            game.step(ticket, 0)
            ep.observe(game)
            actor.observe_encounter(game, ep, captured=captured)
            assert ep.replay_candidate and game.phase == "combat_play"
            saved = ep.replay_candidate["game"]
            assert saved["map_relics"]
            commands = []
            roots.append((game._state, game.features(include_teacher=False)[1], commands))
            for _ in range(120):
                ticket, _ = game.features(include_teacher=False)
                action = next((i for i, choice in enumerate(game._pending[1]) if choice.kind in
                               ("play_card", "skip_card_reward")), 0)
                commands.append((action, game.step(ticket, action)))
                parts = ep.observe(game)
                assert not parts[3]
                actor.observe_encounter(game, ep, terminal=game.phase == "game_over")
                if game.phase in ("map_select", "game_over"):
                    assert game.phase == ("map_select" if boss == 1 else "game_over")
                    assert np.dot(parts, REWARD_WEIGHTS) == reward
                    break
            else:
                pytest.fail(f"Fixture did not defeat Act 3 Boss {boss}")

        latencies = [[], []]
        for attempt in range(config.max_uses):
            for boss, (state, before, commands) in enumerate(roots):
                draw = 0.25 if boss == 0 or attempt == config.max_uses - 1 else 0.75
                replay = ppo_actor.Episode(f"replay-{boss}-{attempt}", np.random.default_rng(attempt))
                previous = actor.replay_restore_seconds[0]
                assert actor.start_replay(0, replay, Mock(random=lambda: draw))
                latencies[boss].append((actor.replay_restore_seconds[0] - previous) * 1000)
                assert replay.replay_kind == "encounter_replay" and replay.act3_boss1_paid == bool(boss)
                assert actor.games[0] is game and game._state == state
                after = game.features(include_teacher=False)[1]
                assert before[0] == after[0] and before[1] == after[1]
                np.testing.assert_array_equal(before[2], after[2])
                if attempt:
                    continue
                for action, expected in commands:
                    ticket, _ = game.features(include_teacher=False)
                    assert game.step(ticket, action) == expected
                    parts = replay.observe(game)
                    if game.phase in ("map_select", "game_over"):
                        assert np.dot(parts, REWARD_WEIGHTS) == (4.0 if boss else 1.50)
                        break
                else:
                    pytest.fail(f"Replay did not reach the Boss {boss + 1} result")
                if boss == 0:
                    assert not replay.replay_survived(game) and game.phase == "map_select"
                    ticket, _ = game.features(include_teacher=False)
                    game.step(ticket, 0)
                    replay.observe(game)
                    assert game._state == roots[1][0]
                    for action, expected in roots[1][2]:
                        ticket, _ = game.features(include_teacher=False)
                        assert game.step(ticket, action) == expected
                        parts = replay.observe(game)
                    assert game.phase == "game_over" and replay.won and np.dot(parts, REWARD_WEIGHTS) == 4.0
        assert not list(tmp_path.glob("encounter-*.json"))
        assert actor.replay_pool.take(0) is None
        for boss, times in enumerate(latencies, start=1):
            print(f"Boss {boss} save replay: first {times[0]:.1f} ms, "
                  f"warm median {median(times[1:]):.1f} ms ({len(times) - 1} restores)")
        _roundtrip_melted_counters(game, saved, tmp_path)
        wrong = deepcopy(saved)
        wrong["map_relics"][0][0] = "RELIC.WRONG_ID"
        with pytest.raises(rollout.native.NativeError, match="Encounter map relic identity or status mismatch"):
            rollout.restore_game(game, wrong)
    finally:
        actor.close()


def _roundtrip_melted_counters(game, saved, tmp_path):
    """Recreate a Toy Box map with every supported private counter on the real host."""
    import base64
    import zlib

    data = json.loads(zlib.decompress(base64.b64decode(saved["continue_save"])))
    relics = deepcopy(saved["map_relics"])
    ids = sorted(rollout.MELTED_TURN_RELICS)
    for i, rid in enumerate(ids, 4):
        data["players"][0]["relics"].append(dict(
            id=rid, floor_added_to_deck=1,
            props=dict(bools=[dict(name=k, value=True) for k in ("IsMelted", "IsWax")])))
        relics.append([rid, "Normal", i])
    request = dict(cmd="save_restore", load=dict(cmd="load_save", json=json.dumps(data)),
                   prefix=saved["commands"], act_list="seeded", map_relics=relics)
    for _ in range(2):
        state, _ = game._game._request_observation(request)
        assert [r["id"] for r in state["player"]["relics"][-len(ids):]] == ids
        counters = game._game._request(dict(cmd="write_continue_save", path=str(tmp_path / "counters.json"),
                                           capture_melted_counters=True))
        assert counters["melted_counters"][-len(ids):] == list(range(4, 4 + len(ids)))
