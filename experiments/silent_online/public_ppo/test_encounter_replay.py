"""CPU coverage of encounter replay through the public PPO actor and logs."""

import argparse
import json

import numpy as np
import pytest

import ppo_actor
import rollout
from encounter_replay import ReplayConfig, ReplayManager, add_replay_arguments
from pipeline_state import EpisodeSteps, LANES
from ppo_timed import TimedActor, write_episode_receipts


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

    def create(states, replay, *, restore_error=False):
        class FakeGame:
            phase = rollout.Rollout.phase
            progress = rollout.Rollout.progress
            act_name = "Overgrowth"

            def __init__(self, _):
                self._game = self
                self.forks = []
                self.restores = []
                self.resets = []
                self.actions = []
                self.closed = False

            def reset(self, seed):
                self.seed = seed
                self.position = 0
                self.resets.append(seed)
                self._state = states[0]
                self.observed_history = rollout.PublicHistory()
                self.macro = FakeMemory(self._state)
                self.selected, self.cursor, self.previous_choice = [], 0, None

            def fork(self):
                self.forks.append(self.position)
                return rollout.native.ReplayFork(dict(seed=self.seed), (), str(self.position))

            def restore(self, fork):
                self.restores.append(fork)
                if restore_error:
                    self.close()
                    raise rollout.native.NativeError("Replay diverged from expected public state")
                self.seed = fork.specification["seed"]
                self.position = int(fork.expected_digest)
                return states[self.position]

            def features(self, **_):
                doc = np.zeros(1, dtype=np.int16)
                return None, (doc, [doc], np.zeros(1))

            def step(self, ticket, action):
                assert action == 0
                self.actions.append(self.phase)
                self.macro.visited.append(self.position)
                self.position += 1
                self._state = states[self.position]
                return b"action", str(self.position)

            def close(self):
                self.closed = True

        def inference(weights, rows, **kwargs):
            return np.zeros((len(rows), 1)), np.zeros(len(rows)), np.zeros(len(rows))

        monkeypatch.setattr(ppo_actor, "Rollout", FakeGame)
        monkeypatch.setattr(ppo_actor, "SCHEMA", 10)
        monkeypatch.setattr(ppo_actor, "HORIZON", 1)
        monkeypatch.setattr(ppo_actor, "infer_np", inference)
        monkeypatch.setattr(rollout, "MacroMemory", FakeMemory)
        actor = OneLaneActor(0, tmp_path, tmp_path, replay=replay)
        actors.append(actor)
        return actor

    yield create
    for actor in actors:
        actor.close()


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
