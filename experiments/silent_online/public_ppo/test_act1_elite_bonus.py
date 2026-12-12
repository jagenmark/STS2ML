"""CPU coverage for Act 1 elite rewards and the supervised continuation flag."""

from concurrent.futures import ThreadPoolExecutor
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def decision(phase, room, *, act=1, floor=5, combat=False, **state):
    return dict(decision=phase, context=dict(act=act, floor=floor, room_type=room), in_combat=combat, **state)


ELITE = decision("combat_play", "Elite", combat=True)
ELITE_REWARD = decision("card_reward", "Elite")
MAP = decision("map_select", "Map")
PROMPTS = [decision("card_select", "Elite", combat=True), decision("card_select", "Elite")]
VICTORY = [ELITE, *PROMPTS, ELITE_REWARD, ELITE_REWARD, decision("card_select", "Elite"), MAP]


@pytest.mark.parametrize("states,origin,bonus,clears", [
    (VICTORY, "fresh", .02, [2]),
    (VICTORY, "fresh", 0., []),
    ([ELITE, MAP], "fresh", .02, [0]),
    ([ELITE, MAP, decision("combat_play", "Elite", floor=8, combat=True),
      decision("card_reward", "Elite", floor=8)], "fresh", .02, [0, 2]),
    ([ELITE, decision("game_over", "Elite", victory=False)], "fresh", .02, []),
    ([ELITE_REWARD, ELITE_REWARD, MAP], "fresh", .02, []),
    ([ELITE, decision("card_reward", "Elite", from_event=True), ELITE_REWARD], "fresh", .02, [1]),
    *[([decision("combat_play", room, act=act, combat=True), decision("card_reward", room, act=act)],
       "fresh", .02, []) for act, room in [(1, "Monster"), (1, "Boss"), (2, "Elite"), (3, "Elite")]],
    *[(VICTORY, origin, .02, []) for origin in ("encounter", "seed", "practice")],
])
def test_actor_bonus_shard_round_trip(monkeypatch, tmp_path, states, origin, bonus, clears):
    import ppo_actor
    import ppo_learner
    from pipeline_state import EpisodeSteps, REWARD_WEIGHTS, Rollout
    from ppo_timed import read_rollout_shard

    class ScriptedRollout:
        act3_boss1_cleared = False

        def __init__(self, _):
            self.states = iter(states)
            self._state = next(self.states)

        @property
        def phase(self):
            return self._state["decision"]

        def progress(self):
            ctx = self._state["context"]
            return ctx["act"], ctx["floor"], ctx["room_type"], self._state.get("victory"), False

        def features(self, **_):
            doc = np.array([self._state["in_combat"]], dtype=np.int16)
            return None, (doc, [doc], np.ones(1))

        def step(self, *_):
            self._state = next(self.states)
            return b"action", "digest"

        def close(self):
            pass

    class ScriptedActor(ppo_actor.Actor):
        def reset(self, lane, split, index):
            episode = ppo_actor.Episode(f"TRAIN_{index}", np.random.default_rng(index))
            episode.act = self.games[lane].progress()[0]
            episode.replayed = origin in ("encounter", "seed")
            episode.replay_kind = origin
            if origin == "seed":
                episode.target = dict(act=3, floor=7, encounter="test")
                episode.target_outcome = "unseen"
            if origin == "practice":
                episode.source = "practice source"
            episode.observe(self.games[lane])
            self.episodes[lane] = episode

    horizon = len(states) - 1
    monkeypatch.setattr(ppo_actor, "HORIZON", horizon)
    monkeypatch.setattr(ppo_actor, "Rollout", ScriptedRollout)
    monkeypatch.setattr(ppo_actor, "infer_np", lambda _, rows, **kw: (
        np.zeros((len(rows), 1)), np.zeros(len(rows)), np.zeros(len(rows)),
    ))
    monkeypatch.setattr(ppo_learner, "HORIZON", horizon)
    monkeypatch.setattr(ppo_learner, "LANES", ScriptedActor.lanes)
    rollout = Rollout(1, 0, "a" * 64)
    actor = ScriptedActor(0, tmp_path, tmp_path, act1_elite_bonus=bonus)
    try:
        actor.collect(1, {}, rollout=rollout)
    finally:
        actor.close()

    path = tmp_path / "g001-actor00.npz"
    with ThreadPoolExecutor(1) as prefetch:
        _, arrays, _, _ = ppo_learner.prepare({0: prefetch.submit(read_rollout_shard, path)}, 1, EpisodeSteps(),
                                               diagnostics=False, rollout=rollout, act1_elite_bonus=bonus)
    expected = np.tile(np.isin(np.arange(horizon), clears), ScriptedActor.lanes)
    if bonus:
        np.testing.assert_array_equal(arrays["act1_elite_clear"], expected)
    else:
        assert "act1_elite_clear" not in read_rollout_shard(path)
    reward = arrays["parts"] @ REWARD_WEIGHTS
    reward[expected] += bonus
    np.testing.assert_array_equal(arrays["reward"], reward)


@pytest.mark.parametrize("saved,override,expected", [
    (None, None, 0.0), (.02, None, .02), (.02, "0.04", .04), (.02, "0.0", 0.),
])
def test_supervised_continue_bonus(monkeypatch, tmp_path, saved, override, expected):
    protocol = {} if saved is None else {"act1_elite_bonus": saved}
    flags = [] if override is None else ["--act1-elite-bonus", override]
    launch = supervised_continue(monkeypatch, tmp_path, protocol, flags)
    assert launch.kwargs["act1_elite_bonus"] == expected


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("saved,override,expected", [
    (False, None, None), (True, None, "1"), (True, "1", "1"), (True, "0", "error"),
])
def test_supervised_continue_smith(monkeypatch, tmp_path, half, saved, override, expected):
    monkeypatch.delenv("PUBLIC_COMMIT_SMITH", raising=False)
    monkeypatch.delenv("PUBLIC_COMMIT_SMITH_FROM", raising=False)
    if override is not None:
        monkeypatch.setenv("PUBLIC_COMMIT_SMITH", override)
    protocol = {"schema": 13, "act1_elite_bonus": 0.}
    if saved:
        protocol["commit_smith"] = True
    flags = ["--half-speed"] if half else []
    if expected == "error":
        with pytest.raises(ValueError, match="PUBLIC_COMMIT_SMITH conflicts"):
            supervised_continue(monkeypatch, tmp_path, protocol, flags)
        return
    launch = supervised_continue(monkeypatch, tmp_path, protocol, flags)
    env = launch.args[3]
    assert env.get("PUBLIC_COMMIT_SMITH") == expected and "PUBLIC_COMMIT_SMITH_FROM" not in env
    assert launch.kwargs["act1_elite_bonus"] == 0.
    supervisor = json.loads((tmp_path / "segments.jsonl").read_text().splitlines()[0])
    assert supervisor["commit_smith"] is saved


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("saved,origin,expected", [
    (True, "19926", None), (True, "", None), (False, "", None), (False, "1", "1"),
])
def test_supervised_smith_marker_is_one_time(monkeypatch, tmp_path, half, saved, origin, expected):
    monkeypatch.setenv("PUBLIC_COMMIT_SMITH", "1")
    monkeypatch.setenv("PUBLIC_COMMIT_SMITH_FROM", origin)
    protocol = dict(schema=13)
    if saved:
        protocol["commit_smith"] = True
    launch = supervised_continue(monkeypatch, tmp_path, protocol, ["--half-speed"] if half else [])
    assert launch.args[3]["PUBLIC_COMMIT_SMITH"] == "1"
    assert launch.args[3].get("PUBLIC_COMMIT_SMITH_FROM") == expected


def test_supervisor_retries_marker_until_menu_is_saved(monkeypatch, tmp_path):
    monkeypatch.setenv("PUBLIC_COMMIT_SMITH", "1")
    monkeypatch.setenv("PUBLIC_COMMIT_SMITH_FROM", "1")
    seen = []

    def retry(args, folder, generation, env, *rest, **kwargs):
        seen.append((generation, env["PUBLIC_COMMIT_SMITH"], env.get("PUBLIC_COMMIT_SMITH_FROM")))
        if len(seen) == 1:
            return generation, "memory"
        if len(seen) == 2:
            (folder / "protocol.json").write_text(json.dumps(dict(schema=13, commit_smith=True)))
            return generation + 1, "restart"
        return generation + 1, "user"

    supervised_continue(monkeypatch, tmp_path, dict(schema=13), [], run_segment=retry)
    assert seen == [(1, "1", "1"), (1, "1", "1"), (2, "1", None)]


def supervised_continue(monkeypatch, tmp_path, protocol, flags, *, run_segment=None):
    import ppo_long

    monkeypatch.delenv("PUBLIC_ACT_LIST", raising=False)
    folder = tmp_path / "train"
    folder.mkdir()
    (folder / "protocol.json").write_text(json.dumps(protocol))
    boundary, weights, opt = ppo_long.boundary_files(folder, 1)
    boundary.write_text(json.dumps(dict(version=1, marks=[1], actors=[None] * ppo_long.ACTORS)))
    weights.write_bytes(b"weights")
    opt.write_bytes(b"optimizer")
    args = ["ppo_long.py", str(tmp_path), "--runtime", str(tmp_path), "--continue", *flags]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(ppo_long.psutil, "Process", Mock())
    monkeypatch.setattr(ppo_long, "supervise", ppo_long.supervise_training)
    monkeypatch.setattr(ppo_long, "checkpoint_architecture", lambda *_: (13, 4, 256, 8))
    monkeypatch.setattr(ppo_long, "import_module", lambda _: SimpleNamespace(library=lambda _: None))
    monkeypatch.setattr(ppo_long, "system_memory", lambda: dict(available=10 * ppo_long.GIB,
                                                               commit_free=10 * ppo_long.GIB))
    monkeypatch.setattr(ppo_long.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * ppo_long.GIB))
    segment = Mock(return_value=(2, "user"), side_effect=run_segment)
    monkeypatch.setattr(ppo_long, "segment", segment)

    ppo_long.main()

    return segment.call_args
