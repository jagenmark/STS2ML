"""Native collection with public command fixtures and no game process.

Run under the CPU lock with S14_TEST_DLL set to the absolute private build.
"""

from copy import deepcopy
from dataclasses import replace
from functools import partial
import io
import json
import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from schema14_actions import encode_actions
from schema14_collect import Collector, FrozenBehavior
from schema14_heads import PublicPolicy
from schema14_learner import Learner
from schema14_model import PublicTrunk
from schema14_private import SLOTS
from schema14_public import encode_public
from schema14_tensor import build_vocab, collate_public
from schema14_value import ValueBranch


def _command(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


def _frame(step):
    if step == 0:
        state = dict(decision="card_reward", player=dict(hp=30),
                     cards=[dict(id="CARD.A", index=0), dict(id="CARD.A", index=1)], can_skip=True)
        actions = (_command("select_card_reward", card_index=1), _command("skip_card_reward"),
                   _command("select_card_reward", card_index=0))
    elif step == 1:
        state = dict(decision="combat_play", player=dict(hp=27),
                     hand=[dict(id="CARD.A", can_play=True, target_type="AnyEnemy")],
                     enemies=[dict(id="MONSTER.ONE", hp=9)])
        actions = (_command("end_turn"), _command("play_card", card_index=0, target_index=0))
    else:
        state, actions = {}, ()
    return SimpleNamespace(state=state, actions=actions, steps=step, done=step == 2,
                           step_limit=False, reward=(0., .02, -1.)[step])


class Fixture:
    def __init__(self, boss="ENCOUNTER.A"):
        self.boss = boss
        self.seeds, self.commands, self.reads = [], [], 0

    def reset(self, seed):
        self.seeds.append(seed)
        self.seed = seed
        self.frame = _frame(0)
        return self.frame

    def initial_save(self):
        assert self.frame.steps == 0
        self.reads += 1
        rooms = dict(boss_id=self.boss, boss_encounters_visited=0,
                     normal_encounters_visited=0, elite_encounters_visited=0, events_visited=0)
        return dict(schema_version=22, current_act_index=0, visited_map_coords=[],
                    map_point_history=[], events_seen=[], acts=[dict(rooms=rooms), {}, {}])

    def step(self, action):
        assert any(action is a for a in self.frame.actions)
        self.commands.append(action)
        self.frame = _frame(self.frame.steps + 1)
        return self.frame

    def snapshot(self):
        assert not self.frame.done
        return dict(steps=self.frame.steps, seed=self.seed)

    def restore(self, snapshot):
        self.seed = snapshot["seed"]
        self.frame = _frame(snapshot["steps"])
        return self.frame


def _example(frame):
    public = encode_public(frame.state)
    return public, encode_actions(frame.state, frame.actions, public)


def _training(vocab):
    if not os.getenv("S14_TEST_DLL"):
        pytest.skip("Set S14_TEST_DLL to a private Schema 14 build")
    assert torch.get_num_threads() == 1
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(14)
        learner = Learner(partial(collate_public, vocab=vocab),
                          PublicTrunk(len(vocab), width=12, layers=1, heads=3, ffn=19),
                          PublicPolicy(12), ValueBranch(3, SLOTS, 12))
    args = dict(lane=5, seed=111, vocab=vocab, private_vocab=("ENCOUNTER.A", "ENCOUNTER.B"),
                manifest="public-14", capture_private=True)
    training = SimpleNamespace(learner=learner, behavior=deepcopy(learner.actor.state_dict()),
                               behavior_version=4, manifest=args["manifest"])
    return args, training


@pytest.fixture
def setup():
    return _training(build_vocab([_example(_frame(i)) for i in (0, 1)]))


def _freeze(training):
    return FrozenBehavior.from_training(os.environ["S14_TEST_DLL"], training)


def test_native_logp_and_bindings_from_lagged_snapshot(setup):
    args, train = setup
    env = Fixture()
    reference = deepcopy(train.learner.actor)
    with torch.no_grad():
        train.learner.actor.trunk.cls.add_(torch.arange(12))
        for p in train.learner.actor.policy.parameters():
            p.zero_()
    behavior = _freeze(train)
    for tensor in train.behavior.values():
        tensor.zero_()
    rows = Collector(env, **args).collect(3, behavior)
    assert [r.behavior_version for r in rows] == [4, 4, 4]
    assert [r.reward for r in rows] == [.02, -1., .02]
    assert [r.terminal for r in rows] == [False, True, False]
    assert [r.observation.trajectory for r in rows] == [0, 0, 1]
    assert [r.observation.step for r in rows] == [0, 1, 0]
    assert rows[0].cut_successor is rows[1].cut_successor is None
    assert rows[-1].cut_successor.follows(rows[-1].observation)
    assert not rows[-1].cut_successor.public["macro"]
    assert len(set(env.seeds)) == env.reads == 2
    for cmd, row in zip(env.commands, rows, strict=True):
        obs = row.observation
        assert obs.actions["bindings"][row.action] is cmd
        batch = collate_public([(obs.public, obs.actions)], args["vocab"])
        with torch.no_grad():
            _, logits = reference(batch)
        assert row.behavior_logp == pytest.approx(logits.log_softmax(0)[row.action].item(), abs=1e-6)
    result = train.learner.targets(rows, behavior_version=4, batch_size=2, gamma=1.,
                                   combat_lambda=.95, macro_lambda=.95)
    assert result.returns[1].item() == pytest.approx(-1.)
    assert torch.isfinite(result.returns).all()


def test_private_initial_only_and_resume_across_cut(setup):
    args, train = setup
    behavior = _freeze(train)
    base = Collector(Fixture(), **args)
    first, = base.collect(1, behavior)
    assert first.observation.future_ids == first.cut_successor.future_ids == (1,)
    assert first.observation.future_slots == first.cut_successor.future_slots
    saved = json.loads(json.dumps(base.checkpoint()))
    buffer = io.BytesIO()
    torch.save(saved, buffer)
    buffer.seek(0)
    env = Fixture("ENCOUNTER.B")
    resumed = Collector(env, **args)
    resumed.restore(torch.load(buffer, map_location="cpu", weights_only=True))
    assert env.reads == 0
    tail = resumed.collect(1, behavior)
    assert tail == base.collect(1, behavior)
    assert tail[0].observation == first.cut_successor
    assert resumed.checkpoint() == base.checkpoint()
    assert resumed.checkpoint()["active"] is None
    fresh = Collector(Fixture(), **args)
    fresh.restore(resumed.checkpoint())
    assert fresh.collect(7, behavior) == base.collect(7, behavior)
    assert fresh.checkpoint() == base.checkpoint()


def test_changed_private_or_disabled_source_keeps_samples(setup):
    args, train = setup
    behavior = _freeze(train)
    envs = [Fixture(), Fixture("ENCOUNTER.B"), Fixture()]
    batches = [Collector(env, **dict(args, capture_private=i < 2)).collect(5, behavior)
               for i, env in enumerate(envs)]
    assert [env.reads for env in envs] == [3, 3, 0]
    for a, b, c in zip(*batches, strict=True):
        assert [x.observation.future_ids for x in (a, b, c)] == [(1,), (2,), ()]
        for x in b, c:
            assert x.observation.public == a.observation.public
            assert x.observation.actions == a.observation.actions
            assert (x.action, x.behavior_logp) == (a.action, a.behavior_logp)


def test_checkpoint_and_stream_guards(setup):
    args, train = setup
    behavior = _freeze(train)
    base = Collector(Fixture(), **args)
    base.collect(1, behavior)
    with pytest.raises(ValueError, match="stale"):
        base.collect(1, replace(behavior, version=3))
    saved = base.checkpoint()
    with pytest.raises(ValueError, match="checkpoint"):
        Collector(Fixture(), **dict(args, lane=7)).restore(saved)
    with pytest.raises(ValueError, match="checkpoint"):
        Collector(Fixture(), **args).restore(dict(saved, step=42))

    class Reordered(Fixture):
        def restore(self, snapshot):
            frame = super().restore(snapshot)
            frame.actions = frame.actions[::-1]
            return frame

    with pytest.raises(ValueError, match="bindings"):
        Collector(Reordered(), **args).restore(saved)
    vocab = dict(args["vocab"])
    first, second = list(vocab)[1:3]
    vocab[first], vocab[second] = vocab[second], vocab[first]
    with pytest.raises(ValueError, match="behavior"):
        Collector(Fixture(), **dict(args, vocab=vocab)).collect(1, behavior)
    train.behavior["critic.weight"] = torch.ones(1)
    with pytest.raises(ValueError, match="public"):
        _freeze(train)
    train.behavior = None
    with pytest.raises(ValueError, match="behavior"):
        _freeze(train)


def test_failed_transition_never_publishes_a_partial_lane(setup):
    args, train = setup
    behavior = _freeze(train)

    class Broken(Fixture):
        def step(self, action):
            frame = super().step(action)
            frame.state["hand"][0]["id"] = "CARD.UNKNOWN"
            return frame

    collector = Collector(Broken(), **args)
    with pytest.raises(ValueError, match="Unknown"):
        collector.collect(1, behavior)
    with pytest.raises(RuntimeError, match="partial"):
        collector.checkpoint()
    with pytest.raises(RuntimeError, match="partial"):
        collector.collect(1, behavior)


def test_real_lane_with_injected_host():
    """Run Lane's command dispatch, history, reward and seeded replay without fast18b."""
    from schema14_env import Lane

    class Host:
        def __init__(self):
            self.reads = 0

        def reset(self, seed):
            self.commands = []
            return _frame(0).state

        def request(self, request):
            assert request == dict(cmd="write_continue_save", inline_save=True)
            assert not self.commands
            self.reads += 1
            private = Fixture()
            private.reset("fixture")
            return dict(success=True, save_json=json.dumps(private.initial_save()))

        def step(self, command):
            self.commands.append(command)
            if len(self.commands) == 1:
                return dict(_frame(1).state, context=dict(act=1, floor=1))
            return dict(decision="game_over", victory=False, player=dict(hp=0))

        def close(self):
            pass

    original, restored = Host(), Host()
    lane, copy = Lane(original), Lane(restored)
    try:
        # Cover the distinct public histories of taking either copy or skipping.
        examples = [_example(lane.reset("fixture"))]
        for index in range(len(lane.frame.actions)):
            frame = lane.reset("fixture")
            examples.append(_example(lane.step(frame.actions[index])))
        args, train = _training(build_vocab(examples))
        behavior = _freeze(train)
        first = Collector(lane, **args)
        row, = first.collect(1, behavior)
        assert row.reward == .02 and row.cut_successor.future_ids == (1,)
        assert original.commands == [row.observation.actions["bindings"][row.action].command()]
        second = Collector(copy, **args)
        second.restore(first.checkpoint())
        assert original.reads == 1 and restored.reads == 0
        assert original.commands == restored.commands
        last, = second.collect(1, behavior)
        assert last.observation == row.cut_successor
        assert last.terminal and last.cut_successor is None
        assert first.collect(1, behavior) == [last]
        assert original.commands == restored.commands
    finally:
        lane.close()
        copy.close()
