"""Exercise S16 through the genuine curriculum bridge and its replay loop."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from . import bridge
from .reward_capture import ENV, isolated_trace
from .test_lane import battle, frame, prize
from .test_travel import node


@pytest.fixture(autouse=True)
def imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


class Chain:
    def __init__(self, path):
        self.path = path
        self.edge = frame([[node(2, 0, "Boss", (3, 0), current=True)], [node(3, 0, "Boss")]])
        self.edge.update(
            context=dict(act=3, act_name="Glory", floor=3, room_type="Boss"),
            current_coord=dict(row=2, col=0),
            choices=self.edge["map_rows"][1],
            act3_boss1_cleared=True,
        )
        self.first = battle(self.edge, "TEST_SUBJECT", "Boss", 3)
        self.second = battle(self.edge, "NIBBIT", "Boss", 4)
        self.final = dict(decision="game_over", context=self.second["context"], victory=True)
        self.sent = []
        self.reject = False

    def request(self, data):
        if data["cmd"] == "training_restore":
            self.sent.clear()
            return deepcopy(self.first)
        assert data["cmd"] == "get_map"
        return dict(type="map", context=self.edge["context"], rows=self.edge["map_rows"])

    def step(self, cmd):
        if self.reject and cmd["action"] == "skip_card_reward":
            raise RuntimeError("Host rejected skip")
        self.sent.append(cmd["action"])
        n = len(self.sent)
        if n in (1, 4):
            assert cmd["action"] == "end_turn"
            row = dict(version=2, act=3, floor=3 if n == 1 else 4, room="Boss", potions=0, statue=False)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
            return dict(prize(self.first if n == 1 else self.second), act3_boss1_cleared=n == 1)
        if n == 3:
            assert cmd["action"] == "select_map_node" and cmd["args"] == {"row": 3, "col": 0}
            return deepcopy(self.second)
        assert n in (2, 5) and cmd["action"] == "skip_card_reward"
        return deepcopy(self.edge if n == 2 else self.final)

    def close(self):
        pass


def open_chain(host, reader, *, paired=False):
    from schema14_curriculum import Report, bank_practice
    from schema14_env import legal_actions
    from schema14_practice import enemies, signature
    from schema14_private import from_initial_save
    from schema14_save import SaveCache
    from schema15 import overlap_collect as oc

    env = oc.Lane(host) if paired else bridge.make_lane(host, mode=0, reader=reader, audit=True)
    env.route = None
    c = SimpleNamespace(env=env, lane=0, private_vocab=(), _trajectory=0)
    practice = (bank_practice if paired else bridge.bank_practice)()(
        c, [], Report(), cache=SaveCache(), openings=True
    )
    c.practice = practice
    first = SimpleNamespace(
        state=dict(host.first, observed_history=[]),
        actions=legal_actions(host.first),
    )
    private = from_initial_save(None, lane=0, trajectory=0, vocab=())
    entry = dict(
        seed="private", prefix=[], history=[], digest=signature(first), hp=20, maximum=70,
        boss=True, opening=enemies(host.first), private=private.checkpoint(),
        group=[3, "Boss", 1, "MONSTER.TEST_SUBJECT", 1], chain=True,
        boss_progress=dict(bosses=[[1, 3], [2, 3], [3, 3]], paid_first=False),
    )
    assert practice.start(entry)
    return c, entry


def test_chain_replays_every_result_but_only_two_policy_choices():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, entry = open_chain(host, reader)
        p, lane = c.practice, c.env
        first = lane.frame
        second = p.bridge(lane.step(first.actions[0]))
        assert second.state["decision"] == "combat_play" and p.second
        assert lane.student.lane.history.visit.floor == 4
        assert len(lane.public_proof()["steps"]) == 4
        assert len(lane.snapshot()["choices"]) == lane.frame.steps == 1
        assert host.sent == ["end_turn", "skip_card_reward", "select_map_node"]
        assert "step" not in vars(host)
        with pytest.raises(ValueError, match="Stale"):
            p.bridge(first)
        with pytest.raises(ValueError, match="Expired"):
            lane.step(first.actions[0])
        assert len(host.sent) == 3
        terminal = p.bridge(lane.step(second.actions[0]))
        assert terminal.done and terminal.won and lane.public_decision is None
        assert set(lane.student.lane.history.drops.seen) == {"3/3/Boss", "3/4/Boss"}
        saved, proof = lane.snapshot(), lane.public_proof()
        assert len(saved["choices"]) == 2 and len(proof["steps"]) == 6
        with lane.verify_replay(proof):
            assert p.restore_active(entry, saved)
        assert lane.public_proof() == proof
        # The edge must not be sent if its own public proof diverges.
        proof["steps"][2] = "changed"
        with pytest.raises(ValueError, match="diverged at step 2"), lane.verify_replay(proof):
            p.restore_active(entry, saved)
        assert host.sent == ["end_turn", "skip_card_reward"]
        assert lane.frame is lane.public_decision is None
        assert "step" not in vars(host)


def test_failed_bridge_invalidates_boundary_without_accepting_failed_command():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, _ = open_chain(host, reader)
        lane = c.env
        frame = lane.step(lane.frame.actions[0])
        host.reject = True
        with pytest.raises(RuntimeError, match="rejected"):
            c.practice.bridge(frame)
        assert lane.student.index is None and host.sent == ["end_turn"]
        assert "step" not in vars(host)
        assert lane.frame is lane.public_decision is None


def test_malformed_reply_does_not_count_as_an_accepted_skip():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, _ = open_chain(host, reader)
        lane = c.env
        frame = lane.step(lane.frame.actions[0])

        def malformed(cmd):
            assert cmd["action"] == "skip_card_reward"
            return {"type": "error", "error": "invalid command"}

        host.step = malformed
        with pytest.raises((KeyError, ValueError, RuntimeError)):
            c.practice.bridge(frame)
        assert lane.student.index is None and lane.frame is lane.public_decision is None
        assert host.step is malformed and "_decision" not in vars(lane)


def test_bridge_rejects_modified_public_projection_before_any_automatic_command():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, _ = open_chain(host, reader)
        lane = c.env
        reward = lane.step(lane.frame.actions[0])
        assert lane.public_decision.macro and lane.student.index is None
        lane.public_decision.context["travel.hp"] = 1234
        with pytest.raises(ValueError, match="Modified S16"):
            c.practice.bridge(reward)
        assert host.sent == ["end_turn"] and "step" not in vars(host)
        assert lane.frame is None and lane.public_decision is None


def test_wire_mismatch_and_skipped_decode_invalidate_automatic_boundary():
    for mode in ("wire", "decode"):
        with isolated_trace() as (env, reader):
            host = Chain(Path(env[ENV]))
            c, _ = open_chain(host, reader)
            lane = c.env
            reward = lane.step(lane.frame.actions[0])
            action, = [a for a in reward.actions if a.kind == "skip_card_reward"]
            command = action.command()
            if mode == "wire":
                command = dict(command, unbound=True)
            with pytest.raises(ValueError, match="Unbound|not decoded"):
                with bridge._observe_bridge(lane, lane._prepare_automatic):
                    host.step(command)
            assert host.sent == (["end_turn"] if mode == "wire" else ["end_turn", "skip_card_reward"])
            assert lane.student.index is None and lane.frame is None
            assert "step" not in vars(host) and "_decision" not in vars(lane)


def test_bool_is_not_an_integer_coordinate_even_when_python_dicts_compare_equal():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, _ = open_chain(host, reader)
        lane = c.env
        reward = lane.step(lane.frame.actions[0])
        skip, = [a for a in reward.actions if a.kind == "skip_card_reward"]
        with pytest.raises(ValueError, match="Unbound automatic"):
            with bridge._observe_bridge(lane, lane._prepare_automatic):
                result = lane._decision(host.step(skip.command()))
                edge = lane._publish(result)
                action, = [a for a in edge.actions if a.kind == "select_map_node"]
                wire = deepcopy(action.command())
                wire["args"]["col"] = False
                assert wire == action.command()
                host.step(wire)
        assert host.sent == ["end_turn", "skip_card_reward"]
        assert lane.student.index is None and lane.frame is None and lane.public_decision is None


def test_inherited_second_boss_and_terminal_checks_are_preserved():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, _ = open_chain(host, reader)
        lane = c.env
        host.second["context"]["room_type"] = "Monster"
        with pytest.raises(ValueError):
            c.practice.bridge(lane.step(lane.frame.actions[0]))
        assert host.sent == ["end_turn", "skip_card_reward", "select_map_node"]
        assert lane.frame is None and lane.public_decision is None
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        c, _ = open_chain(host, reader)
        lane = c.env
        second = c.practice.bridge(lane.step(lane.frame.actions[0]))
        host.final["victory"] = False
        with pytest.raises(ValueError):
            c.practice.bridge(lane.step(second.actions[0]))
        assert len(host.sent) == 5 and lane.frame is None and lane.public_decision is None


def _paired(host, reader):
    from schema15 import distill_collect as source

    class Owner(source.Dual):
        def __init__(self, c):
            self.env, self.control, self.facts = c.env, c, source.Facts()
            self.teacher_calls = 0

        def observe(self, frame):
            self.teacher_calls += 1
            base = source.project_student(
                frame.state, frame.actions, calculate=True, facts=self.facts, mode=0
            )
            return object(), object(), base

    c, _ = open_chain(host, reader, paired=True)
    return bridge.Paired(Owner(c), reader=reader)


def test_paired_uses_original_dual_step_and_consumes_both_reward_sets():
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        pair = _paired(host, reader)
        owner = pair.owner
        _, _, d = pair.observe()
        stale = d.base.bindings[0]
        assert pair.step(stale).state["decision"] == "combat_play"
        assert pair.student.lane.history.visit.floor == 4
        assert set(pair.student.lane.history.drops.seen) == {"3/3/Boss"}
        _, _, d = pair.observe()
        with pytest.raises(ValueError, match="current paired"):
            pair.step(stale)
        assert pair.step(d.base.bindings[0]).won
        assert pair.student.lane.last is None and pair.student.index is None
        assert set(pair.student.lane.history.drops.seen) == {"3/3/Boss", "3/4/Boss"}
        assert owner.teacher_calls == 2 and len(host.sent) == 5
        assert reader.drain() == () and "step" not in vars(host)


@pytest.mark.parametrize("second", [False, True])
def test_paired_rejected_skip_keeps_only_the_accepted_prefix(second):
    with isolated_trace() as (env, reader):
        host = Chain(Path(env[ENV]))
        pair = _paired(host, reader)
        _, _, d = pair.observe()
        if second:
            pair.step(d.base.bindings[0])
            _, _, d = pair.observe()
        host.reject = True
        command = d.base.bindings[0]
        with pytest.raises(RuntimeError, match="Host rejected skip"):
            pair.step(command)
        assert pair.frame is pair.decision is pair.owner.env.frame is None
        assert pair.student.index is None and pair.student.pending is None
        assert len(host.sent) == (4 if second else 1)
        assert pair.owner.teacher_calls == (2 if second else 1)
        expected = {"3/3/Boss", "3/4/Boss"} if second else {"3/3/Boss"}
        assert set(pair.student.lane.history.drops.seen) == expected
        assert "step" not in vars(host) and "_decision" not in vars(pair.owner.env)
        assert reader.drain() == ()
        with pytest.raises(ValueError, match="Missing or stale"):
            pair.step(command)
        with pytest.raises(ValueError, match="Missing or repeated"):
            pair.observe()
        assert len(host.sent) == (4 if second else 1)
