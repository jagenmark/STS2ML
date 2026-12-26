"""Practice Pounce replay must fail closed on any mismatch."""

from types import SimpleNamespace

import pytest

import schema14_env as env
from test_schema14_env import fight, reward


def failure():
    return dict(type="error", runtime_identity=env._IDENTITY,
                message="Action 'play_card' failed: InvalidOperationException: "
                        "Card CARD.POUNCE (1375628) could not be found in combat ID database!",
                stack_trace="\r\n   ".join(env._POUNCE_STACK))


@pytest.mark.parametrize("change", ["identity", "stack", "message", "save", "optional", "idle", "code"])
def test_error_scope(change):
    reply = failure()
    if change == "identity":
        reply["runtime_identity"] = None
    if change == "stack":
        reply["stack_trace"] += "\n at Other()"
    if change == "message":
        reply["message"] = reply["message"].replace("POUNCE", "OTHER")
    if change == "save":
        reply["type"] = "save_error"
    if change == "code":
        reply["error_code"] = "combat_turn_timeout"
    host = object.__new__(env._Fast18b)
    host._pending = change != "idle"
    host._read = lambda: reply
    closed = []
    host.close = lambda: closed.append(True)
    with pytest.raises(RuntimeError) as err:
        host._receive(optional_opening=change == "optional")
    assert type(err.value) is RuntimeError and closed == [True]


@pytest.mark.parametrize("case", ["once", "repeat", "diverge", "wrong_card", "fresh", "inactive"])
def test_practice_replay(monkeypatch, tmp_path, case):
    from schema14_practice import Practice

    calls = []

    def init(self, parent, **options):
        self._options = options
        self._proc = SimpleNamespace(stdin=SimpleNamespace(closed=False))
        self.folder = parent / "lane"
        self._rows = env._RowCache()
        self.writer = self._pending = None
        self.retry = bool(calls)

    def reset(self, seed):
        calls.append(seed)
        return reward(floor=2 if self.retry and case == "diverge" else 1)

    def send(self, command):
        calls.append(command)
        self._pending = True
        self.command = command

    def read(self):
        if self.command["action"] != "play_card":
            state = fight(runtime_identity=env._IDENTITY, _public_rows_v1=[1, 0])
            if case != "wrong_card":
                state["hand"][0]["id"] = "CARD.POUNCE"
            return state
        if self.retry and case != "repeat":
            return reward(runtime_identity=env._IDENTITY, _public_rows_v1=[2, 0])
        return failure()

    def close(self):
        self._proc.stdin.closed = True

    for name, fn in (("__init__", init), ("reset", reset), ("_send", send), ("_read", read), ("close", close)):
        monkeypatch.setattr(env._Fast18b, name, fn)
    lane = env.Lane.fast18b(tmp_path, combat_v2=True)
    lane.track_prefix = True
    first = lane.reset("seed-A")
    before = lane.step(first.actions[0])
    action = next(a for a in before.actions if a.kind == "play_card")
    practice = Practice(SimpleNamespace(lane=0, env=lane, _record=SimpleNamespace(checkpoint=lambda: {})), [])
    practice.active = None if case == "inactive" else {"seed": "seed-A"}
    practice.start = lambda entry: bool(lane.reset(entry["seed"]))
    with pytest.raises(env.MissingPounce):
        lane.step(action)
    if case == "once":
        after = lane.replay_practice_pounce(before, action, practice)
        assert after.steps == 2 and after.state["decision"] == "card_reward"
        assert lane.commands == calls[1:3] == calls[4:6]
    else:
        with pytest.raises((ValueError, RuntimeError)):
            lane.replay_practice_pounce(before, action, None if case == "fresh" else practice)
        assert lane.frame is None
    assert calls.count("seed-A") == (1 if case in {"wrong_card", "fresh", "inactive"} else 2)
