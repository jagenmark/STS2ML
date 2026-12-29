"""Unit and live-host tests for Schema 15 clean-host play replay."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import schema14_env as env
from test_schema14_env import fight, reward

from .. import bundle, overlap_collect as oc


def _card_select_state(*, identity):
    state = fight(runtime_identity=identity, _public_rows_v1=[2, 0])
    state["decision"] = "card_select"
    state["min_select"] = 1
    state["max_select"] = 1
    state["can_skip"] = False
    state["cards"] = [
        dict(
            index=0,
            id="CARD.STRIKE_SILENT",
            name="Strike",
            type="Attack",
            cost=1,
            playable=True,
            upgrades=0,
        )
    ]
    state["card_selection"] = {"kind": "discard", "amount": 1}
    return state


@pytest.mark.parametrize(
    "source", ["shiv", "shiv_practice", "not_played", "not_played_practice"]
)
@pytest.mark.parametrize(
    "failure",
    ["once", "twice", "divergent", "identity", "wrong_card", "missing_binary", "corrupted_binary"],
)
def test_s15_lane_replay_uses_verified_host_and_resets_sidecar(
    monkeypatch, tmp_path, source, failure
):
    is_shiv = source.startswith("shiv")
    is_practice = source.endswith("practice")
    expected_binary = tmp_path / "verified" / "Sts2Headless.dll"
    host_launches = []
    calls = []

    def forbid_legacy(*args, **kwargs):
        raise AssertionError("Legacy _Fast18b launcher must never run for S15 replay")

    monkeypatch.setattr(env._Fast18b, "__init__", forbid_legacy)

    def make_fake_host(parent, binary):
        idx = len(host_launches)
        host_launches.append((Path(parent), Path(binary)))
        folder = Path(parent) / f"lane-fake-{idx}"
        folder.mkdir(parents=True, exist_ok=True)
        side = folder / "selectors.jsonl"
        side.write_text("", encoding="utf-8")

        h = env._Fast18b.__new__(env._Fast18b)
        h.folder = folder
        h.side = side
        h._options = dict(combat_v2=False)
        if failure != "missing_binary":
            h._s15_parent = Path(parent)
            h._s15_binary = Path(binary)
        h._proc = SimpleNamespace(stdin=SimpleNamespace(closed=False))
        h._rows = env._RowCache()
        h.writer = None
        h._pending = None
        h._reader = None
        h._retry = idx > 0
        h._serial = 0

        def write_selector():
            h._serial += 1
            rec = {
                "serial": h._serial,
                "decision": "card_select",
                "source_kind": "card",
                "source_id": "CARD.SURVIVOR",
            }
            with h.side.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        def reset(seed):
            calls.append(("reset", idx, seed))
            return reward(floor=2 if h._retry and failure == "divergent" else 1)

        def send(command):
            calls.append(("cmd", idx, command))
            h._pending = True
            h._command = command

        def read():
            identity = env._IDENTITY
            act = h._command["action"]
            if act == "skip_card_reward" or act != "play_card":
                state = fight(runtime_identity=identity, _public_rows_v1=[1, 0])
                if is_shiv and failure != "wrong_card":
                    state["hand"][0]["id"] = "CARD.SHIV"
                return state
            if h._retry and failure != "twice":
                write_selector()
                return _card_select_state(identity=identity)
            if is_shiv:
                msg = (
                    "Action 'play_card' failed: InvalidOperationException: "
                    "Card CARD.SHIV (31400274) could not be found in combat ID database!"
                )
            else:
                msg = (
                    "Cannot play card Footwork: NotEnoughEnergy"
                    if failure == "wrong_card"
                    else "Card could not be played (still in hand after action): Footwork [CARD.FOOTWORK]"
                )
            return dict(
                type="error",
                message=msg,
                runtime_identity=None if failure == "identity" else identity,
            )

        def close():
            h._proc.stdin.closed = True

        h.reset = reset
        h._send = send
        h._read = read
        h.close = close
        return h

    monkeypatch.setattr(oc, "host", make_fake_host)
    monkeypatch.setattr(oc, "decode", lambda raw, state: {"source_id": raw["source_id"]})
    monkeypatch.setattr(
        bundle,
        "verify",
        lambda _folder: (tmp_path / "tampered" / "Sts2Headless.dll")
        if failure == "corrupted_binary"
        else expected_binary,
    )

    first_host = oc.host(tmp_path, expected_binary)
    lane = oc.Lane(first_host)
    lane.track_prefix = True
    try:
        first = lane.reset("seed-S15")
        # Simulate an already-open selector sidecar from an earlier decision on host 0.
        with first_host.side.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"serial": 1, "source_id": "CARD.OLD"}) + "\n")
        lane.sidecar = first_host.side.open("rb")
        lane.sidecar.readlines()
        lane.serial = 1
        old_sidecar = lane.sidecar

        before = lane.step(first.actions[0])
        action = next(a for a in before.actions if a.kind == "play_card")

        if failure == "identity" or (not is_shiv and failure == "wrong_card"):
            with pytest.raises(RuntimeError) as err:
                lane.step(action)
            assert not isinstance(err.value, (env.MissingShiv, env.CardNotPlayedFailure))
            assert len(host_launches) == 1
            return

        replay = lane.replay_shiv if is_shiv else lane.replay_card_not_played
        expected_exc = env.MissingShiv if is_shiv else env.CardNotPlayedFailure

        if is_practice:
            from schema14_practice import Practice

            collector = SimpleNamespace(
                lane=0, env=lane, _record=SimpleNamespace(checkpoint=lambda: {"tag": "p"})
            )
            practice = Practice(collector, [])
            practice.active = {"seed": "seed-S15"}
            practice.start = lambda entry: bool(lane.reset(entry["seed"]))
            replay = partial(replay, practice=practice)

        with pytest.raises(expected_exc):
            lane.step(action)
        assert lane.frame is None
        assert first_host._proc.stdin.closed

        if failure == "once":
            after = replay(before, action)
            assert after.steps == 2 and after.state["decision"] == "card_select"
            # Exact verified binary launched on fresh host; old sidecar closed; serial reset cleanly!
            assert host_launches == [(tmp_path, expected_binary), (tmp_path, expected_binary)]
            assert old_sidecar.closed
            assert lane._host is not first_host
            assert lane.sidecar is not None and not lane.sidecar.closed
            assert lane.serial == 1
            assert lane.source == {"source_id": "CARD.SURVIVOR"}
            assert lane._replayed_play is True
            # Fresh episodes keep RouteHistory; practice openings clear it on combat_play step 0.
            assert lane.route is not None
            # Second replay attempt in the same episode must fail closed.
            with pytest.raises(RuntimeError, match="Not a recoverable play dispatch"):
                replay(after, action)
        else:
            with pytest.raises((ValueError, RuntimeError)):
                replay(before, action)
            assert lane.frame is None
            if failure in ("wrong_card", "missing_binary", "corrupted_binary"):
                assert len(host_launches) == 1
            else:
                assert len(host_launches) == 2
                assert old_sidecar.closed
    finally:
        lane.close()


@pytest.mark.parametrize(
    "card_id",
    ["CARD.DISCOVERY", "CARD.FRANTIC_ESCAPE", "CARD.ABRASIVE", "CARD.LEADING_STRIKE"],
)
@pytest.mark.parametrize("is_practice", [False, True])
@pytest.mark.parametrize(
    "failure",
    ["once", "twice", "divergent", "identity", "mismatched_card", "bad_stack", "wrong_error", "corrupted_binary"],
)
def test_s15_missing_combat_id_generalized_replay(
    monkeypatch, tmp_path, card_id, is_practice, failure
):
    expected_binary = tmp_path / "verified" / "Sts2Headless.dll"
    host_launches = []

    def forbid_legacy(*args, **kwargs):
        raise AssertionError("Legacy _Fast18b launcher must never run for S15 replay")

    monkeypatch.setattr(env._Fast18b, "__init__", forbid_legacy)

    def make_fake_host(parent, binary):
        idx = len(host_launches)
        host_launches.append((Path(parent), Path(binary)))
        folder = Path(parent) / f"lane-gen-{idx}"
        folder.mkdir(parents=True, exist_ok=True)
        side = folder / "selectors.jsonl"
        side.write_text("", encoding="utf-8")

        h = env._Fast18b.__new__(env._Fast18b)
        h.folder = folder
        h.side = side
        h._options = dict(combat_v2=False)
        h._s15_parent = Path(parent)
        h._s15_binary = Path(binary)
        h._proc = SimpleNamespace(stdin=SimpleNamespace(closed=False))
        h._rows = env._RowCache()
        h.writer = None
        h._pending = None
        h._pending_action = None
        h._reader = None
        h._retry = idx > 0
        h._serial = 0

        def write_selector():
            h._serial += 1
            rec = {
                "serial": h._serial,
                "decision": "card_select",
                "source_kind": "card",
                "source_id": "CARD.SURVIVOR",
            }
            with h.side.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        def reset(seed):
            return reward(floor=2 if h._retry and failure == "divergent" else 1)

        def send(command):
            h._pending = True
            h._pending_action = command.get("action")
            h._command = command

        def read():
            identity = env._IDENTITY
            act = h._command["action"]
            if act == "skip_card_reward" or act != "play_card":
                state = fight(runtime_identity=identity, _public_rows_v1=[1, 0])
                state["hand"][0]["id"] = "CARD.STRIKE_SILENT" if failure == "mismatched_card" else card_id
                return state
            if h._retry and failure != "twice":
                write_selector()
                return _card_select_state(identity=identity)
            msg = (
                f"Action 'play_card' failed: InvalidOperationException: "
                f"Card {card_id} (52105800) could not be found in combat ID database!"
            )
            if failure == "wrong_error":
                msg = "Action 'play_card' failed: InvalidOperationException: Something else!"
            trace = "\r\n   ".join(
                env._MISSING_COMBAT_ID_STACK[:-1]
                if failure == "bad_stack"
                else env._MISSING_COMBAT_ID_STACK
            )
            return dict(
                type="error",
                message=msg,
                stack_trace=trace,
                runtime_identity=None if failure == "identity" else identity,
            )

        def close():
            h._proc.stdin.closed = True

        h.reset = reset
        h._send = send
        h._read = read
        h.close = close
        return h

    monkeypatch.setattr(oc, "host", make_fake_host)
    monkeypatch.setattr(oc, "decode", lambda raw, state: {"source_id": raw["source_id"]})
    monkeypatch.setattr(
        bundle,
        "verify",
        lambda _folder: (tmp_path / "tampered" / "Sts2Headless.dll")
        if failure == "corrupted_binary"
        else expected_binary,
    )

    first_host = oc.host(tmp_path, expected_binary)
    lane = oc.Lane(first_host)
    lane.track_prefix = True
    try:
        first = lane.reset("seed-S15-gen")
        with first_host.side.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"serial": 1, "source_id": "CARD.OLD"}) + "\n")
        lane.sidecar = first_host.side.open("rb")
        lane.sidecar.readlines()
        lane.serial = 1
        old_sidecar = lane.sidecar

        before = lane.step(first.actions[0])
        action = next(a for a in before.actions if a.kind == "play_card")

        if failure in ("identity", "bad_stack", "wrong_error"):
            with pytest.raises(RuntimeError) as err:
                lane.step(action)
            assert not isinstance(err.value, env.MissingShiv)
            assert len(host_launches) == 1
            return

        with pytest.raises(env.MissingShiv) as err:
            lane.step(action)
        assert err.value.card_id == card_id
        assert lane.frame is None and first_host._proc.stdin.closed

        practice = None
        if is_practice:
            from schema14_practice import Practice

            collector = SimpleNamespace(
                lane=0, env=lane, _record=SimpleNamespace(checkpoint=lambda: {"tag": "p"})
            )
            practice = Practice(collector, [])
            practice.active = {"seed": "seed-S15-gen"}
            practice.start = lambda entry: bool(lane.reset(entry["seed"]))

        if failure == "once":
            after = lane.replay_shiv(before, action, practice=practice, card_id=err.value.card_id)
            assert after.steps == 2 and after.state["decision"] == "card_select"
            assert host_launches == [(tmp_path, expected_binary), (tmp_path, expected_binary)]
            assert old_sidecar.closed
            assert lane.serial == 1 and lane.source == {"source_id": "CARD.SURVIVOR"}
            assert lane._replayed_play is True
            with pytest.raises(RuntimeError, match="Not a recoverable play dispatch"):
                lane.replay_shiv(after, action, practice=practice, card_id=card_id)
        else:
            with pytest.raises((ValueError, RuntimeError)):
                lane.replay_shiv(before, action, practice=practice, card_id=err.value.card_id)
            assert lane.frame is None
            if failure in ("mismatched_card", "corrupted_binary"):
                assert len(host_launches) == 1
            else:
                assert len(host_launches) == 2 and old_sidecar.closed
    finally:
        lane.close()


def test_schema14_collect_forwards_missing_combat_id_card_id():
    import schema14_collect as collect

    seen = []

    class DummyEnv:
        def pending_step(self, binding):
            yield
            raise env.MissingShiv(
                "Action 'play_card' failed: InvalidOperationException: "
                "Card CARD.DISCOVERY (52105800) could not be found in combat ID database!",
                card_id="CARD.DISCOVERY",
            )

        def replay_shiv(self, before, action, active=None, *, card_id="CARD.SHIV"):
            seen.append((before, action, active, card_id))
            return SimpleNamespace(steps=1, done=True, won=True, reward=0.0, step_limit=False, state={})

    c = object.__new__(collect.Collector)
    c.env = DummyEnv()
    c.practice = None
    c.lane = 0
    c._trajectory = 1
    c._step = 0
    c._partial = False
    c.manifest = "m"
    c.vocab = ["a"]
    c._identity = {"vocab_hash": "v"}
    c._last_version = None
    c.events_enabled = False
    c.aux234 = False
    c._frame = SimpleNamespace(steps=0, done=False, state={"decision": "combat_play"})
    c._rng = SimpleNamespace(random=lambda: 0.0)
    c.episodes = []
    binding = SimpleNamespace(kind="play_card", args={"card_index": 0})
    obs = SimpleNamespace(actions={"bindings": [binding]})
    c._observe = lambda *args, **kwargs: (obs, None, [0.0])
    behavior = SimpleNamespace(manifest="m", vocab_hash="v", version=1, actor=SimpleNamespace(vocab=1))
    gen = c.pending_collection(1, behavior, deferred=False)
    next(gen)
    try:
        next(gen)
    except (StopIteration, AttributeError, KeyError, TypeError):
        pass
    assert len(seen) == 1 and seen[0][3] == "CARD.DISCOVERY"


def test_s15_real_verified_host_clean_play_replay(tmp_path):
    """End-to-end CPU check on the real verified S15 binary bundle."""
    bundle_dir = bundle.ROOT / bundle.NAME
    if not bundle_dir.is_dir():
        pytest.skip("Verified S15 host bundle unavailable")
    binary = bundle.verify(bundle_dir)
    lane = oc.Lane(oc.host(tmp_path, binary))
    lane.track_prefix = True
    try:
        frame = lane.reset("S15_REPLAY_TEST_0001")
        # Advance cleanly into the first combat_play with a playable card.
        for _ in range(30):
            if frame.done:
                pytest.fail("Episode ended before first combat_play")
            if frame.state["decision"] == "combat_play":
                play = next((a for a in frame.actions if a.kind == "play_card"), None)
                if play is not None:
                    break
            frame = lane.step(frame.actions[0])
        else:
            pytest.fail("Did not reach combat_play with playable card")

        before = frame
        action = play
        old_host = lane._host
        old_pid = old_host._proc.pid
        assert old_host._options == {"combat_v2": False}
        assert old_host._s15_binary == binary

        # Inject a single CardNotPlayedFailure right after dispatch closes the old host.
        real_receive = old_host._receive

        def fail_once(*args, **kwargs):
            old_host.close()
            raise env.CardNotPlayedFailure(
                "Card could not be played (still in hand after action): Strike [CARD.STRIKE_SILENT]"
            )

        old_host._receive = fail_once
        with pytest.raises(env.CardNotPlayedFailure):
            lane.step(action)
        assert lane.frame is None and old_host._proc.stdin.closed

        after = lane.replay_card_not_played(before, action)
        assert lane._host is not old_host
        assert lane._host._proc.pid != old_pid
        assert lane._replayed_play is True
        assert after.steps == before.steps + 1
        assert lane.frame is after
        # Subsequent real step on the replacement S15 host works cleanly.
        if not after.done:
            nxt = lane.step(after.actions[0])
            assert nxt.steps == after.steps + 1
    finally:
        lane.close()
