"""CPU-only shared-memory lifecycle and strict learner wire checks."""

from dataclasses import replace
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from types import SimpleNamespace
import zlib

import pytest

pytest.importorskip("torch")
from schema14_learner import Decision, Observation
from schema14_transport import Binding, _digest, _encode, publish, read


_OPTIONS = dict(manifest="test-14", behavior_version=7)


def _observation(step):
    public = dict(macro=bool(step), records=[dict(role="player", hp=10 - step),
                                           dict(role="map", label="élite")],
                  refs={("map", 1, 2): 1})
    actions = dict(records=[dict(kind="move"), dict(kind="pass")],
                   refs=[(1, -1), (-1, -1)],
                   bindings=[Binding("move", {"row": 1, "col": 2}), Binding("pass", {})])
    return Observation(2, 9, step, public, actions, (7, 12 + step), (0, 3))


def _rows():
    return [Decision(_observation(0), 0, 7, -0.5, 0.1),
            Decision(_observation(1), 1, 7, -0.75, 0, cut_successor=_observation(2)),
            Decision(replace(_observation(0), lane=3, future_ids=(), future_slots=()),
                     1, 7, -0.2, 4.0, terminal=True)]


def test_roundtrip_cut_private_and_neutral_bindings():
    rows = _rows()
    # A transport never serializes the host class or implementation fields.
    rows[0].observation.actions["bindings"][0] = SimpleNamespace(
        kind="move", args=dict(row=1, col=2), host_handle=lambda: None)
    with publish(rows, **_OPTIONS) as descriptor:
        wire = json.loads(json.dumps(descriptor))
        assert wire["rows"] == 3 and 0 < wire["nbytes"] < wire["raw_bytes"]
        assert "private" not in wire and "future_ids" not in wire
        rows[0].observation.public["records"][0]["hp"] = -1
        copied = read(wire, **_OPTIONS)
        assert copied == _rows()
        copied[0].observation.actions["bindings"][0].args.clear()
        detached = read(wire, **_OPTIONS)
    assert detached == _rows()
    with pytest.raises(FileNotFoundError):
        read(wire, **_OPTIONS)


def _spawn_reader(wire, sender):
    try:
        assert read(json.loads(wire), **_OPTIONS) == _rows()
        sender.send_bytes(str(os.getpid()).encode())
    finally:
        sender.close()


def test_spawn_and_exception_release():
    ctx = mp.get_context("spawn")
    with pytest.raises(RuntimeError, match="cancel"):
        with publish(_rows(), **_OPTIONS) as descriptor:
            receiver, sender = ctx.Pipe(duplex=False)
            child = ctx.Process(target=_spawn_reader, args=(json.dumps(descriptor), sender))
            with receiver, sender:
                child.start()
                try:
                    child.join(25)
                    assert child.exitcode == 0
                    assert receiver.poll(1) and int(receiver.recv_bytes()) == child.pid
                finally:
                    if child.is_alive():
                        child.terminate()
                        child.join()
                    child.close()
            assert read(descriptor, **_OPTIONS) == _rows()
            raise RuntimeError("cancel")
    with pytest.raises(FileNotFoundError):
        read(descriptor, **_OPTIONS)


def test_wrong_versions_and_corrupt_metadata():
    with publish(_rows(), **_OPTIONS) as descriptor:
        for override in (dict(manifest="test-15"), dict(behavior_version=8)):
            with pytest.raises(ValueError, match="Incompatible"):
                read(descriptor, **(_OPTIONS | override))
        for override in (dict(schema=13), dict(version=2), dict(behavior_version=7.0),
                         dict(name="other"), dict(rows=4), dict(nbytes=0),
                         dict(raw_bytes=2**40), dict(sha256="0" * 64), dict(extra=1)):
            with pytest.raises(ValueError):
                read(descriptor | override, **_OPTIONS)
        with pytest.raises(ValueError, match="checksum"):
            read(descriptor | dict(manifest="other"), manifest="other", behavior_version=7)


def test_corrupt_bytes_and_independent_decode_validation():
    with publish(_rows(), **_OPTIONS) as descriptor:
        shm = SharedMemory(name=descriptor["name"])
        try:
            shm.buf[1] ^= 1
            with pytest.raises(ValueError, match="checksum"):
                read(descriptor, **_OPTIONS)
            # Even a correctly checksummed producer cannot send invalid links.
            malformed = _rows()[:1]
            data, size = _encode(malformed)
            assert len(data) < descriptor["nbytes"]
            shm.buf[:len(data)] = data
            meta = dict(descriptor, rows=1, nbytes=len(data), raw_bytes=size)
            del meta["sha256"]
            with pytest.raises(ValueError, match="successor"):
                read(dict(meta, sha256=_digest(meta, data)), **_OPTIONS)
            bad = zlib.compress(b'{"row":0,"row":1}' + b"\n")
            shm.buf[:len(bad)] = bad
            meta.update(nbytes=len(bad), raw_bytes=len(zlib.decompress(bad)))
            with pytest.raises(ValueError, match="Duplicate JSON"):
                read(dict(meta, sha256=_digest(meta, bad)), **_OPTIONS)
        finally:
            shm.close()


def test_reject_bad_decisions_before_publication():
    _, row, _ = _rows()
    for change in (dict(action=2), dict(action=True), dict(behavior_version=6),
                   dict(reward=float("nan")), dict(behavior_logp=0.1), dict(terminal=True),
                   dict(cut_successor=None), dict(cut_successor=replace(row.cut_successor, lane=7)),
                   dict(observation=replace(row.observation, future_slots=(0,)))):
        with pytest.raises(ValueError), publish([replace(row, **change)], **_OPTIONS):
            pytest.fail("Invalid rows must not be published")
    for field in ({"future_ids": 42}, {"context": [0.1, 0.2]}, {"hp": float("inf")}):
        rows = _rows()
        rows[1].cut_successor.public["records"][0].update(field)
        with pytest.raises(ValueError), publish(rows, **_OPTIONS):
            pytest.fail("Invalid cut must not be published")
    for key, value in (("refs", [(2, -1), (-1, -1)]), ("bindings", []),
                       ("bindings", [Binding("pass", {}), Binding("move", {})])):
        rows = _rows()
        rows[0].observation.actions[key] = value
        with pytest.raises(ValueError), publish(rows, **_OPTIONS):
            pytest.fail("Misaligned commands must not be published")


def test_reward_shard_size():
    """Measure a synthetic 32-menu shard with 20 cards, three offers and skip."""
    from schema14_actions import encode_actions
    from schema14_public import encode_public

    deck = [dict(id=f"CARD.TEST_{i % 12}", cost=i % 3, upgrades=i % 2) for i in range(20)]
    commands = [Binding("select_card_reward", {"card_index": i}) for i in range(3)]
    commands.append(Binding("skip_card_reward", {}))
    rows = []
    for i in range(32):
        state = dict(decision="card_reward", can_skip=True,
                     player=dict(hp=60 - i, max_hp=70, deck=deck),
                     cards=[dict(deck[(i + j) % 20], index=j) for j in range(3)])
        public = encode_public(state)
        menu = encode_actions(state, commands, public)
        obs = Observation(0, i, 0, public, menu, (2, 3), (0, 1))
        rows.append(Decision(obs, i % 4, 7, -1.3862943611198906, 0., terminal=True))
    with publish(rows, **_OPTIONS) as descriptor:
        assert read(descriptor, **_OPTIONS) == rows
        print({k: descriptor[k] for k in ("rows", "raw_bytes", "nbytes")})
