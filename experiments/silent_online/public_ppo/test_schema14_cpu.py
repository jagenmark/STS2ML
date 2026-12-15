"""Private CPU parity. Synthetic replies only, never creates a simulator."""
from collections import deque
import hashlib
import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import schema14_env as env
from schema14_profile import active, Times
from schema14_selection import SELECTOR
from schema14_practice import RULE
from test_schema14_env import reward, fight, state


def test_window_and_aggregates(tmp_path):
    assert [i for i in range(32) if active(i)] == list(range(2, 16))
    p = Times(tmp_path, 3, "parent", 1, 21)
    f = p.receiver(lambda *a: a[3])
    assert f(None, (3, "unused", (30, 40), 0), 3, (1, 9), None, 21) == (1, 9)
    assert p.timed("wait", lambda x: x)(123) == 123
    p.finish()
    data = json.loads(p.path.read_text())
    assert data["calls"] == {"receive_decode": 1, "wait": 1}
    assert data["arrivals"][0]["size"] == 70
    with pytest.raises(FileExistsError):
        p.finish()


def fake_lane(*, save_bundle=None, prompt=False):
    """Exercise the real pending-step, queue, checkpoint and restore code with an in-memory pipe."""
    host = env._Fast18b.__new__(env._Fast18b)
    host.writer = host._rows = host._reader = None
    host._proc = SimpleNamespace(pid=os.getpid(), stdout=SimpleNamespace(readline=lambda _: host.reply))
    host.close = lambda: None

    node = dict(row=1, col=2, type="Unknown")
    route = state("map_select", choices=[node])
    route["player"]["relics"] = [dict(id="RELIC.ORNAMENTAL_FAN", status="Normal")]

    def send(payload):
        host.cmd = payload["cmd"]
        if host.cmd == "get_map":
            host.reply = dict(type="map", context=route["context"], rows=[[node]], boss=None)
            return
        if payload.get("capture_melted_counters"):
            from test_schema14_save import reply
            assert host.step_number == 1 and save_bundle
            host.reply = reply(host.seed)
            return
        if payload["cmd"] == "write_continue_save":
            rooms = dict(boss_id="ENCOUNTER.A", boss_encounters_visited=0,
                         normal_encounters_visited=0, elite_encounters_visited=0, events_visited=0)
            save = dict(schema_version=22, current_act_index=0, visited_map_coords=[],
                        map_point_history=[], events_seen=[], acts=[dict(rooms=rooms), {}, {}])
            host.reply = dict(success=True, save_json=json.dumps(save))
            return
        if payload["cmd"] == "training_restore":
            host.seed = payload["seed"]
            host.step_number = len(payload["history"])
        elif payload["cmd"] == "save_restore":
            assert save_bundle and len(payload["prefix"]) == 1
            assert payload["prefix"][0]["action"] == "select_map_node"
            assert payload["map_relics"] == (("RELIC.ORNAMENTAL_FAN", "Normal", 4),)
            host.seed = json.loads(payload["load"]["json"])["rng"]["seed"]
            host.step_number = 2
        else:
            assert payload["cmd"] == "action"
            host.step_number += 1
        if host.step_number == 0:
            row = reward()
            row["cards"].pop()
            row["can_skip"] = False
        elif host.step_number == 1:
            row = route
        elif host.step_number < 6:
            row = fight(round=host.step_number)
            row["enemies"][0]["max_hp"] = 10
            if prompt and host.step_number == 2:
                row = state("card_select", in_combat=True, combat_state=row,
                            cards=[dict(index=i, id="CARD.A") for i in range(4)],
                            min_select=0, max_select=4)
        else:
            row = state("game_over", victory=False)
        host.reply = dict(row, act_list="seeded")

    host._send = send
    def receive(*, optional_opening=False):
        if optional_opening:
            assert host.cmd == "training_restore"  # Never relax cache or resume errors.
        return host._proc.stdout.readline(30)

    host._receive = receive
    return env.Lane(host)


def fixture_vocab(prompt=False):
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    from schema14_tensor import build_vocab
    examples = []
    for choice in (0, -1):
        lane = fake_lane(prompt=prompt)
        frame = lane.reset("example")
        while not frame.done:
            public = encode_public(frame.state)
            examples.append((public, encode_actions(frame.state, frame.actions, public)))
            frame = lane.step(frame.actions[choice])
    return build_vocab(examples)


@pytest.fixture
def encoders():
    if not os.getenv("S14_TEST_CPU_BUNDLE"):
        pytest.skip("Private PERF-06 bundle required")
    from schema14_cpu import configure
    from schema14_packed import Encoder
    from schema14_vocab import build_public_vocab
    vocab = build_public_vocab()
    a, b = Encoder(vocab), Encoder(vocab)
    configure(b, vocab, os.environ["S14_TEST_CPU_BUNDLE"], single=True)
    return a, b


def identical(x, y):
    assert (x.shape, x.strides, x.dtype, x.tobytes()) == (y.shape, y.strides, y.dtype, y.tobytes())


def test_archived_actions(encoders, monkeypatch):
    from test_schema14_integration import archived_menus
    from schema14_actions import encode_actions
    a, b = encoders
    count = 0
    for state, actions in archived_menus(monkeypatch):
        state = json.loads(json.dumps(state))
        public = a.compiled.encode_public(state)
        expected = encode_actions(state, actions, public)
        candidate = b.encode_actions(state, actions, public)
        assert candidate == expected
        assert all(x is y for x, y in zip(actions, candidate["bindings"], strict=True))
        left, right = a(public, expected), b(public, candidate)
        assert left.keys() == right.keys()
        for key in left:
            identical(left[key], right[key])
        count += 1
    assert count == 586


def test_compiled_menu_releases_public_frame_before_cyclic_gc(encoders):
    import gc
    import weakref

    class Public(dict):
        pass

    _, encoder = encoders
    state = fight()
    actions = env.legal_actions(state)
    with pytest.MonkeyPatch.context() as patch:
        # A long rollout deliberately defers cyclic collection.
        patch.setattr(gc, "collect", lambda *args: pytest.fail("unexpected full collection"))
        enabled = gc.isenabled()
        gc.disable()
        try:
            public = Public(encoder.compiled.encode_public(state))
            seen = weakref.ref(public)
            menu = encoder.encode_actions(state, actions, public)
            del public
            assert seen() is None
            assert menu["bindings"] == list(actions)
        finally:
            if enabled:
                gc.enable()


def test_numeric_aliases_and_guards(encoders):
    import numpy as np
    a, b = encoders
    for row in ({"hp": -0.0}, {"block": True}, {"cost": -1}, {"count": 255},
                {"hp": 256}, {"round": 10**8}, {"gold": np.int64(13)},
                {"hp": 1.234567890123456}, {"vars.randomcard": "Dingy Dagger+"},
                {"vars.relic": "Relic"}, {"vars.potion": ""}):
        for x, y in zip(a._matrix([row]), b._matrix([row]), strict=True):
            identical(x, y)
    for row in ({"hp": float("inf")}, {"age": None}, {"missing.perf06": 1},
                {"vars.randomcard": "Fine Dagger+abc"}, {"vars.relic": "MissingItem.title"}, {}):
        for enc in encoders:
            with pytest.raises(ValueError):
                enc._matrix([row])
    for age in (1, 0, False, 65536):
        p = dict(records=[dict(role="history", age=age), dict(role="player")], refs={1:1})
        for ref in (0, 1, -2, False, np.int32(1)):
            m = dict(refs=[(ref, -1)])
            try:
                layout = a.layout(p, m)
            except ValueError:
                with pytest.raises(ValueError):
                    b.layout(p, m)
            else:
                assert b.layout(p, m) == layout


def _job(dll, contract, behavior, streams, number, size, profile=None, *, factory=fake_lane, tickets=None, reports=None, indices=(0, 8, 16)):
    """Run the actual worker loop on the calling thread. No process or learner."""
    from schema14_workers import _worker, _panel, _receive
    answers = []
    with _panel(behavior) as panel:
        job = (number, panel, size)
        jobs = deque([job if tickets is None else job + (tickets,), number, None])

        def send(item):
            if isinstance(item, str):
                raise AssertionError(item)
            block = SharedMemory(name=item[1])
            try:
                digest = hashlib.sha256(block.buf[:sum(item[2])]).hexdigest()
            finally:
                block.close()
            receipt = SimpleNamespace(send=lambda seq: None)
            rows = _receive(receipt, item, number, indices, behavior, size)
            saved = {}
            for lane, batch, stream, _ in rows:
                assert len(batch) == size
                assert all(x.observation.future_ids for x in batch)
                assert stream["practice"]["selector"] == SELECTOR
                stream.pop("episodes")
                assert not stream.pop("practice_counts")[1]
                stream.pop("selection_metrics", None)
                if "bank_report" in stream:
                    reports.append(stream.pop("bank_report"))
                saved[lane] = stream
            answers.append((digest, saved))

        conn = SimpleNamespace(send=send, recv=jobs.popleft, close=lambda: None)
        cancel = SimpleNamespace(is_set=lambda: False)
        _worker(conn, cancel, factory, indices, contract, "fixture", dll, streams, profile)
    assert not jobs and len(answers) == 1
    return answers[0]


@pytest.mark.skipif(not os.getenv("S14_TEST_CPU_BUNDLE"), reason="Private PERF-06 bundle required")
def test_worker_and_replay(monkeypatch, tmp_path):
    import torch
    from schema14_model import PublicTrunk
    from schema14_heads import PublicPolicy
    from schema14_native import NativeActor
    from schema14_collect import _digest, FrozenBehavior
    from schema14_packed import Encoder

    torch.set_num_threads(1)
    # The real workers set this once in a new interpreter. Here one test
    # interpreter runs multiple consecutive jobs on a single thread.
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    torch.manual_seed(29)
    dll = Path(os.environ["S14_TEST_DLL"])
    vocab = fixture_vocab()
    shape = dict(width=256, layers=4, heads=4, ffn=512)
    actor = NativeActor(dll, PublicTrunk(len(vocab), **shape), PublicPolicy(shape["width"]))
    behavior = FrozenBehavior(actor, 7, "fixture", _digest(vocab))
    contract = dict(vocab=vocab, shape=shape, seed=41, private_vocab=("ENCOUNTER.A",),
                    capture_private=True, dll=hashlib.sha256(dll.read_bytes()).hexdigest())
    monkeypatch.setenv("STS2_S14_PRACTICE", RULE)
    monkeypatch.setenv("STS2_S14_RESTORE", "1")
    monkeypatch.setenv("STS2_S14_SELECTOR", SELECTOR)
    monkeypatch.delenv("STS2_S14_CPU", raising=False)
    monkeypatch.delenv("STS2_S14_SINGLE", raising=False)
    monkeypatch.delenv("STS2_S14_SAVE", raising=False)
    monkeypatch.delenv("STS2_S14_OPENINGS", raising=False)
    initial = _job(dll, contract, behavior, {}, 1, 43)
    stream = initial[1][0]["practice"]
    assert stream["history"] and stream["active"] and stream["queue"]
    expected = _job(dll, contract, behavior, initial[1], 2, 61)
    original = Encoder.__call__
    assert _job(dll, contract, behavior, initial[1], 2, 61, tmp_path) == expected
    assert Encoder.__call__ is original
    profile = json.loads((tmp_path/"0-02.json").read_text())
    assert profile["hosts"][0]["prefix_calls"] > 0
    assert profile["calls"]["native"] == 3*61
    assert profile["calls"]["shard"] == 3
    assert profile["calls"]["prefix_pipe"] == profile["calls"]["prefix_receive"]
    monkeypatch.setenv("STS2_S14_CPU", os.environ["S14_TEST_CPU_BUNDLE"])
    assert _job(dll, contract, behavior, {}, 1, 43) == initial
    assert _job(dll, contract, behavior, initial[1], 2, 61) == expected
    assert _job(dll, contract, behavior, initial[1], 3, 61, tmp_path) == expected
    monkeypatch.setenv("STS2_S14_SINGLE", "1")
    assert _job(dll, contract, behavior, {}, 1, 43) == initial
    assert _job(dll, contract, behavior, initial[1], 4, 61, tmp_path) == expected
    profile = json.loads((tmp_path/"0-04.json").read_text())
    assert profile["calls"]["native"] < 3*61
    assert profile["calls"]["native"] + profile["calls"]["single"] == 3*61

    # Compare legacy and new tickets across a cut while practice is active.
    monkeypatch.setenv("STS2_S14_SAVE", "in-memory")
    assert _job(dll, contract, behavior, {}, 5, 43, tmp_path) == initial
    assert _job(dll, contract, behavior, initial[1], 6, 61, tmp_path) == expected
    profile = json.loads((tmp_path/"0-06.json").read_text())
    assert profile["saves"]["captures"] >= profile["saves"]["stored"] > 0
    assert profile["saves"]["restores"] == profile["calls"]["save_receive"] > 0
    assert profile["saves"]["prefixes"] > 0  # legacy queued tickets remain usable
    assert "save_json" not in repr(expected) and "map_relics" not in repr(expected)

    with monkeypatch.context() as nested:
        nested.setenv("STS2_S14_GROUP_CACHE", "1")
        nested.setenv("STS2_S14_OVERLAP_NATIVE", "1")
        assert _job(dll, contract, behavior, {}, 5, 43) == initial
        assert _job(dll, contract, behavior, initial[1], 6, 61) == expected

    # Migrate an old in-flight combat and its queue with only the opening rule.
    from schema14_practice import OPENINGS
    for name in ("STS2_S14_SAVE", "STS2_S14_CPU", "STS2_S14_SINGLE"):
        monkeypatch.delenv(name)
    monkeypatch.setenv("STS2_S14_OPENINGS", OPENINGS)
    upgraded = _job(dll, contract, behavior, initial[1], 7, 61)
    for i, current in upgraded[1].items():
        old = expected[1][i]
        assert current["practice"]["openings"] == OPENINGS
        without_marker = {k:v for k,v in current["practice"].items() if k != "openings"}
        assert without_marker == old["practice"]
        assert {k:v for k,v in current.items() if k not in ("sha256", "practice")} == {
            k:v for k,v in old.items() if k not in ("sha256", "practice")}

    # Every fresh fight opens on a four-way subset prompt. The practice
    # cut falls in the middle of that prompt, before any command is sent.
    from functools import partial
    factory = partial(fake_lane, prompt=True)
    vocab = fixture_vocab(prompt=True)
    contract = dict(contract, vocab=vocab)
    actor = NativeActor(dll, PublicTrunk(len(vocab), **shape), PublicPolicy(shape["width"]))
    behavior = FrozenBehavior(actor, 7, "fixture", _digest(vocab))
    cut = _job(dll, contract, behavior, {}, 8, 11, factory=factory)
    practice = cut[1][0]["practice"]
    assert practice["history"] and practice["active"] and practice["queue"]
    assert len(cut[1][0]["active"]["env"]["choices"]) == 2
    assert len(practice["active"]["prefix"]) == 2
    restored = _job(dll, contract, behavior, cut[1], 9, 41, factory=factory)
    monkeypatch.setenv("STS2_S14_SAVE", "in-memory")
    assert _job(dll, contract, behavior, {}, 10, 11, factory=factory) == cut
    assert _job(dll, contract, behavior, cut[1], 11, 41, tmp_path, factory=factory) == restored
    stats = json.loads((tmp_path/"0-11.json").read_text())["saves"]
    assert stats["restores"] and stats["prefixes"]
    # Repeat the prompt cut and restoration with the complete production schedule.
    monkeypatch.setenv("STS2_S14_CPU", os.environ["S14_TEST_CPU_BUNDLE"])
    monkeypatch.setenv("STS2_S14_SINGLE", "1")
    monkeypatch.setenv("STS2_S14_GROUP_CACHE", "1")
    monkeypatch.setenv("STS2_S14_OVERLAP_NATIVE", "1")
    assert _job(dll, contract, behavior, {}, 12, 11, factory=factory) == cut
    assert _job(dll, contract, behavior, cut[1], 13, 41, factory=factory) == restored

    from schema14_bank import Bank, VERSION, from_run
    monkeypatch.setenv("STS2_S14_BANK", VERSION)
    bank = from_run(SimpleNamespace(version=12, streams=cut[1], queues={}))
    reports = []
    plans = bank.plan()
    _, saved = _job(dll, contract, behavior, cut[1], 14, 41, factory=factory,
                    tickets=plans[0], reports=reports)
    assert reports[0]["new"] and reports[0]["used"]
    bank.finish({0: reports[0]}, plans)
    next_plan = Bank(json.loads(json.dumps(bank.checkpoint())), 13).plan()
    reports = []
    run = _job(dll, contract, behavior, saved, 15, 41, factory=factory,
               tickets=next_plan[1], reports=reports)
    assert reports[0]["used"]
    assert run == _job(dll, contract, behavior, saved, 15, 41, factory=factory,
                       tickets=next_plan[1], reports=[])
