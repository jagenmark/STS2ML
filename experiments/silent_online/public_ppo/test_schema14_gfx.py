"""Verify the bounded public device interface on CPU. No HIP device is opened."""
from contextlib import ExitStack
import ctypes as C
import hashlib
import os
from pathlib import Path
import sysconfig
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from schema14_gfx import DeviceActor
from schema14_gfx_build import packer
from schema14_gfx_queue import Broker, Client, TAG, WORDS


def test_desktop_requires_both_pinned_files(tmp_path, monkeypatch):
    import schema14_gfx_build as build
    import schema14_main as main

    dest = tmp_path / "artifacts" / "approved"
    dest.mkdir(parents=True)
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "BUNDLE", dest)
    assert main.inference_bundle(False, False) is None
    assert main.inference_bundle(True, False) is None
    with pytest.raises(ValueError, match="desktop"):
        main.inference_bundle(False, True)
    with pytest.raises(FileNotFoundError):
        main.inference_bundle(True, True)
    codec_path = dest / (build.packer_name() + sysconfig.get_config_var("EXT_SUFFIX"))
    device_path = build.binary(dest)
    for path, key in ((codec_path, "PACKER_SHA"), (device_path, "PROGRAM_SHA")):
        path.write_bytes(key.encode())
        monkeypatch.setattr(build, key, hashlib.sha256(path.read_bytes()).hexdigest())
    assert main.inference_bundle(True, True) == dest
    with pytest.raises(ValueError, match="deployment"):
        build.check_deployment(tmp_path)
    for path in (codec_path, device_path):
        data = path.read_bytes()
        path.write_bytes(data+b"!")
        with pytest.raises(ValueError, match="Changed"):
            main.inference_bundle(True, True)
        path.write_bytes(data)


def test_local_deployment_when_installed():
    from schema14_gfx_build import BUNDLE, check_deployment
    if "S14_TEST_GFX" not in os.environ or Path(os.environ["S14_TEST_GFX"]).resolve() != BUNDLE:
        pytest.skip("Require a separately installed verified gfx1201 bundle")
    assert check_deployment(BUNDLE) == BUNDLE


def test_device_cannot_start_outside_supervised_topology(tmp_path):
    from schema14_pipeline import fast18b_pipeline
    with pytest.raises(ValueError, match="desktop topology"):
        with fast18b_pipeline(tmp_path, lane_count=24, groups=8, dll=None, seed=3,
                              desktop=True, combat_v2=True, device_folder=tmp_path):
            pytest.fail("Started an unverified device actor")


def test_desktop_device_lifetime_ends_after_workers(tmp_path, monkeypatch):
    """Exercise the supervised branch with a fake stream and no device or host."""
    import schema14_pipeline as pipeline
    import schema14_workers as workers
    import schema14_gfx as gfx
    import schema14_gfx_build as build

    events = []
    public = object()
    stream = object()
    run = SimpleNamespace(stage=1, device="cuda")
    p = SimpleNamespace(run=run, dll=tmp_path)
    monkeypatch.setenv("STS2_S14_OVERLAP_NATIVE", "0")
    monkeypatch.setattr(pipeline, "Pipeline", lambda *args, **kwargs: p)
    monkeypatch.setattr("schema14_vocab.build_public_vocab", lambda: {})
    monkeypatch.setattr("schema14_vocab.public_vocab_manifest", lambda: "vocab")
    monkeypatch.setattr(pipeline.FrozenBehavior, "from_training",
                        lambda dll, train: SimpleNamespace(actor=public))
    monkeypatch.setattr(pipeline.torch.cuda, "Stream", lambda device: stream if device == run.device else None)
    monkeypatch.setattr(build, "check_deployment", lambda path: path)

    class Device:
        def __init__(self, path, actor, stream_arg):
            assert path == tmp_path and actor is public and stream_arg is stream
            events.append("device")

        def close(self):
            events.append("device closed")

    class Workers:
        def __init__(self, parent, factory, groups, guard, *, desktop, broker):
            assert parent is p and groups == 8 and desktop
            assert isinstance(broker.device, Device) and broker.folder == tmp_path

        def __enter__(self):
            events.append("workers")
            return self

        def __exit__(self, *exc):
            events.append("workers closed")

    monkeypatch.setattr(gfx, "DeviceActor", Device)
    monkeypatch.setattr(workers, "Workers", Workers)
    opts = dict(lane_count=24, groups=8, dll=tmp_path, seed=3, device="cuda", resume=tmp_path,
                desktop=True, combat_v2=True, device_folder=tmp_path, guard=lambda: events.append("guard"))
    with pytest.raises(RuntimeError, match="simulated exit"):
        with pipeline.fast18b_pipeline(tmp_path, **opts) as result:
            assert result is p and isinstance(result.workers, Workers)
            raise RuntimeError("simulated exit")
    assert events == ["guard", "device", "guard", "workers", "workers closed", "device closed"]
    assert p.workers is None
    monkeypatch.setenv("STS2_S14_OVERLAP_NATIVE", "1")
    with pytest.raises(RuntimeError, match="schedule"):
        with pipeline.fast18b_pipeline(tmp_path, **opts):
            pytest.fail("Combined the native and device queues")


def test_prefetch_reports_the_collected_publication(monkeypatch):
    import schema14_pipeline as pipeline
    # Force the second publication to update its counters before the first receipt.
    started = threading.Event()
    broker = SimpleNamespace(stats={})
    actor = SimpleNamespace(trunk=None, policy=None, state_dict=lambda: {})
    p = pipeline.Pipeline.__new__(pipeline.Pipeline)
    p._failed, p.remote, p.dll, p.contract = False, True, None, dict(lanes=24)
    p.collection_dll, p.aux234 = p.dll, False
    p.workers = SimpleNamespace(broker=broker, cancel=threading.Event(), collection_min_headroom_gib={})
    p.run = SimpleNamespace(version=23, stage=1, learner=SimpleNamespace(actor=actor),
                            plan=SimpleNamespace(schedule=lambda stage: (49152, 1e-4, 24)))
    frozen = pipeline.FrozenBehavior(actor, 22, "manifest", "vocab")
    monkeypatch.setattr(pipeline.FrozenBehavior, "from_training", lambda *args: frozen)
    monkeypatch.setattr(pipeline, "NativeActor", lambda *args, **kwargs: actor)

    def collect(public, count, on_lane):
        if callable(public):
            public = public()
        assert count == 2048
        broker.stats["menus"] = public.version * 100
        p.workers.collection_min_headroom_gib["ram"] = public.version - 16
        p.workers.collection_group_times = dict(sequence=public.version-21)
        if public.version == 23:
            started.set()
        return SimpleNamespace(terminal_count=0), {}, 0

    def update(rows, **kwargs):
        assert started.wait(timeout=5)
        p.run.version += 1
        return dict(version=p.run.version)

    p.run.update, p._collect = update, collect
    receipts = []
    p.run_block(2, on_update=receipts.append)
    assert [(r["version"], r["public_device"]["menus"]) for r in receipts] == [(24, 2200), (25, 2300)]
    assert [r["collection_min_headroom_gib"] for r in receipts] == [dict(ram=6), dict(ram=7)]
    assert [r["collection_group_times"]["sequence"] for r in receipts] == [1, 2]


@pytest.fixture(scope="module")
def codec():
    if "S14_TEST_GFX" not in os.environ:
        pytest.skip("Optional private GPU wire codec")
    return packer(os.environ["S14_TEST_GFX"])


def example(macro=False):
    return dict(public_ids=np.array([[[1, 0], [3, 5], [2, 0], [6, 0], [7, 0]]], np.int64),
                public_weights=np.array([[[1., 0], [-.5, 6.], [1., 0], [1., 0], [1., 0]]], np.float32),
                valid=np.ones((1,5), np.bool_), owner=np.zeros(2, np.int64),
                history_age=np.array([[0, 0, 4, 1, -3]], np.int64),
                macro=np.array([macro]), refs=np.array([[1, 0], [-1, -1]], np.int64),
                action_ids=np.array([[8], [9]], np.int64),
                action_weights=np.array([[.25], [-2.5]], np.float32))


def packet(codec, *batches):
    buf = np.empty(4096, np.int32)
    n = codec.pack(list(batches), 10, buf)
    return buf[:n]


def test_public_packet_assembly(codec):
    scratch = np.full(1024, -999, np.int32)
    wires = [packet(codec, example(), example(True)), packet(codec, example(True))]
    counts, (live, att, cross, refs, scale, spans, ids, weights), used, menus, groups = (
        codec.assemble(wires, 10, scratch))
    assert counts == (6, 9, 6, 15) and groups == [4, 2]
    assert menus == [(0, 0, 2, False), (5, 2, 2, True), (10, 4, 2, True)]
    assert scratch[live:live+10].tolist() == [-1,0, 0,0, 1,0, 0,2, 2,1]
    assert scratch[live+20:att].tolist() == [-1,0, 4,0, 5,0, 6,2, 8,1]
    assert scratch[att:cross].tolist() == [0,5]*5 + [5,5]*5 + [10,5]*5
    assert scratch[cross:refs].tolist() == [1,4]*2 + [6,4]*2 + [11,4]*2
    assert scratch[refs:scale].tolist() == [2,1,0, -1,-1,0, 7,6,5, -1,-1,5, 12,11,10, -1,-1,10]
    expected_scale = np.array([1/np.sqrt(8), 1/np.sqrt(2), 1/np.sqrt(3)]*3, np.float32)
    np.testing.assert_array_equal(scratch[scale:spans].view(np.float32), expected_scale)
    expected_ids = [[1], [3,5]]*3 + [[2], [6], [7]]*3 + [[8], [9]]*3
    for (first, last), expected in zip(scratch[spans:ids].reshape(-1,2), expected_ids, strict=True):
        assert scratch[ids+first:ids+last].tolist() == expected
    assert scratch[weights:used].view(np.float32).tolist() == [1.,-.5,6.,1.,1.,1.,.25,-2.5]*3
    assert np.all(scratch[used:] == -999)


def test_bad_public_requests_never_reach_device(codec):
    dest = np.zeros(2048, np.int32)
    for key, index, value in (("public_ids", (0,0,0), 10), ("action_weights", (1,0), np.nan),
                              ("refs", (0,0), 2), ("history_age", (0,2), -4)):
        menu = example()
        menu[key][index] = value
        with pytest.raises(ValueError):
            packet(codec, menu)
    wire = packet(codec, example())
    for i in range(len(wire)):
        with pytest.raises((IndexError, ValueError)):
            codec.assemble([wire[:i]], 10, dest)
    for i in range(6):
        broken = wire.copy()
        broken[i] += 1
        with pytest.raises((IndexError, ValueError)):
            codec.assemble([broken], 10, dest)
    with pytest.raises(codec.OutsideTile):
        codec.assemble([wire], 10, dest[:20])
    with pytest.raises(codec.OutsideTile):
        codec.pack([example()], 10, dest[:20])


@pytest.mark.parametrize("enabled", [False, True])
def test_one_batch_one_native_head_per_menu(codec, enabled):
    class Device:
        def publish(self, actor):
            pass

        def execute(self, wires, *, modes=None):
            assert modes == ([1, 0] if enabled else None)
            _, _, _, menus, groups = codec.assemble(wires, 10, np.empty(4096, np.int32))
            return np.arange(sum(groups)*1024, dtype=np.float32).reshape(-1,1024), menus, groups

    class Pipe:
        def send(self, item):
            if self.response:
                self.reply = item
            else:
                self.response = True
                broker.serve([(self, item)])

        def recv(self):
            self.response = False
            return self.reply

    class Actor:
        vocab = 10

        def score(self, features, macro):
            assert len(features) == 2
            return features[:,0].copy() + macro

    broker, conn, actor = Broker("fixture", Device()), Pipe(), Actor()
    actor.mode_emb = enabled
    conn.response = False
    with ExitStack() as stack:
        broker.allocate(stack, conn)
        broker.begin(3, actor)
        buffer = np.ndarray(WORDS, np.int32, buffer=broker.blocks[conn].buf)
        client = Client(conn, codec, buffer).begin(3)
        force = np.zeros(1, np.float32)
        menus = [SimpleNamespace(batch=example(), forced=None),
                 SimpleNamespace(batch=None, forced=force),
                 SimpleNamespace(batch=example(True), forced=None)]
        menus[0].batch["mode"] = np.array([1], np.int64)
        menus[2].batch["mode"] = np.array([0], np.int64)
        got = client.finish([(i, m, actor) for i, m in enumerate(menus)])
        assert got[0].tolist() == [0, 1024] and got[1] is force
        assert got[2].tolist() == [2049, 3073]
        assert broker.stats["menus"] == 2 and broker.stats["batches"] == 1
        with pytest.raises(ValueError, match="ticket"):
            broker.serve([(conn, (TAG, 3, 1, 6, 0))])
        with pytest.raises(ValueError, match="Damaged"):
            broker.serve([(conn, (TAG, 3, 2, 6, 0))])
        client.buffer = None
        del buffer


def test_oversize_menus_use_native_and_invalid_requests_abort(codec):
    actor = SimpleNamespace(vocab=10, _score_encoded=lambda batch: "native")
    conn = SimpleNamespace(send=lambda _: pytest.fail("unexpected public request"))
    client = Client(conn, codec, np.empty(4096, np.int32)).begin(3)
    batch = example()
    batch["refs"] = np.zeros((5, 2), np.int64)
    batch["action_ids"] = np.ones((5, 1), np.int64)
    batch["action_weights"] = np.ones((5, 1), np.float32)
    batch["owner"] = np.zeros(5, np.int64)
    menu = SimpleNamespace(batch=batch, forced=None)
    assert client.finish([(0, menu, actor)]) == ["native"]
    assert client.number == 0
    menu.batch = example()
    menu.batch["refs"][0, 0] = 100
    with pytest.raises(ValueError, match="reference"):
        client.finish([(0, menu, actor)])
    assert client.number == 0


def test_device_launch_sequence(codec):
    signature = C.CFUNCTYPE(C.c_int, C.c_void_p, *([C.c_uint]*7), C.c_void_p,
                             C.POINTER(C.c_void_p), C.c_void_p)
    calls = []

    @signature
    def fake(fn, x, y, z, t, u, v, scratch, stream, args, extra):
        calls.append((fn, x, y, t, stream, C.c_uint64.from_address(args[0]).value))
        return int(fn == 17)

    commands = codec.Commands(fake, 9)
    commands.append(15, 2, 7, 64, (2**47+23,))
    commands.append(17, 3, 8, 128, (21,))
    commands.append(19, 4, 9, 256, (100,))
    assert commands.submit() == 1
    assert calls == [(15, 2, 7, 64, 9, 2**47+23), (17, 3, 8, 128, 9, 21)]
    with pytest.raises(ValueError):
        commands.submit()
    with pytest.raises(ValueError):
        commands.append(0, 1, 1, 1, (0,))


def test_all_launches_have_bounded_public_layout():
    from collections import defaultdict
    dev = DeviceActor.__new__(DeviceActor)
    calls = []
    dev.program = SimpleNamespace(launch=lambda *args: calls.append(args))
    dev.wire = SimpleNamespace(data_ptr=lambda: 4000)
    dev.ptr = defaultdict(lambda: 2000)
    dev.w = defaultdict(lambda: 1000)
    dev._submit((10, 3, 5, 13), tuple(range(8)))
    assert len(calls) == 38
    assert all(1 <= len(args[4:]) <= 8 and min(args[1:4]) > 0 for args in calls)
    assert calls[0][0:4] == ("embed", 18, 1, 256)
    assert calls[-1][:4] == ("add_read", 5, 1, 256)
    assert [args[0] for args in calls].count("attend") == 4

    calls.clear()
    modes = [0, 1] * 12
    menus = [(i*3, i, 1, False) for i in range(24)]
    dev._submit((48, 0, 24, 72), tuple(range(8)), menus, modes)
    assert len(calls) <= 64
    start = next(i for i, args in enumerate(calls) if args[0] == "kv") + 1
    assert calls[start+24][0] == "gather"
    for i, mode in enumerate(modes):
        assert calls[start+i] == ("add_read", 1, 1, 256, 2000+i*3072, 1000+mode*1024)
