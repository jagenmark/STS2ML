"""Exercise an explicitly pinned isolated DLL. This test never invokes a compiler."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch

from . import inference, model, native, native_build
from .observation import ACTION_INDEX, CONTEXT_INDEX, Frame, Lane
from .test_inventory import removals
from .test_model import records


@pytest.fixture(scope="module")
def library():
    if "S16_ABI2" not in os.environ:
        pytest.skip("Set S16_ABI2 and S16_ABI2_SHA256 to the isolated ABI 2 library")
    lib = native.Library(Path(os.environ["S16_ABI2"]), os.environ["S16_ABI2_SHA256"])
    lib.verify()
    return lib


def test_source_and_package_boundary():
    with pytest.raises(ValueError, match="Requalify"):
        native_build._specialize("unexpected")
    with pytest.raises(ValueError, match="outside"):
        native_build.build(native.manifest.HERE)
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
            f"from {__package__} import native, collector, forest, streams; "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def menus():
    strike = dict(id="CARD.STRIKE_SILENT")
    removal = Lane().observe(Frame(removals([strike, strike]), bias=(0.125, -0.125)))
    key = next(iter(ACTION_INDEX))
    removal = replace(removal, actions=({key: 1}, {key: 0}), context={next(iter(CONTEXT_INDEX)): 0})
    empty = replace(removal, context={}, actions=({}, {}))
    return (*records(), removal, empty, removal)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("shape", [(4, 256, 512), (4, 256, 768), (6, 256, 512)])
def test_nonzero_sparse_native_queue_and_packed(library, shape, bf16):
    decisions = menus()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(1616)
        actor = model.Actor(shape, bf16=bf16)
        original = native.legacy.NativeActor(inference.export_zero(actor))
        baseline = original.predict(d.base for d in decisions)
        zero = inference.Frozen(actor, native=True, library=library).predict(decisions)
        for name in vars(zero):
            np.testing.assert_array_equal(getattr(zero, name), getattr(baseline, name))
        assert not hasattr(native._load(library), "schema15_run")
        actor.s16.context.normal_(0, 0.02)
        actor.s16.action.normal_(0, 0.02)
        actor.s16.action[0, -1] = 5
        actor.s16.action[len(ACTION_INDEX), -1] = 10
        packed = inference.Frozen(actor).predict(decisions)
        frozen = inference.Frozen(actor, native=True, library=library)
        assert frozen._native.shape == shape and frozen._native.bf16 == bf16
        actual = frozen.predict(decisions)
        # Shared score source and action bias are applied before the correction.
        assert actual.logits[-1, 0] - actual.logits[-1, 1] > 0.25
        np.testing.assert_array_equal(actual.legal, packed.legal)
        np.testing.assert_array_equal(actual.logits[1], baseline.logits[1])
        np.testing.assert_array_equal(actual.logits[-2], baseline.logits[-2])
        mask = actual.legal
        if bf16:
            p, q = (x.probabilities[mask].astype(np.float64) for x in (packed, actual))
            assert (p * np.log(p / q)).sum() / len(decisions) < 0.001
        else:
            assert np.max(np.abs(actual.logits[mask] - packed.logits[mask])) < 2e-5
        queue = native.ScoreQueue(frozen._native, profile=True)
        try:
            scores = [queue.submit(native.Staged(d)) for d in decisions * 2]
            queue.wait()
            for i, logits in enumerate(scores):
                j = i % len(decisions)
                np.testing.assert_array_equal(logits, actual.logits[j, mask[j]])
            assert queue.pending is None
            final = queue.submit(native.Staged(decisions[-1]))
        finally:
            elapsed = queue.close()
        assert elapsed > 0
        np.testing.assert_array_equal(final, actual.logits[-1, mask[-1]])
        with pytest.raises(RuntimeError, match="Closed"):
            queue.submit(native.Staged(decisions[-1]))


@pytest.mark.parametrize("parameter", ["context", "action"])
def test_one_live_adapter_full_sparse_range_and_queue_ownership(library, parameter):
    """Cover both C++ fast paths, all ordinals, signed zero, absence and large values."""
    first, fight = records()[:2]

    def fields(index):
        finite = (-0., 0., -1.5, 0.125, 1., 3., -1000.)
        row = {k: finite[v % len(finite)] for k, v in reversed(list(index.items()))}
        row[next(reversed(index))] = float(np.finfo(np.float32).max)
        return row

    d = replace(first, context=fields(CONTEXT_INDEX), actions=(fields(ACTION_INDEX), {}))
    empty = replace(first, context={}, actions=({}, {}))
    rows = (d, fight, empty, d)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(6144)
        actor = model.Actor((4, 256, 768), bf16=False)
        original = native.legacy.NativeActor(inference.export_zero(actor)).predict(
            r.base for r in rows
        )
        getattr(actor.s16, parameter).normal_(0, 0.015)
        policy = inference.Frozen(actor, native=True, library=library)
        actual = policy.predict(rows)
        expected = inference.Frozen(actor).predict(rows)
        np.testing.assert_array_equal(actual.legal, expected.legal)
        np.testing.assert_allclose(actual.probabilities, expected.probabilities, atol=2e-5, rtol=0)
        for i in (1, 2):
            np.testing.assert_array_equal(actual.logits[i], original.logits[i])
        assert not np.array_equal(actual.logits[0], original.logits[0])
        np.testing.assert_array_equal(actual.logits[0], actual.logits[-1])

        # A queued owner must survive after the caller has dropped all input
        # references. The next actor load must not reuse the previous memo.
        getattr(actor.s16, parameter).neg_()
        changed = native.NativeActor(inference.export_actor(actor), library)
        other = changed.predict(rows)
        assert not np.array_equal(actual.logits[0], other.logits[0])
        for backend, ref in ((policy._native, actual), (changed, other)):
            scores = native.ScoreQueue(backend)
            try:
                outputs = [scores.submit(native.Staged(r)) for r in rows]
            finally:
                scores.close()
            for i, out in enumerate(outputs):
                np.testing.assert_array_equal(out, ref.logits[i, ref.legal[i]])


def test_integrity_on_both_layers(library):
    with torch.no_grad():
        data = inference.export_actor(model.Actor())
    with pytest.raises(ValueError, match="Unpinned"):
        native.NativeActor(data, replace(library, sha256="0" * 64))
    with pytest.raises(ValueError, match="checksum"):
        native.NativeActor(data[:-1] + bytes([data[-1] ^ 1]), library)
    for offset in (0, 8, 12, 16, 20, 24, 32, native.HEADER.size, native.HEADER.size + 72):
        body = bytearray(data[:-32])
        body[offset] ^= 1
        with pytest.raises(ValueError):
            native.NativeActor(bytes(body) + hashlib.sha256(body).digest(), library)
    body = data[:-36] + struct.pack("<f", np.nan)
    with pytest.raises(ValueError, match="nonfinite adapter"):
        native.NativeActor(body + hashlib.sha256(body).digest(), library)
    count = native.HEADER.unpack_from(data)[5]
    start = native.HEADER.size + count
    body = data[:start] + struct.pack("<f", np.inf) + data[start + 4:-32]
    with pytest.raises(ValueError, match="nonfinite adapter"):
        native.NativeActor(body + hashlib.sha256(body).digest(), library)


def test_revalidation_of_mutated_sparse_inputs(library):
    actor = native.NativeActor(inference.export_actor(model.Actor()), library)
    d, fight = records()[:2]
    batch = native.Prepared((d, fight))
    bound = actor.bind(batch)
    a = batch.rows[0].sparse
    for array, key, bad in [
        (a.offsets, 0, 1),
        (a.offsets, 1, -3),
        (a.offsets, -1, 3),
        (a.index, 0, 65535),
        (a.index, 1, a.index[0]),
        (a.values, -1, np.nan),
        (a.values, 0, 24.0),
    ]:
        old = array[key]
        array[key] = bad
        with pytest.raises(ValueError, match="invalid owner"):
            bound.run()
        array[key] = old
        bound.run()
    batch.inputs[1].rows = 1
    with pytest.raises(ValueError, match="invalid owner"):
        bound.run()
    queue = native.ScoreQueue(actor)
    try:
        row = native.Staged(d)
        row.sparse.index[-1] = len(ACTION_INDEX)
        queue.submit(row)
        with pytest.raises(ValueError, match="invalid owner"):
            queue.wait()
        queue.submit(native.Staged(fight))
        queue.wait()
    finally:
        queue.close()


def test_canonical_replay_order_and_checked_cpu_producers(library, monkeypatch):
    from . import forest

    def reverse(row):
        return dict(reversed(list(row.items())))

    rows = menus()
    flipped = [
        replace(d, actions=tuple(map(reverse, d.actions)), context=reverse(d.context))
        for d in rows
    ]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(16)
        actor = model.Actor()
        for p in actor.s16.parameters():
            p.normal_(0, 0.02)
        abi = native.NativeActor(inference.export_actor(actor), library)
        original = abi.bind(native.Prepared(rows)).run()
        fast = abi.predict(flipped)
        for k in ("logits", "legal", "probabilities"):
            np.testing.assert_array_equal(getattr(fast, k), getattr(original, k))
        bad = replace(rows[0], base=replace(rows[0].base, refs=()))
        with pytest.raises(ValueError):
            abi.predict([bad])
        with pytest.raises(ValueError):
            abi.predict([replace(rows[0], context={"outside": 1})])

        def absent():
            raise FileNotFoundError("prebuilt encoder absent")

        monkeypatch.setattr(forest, "require_extension", absent)
        np.testing.assert_array_equal(abi.predict(flipped).logits, original.logits)
        with pytest.raises(ValueError):
            abi.predict([bad])


def test_qualification_requires_both_oracles_and_rejects_small_report(library, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from . import forest, native_qualification as q

    try:
        forest.require_extension()
    except FileNotFoundError:
        pytest.skip("No matching prebuilt S15 encoder")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(16)
        actor = model.Actor(q.migration.SHAPE, bf16=True)
        with pytest.raises(ValueError, match="nonzero"):
            q.audit(actor, menus(), library)
        for p in actor.s16.parameters():
            p.normal_(0, 0.02)
        before = inference.export_actor(actor)
        report = q.audit(actor, menus(), library, width=3, passes=2)
        assert before == inference.export_actor(actor)
        g = report["gate"]
        assert g["rows"] == len(menus()) * 2 and g["changed_macro"] > 0
        assert g["zero_errors"] == g["combat_errors"] == g["queue_errors"] == 0
        assert g["fp32_max_error"] <= 2e-5 and g["packed_fp32_max_error"] <= 2e-5
        assert max(g["bf16_mean_kl"], g["packed_bf16_mean_kl"]) < 0.001
        with pytest.raises(ValueError, match="Unpinned"):
            q.verify(report, library, q.migration.SHAPE, expected_sha256="0" * 64)
        with pytest.raises(ValueError, match="stale"):
            q.verify(report, library, q.migration.SHAPE, expected_sha256=q.streams.digest(report))
        bad = native.legacy.Result(
            np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32), np.ones((1, 1), bool)
        )
        with pytest.raises(ValueError, match="probability"):
            q._distribution(bad, torch.zeros((1, 1)))
