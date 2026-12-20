"""CPU DLL gates. Set S15_NATIVE_REPORT=1 for the isolated timing replay."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
import random
import struct
import sys
import threading
from time import perf_counter_ns

import numpy as np
import pytest
import torch

from ..accelerated import FastRows
from ..coverage_gate import CORPUS, guard
from ..export import _layout, export_actor
from ..gpu_benchmark import boundary
from ..manifest import LAYOUTS, manifest_hash, execution_fingerprint
from ..model import SHAPES, Actor
from ..native_actor import DLL, NativeActor, Prepared, Staged
from ..staging import Sparse, flags, scatter
from .fixtures import event, fight, view
from .test_phase2a import mixed as mixed

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows AVX-512 DLL")
REPORT = os.getenv("S15_NATIVE_REPORT") == "1"
FALLBACK = DLL.parent / "fp32" / DLL.name


@pytest.fixture(scope="module", autouse=True)
def cpu():
    guard()
    if not DLL.exists() or not FALLBACK.exists():
        from ..native_build import build

        build()
        build(fp32_only=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def staged(mixed):
    packer = FastRows(json.dumps)
    return [Staged(d, packer=packer) for d in mixed]


def test_export_and_rejections():
    torch.manual_seed(515)
    actor = Actor()
    data = export_actor(actor)
    original = NativeActor(data)
    other = NativeActor(data, path=FALLBACK)
    rows = [view(fight(), calculate=True), view(event())]
    np.testing.assert_array_equal(original.predict(rows).logits, other.predict(rows).logits)
    with pytest.raises(ValueError, match="precision"):
        NativeActor(export_actor(actor, bf16=True), path=FALLBACK)
    _, entries, _ = _layout(SHAPES[0], False)
    for offset, msg in (
        (24, "ABI"),
        (64, "ABI"),
        (72, "manifest"),
        (104, "manifest"),
        (180, "directory"),
        (entries["scales"][2], "scale"),
        (entries["cls"][2], "nonfinite"),
    ):
        bad = bytearray(data)
        if msg == "nonfinite":
            struct.pack_into("<f", bad, offset, float("nan"))
        else:
            bad[offset] ^= 1
        bad[-32:] = hashlib.sha256(bad[:-32]).digest()
        with pytest.raises(ValueError, match=msg):
            NativeActor(bytes(bad))
    with pytest.raises(ValueError, match="checksum"):
        NativeActor(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="ABI"):
        NativeActor(data[:-1])

    row = Staged(rows[0])
    task = original.bind(Prepared([row, rows[1]]))
    target = np.flatnonzero(row.nodes["target"] >= 0)[0]
    for arr, index, value in (
        (row.csr.layouts, 0, 65535),
        (row.csr.masks, 0, 255),
        (row.csr.ordinals, 0, 40),
        (row.csr.offsets, 1, len(row.csr.values) + 1),
        (row.csr.values, 0, float("nan")),
        (row.nodes["end"], 0, 0),
        (row.nodes["target"], target, len(row.nodes)),
        (row.nodes["target"], target, 0),
        (row.arrays[-2], (0, 0), row.input.board),
        (row.arrays[-1], 0, float("inf")),
    ):
        saved = arr[index]
        arr[index] = value
        with pytest.raises(ValueError, match="owner or CSR"):
            task.run()
        arr[index] = saved
    task.run()


def test_scatter_and_singleton():
    actor = NativeActor(export_actor(Actor()))
    row = view(dict(decision="combat_play", hand=[], enemies=[], player={}))
    probes = []
    for layout in LAYOUTS:
        for x in (None, 0, -200, 999, 1.00000007):
            present = {} if x is None else dict.fromkeys(layout.fields, x)
            sparse = Sparse(
                layout.layout_id, tuple(enumerate(present.values())), flags(layout, present)
            )
            probes.append(replace(row.board[0], live=sparse))
    staged = Staged(replace(row, board=(*row.board, *probes)))
    np.testing.assert_allclose(actor.scatter(staged), scatter(staged.csr), atol=1e-7, rtol=1e-6)
    forced = actor.bind(Prepared([staged]))
    assert forced.scratch_bytes > 0
    assert forced.run().probabilities.tolist() == [[1.0]]
    ref = Actor().eval()
    biased = replace(row, event_bias=(1.75,))
    with torch.no_grad():
        expected = ref(biased).logits.numpy()
    actual = NativeActor(export_actor(ref)).predict([biased])
    np.testing.assert_allclose(actual.logits[0], expected, atol=2e-6)
    assert actual.probabilities.tolist() == [[1.0]]


def test_bias_mode_and_threads():
    torch.manual_seed(115)
    ref = Actor()
    with torch.no_grad():
        ref.mode.weight.normal_()
    a = view(fight(), calculate=True)
    b = replace(a, mode=0)
    c = replace(b, event_bias=tuple(0.125 * i for i in range(len(b.menu))))
    actor = NativeActor(export_actor(ref))
    batch = Prepared([a, b, c])
    bound = actor.bind(batch)
    actual = bound.run().logits
    with torch.no_grad():
        expected = torch.stack([ref(d).logits for d in (a, b, c)]).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    np.testing.assert_allclose(actual[2] - actual[1], c.event_bias, atol=1e-7)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(RuntimeError, match="thread"):
            pool.submit(bound.run).result()
        for result in pool.map(lambda _: actor.bind(batch).run(), range(8)):
            np.testing.assert_array_equal(result.logits, actual)


def gate(ref, actors, rows, staged):
    # Same seed, 500 public decisions and 20 shuffled passes as Phase 2a.
    # Cache only the Python oracle. Both DLLs execute every row on every pass.
    refs = [ref(d).logits for d in rows]
    rng = random.Random(15)
    order = list(range(len(rows)))
    mismatch = count = 0
    error = kl = 0.0
    for _ in range(20):
        rng.shuffle(order)
        for start in range(0, len(order), 32):
            idx = order[start : start + 32]
            batch = Prepared(staged[i] for i in idx)
            expected = torch.nn.utils.rnn.pad_sequence(
                [refs[i] for i in idx], batch_first=True, padding_value=-torch.inf
            )
            exact, approx = [a.bind(batch).run() for a in actors]
            legal = expected.isfinite()
            for actual in (exact, approx):
                assert np.array_equal(actual.legal, legal.numpy())
                assert np.array_equal(np.isfinite(actual.logits), actual.legal)
                assert np.isneginf(actual.logits[~actual.legal]).all()
                assert not actual.probabilities[~actual.legal].any()
                np.testing.assert_allclose(actual.probabilities.sum(1), 1, atol=2e-6)
                np.testing.assert_allclose(
                    actual.probabilities, torch.from_numpy(actual.logits).softmax(1), atol=2e-6
                )
            error = max(
                error, np.abs(expected.softmax(1).numpy() - exact.probabilities).max().item()
            )
            p = expected.double().log_softmax(1)
            q = torch.from_numpy(approx.logits).double().log_softmax(1)
            kl += (p.exp() * (p - q).masked_fill(~legal, 0)).sum().item()
            mismatch += (p.argmax(1) != q.argmax(1)).sum().item()
            count += len(idx)
    result = dict(
        rows=count,
        distinct_inputs=len(rows),
        mask_errors=0,
        fp32_max_error=error,
        bf16_mean_kl=kl / count,
        bf16_top1=(count - mismatch) / count,
    )
    print("gate", result, flush=True)
    assert count >= 10000 and error <= 2e-5 and kl / count <= 0.001 and mismatch / count <= 0.01
    return result


def stress(ref, actors):
    results = []
    for m in (256, 512, 1024):
        row = boundary(m)
        assert len(row.menu) == m and all(
            len(x.args["indices"].split(",")) == 2 for x in row.bindings
        )
        expected = ref(row).probabilities.numpy()
        batch = Prepared([row])
        result = dict(menu=m)
        for key, actor in zip(("fp32", "bf16"), actors, strict=True):
            task = actor.bind(batch)
            actual = task.run()
            assert actual.legal.all() and actual.legal.shape == (1, m)
            diff = np.abs(actual.probabilities[0] - expected).max().item()
            assert diff <= (2e-5 if key == "fp32" else 0.001)
            times = []
            for _ in range(5):
                start = perf_counter_ns()
                task.run()
                times.append((perf_counter_ns() - start) / 1e6)
            result[key] = dict(
                ms=float(np.median(times)), max_error=diff, scratch_bytes=task.scratch_bytes
            )
        print("stress", result, flush=True)
        results.append(result)
    for key in ("fp32", "bf16"):
        a, b, c = [r[key]["scratch_bytes"] for r in results]
        assert a < b <= 2 * a and b < c <= 2 * b and c - b == 2 * (b - a)
    return results


def replay(actor, rows):
    """Warm binding calls only. Percentiles use per-decision amortized times."""
    assert len(rows) == 407
    report = {}
    for size in (1, 24):
        jobs = [actor.bind(Prepared(rows[i : i + size])) for i in range(0, len(rows), size)]
        for job in jobs:
            job.run()
        samples = []
        for _ in range(3):
            for job in jobs:
                count = len(job.batch.rows)
                start = perf_counter_ns()
                job.run()
                samples.extend([(perf_counter_ns() - start) / 1000 / count] * count)
        report[f"batch_{size}"] = dict(
            mean_us=float(np.mean(samples)), p99_us=float(np.percentile(samples, 99))
        )

    # Simulate eight independent actor groups of three lanes. Share only immutable
    # inputs and model storage. Exclude thread startup and per-group warm-up.
    ready = threading.Barrier(8, timeout=30)

    def group(index):
        jobs = [
            actor.bind(Prepared(rows[(t + 17 * (3 * index + j)) % len(rows)] for j in range(3)))
            for t in range(len(rows))
        ]
        for job in jobs[:8]:
            job.run()
        ready.wait()
        start = perf_counter_ns()
        for job in jobs:
            job.run()
        return start, perf_counter_ns()

    with ThreadPoolExecutor(max_workers=8) as pool:
        spans = list(pool.map(group, range(8)))
    elapsed = (max(b for a, b in spans) - min(a for a, b in spans)) / 1e9
    report["eight_groups_three_lanes_per_second"] = len(rows) * 24 / elapsed
    return report


@pytest.mark.parametrize("shape", SHAPES)
@torch.no_grad()
def test_native_gate(shape, mixed, staged):
    guard()
    torch.manual_seed(515)
    ref = Actor(shape).eval()
    actors = [NativeActor(export_actor(ref, bf16=b)) for b in (False, True)]
    assert all(a.shape == shape for a in actors)
    assert [a.bf16 for a in actors] == [False, True]
    result = dict(
        shape=shape,
        manifest=manifest_hash(),
        execution_fingerprint=execution_fingerprint(),
        corpus=CORPUS,
        seed=515,
        dll_sha256=hashlib.sha256(DLL.read_bytes()).hexdigest(),
    )
    result["gate"] = gate(ref, actors, mixed, staged)
    result["stress"] = stress(ref, actors)
    if REPORT:
        for key, actor in zip(("fp32", "bf16"), actors, strict=True):
            guard()
            result[key] = replay(actor, staged[:407])
            print(shape, key, result[key], flush=True)
    if REPORT or os.getenv("S15_PARITY_REPORT") == "1":
        name = "x".join(map(str, shape))
        (DLL.parent / f"report-{name}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )


@pytest.mark.parametrize("shape", SHAPES)
def test_queue_matches_checked_bf16(shape, staged):
    from ..native_actor import ScoreQueue

    torch.manual_seed(515)
    actor = NativeActor(export_actor(Actor(shape), bf16=True))
    queue = ScoreQueue(actor, profile=True)
    try:
        # Exercise pending replacement, alternating widths and forced rows.
        actual = [queue.submit(row) for row in staged]
        queue.wait()
        expected = actor.predict(staged)
        for i, row in enumerate(actual):
            np.testing.assert_array_equal(row, expected.logits[i, : len(row)])
        bad = Staged(view(fight(), calculate=True))
        bad.nodes["end"][0] = 0
        queue.submit(bad)
        with pytest.raises(ValueError, match="owner or CSR"):
            queue.wait()
        queue.submit(staged[0])
    finally:
        assert queue.close() > 0
    with pytest.raises(RuntimeError, match="Closed"):
        queue.submit(staged[0])
