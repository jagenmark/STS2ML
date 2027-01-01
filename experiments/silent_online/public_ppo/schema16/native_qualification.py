"""Audit and time original public decisions, never labels, saves or generated padding.

Supply a frozen nonzero CPU actor plus the pinned isolated library. This
module does not launch a host, build an extension, publish a report or grant
a launch gate. A small calibration cannot satisfy the production row count.
"""

from contextlib import closing
import hashlib
import random
from time import perf_counter_ns, process_time_ns, thread_time_ns
from types import SimpleNamespace

import numpy as np
import torch

from . import forest, inference, migration, model, native, offline, streams

VERSION = "schema16.native-parity.v3"


def _sample(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(bytes.fromhex(offline.fingerprint(r)))
    return h.hexdigest()


def _actor(source, bf16):
    shape = len(source.blocks), source.cls.size(1), source.blocks[0].fc1.out_features
    with torch.device("meta"):
        target = model.Actor(shape, bf16=bf16)
    target.load_state_dict(source.state_dict(), strict=True, assign=True)
    return target.eval()


def _chunks(rows, width):
    return [rows[i:i + width] for i in range(0, len(rows), width)]


def _equal(left, right, mask):
    return all(
        np.array_equal(getattr(left, k)[mask], getattr(right, k)[mask])
        for k in ("logits", "probabilities", "legal")
    )


def _logs(scores):
    x = scores.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def _distribution(actual, expected):
    legal = expected.isfinite().numpy()
    if not np.array_equal(actual.legal, legal):
        raise ValueError("Native parity changed the legal mask")
    if (
        not np.isfinite(actual.logits[legal]).all()
        or not np.isneginf(actual.logits[~legal]).all()
        or not np.isfinite(actual.probabilities).all()
        or (actual.probabilities < 0).any()
        or actual.probabilities[~legal].any()
        or not np.allclose(actual.probabilities.sum(1), 1, atol=2e-6, rtol=0)
        or not np.allclose(
            actual.probabilities, torch.from_numpy(actual.logits).softmax(1).numpy(),
            atol=2e-6, rtol=0,
        )
    ):
        raise ValueError("Invalid native probability, score or padding")
    return legal


def _compare(gate, actual, expected, reduced, prefix):
    legal = _distribution(actual, expected)
    logits = expected.numpy()
    name = prefix + ("bf16" if reduced else "fp32")
    key = name + "_max_logit_error"
    gate[key] = max(gate[key], float(np.max(np.abs(logits[legal] - actual.logits[legal]))))
    if reduced:
        p, q = map(_logs, (logits, actual.logits))
        kl = np.exp(p[legal]) * (p[legal] - q[legal])
        gate[name + "_mean_kl"] += float(kl.sum())
        gate[name + "_top1"] += int((p.argmax(1) == q.argmax(1)).sum())
    else:
        # Match the units of schema15/tests/test_phase2b_native.py::gate.
        error = float(np.max(np.abs(expected.softmax(1).numpy() - actual.probabilities)))
        gate[name + "_max_error"] = max(gate[name + "_max_error"], error)


@torch.no_grad()
def audit(actor, decisions, library, *, width=32, passes=1, guard=lambda: None):
    """Check both oracles and run both DLLs, the sparse scorer and the queue.

    The native gate uses the individual FP32 reference even for BF16, just as
    S15 does. The second oracle compares packed inference at matching precision.
    Each pass permutes actual menus, preserving every binding and legal score.
    """
    rows = tuple(d.validate() for d in decisions)
    if (
        not rows or inference._check(actor) or type(width) is not int or width < 1
        or type(passes) is not int or passes < 1
    ):
        raise ValueError("Expected nonzero S16 weights and a real public sample")
    guard()
    library.verify()
    forest.require_extension()
    shape = len(actor.blocks), actor.cls.size(1), actor.blocks[0].fc1.out_features
    gate = dict(
        rows=len(rows) * passes, macro=sum(bool(d.macro) for d in rows) * passes,
        mask_errors=0, zero_errors=0, combat_errors=0, queue_errors=0,
        distinct_inputs=len({offline.fingerprint(d) for d in rows}),
        passes=passes, width=width, inputs=len(rows), changed_macro=0,
        adapters=[bool(torch.count_nonzero(p)) for p in actor.s16.parameters()],
    )
    for base in ("", "packed_"):
        gate.update({base + k: 0.0 for k in (
            "fp32_max_error", "bf16_mean_kl", "bf16_top1",
            "fp32_max_logit_error", "bf16_max_logit_error",
        )})
    oracle = _actor(actor, False)
    refs, staged, portable = [], [], []
    for part in _chunks(rows, width):
        guard()
        refs.extend(oracle(d).logits for d in part)
        staged.extend(native.Prepared.accelerated(part).rows)
        portable.extend(native.legacy.Prepared(d.base for d in part).rows)
    for reduced in (False, True):
        guard()
        tested = _actor(actor, reduced)
        # Allocate independent zeros, never mutate the supplied actor.
        zero = _actor(actor, reduced)
        zero.s16 = model.Adapter(shape[1])
        original = native.legacy.NativeActor(inference.export_zero(zero))
        extended = native.NativeActor(inference.export_actor(zero), library)
        learned = native.NativeActor(inference.export_actor(tested), library)
        order = list(range(len(rows)))
        rng = random.Random(15)
        with closing(native.ScoreQueue(learned)) as queue:
            for _ in range(passes):
                rng.shuffle(order)
                for ids in _chunks(order, width):
                    guard()
                    part = tuple(rows[i] for i in ids)
                    mask = np.array([not d.macro for d in part], dtype=bool)
                    expected = torch.nn.utils.rnn.pad_sequence(
                        [refs[i] for i in ids], batch_first=True, padding_value=-torch.inf
                    )
                    baseline = original.bind(native.legacy.Prepared(portable[i] for i in ids)).run()
                    batch = native.Prepared(staged[i] for i in ids)
                    result = extended.bind(batch).run()
                    actual = learned.bind(batch).run()
                    _distribution(baseline, expected)
                    gate["zero_errors"] += int(not _equal(baseline, result, slice(None)))
                    gate["combat_errors"] += int(not _equal(baseline, actual, mask))
                    if not reduced:
                        gate["changed_macro"] += int(
                            (baseline.logits[~mask] != actual.logits[~mask]).any(axis=1).sum()
                        )
                    logits = [queue.submit(r) for r in batch.rows]
                    queue.wait()
                    for i, out in enumerate(logits):
                        gate["queue_errors"] += int(
                            not np.array_equal(out, actual.logits[i, :len(out)])
                        )
                    public = model.collate(part).public
                    packed = model.packed_policy(tested, public)
                    if (
                        not np.array_equal(public.legal.numpy(), actual.legal)
                        or not expected[~public.legal].isneginf().all()
                        or not packed.logits[~public.legal].isneginf().all()
                    ):
                        raise ValueError("Packed, reference and native legal menus disagree")
                    _compare(gate, actual, expected, reduced, "")
                    _compare(gate, actual, packed.logits, reduced, "packed_")
    for base in ("", "packed_"):
        key = base + "bf16_mean_kl"
        gate[key] = max(gate[key] / gate["rows"], 0.0)
        gate[base + "bf16_top1"] /= gate["rows"]
    return dict(
        version=VERSION, shape=list(shape), manifest=offline.contract(),
        execution=migration.execution(), abi=native.ABI, dll_sha256=library.sha256,
        s15_sha256=migration.runner.digest(migration.DLL), encoder_sha256=forest.encoder_digest(),
        actor_sha256=hashlib.sha256(inference.export_actor(actor)).hexdigest(),
        sample_sha256=_sample(rows), gate=gate,
    )


def verify(report, library, shape, *, expected_sha256):
    """Verify a pinned report, the original native gate and both S16 comparisons."""
    library.verify()
    if streams.digest(report) != expected_sha256:
        raise ValueError("Unpinned S16 native qualification")
    gate = report["gate"]
    s15 = migration.runner.verify_native_parity(shape)
    if (
        report["version"] != VERSION or report["shape"] != list(shape)
        or report["manifest"] != offline.contract() or report["execution"] != migration.execution()
        or report["abi"] != native.ABI or report["dll_sha256"] != library.sha256
        or report["encoder_sha256"] != forest.encoder_digest()
        or report["s15_sha256"] != s15 or gate["rows"] < 10000
        or not 0 < gate["macro"] < gate["rows"]
        or gate["distinct_inputs"] < 500 or gate["distinct_inputs"] > gate["inputs"]
        or gate["rows"] != gate["inputs"] * gate["passes"]
        or gate["passes"] < 1 or gate["width"] < 1 or gate["adapters"] != [True, True]
        or not 0 < gate["changed_macro"] <= gate["macro"]
        or any(gate[k] != 0 for k in ("mask_errors", "zero_errors", "combat_errors", "queue_errors"))
        or any(
            not 0 <= gate[p + "fp32_max_error"] <= 2e-5
            or not 0 <= gate[p + "bf16_mean_kl"] <= 0.001
            or not 0.99 <= gate[p + "bf16_top1"] <= 1
            for p in ("", "packed_")
        )
    ):
        raise ValueError("Missing or stale S16 native qualification")
    return library.sha256


def _summary(samples):
    x = np.asarray(samples, dtype=np.float64)
    return dict(
        median=float(np.median(x)), q1=float(np.quantile(x, 0.25)),
        q3=float(np.quantile(x, 0.75)), minimum=float(x.min()), maximum=float(x.max()),
        samples=x.tolist(),
    )


def _queue(actor, rows, extended, ext):
    if "." in __package__:
        from ..schema15.stream_forest import StreamBlock as Original
    else:
        from schema15.stream_forest import StreamBlock as Original

    # A new producer, memo, public forest and queue per pass. The original
    # collector also skips inference on a forced menu while retaining the row.
    api = native if extended else native.legacy
    queue = api.ScoreQueue(actor, profile=True)
    block = forest.StreamBlock(len(rows), (0, 0, 0)) if extended else Original(len(rows))
    cache = SimpleNamespace(payloads=ext.new_cache())
    try:
        for d in rows:
            staged = block.push(d if extended else d.base, cache)
            if staged is not None:
                queue.submit(staged)
        block.finish()
        queue.wait()
    finally:
        worker = queue.close()
    return worker


def _original(actor, rows, ext):
    """Same accelerated, checked S15 producer as ABI 2, fresh cache per call."""
    cache = SimpleNamespace(native=ext, payloads=ext.new_cache())
    return actor.bind(native.legacy.Prepared(
        native.legacy.Staged.accelerated(d, cache) for d in rows
    )).run()


def _measure(functions, count, repeats, guard):
    """Interleave paired passes. CPU clocks and wall times include all Python calls."""
    data = {name: dict(wall=[], cpu=[], thread=[], worker=[]) for name in functions}
    rng = random.Random(1601)
    for i in range(-1, repeats):
        order = list(functions)
        rng.shuffle(order)
        for name in order:
            guard()
            fn = functions[name]
            start, cpu, thread = perf_counter_ns(), process_time_ns(), thread_time_ns()
            worker = fn()
            thread, cpu, wall = thread_time_ns() - thread, process_time_ns() - cpu, perf_counter_ns() - start
            if i >= 0:
                for key, ns in (("wall", wall), ("cpu", cpu), ("thread", thread), ("worker", worker)):
                    if ns is not None:
                        data[name][key].append(ns / count / 1e6)
    return {
        name: {key: _summary(samples) for key, samples in clocks.items() if samples}
        for name, clocks in data.items()
    }


@torch.no_grad()
def benchmark(actor, decisions, library, *, widths=(1, 8, 32), repeats=7, guard=lambda: None):
    """BF16 costs per macro menu in milliseconds. One warm pass per case.

    No fixture duplication within a pass. Equal cohorts and a final short
    batch are used for each width. Actor construction, host RPC and public
    projection are outside the timed interval. The queue case includes
    accelerated staging, the record memo, queue lifetime and forest finish.
    """
    rows = tuple(d.validate() for d in decisions)
    if (
        torch.get_num_threads() != 1 or not actor.query.bf16 or inference._check(actor)
        or type(repeats) is not int or repeats < 3 or not rows or not all(d.macro for d in rows)
        or not widths or any(type(w) is not int or not 0 < w <= len(rows) for w in widths)
    ):
        raise ValueError("Expected single-threaded nonzero BF16 and enough real macro decisions")
    ext = forest.require_extension()
    original = native.legacy.NativeActor(inference._base_bytes(actor))
    learned = native.NativeActor(inference.export_actor(actor), library)
    fallback = inference.Frozen(actor, native=True)
    extended = inference.Frozen(actor, native=True, library=library)
    output = dict(
        version="schema16.native-benchmark.v3", execution=migration.execution(),
        encoder_sha256=forest.encoder_digest(), s15_sha256=migration.runner.digest(migration.DLL),
        unit="ms/menu", threads=torch.get_num_threads(), precision="BF16",
        rows=len(rows), actions=sum(len(d.base.menu) for d in rows),
        forced=sum(len(d.base.menu) == 1 for d in rows),
        sample_sha256=_sample(rows), actor_sha256=hashlib.sha256(inference.export_actor(actor)).hexdigest(),
        library=library.sha256, repetitions=repeats, widths={},
    )
    for w in widths:
        guard()
        chunks = _chunks(rows, w)
        base = [[d.base for d in chunk] for chunk in chunks]
        old = [original.bind(native.legacy.Prepared(c)) for c in base]
        new = [learned.bind(native.Prepared.accelerated(c)) for c in chunks]
        for part, b in zip(base, old, strict=True):
            if not _equal(_original(original, part, ext), b.run(), slice(None)):
                raise ValueError("S15 portable and accelerated staging disagree")

        def run(fn, samples):
            for part in samples:
                fn(part)

        output["widths"][str(w)] = _measure({
            "s15_prepared": lambda: run(lambda b: b.run(), old),
            "s16_prepared": lambda: run(lambda b: b.run(), new),
            "s15_direct": lambda: run(lambda part: _original(original, part, ext), base),
            "s16_direct": lambda: run(learned.predict, chunks),
            "s16_checked": lambda: run(extended.predict, chunks),
            "s16_packed": lambda: run(fallback.predict, chunks),
        }, len(rows), repeats, guard)
        del old, new
    output["collector"] = _measure({
        "s15": lambda: _queue(original, rows, False, ext),
        "s16": lambda: _queue(learned, rows, True, ext),
    }, len(rows), repeats, guard)
    return output
