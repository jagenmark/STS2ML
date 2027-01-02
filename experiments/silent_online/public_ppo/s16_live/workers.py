"""8-group x 3-lane CPU worker pool with sampler-compatible panels and save-backed host replay."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import gc
import heapq
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .config import SHAPE, ensure_import_paths, install_worker_variants


class SamplePanel:
    """Reservoir-sampled KL panel matching schema14_collect._sample reduction order."""

    def __init__(self, generation: int, group: int):
        ensure_import_paths()
        from schema15 import overlap_collect as oc

        self._base = oc.Panel(generation, group)
        self.counts = self._base.counts
        self.samples = self._base.samples
        self.rng = self._base.rng

    def offer(self, domain: int, key, decision, logits) -> None:
        if len(logits) < 2:
            return
        self.counts[domain] += 1
        bucket = self.samples[domain]
        priority = self.rng[key[0]].getrandbits(64)
        if len(bucket) == 128 and priority <= bucket[0][0]:
            return
        z = np.asarray(logits, dtype=np.float64)
        z = z - z.max()
        logp = (z - math.log(np.exp(z).cumsum()[-1])).astype(np.float32)
        heapq.heappush(bucket, (priority, key, decision, logp))
        if len(bucket) > 128:
            heapq.heappop(bucket)


def _resources(group: int):
    from schema15 import overlap_collect as oc
    from schema16 import public_codec

    if "torch" in sys.modules:
        raise RuntimeError("Worker must not import torch")
    if public_codec.load() is None:
        raise RuntimeError("Missing S16 public codec")
    vocab, _ = oc.vocabulary()
    encoder = oc.Encoder(vocab)
    oc.configure(encoder, vocab, oc.bundle.ROOT / "perf06-s14-20261216-opt4-mode", single=True)
    report = (
        oc.replacement_report(oc.live_pool(oc.bundle.ROOT / "human-decks", group, reset=True))
        if group in oc.LANES
        else oc.Report()
    )
    return encoder, report, oc.SaveCache(), {}


def _open_lane(stack: ExitStack, folder: Path, binary: Path, lane: int, parts, cursor):
    from schema15 import overlap_collect as oc
    from schema16 import collector, reward_capture

    encoder, report, cache, templates = parts
    delta, reader = stack.enter_context(reward_capture.isolated_trace())
    launch0 = oc._launch

    def launch(*args, **kw):
        argv, env = launch0(*args, **kw)
        return argv, dict(env, **delta)

    with patch.object(oc, "_launch", launch):
        host = oc.host(folder, binary)
    try:
        student = collector.make_student(
            host, reader, lane, report, cache, templates=templates, encode_actions=encoder.encode_actions
        )
        pinned_binary = Path(binary).resolve(strict=True)
        pinned_parent = Path(folder).resolve(strict=True)

        def relaunch(old, current):
            if current is not reader:
                raise RuntimeError("S16 reward channel mismatch on relaunch")
            if old._proc.poll() is None:
                raise RuntimeError("Previous host has not exited")
            if reader.drain():
                raise RuntimeError("Unconsumed reward offers on failed dispatch")
            with patch.object(oc, "_launch", launch):
                return oc.host(pinned_parent, pinned_binary)

        student.env._private_relaunch = relaunch
    except BaseException:
        host.close()
        raise
    stack.callback(student.env.close)
    student.resume(cursor)
    return student


def _collect_group(lanes, report, shards, behavior, cancel, *, generation, tickets, count, block_size):
    from schema15 import overlap_collect as oc
    from schema16.collector import Scorer, _require_curriculum, summarize

    if any(c.practice for c in lanes.values()):
        _require_curriculum()
    report.chain_generation = generation
    report.reset_batch(tickets)
    panel = SamplePanel(generation, min(lanes) % 8)
    for lane in lanes.values():
        lane.begin(panel, shards, block_size, generation=generation)
    scoring = Scorer(behavior.actor, temperature=1.0)
    result = {}
    for i, rows, stream in oc.pipeline(lanes, count, behavior, cancel, scoring, report, ready=oc.readable):
        result[i] = summarize(lanes[i], rows, stream, behavior.version)
    return result, panel


def _worker_main(conn, cancel, folder: Path, group: int, states: dict, library, bundle: Path, rt_dir: Path):
    previous_gc = gc.get_threshold()
    gc.set_threshold(1 << 20, 10, 10)
    try:
        ensure_import_paths()
        from schema15 import overlap_collect as oc
        from schema16.collector import behavior_for

        binary = bundle / "host" / oc.bundle.seq.bundle.BINARY
        with ExitStack() as stack:
            conn = stack.enter_context(install_worker_variants(rt_dir))(conn)
            parts = _resources(group)
            lanes = {}
            for lane_id, cursor in states.items():
                if cancel.is_set():
                    return
                lanes[lane_id] = _open_lane(stack, folder, binary, lane_id, parts, cursor)
            report = parts[1]
            library.verify()
            conn.send("ready")
            while (job := conn.recv()) is not None and not cancel.is_set():
                version, generation, publication, tickets, count, target, _temperature = job
                with ExitStack() as storage:
                    with oc.SharedMemoryOwner(publication) as data:
                        behavior = behavior_for(data, version, lanes, SHAPE, library)
                    del data
                    shards = oc.Shards(storage)
                    output, sample = _collect_group(
                        lanes,
                        report,
                        shards,
                        behavior,
                        cancel,
                        generation=generation,
                        tickets=tickets,
                        count=count,
                        block_size=target,
                    )
                    priorities = [[(p, k) for p, k, _, _ in bucket] for bucket in sample.samples]
                    conn.send(
                        (
                            output,
                            shards.descriptors,
                            report.export(),
                            dict(report.metrics),
                            sample.counts,
                            priorities,
                        )
                    )
                    requested = conn.recv()
                    if requested is None:
                        return
                    conn.send(
                        {
                            key: (d, logp)
                            for bucket in sample.samples
                            for _, key, d, logp in bucket
                            if key in requested
                        }
                    )
                    for lane in lanes.values():
                        lane.panel = None
                    del sample, output, behavior, shards
                gc.collect()
    except (BrokenPipeError, EOFError, InterruptedError):
        if not cancel.is_set():
            raise
    except BaseException:
        if not cancel.is_set() and not conn.closed:
            conn.send(traceback.format_exc())
        if not cancel.is_set():
            raise
    finally:
        gc.set_threshold(*previous_gc)
        conn.close()


@contextmanager
def worker_groups(folder: Path, monitor, bank, cursors: dict, runtime, rt_dir: Path):
    """Spawn 8 worker groups (24 headless game hosts total) and tear them down cleanly on exit."""
    ensure_import_paths()
    from schema15 import overlap_runner as run
    from schema16.learner import Groups

    folder.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    runtime.identity()
    peers = {}
    try:
        for group_id in range(8):
            monitor.check()
            parent, child = ctx.Pipe()
            states = {lane: cursors[lane] for lane in range(group_id, 24, 8)}
            proc = ctx.Process(
                target=_worker_main,
                args=(child, monitor.cancel, folder, group_id, states, runtime.library, runtime.bundle, rt_dir),
            )
            try:
                proc.start()
            finally:
                child.close()
            peers[parent] = (group_id, proc)
        running = Groups(peers, monitor, bank)
        for _, msg in running.receive():
            if msg != "ready":
                raise RuntimeError(f"Worker startup failed: {msg}")
        yield running
    finally:
        run.Groups.__exit__(SimpleNamespace(monitor=monitor, procs=peers))
