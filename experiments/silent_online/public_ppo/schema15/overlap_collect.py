"""Torch-free, persistent three-host groups for the isolated Helmer gate."""

from contextlib import ExitStack, contextmanager
import gc
import hashlib
import heapq
import json
from multiprocessing.shared_memory import SharedMemory
import pickle
import random
import subprocess
import tempfile
import threading
import traceback
from pathlib import Path
import zlib

import numpy as np
from schema14_calc import vocabulary
from schema14_collect import Collector, FrozenBehavior
from schema14_cpu import configure
from schema14_curriculum import LANES, Report, bank_practice
from schema14_env import _Fast18b, _launch, _codec, _writer, _COMBAT_RUNTIME
from schema14_human_pool import live_pool, replacement_report
from schema14_native import checked_bf16
from schema14_packed import Encoder
from schema14_private import build_private_vocab
from schema14_rows import Observation
from schema14_save import SaveCache
from schema14_sequence_lane import SequenceLane
from schema14_workers import _NativeQueue, _interleaved, _load, overlap_extension

from . import bundle
from .accelerated import FastRows, kernels
from .calc import Facts
from .calc_macro import filter_rest
from .fast_search import Native
from .manifest import manifest_hash
from .native_actor import NativeActor, Staged
from .packed_forest import PublicForest
from .projection import project
from .trace import decode

ROOT = bundle.ROOT / "s15-phase2b-qual"
PER_LANE = 4096
ROWS = 24 * PER_LANE


def host(parent, binary):
    """Use the verified selection adapter with fast18b's binary wire and exact Lane type checks."""
    from response_pipe import BinaryReplies, ResponsePipe
    from response_wire import ResponseWire
    import queue

    h = _Fast18b.__new__(_Fast18b)
    h.folder = Path(tempfile.mkdtemp(dir=parent, prefix="lane-"))
    h.side = h.folder / "selectors.jsonl"
    argv, env = _launch(h.folder, combat_v2=True)
    env.update(
        STS2_SELECTION_FILE=str(h.side),
        DOTNET_ReadyToRun="0",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_GCConserveMemory="9",
    )
    h.writer = _writer()()
    h._wire = ResponseWire(_codec(), None)
    h._rows = overlap_extension()._RowCache(h.writer)
    h._encode = _codec().json.encode
    h._pending = None
    h._lines = queue.Queue()
    h._reader = None
    # Fail closed on a simulator fault. The legacy replay launcher cannot verify this bundle.
    h._options = dict(combat_v2=False)
    with (h.folder / "engine.log").open("wb") as errors:
        h._proc = BinaryReplies.Popen(
            [argv[0], str(binary)],
            cwd=h.folder,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    try:
        if not isinstance(h._proc.stdout, ResponsePipe):
            h._reader = threading.Thread(target=h._pump, daemon=True)
            h._reader.start()
        if h._read().get("type") != "ready":
            raise RuntimeError("Missing simulator handshake")
        return h
    except BaseException:
        h.close()
        raise


class Lane(SequenceLane):
    serial = offset = 0
    source = None

    def _publish(self, state):
        frame = super()._publish(state)
        if state["decision"] not in ("card_select", "bundle_select"):
            self.source = None
        elif not (state.get("subset_progress") or {}).get("cursor"):
            with self._host.side.open("rb") as f:
                f.seek(self.offset)
                records = f.readlines()
                self.offset = f.tell()
            if not records:
                raise ValueError("Missing selector sidecar")
            # A private map restore can replay a complete historical prefix internally.
            for line in records:
                raw = json.loads(line)
                self.serial += 1
                if raw["serial"] != self.serial:
                    raise ValueError("Selector serial gap")
            self.source = decode(raw, state)
        return frame


class Panel:
    """Merge independent uniform priority reservoirs without bias toward shorter groups."""

    def __init__(self, generation, group):
        self.rng = random.Random(f"schema15/{generation}/{group}")
        self.counts = [0, 0]
        self.samples = [[], []]

    def offer(self, domain, key, decision, logits):
        if len(logits) < 2:
            return
        self.counts[domain] += 1
        bucket = self.samples[domain]
        priority = self.rng.getrandbits(64)
        if len(bucket) == 128 and priority <= bucket[0][0]:
            return
        z = np.asarray(logits, dtype=np.float32)
        z = z - z.max()
        logp = z - np.log(np.exp(z).sum())
        heapq.heappush(bucket, (priority, key, decision, logp))
        if len(bucket) > 128:
            heapq.heappop(bucket)


class Shards:
    """Immutable generation handles. On Windows the receiver keeps each mapping alive."""

    def __init__(self, stack):
        self.stack = stack
        self.descriptors = {}

    def add(self, key, value):
        if key in self.descriptors:
            raise ValueError("Duplicate rollout block")
        data = pickle.dumps(value, protocol=5)
        block = SharedMemory(create=True, size=len(data))
        self.stack.callback(block.close)
        block.buf[: len(data)] = data
        self.descriptors[key] = (block.name, len(data), zlib.crc32(data))


class ForestBlock(PublicForest):
    """Carry compact owner indices and CSR. No host objects, labels or private records."""

    def __init__(self, decisions):
        super().__init__(decisions)
        live, hist, act, refs, bias, lengths, menus = [], [], [], [], [], [], []
        groups, scale, order, routes = [], [], [], []
        n = len(decisions)
        pooled = 0
        for i, (d, roots) in enumerate(zip(decisions, self.roots, strict=True)):
            before = len(order)
            order.append(i)
            positions = {-1: -1}
            for j, r in enumerate(d.board):
                if r.role not in ("history", "past_enemy"):
                    positions[j] = len(order)
                    order.append(n + len(live))
                    live.append(roots[j])
            for ids in self.history[id(d.board)]:
                if ids:
                    order.append(-1 - pooled)
                    for j, age in ids:
                        hist.append(roots[j])
                        groups.append(pooled)
                        scale.append((age * len(ids)) ** -0.5)
                    pooled += 1
            lengths.append(len(order) - before)
            menus.append(len(d.menu))
            seen = {}
            for action, (a, b) in zip(roots[len(d.board) :], d.refs, strict=True):
                routes.append(
                    seen.setdefault(
                        (action, roots[a] if a >= 0 else -1, roots[b] if b >= 0 else -1), len(act)
                    )
                )
                act.append(action)
                refs.append((positions[a], positions[b]))
            bias.extend(d.event_bias)
        self.live, self.hist, self.act, self.refs, self.groups, self.order, self.routes = (
            np.array(x, np.int64) for x in (live, hist, act, refs, groups, order, routes)
        )
        self.scale, self.bias = np.array(scale, np.float32), np.array(bias, np.float32)
        self.lengths, self.menus = np.array(lengths), np.array(menus)
        self.macro = np.array([d.macro for d in decisions])
        self.mode = np.array([d.mode for d in decisions])
        del self.history, self.decisions, self.roots

    def public(self, start, end):
        import torch
        from .packed_batch import PublicBatch, Spans, _routes

        n = end - start
        a, b = int(self.lengths[:start].sum()), int(self.lengths[:end].sum())
        x, y = int(self.menus[:start].sum()), int(self.menus[:end].sum())
        order = self.order[a:b].copy()
        cls = (order >= 0) & (order < len(self.mode))
        pool = order < 0
        normal = ~(cls | pool)
        order[cls] -= start
        live = order[normal] - len(self.mode)
        order[normal] = n + np.arange(len(live))
        p = -1 - order[pool]
        order[pool] = n + len(live) + np.arange(len(p))
        left, right = np.searchsorted(self.groups, [p[0], p[-1] + 1]) if len(p) else (0, 0)
        sparse, tags, prior, dst, idx, levels, tag_index, live, hist, act = self.plan(
            self.live[live], self.hist[left:right], self.act[x:y]
        )
        macro = torch.from_numpy(self.macro[start:end])
        lengths = self.lengths[start:end]
        menus = self.menus[start:end]
        owner = torch.from_numpy(np.repeat(np.arange(n), menus))
        return PublicBatch(
            sparse,
            tags,
            prior,
            dst,
            idx,
            levels,
            Spans.build(lengths.tolist()),
            Spans.build(menus.tolist()),
            Spans.build((lengths - 1).tolist()),
            live,
            hist,
            torch.from_numpy(self.groups[left:right] - (p[0] if len(p) else 0)),
            torch.from_numpy(self.scale[left:right]),
            torch.from_numpy(order),
            act,
            owner,
            torch.from_numpy(np.maximum(-1, self.refs[x:y] - a)),
            torch.from_numpy(self.bias[x:y]),
            torch.from_numpy(self.mode[start:end]),
            macro,
            _routes(macro[owner]),
            _routes(macro),
            tag_index,
            torch.from_numpy(self.routes[x:y] - x),
        )


def menu_state(d):
    """Fingerprint the actor input by value. Command addresses are hashed by Collector."""
    return [
        d.mode,
        len(d.board),
        len(d.menu),
        *[hashlib.sha256(a).hexdigest() for a in Staged(d).arrays],
    ]


class Student(Collector):
    def begin(self, panel, shards, block_size):
        self.panel, self.shards, self.block_size = panel, shards, block_size
        self.buffer = []
        self.position = 0
        self.cut = None
        self.replay_rows = 0

    def _observe(
        self, encoder=None, actor=None, *, validate_only=False, deferred=False, source_menu=None
    ):
        frame = self._frame
        if frame.done or frame.steps != self._step:
            raise ValueError("Invalid decision position")
        if not self._step or getattr(self, "cache", None) is None:
            self.cache = FastRows(
                _codec().json.encode, self.encode_actions, templates=self.templates
            )
        state = frame.state
        view = (
            self.env.event_state(state)
            if state["decision"] == "event_choice"
            else self.env.sequence_state(state)
        )
        d = project(
            view,
            frame.actions,
            mode=int(self.practice.active is None),
            selection_source=self.env.source,
            calculate=True,
            cache=self.cache,
            facts=self.facts,
        )
        if any(
            a is not b for a, b in zip(d.bindings, filter_rest(state, frame.actions), strict=True)
        ):
            raise ValueError("Reordered legal commands")
        public = dict(macro=d.macro, mode=d.mode)
        menu = dict(bindings=d.bindings)
        obs = Observation(
            self.lane,
            self._trajectory,
            self._step,
            public,
            menu,
            **self._record.inputs(lane=self.lane, trajectory=self._trajectory),
        )
        if validate_only:
            public.update(records=menu_state(d), refs={})
            menu.update(records=[], refs=d.refs)
            return obs, None, None
        if actor is None:
            self.cut = d
            return obs, None, None
        self.replay_rows += int(self.practice.replay_seed is not None)
        job = (
            self,
            self.position,
            d,
            Staged.accelerated(d, self.cache) if len(d.menu) > 1 else None,
        )
        self.position += 1
        self.buffer.append(d)
        if len(self.buffer) == self.block_size:
            self.shards.add((self.lane, self.position - self.block_size), ForestBlock(self.buffer))
            self.buffer.clear()
        return obs, job, None


class Scorer(_NativeQueue):
    def start(self, actor, event):
        staged = event.batch[-1]
        return self.pool.submit(actor.predict, [staged]) if staged is not None else None

    def finish(self, menus):
        for lane, event, future in menus:
            collector, position, d, _ = event.batch
            logits = future.result().logits[0] if future else (0.0,)
            collector.panel.offer(d.macro, (lane, position), d, logits)
            yield logits


@contextmanager
def behavior_for(panel, version, lanes, shape):
    c = next(iter(lanes.values()))
    if shape is None:
        with _load(
            panel,
            checked_bf16(),
            len(c.vocab),
            (256, 4, 4, 512),
            c.manifest,
            c._identity["vocab_hash"],
        ) as b:
            yield b
    else:
        with SharedMemoryOwner(panel) as data:
            actor = NativeActor(data)
        if not actor.bf16 or actor.shape != shape:
            raise ValueError("Wrong student actor")
        actor.vocab = len(c.vocab)
        yield FrozenBehavior(actor, version, c.manifest, c._identity["vocab_hash"])


@contextmanager
def SharedMemoryOwner(descriptor):
    name, size, crc = descriptor
    block = SharedMemory(name)
    try:
        data = bytes(block.buf[:size])
        if zlib.crc32(data) != crc:
            raise ValueError("Corrupt generation")
        yield data
    finally:
        block.close()


def make_group(stack, folder, group, shape, streams):
    binary = bundle.verify(bundle.ROOT / bundle.NAME)
    vocab, _ = vocabulary()
    private = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    enc = Encoder(vocab)
    configure(enc, vocab, bundle.ROOT / "perf06-s14-20261216-opt4-mode", single=True)
    report = (
        replacement_report(live_pool(bundle.ROOT / "human-decks", group, reset=True))
        if group in LANES
        else Report()
    )
    practice = bank_practice()
    cache = SaveCache()
    lanes = {}
    templates = {}
    facts = Facts(search=Native(solve=kernels().solve))
    for i in range(group, 24, 8):
        env = Lane(host(folder, binary))
        stack.callback(env.close)
        cls = Student if shape else Control
        c = cls(
            env,
            lane=i,
            seed=141 + i,
            vocab=vocab,
            private_vocab=private,
            manifest=manifest_hash() if shape else "s15-control",
            capture_private=True,
            aux234=True,
        )
        c._identity["schema"] = 15
        c.encode_actions, c.templates, c.facts = enc.encode_actions, templates, facts
        c.practice = practice(c, [], report, openings=True, cache=cache)
        c.overlap_restore = i in LANES
        if streams:
            c.restore(streams[i])
        lanes[i] = c
    return lanes, report, enc


def summarize(c, rows, stream, version):
    from schema14_aux_wire import take_targets

    aux = take_targets(rows, {c.lane: dict(stream, aux234=c.take_aux())}, version)
    if any(
        not b.observation.follows(a.observation) for a, b in zip(rows, rows[1:]) if not a.terminal
    ):
        raise ValueError("Broken trajectory")
    cut = rows[-1].cut_successor
    if (cut is None) != rows[-1].terminal or (
        cut is not None and not cut.follows(rows[-1].observation)
    ):
        raise ValueError("Broken lane cut")
    return dict(
        stream=stream,
        aux=aux,
        practice=c.practice.rows,
        replay=c.replay_rows,
        choice=np.array([r.action for r in rows]),
        reward=np.array([r.reward for r in rows], np.float32),
        terminal=np.array([r.terminal for r in rows]),
        logp=np.array([r.behavior_logp for r in rows], np.float32),
        macro=np.array([r.observation.public["macro"] for r in rows], bool),
        episodes=c.episodes,
    )


def worker(conn, cancel, folder, group, shape, streams):
    gc.set_threshold(300000, 10, 10)
    try:
        with ExitStack() as stack:
            lanes, report, encoder = make_group(stack, folder, group, shape, streams)
            conn.send("ready")
            while (job := conn.recv()) is not None and not cancel.is_set():
                version, generation, publication, tickets, count, target = job
                report.chain_generation = generation
                report.reset_batch(tickets)
                sample = Panel(generation, group)
                with (
                    ExitStack() as storage,
                    behavior_for(publication, version, lanes, shape) as behavior,
                ):
                    shards = Shards(storage)
                    for c in lanes.values():
                        c.begin(sample, shards, target)
                    output = {}
                    scoring = Scorer() if shape else ControlScorer(behavior.actor, lanes)
                    for i, rows, stream in _interleaved(
                        lanes, count, behavior, None if shape else encoder, cancel, scoring
                    ):
                        c = lanes[i]
                        result = summarize(c, rows, stream, version)
                        if shape:
                            if c.buffer or c.position != count:
                                raise ValueError("Incomplete block")
                            obs = [r.observation for r in rows]
                            if c.cut is not None:
                                obs.append(rows[-1].cut_successor)
                            width = max(len(o.future_ids) for o in obs)
                            private = np.zeros((2, len(obs), width), np.int16)
                            for j, o in enumerate(obs):
                                private[0, j, : len(o.future_ids)] = o.future_ids
                                private[1, j, : len(o.future_slots)] = o.future_slots
                            result.update(private=private, cut=c.cut)
                        else:
                            from schema14_shard import encode

                            shards.add((i, 0), encode(rows, stream))
                        output[i] = result
                        del rows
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
                    for c in lanes.values():
                        c.panel = None
                    del sample, output, behavior, scoring
                gc.collect()
    except (BrokenPipeError, EOFError, InterruptedError):
        return
    except BaseException:
        if not cancel.is_set():
            conn.send(traceback.format_exc())
            raise
    finally:
        conn.close()


class Control(Collector):
    def begin(self, panel, shards, block_size):
        self.panel = panel
        self.position = self.replay_rows = 0

    def _observe(self, encoder=None, actor=None, **kwargs):
        from dataclasses import replace

        frame = self._frame
        try:
            if frame.state["decision"] == "rest_site":
                actions = filter_rest(frame.state, frame.actions)
                if len(actions) != len(frame.actions):
                    enabled = {a.args["option_index"] for a in actions if a.kind == "choose_option"}
                    options = [
                        o if o.get("index", j) in enabled else dict(o, is_enabled=False)
                        for j, o in enumerate(frame.state["options"])
                    ]
                    self._frame = replace(
                        frame, state=dict(frame.state, options=options), actions=actions
                    )
            obs, batch, scores = super()._observe(encoder, actor, **kwargs)
        finally:
            self._frame = frame
        if actor is not None:
            self.pending = (self.position, obs.public["macro"], tuple(obs.actions["bindings"]))
            self.position += 1
            self.replay_rows += int(self.practice.replay_seed is not None)
        return obs, batch, scores


class ControlScorer(_NativeQueue):
    def __init__(self, actor, lanes):
        self.delegate = _NativeQueue(actor)
        self.start = self.delegate.start
        self.close = self.delegate.close
        self.lanes = lanes

    def finish(self, menus):
        logits = self.delegate.finish(menus)
        for (i, _, _), scores in zip(menus, logits, strict=True):
            c = self.lanes[i]
            pos, macro, commands = c.pending
            c.panel.offer(macro, (i, pos), commands, scores)
        return logits
