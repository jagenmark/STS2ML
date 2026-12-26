"""Torch-free, persistent three-host groups for the isolated Helmer gate."""

from contextlib import ExitStack, contextmanager
from bisect import insort
from dataclasses import replace
import gc
import hashlib
import heapq
import json
from multiprocessing.shared_memory import SharedMemory
import os
import pickle
import random
import re
import subprocess
import tempfile
import threading
from time import perf_counter_ns, sleep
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
from .routes import RouteHistory
from .calc_macro import filter_rest
from .fast_search import Native
from .manifest import manifest_hash
from .native_actor import NativeActor, ScoreQueue, Staged
from .packed_forest import PublicForest
from .combat_projection import project
from .projection import record
from .static_prior import DAGGER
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
    serial = 0
    source = sidecar = route = None

    def reset(self, seed):
        # Lane.restore re-enters reset and dispatches its verified prefix.
        self.route = (
            None if getattr(self, "macro_enabled", False) and not getattr(self, "dual", False)
            else RouteHistory()
        )
        return super().reset(seed)

    def _dispatch(self, state, action):
        after = yield from super()._dispatch(state, action)
        if self.route is not None:
            self.route.advance(state, action, after)
        return after

    def route_facts(self, facts):
        if self.route is None:
            return facts
        return replace(facts, memory=self.route.memory, boss=self.route.boss)

    def close(self):
        try:
            if self.sidecar is not None:
                self.sidecar.close()
        finally:
            super().close()

    def _publish(self, state):
        frame = super()._publish(state)
        if state["decision"] == "combat_play" and not frame.steps:
            # Practice restores publish an opening without a verified path.
            self.route = None
        if self.route is not None and state["decision"] != "combat_play":
            self.route.observe(state)
        if state["decision"] not in ("card_select", "bundle_select"):
            self.source = None
        elif not (state.get("subset_progress") or {}).get("cursor"):
            # The pinned host appends before publishing the decision. Retain
            # the reader at EOF and validate every new serial, including replay.
            if self.sidecar is None:
                self.sidecar = self._host.side.open("rb")
            records = self.sidecar.readlines()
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
        self.rng = {
            i: random.Random(f"schema15/{generation}/{group}/{i}") for i in range(group, 24, 8)
        }
        self.counts = [0, 0]
        self.samples = [[], []]

    def offer(self, domain, key, decision, logits):
        if len(logits) < 2:
            return
        self.counts[domain] += 1
        bucket = self.samples[domain]
        priority = self.rng[key[0]].getrandbits(64)
        if len(bucket) == 128 and priority <= bucket[0][0]:
            return
        z = np.asarray(logits, dtype=np.float64)
        z = z - z.max()
        logp = (z - np.log(np.exp(z).sum())).astype(np.float32)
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
        from .accelerated import SPECS
        from .manifest import REFERENCES, VOCAB

        native = kernels()
        cache = native.new_cache()
        base, owner = native.forest_block(decisions, REFERENCES, len(VOCAB), SPECS, cache)
        self._load_native(base, owner)

    @classmethod
    def _from_native(cls, base, owner):
        self = cls.__new__(cls)
        self._load_native(base, owner)
        return self

    def _load_native(self, base, owner):
        levels, sparse, targets, links, tag_ids, tags_flat, tag_width, prior_ids, priors_flat = base
        self.levels = [
            (
                np.frombuffer(r, np.int64),
                np.frombuffer(p, np.int64),
                np.frombuffer(c, np.int64),
                np.frombuffer(w, np.float32),
            )
            for r, p, c, w in levels
        ]
        self.targets = np.frombuffer(targets, np.int64)
        self.links = np.frombuffer(links, np.int64)
        self.offsets, self.layouts, self.flags, self.ordinals, self.values = (
            np.frombuffer(data, dtype)
            for data, dtype in zip(
                sparse, (np.int32, np.uint16, np.uint8, np.uint8, np.float32), strict=True
            )
        )
        self.tag_ids = np.frombuffer(tag_ids, np.int64)
        self.tags = (
            np.frombuffer(tags_flat, np.int64).reshape(-1, tag_width)
            if tag_width
            else np.empty((0, 0), np.int64)
        )
        self.prior_ids = np.frombuffer(prior_ids, np.int64)
        self.priors = np.frombuffer(priors_flat, np.float32).reshape(-1, 128)
        (
            live,
            hist,
            act,
            refs,
            groups,
            order,
            routes,
            scale,
            bias,
            lengths,
            menus,
            macro,
            mode,
        ) = owner
        self.live = np.frombuffer(live, np.int64)
        self.hist = np.frombuffer(hist, np.int64)
        self.act = np.frombuffer(act, np.int64)
        self.refs = np.frombuffer(refs, np.int64).reshape(-1, 2)
        self.groups = np.frombuffer(groups, np.int64)
        self.order = np.frombuffer(order, np.int64)
        self.routes = np.frombuffer(routes, np.int64)
        self.scale = np.frombuffer(scale, np.float32)
        self.bias = np.frombuffer(bias, np.float32)
        self.lengths = np.frombuffer(lengths, np.int64)
        self.menus = np.frombuffer(menus, np.int64)
        self.macro = np.frombuffer(macro, np.bool_).copy()
        self.mode = np.frombuffer(mode, np.int64).copy()

    def public(self, start, end):
        import torch
        from .packed_batch import PublicBatch, Spans, _routes
        from .packed_forest import _tensor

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
        macro = _tensor(self.macro[start:end])
        lengths = self.lengths[start:end]
        menus = self.menus[start:end]
        owner = torch.from_numpy(np.repeat(np.arange(n), menus))
        mem_lengths = lengths - 1
        mem_total = int(mem_lengths.sum())
        non_cls = torch.from_numpy(
            np.arange(mem_total, dtype=np.int64)
            + np.repeat(np.arange(n, dtype=np.int64), mem_lengths)
            + 1
        )
        return PublicBatch(
            sparse,
            tags,
            prior,
            dst,
            idx,
            levels,
            Spans.from_lengths(lengths),
            Spans.from_lengths(menus),
            Spans.from_lengths(mem_lengths),
            live,
            hist,
            torch.from_numpy(self.groups[left:right] - (p[0] if len(p) else 0)),
            _tensor(self.scale[left:right]),
            torch.from_numpy(order),
            act,
            owner,
            torch.from_numpy(np.maximum(-1, self.refs[x:y] - a)),
            _tensor(self.bias[x:y]),
            _tensor(self.mode[start:end]),
            macro,
            _routes(macro[owner]),
            _routes(macro),
            tag_index,
            torch.from_numpy(self.routes[x:y] - x),
            non_cls,
        )


def menu_state(d):
    """Fingerprint the actor input by value. Command addresses are hashed by Collector."""
    return [
        d.mode,
        len(d.board),
        len(d.menu),
        *[hashlib.sha256(a).hexdigest() for a in Staged(d).arrays],
    ]


def student_event(view):
    """Adapt only the pinned host's empty Sea Glass display variable."""
    if (view.get("event_id") or "").removeprefix("EVENT.") != "OROBAS":
        return view
    options = list(view["options"])
    for i, option in enumerate(options):
        variables = option.get("vars") or {}
        if (option.get("text_key") or "").split(".")[-1] != "SEA_GLASS":
            continue
        # The host looks up an unbound relic and casts StringVar.BaseValue
        # to int. Zero carries no character identity. Preserve the actual
        # Cards scalar, binding, offer and unmodified replay transcript.
        if "Character" in variables:
            marker = variables["Character"]
            if type(marker) is not int or marker != 0:
                raise ValueError("Unexpected Sea Glass character marker")
            fields = variables.copy()
            del fields["Character"]
            options[i] = dict(option, vars=fields)
    return dict(view, options=options)


def project_student(view, actions, **kwargs):
    """Resolve the one event card with level-specific localization keys."""
    if (view.get("event_id") or "").removeprefix("EVENT.") != "SLIPPERY_BRIDGE":
        return project(view, actions, **kwargs)
    options = list(view["options"])
    levels = {}
    for i, option in enumerate(options):
        variables = option.get("vars") or {}
        title = variables.get("RandomCard")
        if not isinstance(title, str):
            continue
        match = re.fullmatch(r"(Dingy|Fine|Pristine) Dagger(?:\+([1-9][0-9]*))?", title)
        if not match:
            continue
        level = int(match[2] or 0)
        if match[1] != ("Dingy" if level < 3 else "Fine" if level < 6 else "Pristine"):
            raise ValueError("Inconsistent Dagger display level")
        levels[i] = level
        options[i] = dict(option, vars=dict(variables, RandomCard=DAGGER))
    if not levels:
        return project(view, actions, **kwargs)
    # Slippery Bridge's rule is remove_displayed. Only the binding owns
    # the level. Preserve every option and attach the exact public prior.
    d = project(dict(view, options=options), actions, **kwargs)
    board = list(d.board)
    slots = [j for j, r in enumerate(board) if r.role == "option"]
    if len(slots) != len(options):
        raise ValueError("Bridge option alignment")
    for i, level in levels.items():
        row = board[slots[i]]
        (binding,) = [c for c in row.children if c.relation == "vars.randomcard"]
        if binding.identity != DAGGER or not any(
            c.role == "deck" and c.identity == DAGGER and c.fields["upgrades"] == level
            for c in board
        ):
            raise ValueError("Dagger offer does not match public deck")
        if level:
            item = record(
                "binding", {"upgrades": level}, identity=DAGGER, relation=binding.relation
            )
            board[slots[i]] = replace(
                row, children=tuple(item if c is binding else c for c in row.children)
            )
    return replace(d, board=tuple(board)).validate()


class Student(Collector):
    dispatch = teacher = None
    cache_type = FastRows
    block_factory = None

    def begin(self, panel, shards, block_size):
        self.panel, self.shards, self.block_size = panel, shards, block_size
        self.buffer = []
        self.compiled = None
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
            self.cache = self.cache_type(
                kernels().fast_encode, self.encode_actions, templates=self.templates
            )
        state = frame.state
        view = (
            student_event(self.env.event_state(state))
            if state["decision"] == "event_choice"
            else self.env.sequence_state(state)
        )
        d = project_student(
            view,
            frame.actions,
            mode=int(self.practice.active is None),
            selection_source=self.env.source,
            calculate=True,
            cache=self.cache,
            facts=self.env.route_facts(self.facts)
            if state["decision"] in ("map_select", "rest_site")
            else self.facts,
            on_projected=self.dispatch,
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
        if self.teacher is not None:
            self.teacher.observe(self, d)
        self.replay_rows += int(self.practice.replay_seed is not None)
        factory = self.block_factory
        if factory is None:
            from .stream_forest import StreamBlock

            factory = StreamBlock
        if factory is False:
            staged = Staged.accelerated(d, self.cache) if len(d.menu) > 1 else None
            self.buffer.append(d)
        else:
            if self.compiled is None:
                self.compiled = factory(self.block_size)
            staged = self.compiled.push(d, self.cache)
        job = (self, self.position, d, staged)
        self.position += 1
        if self.position % self.block_size == 0:
            if self.compiled is not None:
                block = self.compiled.finish()
                self.compiled = None
            else:
                if len(self.buffer) != self.block_size:
                    raise ValueError("Incomplete owner block")
                block = ForestBlock(self.buffer)
                self.buffer.clear()
            self.shards.add((self.lane, self.position - self.block_size), block)
        return obs, job, None


class Scorer:
    def __init__(self, actor, profile, temperature=1.0):
        self.queue = ScoreQueue(actor, profile is not None)
        self.profile = profile
        self.temperature = float(temperature)

    def start(self, actor, event):
        if actor is not self.queue.actor:
            raise RuntimeError("Unexpected actor publication")
        staged = event.batch[-1]
        return self.queue.submit(staged) if staged is not None else None

    def finish(self, menus):
        for lane, event, logits in menus:
            collector, position, d, _ = event.batch
            if logits is None:
                logits = (0.0,)
            elif self.queue.pending is not None and logits is self.queue.pending[1]:
                self.queue.wait()
            if self.temperature != 1.0 and len(logits) > 1:
                logits = np.asarray(logits, dtype=np.float32) / self.temperature
            collector.panel.offer(d.macro, (lane, position), d, logits)
            yield logits

    def close(self):
        elapsed = self.queue.close()
        if self.profile:
            self.profile.times["inference"] = elapsed
            self.profile.calls["inference"] = self.profile.calls["pack"]


class OrderedOutbox:
    """Keep only the last N entries in logical turn order, independent of pipe latency."""

    def __init__(self, report, limit=None):
        self.report, self.limit = report, limit
        self.entries = []

    def append(self, item):
        insort(self.entries, (self.report.turn, item), key=lambda pair: pair[0])
        if self.limit and len(self.entries) > self.limit:
            self.entries.pop(0)

    def __iter__(self):
        return (item for _, item in self.entries)


def readable(lane):
    import _winapi

    h = lane.env._host
    pipe = h._proc.stdout
    if h._pending is None or h._reader is not None or pipe.pending:
        return True
    return bool(_winapi.PeekNamedPipe(pipe.handle, 0)[0])


def pipeline(lanes, count, behavior, cancel, queue, report=None, ready=readable):
    """Consume ready replies first. Only the reserved lane can draw a practice ticket."""
    streams = {
        i: lane.pending_collection(count, behavior, cancel=cancel, deferred=True)
        for i, lane in lanes.items()
    }
    sent = dict.fromkeys(lanes, 0)
    pending = []
    offsets = dict.fromkeys(lanes, 0)
    if report is not None:
        report.new = [OrderedOutbox(report, q.maxlen) for q in report.new]
        report.results = OrderedOutbox(report)

    def flush():
        if pending:
            i = pending[0][0]
            (scores,) = queue.finish(pending)
            if streams[i].send(scores) is not None:
                raise RuntimeError("Missing simulator dispatch")
            pending.clear()

    def advance(i):
        if report is not None:
            # Reconstruct the original twelve fresh rounds per practice restore.
            final = sent[i] == count
            report.turn = (final, 0 if final else sent[i] + offsets[i], i)
        return next(streams[i])

    def dispatch():
        # Give the previous simulator a head start during Calc. For very
        # short projections leave the scorer running until the next submit.
        if pending and perf_counter_ns() >= earliest:
            flush()

    try:
        early = os.getenv("S15_EARLY_SEND") == "1"
        earliest = 0
        if early:
            for lane in lanes.values():
                lane.dispatch = dispatch
        active = list(streams)
        while active:
            # Prefer the least advanced lane to limit the single-host tail.
            active.sort(key=sent.get)
            i = next(
                (j for j in active if (not pending or pending[0][0] != j) and ready(lanes[j])), None
            )
            if i is None:
                flush()
                i = active[0]
                if len(active) > 1:
                    # Bound polling, then let the existing RPC deadline handle a stalled host.
                    deadline = perf_counter_ns() + 20_000_000
                    while perf_counter_ns() < deadline:
                        available = next((j for j in active if ready(lanes[j])), None)
                        if available is not None:
                            i = available
                            break
                        sleep(0.00025)
            event = advance(i)
            if event == "restore":
                offsets[i] += 12
                continue
            token = queue.start(behavior.actor, event)
            if early:
                earliest = perf_counter_ns() + 550_000
            flush()
            pending.append((i, event, token))
            if early and token is None:
                flush()
            sent[i] += 1
            if sent[i] == count:
                active.remove(i)
        flush()
    finally:
        if early:
            for lane in lanes.values():
                lane.dispatch = None
        queue.close()
    # Finish all outcomes before snapshotting the shared ticket pool.
    finished = {i: advance(i) for i in streams}
    if report is not None:
        report.results = list(report.results)
        report.new = [list(q) for q in report.new]
    for stream in streams.values():
        stream.close()
    for i, lane in lanes.items():
        rows = finished.pop(i)
        if len(rows) != count:
            raise RuntimeError("Incomplete pipelined lane")
        yield i, rows, lane.checkpoint()
        del rows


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


class FreshOnly:
    """Expose the Student counters without enabling any Collector practice hooks."""

    active = replay_seed = None
    rows = 0

    def __bool__(self):
        return False


class FreshBank:
    def __init__(self, state, generation):
        self.generation = generation
        if state is not None and state != self.checkpoint():
            raise ValueError("Unexpected fresh bank state")

    def checkpoint(self):
        return dict(generation=self.generation, practice_lanes=0)

    def plan(self):
        return {}

    def finish(self, reports, plans):
        if plans or set(reports) != set(range(8)) or any(
            report != dict(used=[], new=[], results=[]) for report in reports.values()
        ):
            raise ValueError("Unexpected practice activity")
        self.generation += 1


def make_group(stack, folder, group, shape, streams, dual=False, *, fresh_only=False):
    binary = bundle.verify(bundle.ROOT / bundle.NAME)
    vocab, _ = vocabulary()
    private = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    enc = Encoder(vocab)
    configure(enc, vocab, bundle.ROOT / "perf06-s14-20261216-opt4-mode", single=True)
    report = (
        replacement_report(live_pool(bundle.ROOT / "human-decks", group, reset=True))
        if not fresh_only and group in LANES
        else Report()
    )
    practice = None if fresh_only else bank_practice()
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
        if shape:
            # Student.project builds its own route graph from the public map.
            # Only Control consumes the legacy MapMemory projection.
            env.macro_enabled = env.dual = dual
            if dual:
                from .dual_menu import Addresses

                c.cache_type = Addresses
        c.encode_actions, c.templates, c.facts = enc.encode_actions, templates, facts
        c.practice = FreshOnly() if fresh_only else practice(c, [], report, openings=True, cache=cache)
        c.overlap_restore = not fresh_only and i in LANES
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


def worker(conn, cancel, folder, group, shape, streams, frozen=None, *, fresh_only=False):
    # Match the grouped collector. Release cyclic references in full after
    # every generation, avoiding repeated scans of still-live staged blocks.
    gc.set_threshold(1 << 20, 10, 10)
    try:
        with ExitStack() as stack:
            lanes, report, encoder = make_group(
                stack, folder, group, shape, streams, frozen is not None, fresh_only=fresh_only
            )
            if frozen is not None:
                from .fading_collect import open_actor

                teacher = stack.enter_context(open_actor(frozen, lanes))
            profile = None
            if shape and os.getenv("S15_PROFILE_GROUPS") == "1":
                from .overlap_profile import Profile

                profile = Profile(stack, lanes, conn, folder / f"profile-{group}.jsonl")
            conn.send("ready")
            while (job := conn.recv()) is not None and not cancel.is_set():
                if profile:
                    profile.begin()
                version, generation, publication, tickets, count, target, temperature = (
                    (*job, 1.0) if len(job) == 6 else job
                )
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
                        if frozen is not None:
                            from .fading_collect import Labels, active

                            if generation >= 129:
                                c.env.macro_enabled = c.env.dual = False
                            c.teacher = Labels(teacher, encoder, c) if active(generation) else None
                    output = {}
                    scoring = (
                        Scorer(behavior.actor, profile, temperature)
                        if shape
                        else ControlScorer(behavior.actor, lanes)
                    )
                    collected = (
                        pipeline(lanes, count, behavior, cancel, scoring, report)
                        if shape
                        else _interleaved(lanes, count, behavior, encoder, cancel, scoring)
                    )
                    for i, rows, stream in collected:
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
                            size = len(obs)
                            j = 0
                            while j < size:
                                ids = obs[j].future_ids
                                private[0, j, : len(ids)] = ids
                                slots = obs[j].future_slots
                                private[1, j, : len(slots)] = slots
                                j += 1
                                if j == size or obs[j].future_ids is not ids:
                                    continue
                                # Other values can run conversion code on every assignment.
                                if (
                                    type(ids) is tuple
                                    and type(slots) is tuple
                                    and getattr(obs[j], "future_slots", None) is slots
                                    and all(type(v) is int for v in ids)
                                    and all(type(v) is int for v in slots)
                                ):
                                    start = j
                                    j += 1
                                    while (
                                        j < size
                                        and obs[j].future_ids is ids
                                        and obs[j].future_slots is slots
                                    ):
                                        j += 1
                                    # Broadcast each plane separately to avoid NumPy's overlap copy.
                                    private[0, start:j] = private[0, start - 1]
                                    private[1, start:j] = private[1, start - 1]
                            # The worker frame survives the wait for the next generation.
                            del obs, ids, slots
                            result.update(private=private, cut=c.cut)
                            if c.teacher is not None:
                                result["teacher"] = c.teacher.finish(count)
                                c.teacher = None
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
                    if profile:
                        waiting = perf_counter_ns()
                    requested = conn.recv()
                    if profile:
                        barrier = perf_counter_ns() - waiting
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
                if profile:
                    profile.finish(generation, 3 * count, barrier)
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
