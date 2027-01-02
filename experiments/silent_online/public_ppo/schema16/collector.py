"""S16 scratch collectors for already isolated, verified hosts.

The caller supplies the host and its own public reward reader, the selection
report and the shared save cache. Nothing here opens a simulator, configures
the curriculum, touches live pools or starts workers. Collection shares the
original lane, sampler, credit, practice and auxiliary-trace machinery.
"""

from contextlib import ExitStack, nullcontext
import gc
import math
import os
import traceback

import numpy as np

from . import bridge, exact_search, forest, native, offline, public_codec, streams
from .base import projection

if "." in __package__:
    from ..schema15 import overlap_collect as oc
else:
    from schema15 import overlap_collect as oc


class CollectorRows(oc.FastRows):
    """Keep checked player powers when only health or inventory counts change."""

    def player(self, info, player, powers):
        # The inherited player projection reads exactly these three inputs.
        # Include every power field in the typed key, including visibility
        # and vars. Limit both entries to the existing per-episode cache.
        signature = self.native.fast_encode((player.get("name"), powers))
        key = ("s16.player", signature, self.native.fast_encode(info))
        if (row := self.records.get(key)) is not None:
            return row
        if len(self.records) >= 8192:
            self.records.clear()
        template = ("s16.player_powers", signature)
        base = self.records.get(template)
        if base is None:
            row = projection.record(
                "player", info, categories=projection.cats(player, "name"),
                children=projection.powers(powers, "player_power"),
            )
            # Never inherit overflow pages from another set of live scalars.
            if not any(child.extra for child in row.children):
                self.records[template] = row
        else:
            live, extra = self.numeric("player", info)
            row = projection.Record("player", base.tags, live, children=base.children + tuple(extra))
        self.records[key] = row
        return row


class Lane(bridge.PublicMixin, oc.Lane):
    restoring_opening = False

    # S16 uses a separately pinned simulator with a private offer channel.
    # This callback is installed by the verified host owner, never by a cursor.
    _private_relaunch = None
    _recovery_prefix = None

    def _make_replay_host(self, old):
        if not self._can_replay_host(old) or self._private_relaunch is None:
            raise RuntimeError("No verified private host factory")
        if self.sidecar is not None:
            try:
                self.sidecar.close()
            finally:
                self.sidecar = None
        self.serial = 0
        self.source = None
        return self._private_relaunch(old, self.student.reader)

    def _replay_play(self, before, action, **options):
        # The failed receive consumed the inherited frame but did not advance
        # the public student. Revalidate it before rebuilding the same prefix.
        if (self._recovery_prefix is not None or not self._audit
                or before != self._published_frame or self.frame is not None
                or before.state is not self._published_frame.state
                or before.actions is not self._published_frame.actions
                or sum(b is action for b in self.public_decision.base.bindings) != 1
                or not self._verify_public() or self._expected is not None
                or self._private_relaunch is None or self._replayed_play):
            raise RuntimeError("Not a recoverable play dispatch")
        proof = dict(version=offline.TRACE_VERSION, contract=offline.contract(), steps=list(self._trail))
        try:
            with ExitStack() as prefix:
                prefix.enter_context(self.verify_replay(proof))
                self._recovery_prefix = prefix
                result = super()._replay_play(before, action, **options)
                if self._recovery_prefix is not None:
                    raise RuntimeError("Recovery did not dispatch the verified retry")
                return result
        except BaseException:
            self.frame = self.public_decision = None
            raise
        finally:
            self._recovery_prefix = None

    def step(self, action):
        # The inherited replay marks the retry only after verifying the whole
        # fresh/practice prefix, command binding and any practice sidecars.
        if self._recovery_prefix is not None and self._replayed_play:
            self._recovery_prefix.close()
            self._recovery_prefix = None
            if not self._verify_public():
                raise ValueError("Invalid S16 boundary after recovery")
        return super().step(action)







    def _project(self, *args, **kw):
        return oc.project_student(*args, **kw, on_projected=self.collector.dispatch)

    def practice_origin(self):
        # The original Lane clears RouteHistory at an opening combat_play.
        # A nested opening is also missing its map prefix.
        self.public_fresh, self.public_mode = False, 0
        self.route = None
        self.restoring_opening = True

    def reset(self, seed):
        if self.restoring_opening:
            # An optional training_restore can reject a historical prefix
            # without publishing any frame (including the known Shiv reply).
            # Drain that reply before sending a new host reset, never afterwards.
            self.student.reader.drain()
            self.restoring_opening = False
        self.public_fresh, self.public_mode = True, 1
        return super().reset(seed)

    def _publish_both(self, state):
        if not self._choices:
            c = self.collector
            encode = forest.require_extension().fast_encode
            slots = getattr(getattr(self._host, "_rows", None), "_slot_of", None)
            if self._codec is not None and type(slots) is dict:
                cached = self._codec.wire_keys(encode, slots)
                if cached is not NotImplemented:
                    encode = cached
            self.public_cache = CollectorRows(encode, c.encode_actions, templates=c.templates)
        frame = super()._publish_both(state)
        self.restoring_opening = False
        return frame


def _require_curriculum():
    from schema14_curriculum import VERSION
    from schema14_gap import V10_VERSION
    from schema14_human_pool import CHAIN_VERSION

    required = dict(BANK=VERSION, HUMAN=CHAIN_VERSION, GAP=V10_VERSION)
    if any(os.getenv("STS2_S14_" + k) != v for k, v in required.items()):
        raise ValueError("S16 practice requires the pinned scratch curriculum")


def practice_type():
    _require_curriculum()

    class Practice(bridge.bank_practice()):
        def request(self, entry):
            self.c.env.practice_origin()
            return super().request(entry)

        def start(self, entry, reply=None):
            self.c.env.practice_origin()
            return super().start(entry, reply)

    return Practice


class Student(oc.Student):
    """Reuse the projected owner, including at the rollout cut and during replay."""

    def begin(self, panel, shards, block_size, *, generation):
        if type(generation) is not int or generation < 0:
            raise ValueError("Invalid S16 collection generation")
        super().begin(panel, shards, block_size)
        self.generation = generation

    def _observe(
        self, encoder=None, actor=None, *, validate_only=False, deferred=False, source_menu=None
    ):
        frame = self._frame
        decision = self.env.public_decision
        if (
            frame is None or frame.done or frame.steps != self._step or decision is None
            or self.env.frame is None or self.env.frame.state is not frame.state
            or self.env.student.previous is not decision
            or decision.base.mode != int(self.practice.active is None)
            or source_menu is not None or encoder is not None or self.teacher is not None
        ):
            raise ValueError("Stale, incompatible or unaligned S16 decision")
        d = decision.base
        public = dict(macro=d.macro, mode=d.mode)
        actions = dict(bindings=d.bindings)
        obs = oc.Observation(
            self.lane, self._trajectory, self._step, public, actions,
            **self._record.inputs(lane=self.lane, trajectory=self._trajectory),
        )
        if validate_only:
            public.update(records=oc.menu_state(d), refs={})
            actions.update(records=[], refs=d.refs)
            return obs, None, None
        if actor is None:
            self.cut = decision
            return obs, None, None
        if not deferred or not isinstance(actor, native.NativeActor):
            raise ValueError("S16 collection requires deferred ABI 2 scoring")
        self.replay_rows += int(self.practice.replay_seed is not None)
        if self.compiled is None:
            key = self.generation, self.lane, self.position
            self.compiled = forest.StreamBlock(self.block_size, key)
        staged = self.compiled.push(decision, self.env.public_cache)
        job = (self, self.position, decision, staged)
        self.position += 1
        if self.position % self.block_size == 0:
            block = self.compiled.finish()
            self.compiled = None
            self.shards.add((self.lane, self.position - self.block_size), block)
        return obs, job, None

    def checkpoint(self):
        base = super().checkpoint()
        proof = self.env.public_proof() if base["active"] is not None else None
        return streams.wrap(base, proof)

    def _mode(self, base):
        practice = bool(self.practice)
        if ("practice" in base) != practice:
            raise ValueError("Incompatible S16 collector practice mode")
        if practice:
            _require_curriculum()
            p = base["practice"]
            if (
                ("gap" in p) != (self.lane in oc.LANES)
                or ("gap" in p and p["gap"]["version"] != os.environ["STS2_S14_GAP"])
            ):
                raise ValueError("Missing or stale solver marker")
        return base

    def restore(self, data):
        base = self._mode(streams.unwrap(data, self.lane))
        proof = data["public"]
        try:
            with self.env.verify_replay(proof) if proof is not None else nullcontext():
                super().restore(base)
        except BaseException:
            self._partial = True
            raise

    def restore_migrated(self, data, *, expected_hash):
        """One-time import from an already verified step-zero S15 stream."""
        if streams.digest(data) != expected_hash:
            raise ValueError("Unpinned migration stream")
        super().restore(self._mode(streams.legacy(data, self.lane)))

    def resume(self, cursor):
        """Resume a caller-owned lane once, before its next generation is admitted."""
        if not isinstance(cursor, streams.Cursor):
            raise TypeError("Expected a verified S16 cursor")
        data = cursor.unpack(self.lane)
        if cursor.migrated:
            super().restore(self._mode(streams.legacy(data, self.lane)))
        else:
            self.restore(data)
        self.generation = cursor.generation - 1


def make_student(
    host, reader, lane, report, cache, *, templates=None, encode_actions=projection.encode_actions,
    fresh_only=False, read_map=None,
):
    if type(lane) is not int or not 0 <= lane < 24 or reader is None:
        raise ValueError("Expected one S16 lane and one reward reader")
    kernels = forest.require_extension()
    env = Lane(host)
    observer = offline.Student(
        project_student=env._project,
        student_event=oc.student_event,
        read_map=read_map or (lambda: env._host.request(dict(cmd="get_map"))),
        reader=reader,
    )
    facts = oc.Facts(search=exact_search.Search(kernels, public_codec.load()))
    env.bind_public(observer, fresh=True, facts=facts, audit=True)
    vocab, _ = oc.vocabulary()
    c = Student(
        env, lane=lane, seed=141 + lane, vocab=vocab,
        private_vocab=oc.build_private_vocab(oc._COMBAT_RUNTIME, combat_v2=True),
        manifest=oc.manifest_hash(), capture_private=True, aux234=True,
    )
    c._identity["schema"] = 15
    env.macro_enabled = env.dual = False
    env.collector = c
    c.encode_actions = encode_actions
    c.templates = {} if templates is None else templates
    c.practice = oc.FreshOnly() if fresh_only else practice_type()(
        c, [], report, openings=True, cache=cache
    )
    c.overlap_restore = not fresh_only and lane in oc.LANES
    return c


class Scorer(oc.Scorer):
    def __init__(self, actor, temperature=1.0, profile=None):
        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid S16 collection temperature")
        self.profile = profile
        self.queue = native.ScoreQueue(actor, profile is not None)


def behavior_for(data, version, lanes, shape, library):
    if type(version) is not int or version < 0 or not lanes:
        raise ValueError("Invalid S16 publication version or owners")
    actor = native.NativeActor(data, library)
    if not actor.bf16 or actor.shape != shape:
        raise ValueError("Wrong S16 student actor")
    c = next(iter(lanes.values()))
    actor.vocab = len(c.vocab)
    return oc.FrozenBehavior(actor, version, c.manifest, c._identity["vocab_hash"])


def summarize(c, rows, stream, version):
    base = streams.unwrap(stream, c.lane)
    result = oc.summarize(c, rows, base, version)
    if c.compiled is not None or c.buffer or c.position != len(rows):
        raise ValueError("Incomplete S16 forest")
    obs = [r.observation for r in rows]
    if c.cut is not None:
        obs.append(rows[-1].cut_successor)
    width = max(len(o.future_ids) for o in obs)
    private = np.zeros((2, len(obs), width), np.int16)
    for j, o in enumerate(obs):
        private[0, j, : len(o.future_ids)] = o.future_ids
        private[1, j, : len(o.future_slots)] = o.future_slots
    return dict(result, stream=stream, private=private, cut=c.cut)


def collect(
    lanes, report, shards, behavior, cancel, *, generation, tickets, count, block_size,
    temperature, ready=oc.readable,
):
    """Collect one generation in an existing group, without a launcher."""
    if not lanes or type(generation) is not int or generation < 0:
        raise ValueError("Invalid S16 collector generation or lanes")
    group = min(lanes) % 8
    if (
        any(i % 8 != group or i != c.lane for i, c in lanes.items())
        or any(getattr(c, "generation", generation - 1) != generation - 1 for c in lanes.values())
        or any(c._last_version is not None and c._last_version not in
               (generation - 1, generation - 2) for c in lanes.values())
        or behavior.version < 0 or behavior.version not in (generation, generation - 1)
        or temperature != 1.0 or any(c._partial for c in lanes.values())
        or any(c.practice and c.practice.selection is not report for c in lanes.values())
        or len({bool(c.practice) for c in lanes.values()}) != 1
        or type(count) is not int or type(block_size) is not int
        or not 0 < block_size <= count or count % block_size
    ):
        raise ValueError("Wrong S16 collector generation, lanes or block size")
    if any(c.practice for c in lanes.values()):
        _require_curriculum()
    report.chain_generation = generation
    report.reset_batch(tickets)
    panel = oc.Panel(generation, group)
    for c in lanes.values():
        c.begin(panel, shards, block_size, generation=generation)
    scoring = Scorer(behavior.actor, temperature=temperature)
    result = {}
    for i, rows, stream in oc.pipeline(lanes, count, behavior, cancel, scoring, report, ready=ready):
        result[i] = summarize(lanes[i], rows, stream, behavior.version)
    return result, panel


def worker(conn, cancel, lanes, report, shape, library):
    """Compatible group transport for three caller-owned lanes. No host starts."""
    # Match the S15 worker. Scan cycles after the barrier and release of all
    # staged blocks, rather than repeatedly scanning them while collecting.
    previous_gc = gc.get_threshold()
    gc.set_threshold(1 << 20, 10, 10)
    try:
        if set(lanes) != set(range(min(lanes), 24, 8)) or len(lanes) != 3:
            raise ValueError("Incomplete S16 worker group")
        library.verify()
        conn.send("ready")
        while (job := conn.recv()) is not None and not cancel.is_set():
            version, generation, publication, tickets, count, target, temperature = job
            with ExitStack() as storage:
                with oc.SharedMemoryOwner(publication) as data:
                    behavior = behavior_for(data, version, lanes, shape, library)
                del data
                shards = oc.Shards(storage)
                output, sample = collect(
                    lanes, report, shards, behavior, cancel, generation=generation, tickets=tickets,
                    count=count, block_size=target, temperature=temperature,
                )
                priorities = [[(p, k) for p, k, _, _ in bucket] for bucket in sample.samples]
                conn.send((
                    output, shards.descriptors, report.export(), dict(report.metrics),
                    sample.counts, priorities,
                ))
                requested = conn.recv()
                if requested is None:
                    return
                conn.send({
                    key: (d, logp) for bucket in sample.samples
                    for _, key, d, logp in bucket if key in requested
                })
                for c in lanes.values():
                    c.panel = None
                del sample, output, behavior, shards
            gc.collect()
    except (BrokenPipeError, EOFError, InterruptedError):
        return
    except BaseException:
        if not cancel.is_set():
            conn.send(traceback.format_exc())
            raise
    finally:
        gc.set_threshold(*previous_gc)
        conn.close()
