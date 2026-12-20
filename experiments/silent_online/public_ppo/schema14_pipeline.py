"""Private Schema 14 reference runner. No production supervisor or implicit devices.

Collect serially or prefetch one generation using immutable public weights.
Callers own the lanes and close them even on failure. Only resume trusted local
boundaries. Never reuse an interrupted pipeline or its live simulator instances.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from schema14_collect import Collector, FrozenBehavior
from schema14_heads import PublicPolicy
from schema14_learner import Learner
from schema14_model import PublicTrunk
from schema14_native import NativeActor, checked_bf16
from schema14_private import SLOTS
from schema14_tensor import collate_public
from schema14_training import Plan, ScratchTraining
from schema14_transport import publish, read
from schema14_value import ValueBranch


@dataclass(frozen=True)
class Shape:
    width: int = 256
    layers: int = 4
    heads: int = 4
    ffn: int = 512


def _factory(vocab, private_size, shape, mode_emb=False, *, hl_gauss=False):
    from schema14_sequencing import MARKER
    trunk = PublicTrunk(len(vocab), **asdict(shape), mode_emb=mode_emb)
    if MARKER in vocab:
        trunk.dense_extension_start = vocab[MARKER]
    return Learner(partial(collate_public, vocab=vocab), trunk, PublicPolicy(shape.width),
                   ValueBranch(private_size + 1, SLOTS, shape.width, hl_gauss=hl_gauss))


class Pipeline:
    def __init__(self, lanes, *, dll, vocab, runtime_id, seed, private_vocab=(),
                 capture_private=False, plan=Plan(), shape=Shape(), device="cpu",
                 resume=None, remote=False, mode_emb=False, hl_gauss=False, bf16=False, aux234=False):
        self.remote, self.workers = remote, None
        lanes = tuple(range(lanes)) if remote else tuple(lanes)
        if (not lanes or len({id(env) for env in lanes}) != len(lanes)
                or plan.initial_rows % len(lanes)):
            raise ValueError("Require independent lanes with equal row counts")
        if not runtime_id or (capture_private and not private_vocab):
            raise ValueError("Missing runtime identity or private vocabulary")
        self.dll = Path(dll).resolve(strict=True)
        # As for GPU collection, retain the independently validated FP32
        # checkpoint contract. Workers verify both binaries before acting.
        if bf16 and (not remote or not mode_emb or shape != Shape()):
            raise ValueError("BF16 requires the native mode topology")
        candidate = checked_bf16() if bf16 else None
        self.bf16 = candidate is not None
        self.collection_dll = candidate or self.dll
        vocab, private_vocab = dict(vocab), tuple(private_vocab)
        self.contract = dict(format=2, history="gelu-age-v1", runtime=runtime_id, shape=asdict(shape),
                             dll=hashlib.sha256(self.dll.read_bytes()).hexdigest(),
                             lanes=len(lanes), plan=asdict(plan), seed=seed,
                             capture_private=capture_private, private_vocab=private_vocab,
                             slots=SLOTS, vocab=vocab)
        if mode_emb:
            self.contract["shape"]["mode_emb"] = True
        payload = json.dumps(self.contract, sort_keys=True, allow_nan=False).encode()
        self.manifest = hashlib.sha256(payload).hexdigest()
        factory = partial(_factory, vocab, len(private_vocab), shape, mode_emb, hl_gauss=hl_gauss)
        training = dict(aux234=aux234) if aux234 is not False else {}
        if resume is None:
            self.run = ScratchTraining(factory, seed=seed, manifest=self.manifest,
                                       plan=plan, device=device, **training)
        else:
            from schema14_main import checkpoint_plan
            state = torch.load(resume, map_location="cpu", weights_only=True)
            # Keep the hashed launch contract immutable across scheduled plan changes.
            expected = checkpoint_plan(plan, self.manifest, state["training"]["version"])
            if (state["contract"] != self.contract or state["training"]["seed"] != seed
                    or state["training"]["plan"] != asdict(expected)):
                raise ValueError("Incompatible pipeline contract")
            self.run = ScratchTraining.resume(factory, state["training"],
                                              manifest=self.manifest, device=device, **training)
            if (not self.run.version or set(self.run.streams) != set(range(len(lanes)))
                    or any(stream["last_version"] != max(0, self.run.version - 2)
                           for stream in self.run.streams.values())):
                raise ValueError("Incomplete lane checkpoint")
        self.aux234 = bool(self.run.aux234)
        self.collectors = []
        for i, env in enumerate(() if remote else lanes):
            collector = Collector(env, lane=i, seed=seed + i, vocab=vocab,
                                  private_vocab=private_vocab, manifest=self.manifest,
                                  capture_private=capture_private, aux234=self.aux234)
            if resume is not None:
                collector.restore(self.run.streams[i])
            self.collectors.append(collector)
        self.clean = resume is not None
        self._failed = False

    def _collect(self, behavior, count, on_lane=None):
        if self.remote:
            if self.workers is None:
                raise RuntimeError("Missing worker context")
            return self.workers.collect(behavior, count, on_lane)
        tags = dict(manifest=self.manifest, behavior_version=behavior.version)
        rows, streams, nbytes = [], {}, 0
        for lane, collector in enumerate(self.collectors):
            if on_lane is not None:
                on_lane(lane)
            with publish(collector.collect(count, behavior), **tags) as descriptor:
                batch = read(descriptor, **tags)
                nbytes += descriptor["nbytes"]
            if len(batch) != count or any(r.observation.lane != lane for r in batch):
                raise ValueError("Incorrect lane or collection length")
            rows.extend(batch)
            streams[lane] = collector.checkpoint()
            if self.aux234:
                streams[lane]["aux234"] = collector.take_aux()
        return rows, streams, nbytes

    def step(self, **kwargs):
        return self.run_block(1, **kwargs)[0]

    def run_block(self, generations, *, on_lane=None, guard=None, on_update=None, stop_requested=None, schedule=None):
        """Overlap only within a bounded block. Drain before saving or advancing stage."""
        if self._failed:
            raise RuntimeError("Restore a clean boundary before continuing")
        if type(generations) is not int or generations < 1:
            raise ValueError("Expected a positive number of generations")
        self.clean = False
        self._failed = True
        behavior = FrozenBehavior.from_training(self.collection_dll, self.run)
        count = self.run.plan.schedule(self.run.stage)[0] // self.contract["lanes"]
        results = []

        def timed_collection(public):
            start = time.perf_counter()
            collected = self._collect(public, count, on_lane)
            # Snapshot before the next collection can reset its own counters.
            broker = getattr(self.workers, "broker", None)
            device_stats = dict(broker.stats) if broker is not None else None
            margins = getattr(self.workers, "collection_min_headroom_gib", None)
            stats = dict(public_device=device_stats,
                         collection_min_headroom_gib=dict(margins) if margins else None)
            group_times = getattr(self.workers, "collection_group_times", None)
            if group_times is not None:
                stats["collection_group_times"] = group_times
            return collected, time.perf_counter() - start, stats

        # Desktop runs only one side at a time. update stores the pre-step
        # actor in run.behavior, preserving the same one-generation lag.
        serial = schedule is not None and schedule.desktop
        with ThreadPoolExecutor(max_workers=1) as pool:
            batch, collection_seconds, collection_stats = timed_collection(behavior)
            for i in range(generations):
                rows, streams, nbytes = batch
                episodes = [e for stream in streams.values() for e in stream.pop("episodes", ())]
                counts = [stream.pop("practice_counts", (0, 0)) for stream in streams.values()]
                mode_counts = {}
                if self.contract.get("shape", {}).get("mode_emb"):
                    if hasattr(rows, "mode"):
                        full = int(rows.mode[:len(rows)].sum())
                        full_combat = int((rows.mode[:len(rows)] & ~rows.macro[:len(rows)]).sum())
                    else:
                        full = sum(r.observation.public["mode"] for r in rows)
                        full_combat = sum(r.observation.public["mode"] for r in rows
                                          if not r.observation.public["macro"])
                    if self.remote and len(rows) - full != sum(x[0] for x in counts):
                        raise ValueError("Decision modes disagree with active practice rows")
                    mode_counts = dict(mode_full_rows=full, mode_full_combat_rows=full_combat,
                                       mode_practice_rows=len(rows)-full)
                selection = Counter()
                for stream in streams.values():
                    selection.update(stream.pop("selection_metrics", {}))
                terminal_count = (rows.terminal_count if hasattr(rows, "terminal_count")
                                  else sum(r.terminal for r in rows))
                reduced = False
                if schedule is not None:
                    reduced = schedule.choose(guard())
                    self.workers.active_groups = min(4, self.workers.groups) if reduced else self.workers.groups
                # Decide before prefetch so a graceful stop never discards
                # advanced streams or publishes mismatched sampler state.
                last = i + 1 == generations or (stop_requested is not None and
                       (self.run.version + 1) % 16 == 0 and stop_requested())
                behavior_snapshot = None
                if not last and not serial:
                    # Freeze public t before the learner mutates it. The next batch
                    # will train t+1. No optimizer or value weights go to the DLL.
                    actor = self.run.learner.actor
                    behavior_snapshot = {k: v.detach().to("cpu", copy=True)
                                         for k, v in actor.state_dict().items()}
                    next_version = self.run.version
                    if self.remote:
                        # Build NativeActor panels on the background thread off the learner critical path.
                        def _make_behavior(state=behavior_snapshot, ver=next_version):
                            native = NativeActor(self.collection_dll, actor.trunk, actor.policy, behavior=state)
                            return replace(behavior, actor=native, version=ver)
                        pending = pool.submit(timed_collection, _make_behavior)
                    else:
                        native = NativeActor(self.collection_dll, actor.trunk, actor.policy, behavior=behavior_snapshot)
                        upcoming = replace(behavior, actor=native, version=next_version)
                        pending = pool.submit(timed_collection, upcoming)
                try:
                    started = time.monotonic()
                    options = {}
                    if self.aux234:
                        from schema14_aux_wire import take_targets
                        options["aux_targets"] = take_targets(rows, streams, self.run.behavior_version)
                    elif any("aux234" in stream for stream in streams.values()):
                        raise ValueError("Unexpected auxiliary labels")
                    metrics = self.run.update(rows, guard=guard, behavior_snapshot=behavior_snapshot,
                                              low_memory=reduced, **options)
                    del options
                    if mode_counts:
                        table = self.run.learner.actor.trunk.mode_emb.weight.detach()
                        metrics.update(mode_counts, mode_emb=True,
                                       mode_distance=(table[0] - table[1]).norm().item())
                    if on_update:
                        on_update(dict(metrics, collection_seconds=collection_seconds,
                                       **collection_stats,
                                       episodes=episodes, terminal=terminal_count,
                                       practice_selection=dict(selection), practice_rows=sum(x[0] for x in counts),
                                       practice_rejected=sum(x[1] for x in counts),
                                       update_seconds=time.monotonic()-started,
                                       transport_bytes=nbytes))
                except BaseException:
                    if self.workers:
                        self.workers.cancel.set()
                    raise
                self.run.streams = streams
                results.append(dict(metrics, transport_bytes=nbytes))
                del rows, batch
                if last:
                    break
                if serial:
                    behavior = FrozenBehavior.from_training(self.collection_dll, self.run)
                    batch, collection_seconds, collection_stats = timed_collection(behavior)
                else:
                    batch, collection_seconds, collection_stats = pending.result()
                    del pending
        self.clean = True
        self._failed = False
        return results

    def save(self, path):
        """Publish a complete new boundary without replacing a previous one."""
        if not self.clean:
            raise RuntimeError("No complete collection boundary")
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as out:
                torch.save(dict(contract=self.contract, training=self.run.checkpoint()), out)
                out.flush()
                os.fsync(out.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def fast18b_pipeline(folder, *, lane_count, dll, seed, plan=Plan(), shape=Shape(),
                     device="cpu", capture_private=False, resume=None, groups=0, guard=None,
                     combat_v2=False, desktop=False, device_folder=None, macro_v1=False, mode_emb=False,
                     hl_gauss=False, bf16=False, sequencing=False, aux234=False, curses=False, events=False,
                     calc=False):
    """Explicit private host entry for an approved window. Caller owns resource guards."""
    from schema14_env import Lane, _RUNTIME, _HOST_SHA, _COMBAT_RUNTIME, _COMBAT_SHA
    from schema14_private import build_private_vocab
    from schema14_vocab import build_public_vocab, public_vocab_manifest

    if type(lane_count) is not int or lane_count <= 0 or plan.initial_rows % lane_count:
        raise ValueError("Invalid lane count")
    if device_folder is not None and (not desktop or not combat_v2 or lane_count != 24 or groups != 8
                                      or resume is None or torch.device(device).type != "cuda"):
        raise ValueError("A device actor requires the supervised desktop topology")
    if bf16 and (not groups or not mode_emb or desktop or device_folder is not None):
        raise ValueError("BF16 requires native mode groups")
    if calc and not events:
        raise ValueError("Tactical calculator requires event projection")
    if events and not curses:
        raise ValueError("Event projection requires curse persistence")
    if curses and not (sequencing and aux234):
        raise ValueError("Curse projection requires sequencing and AUX-02")
    if sequencing:
        if not (combat_v2 and macro_v1 and mode_emb and hl_gauss and resume is not None):
            raise ValueError("Sequencing requires a converted mode checkpoint")
        if calc:
            from schema14_calc import vocabulary
        elif events:
            from schema14_events import vocabulary
        elif curses:
            from schema14_curses import vocabulary
        else:
            from schema14_sequencing import vocabulary
        vocab, public_info = vocabulary()
    elif macro_v1:
        if not combat_v2:
            raise ValueError("Macro projection requires combat-v2")
        from schema14_macro import vocabulary
        vocab, public_info = vocabulary()
    else:
        vocab, public_info = build_public_vocab(), public_vocab_manifest()
    runtime, host = (_COMBAT_RUNTIME, _COMBAT_SHA) if combat_v2 else (_RUNTIME, _HOST_SHA)
    private_vocab = build_private_vocab(runtime, combat_v2=combat_v2) if capture_private else ()
    identity = dict(host=host, public=public_info)
    if sequencing:
        if events:
            from schema14_event_bundle import SIGNATURE
        else:
            from schema14_sequence_bundle import SIGNATURE
        from schema14_sequence_lane import SequenceLane
        identity["sequence_bundle"] = SIGNATURE
        lane_factory = partial(SequenceLane.deployed, folder, events=events)
    else:
        lane_factory = partial(Lane.fast18b, folder, **({"combat_v2": True} if combat_v2 else {}))
    if desktop:
        if not groups:
            raise ValueError("Desktop collection needs actor groups")
        lane_factory = partial(lane_factory, desktop=True)
    if groups:
        from schema14_workers import Workers
        p = Pipeline(lane_count, remote=True, dll=dll, vocab=vocab, runtime_id=identity,
                     seed=seed, private_vocab=private_vocab, capture_private=capture_private,
                     plan=plan, shape=shape, device=device, resume=resume, mode_emb=mode_emb,
                     hl_gauss=hl_gauss, bf16=bf16, aux234=aux234)
        try:
            with ExitStack() as stack:
                broker = None
                if device_folder is not None:
                    from schema14_gfx import DeviceActor
                    from schema14_gfx_build import check_deployment
                    from schema14_gfx_queue import Broker
                    device_folder = check_deployment(device_folder)
                    if guard is None or p.run.stage != 1 or os.getenv("STS2_S14_OVERLAP_NATIVE") != "0":
                        raise RuntimeError("Unexpected desktop actor schedule")
                    guard()
                    snapshot = FrozenBehavior.from_training(p.dll, p.run)
                    stream = torch.cuda.Stream(device=p.run.device)
                    actor = DeviceActor(device_folder, snapshot.actor, stream)
                    stack.callback(actor.close)
                    broker = Broker(device_folder, actor)
                    del snapshot
                    guard()
                p.workers = stack.enter_context(Workers(p, lane_factory, groups, guard, desktop=desktop,
                                                        broker=broker))
                yield p
        finally:
            # Drop the worker -> pipeline cycle before the next segment loads.
            p.workers = None
        return
    with ExitStack() as stack:
        lanes = []
        for _ in range(lane_count):
            env = lane_factory()
            stack.callback(env.close)
            lanes.append(env)
        yield Pipeline(lanes, dll=dll, vocab=vocab, runtime_id=identity, seed=seed,
                       private_vocab=private_vocab, capture_private=capture_private,
                       plan=plan, shape=shape, device=device, resume=resume, mode_emb=mode_emb,
                       hl_gauss=hl_gauss, aux234=aux234)
