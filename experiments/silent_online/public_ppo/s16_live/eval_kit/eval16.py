"""Private CPU milestone bridge. Caller owns exclusive lock, parity pin and process limits."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import panel16 as panel
from panel16 import dashboard_panel, due, next_milestone, need


def guard(root):
    from schema15.trace import guard as headroom
    headroom()
    if (root / "STOP").exists():
        raise InterruptedError("S16 evaluation stopped")


def setup(root):
    import torch
    need(not torch.version.hip and not torch.version.cuda, "CPU torch required")
    torch.set_num_threads(1)
    guard(root)
    from schema16 import checkpoint
    need(checkpoint.m._offline(root) == root, "Unexpected root")
    # Original milestone prepends public_ppo to sys.path at import.
    before = sys.path[:]
    try:
        import schema15_eval_milestone as stats
        import schema15_crossover as cross
    finally:
        sys.path[:] = before
    for module in (stats, cross):
        need(Path(module.__file__).resolve() == Path.cwd()/"scripts"/(module.__name__+".py"),
             "Unexpected reporting module")
    return stats, cross


def pinned(train, version, runtime, receipt):
    from schema16 import checkpoint
    need(checkpoint._directory(train) == train
         and checkpoint._latest(train, receipt) == version, "Not latest S16 milestone")
    ck, meta = checkpoint._files(train, version, receipt)
    need(meta["schema"] == 16 and meta["format"] == checkpoint.VERSION
         and meta["runtime"] == runtime.identity(), "Wrong S16 runtime")
    return ck, meta


def actor_bytes(restored):
    import torch
    from schema16 import inference, learner, migration, model, native
    raw = restored.learner
    blobs = {"raw": learner.snapshot(raw)}
    for arm, state in (("ema5m", raw.ema5m), ("ema", restored.ema)):
        weights = {k.removeprefix("actor."): t for k,t in state.items() if k.startswith("actor.")}
        need(set(model.NEW) <= weights.keys(), "Missing EMA adapters")
        with torch.device("meta"):
            actor = model.Actor(migration.SHAPE, bf16=True)
        actor.load_state_dict(weights, strict=True, assign=True)
        blobs[arm] = inference.export_actor(actor)
    for arm, source in (("raw", raw.model.state_dict()), ("ema5m", raw.ema5m), ("ema", restored.ema)):
        # Compare ABI2 suffixes directly against each original tensor, including exact zeros.
        data = blobs[arm]
        size = native.HEADER.unpack_from(data)[5]
        ctx = source["actor.s16.context"].detach().t().contiguous().numpy().tobytes()
        actions = source["actor.s16.action"].detach().contiguous().numpy().tobytes()
        need(data[:native.HEADER.size] == native.header(size)
             and data[native.HEADER.size+size:-32] == ctx + actions
             and data[-32:] == sha256(data[:-32]).digest(), "Adapter export drift")
    return blobs


def prepare(root, version, runtime, receipt, parity):
    need(due(version, {"milestones":{}}), "Off-grid checkpoint")
    panel.safe(root)
    stats, cross = setup(root)
    from schema16 import checkpoint, migration, native_qualification as q
    train = panel.safe(root/"train")
    ck, meta = pinned(train, version, runtime, receipt)
    path, pin = parity if parity is not None else (
        os.environ["S16_EVAL_PARITY"], os.environ["S16_EVAL_PARITY_DIGEST"])
    q.verify(json.loads(Path(path).read_bytes()), runtime.library, migration.SHAPE, expected_sha256=pin)
    seeds = (stats.REPO/"artifacts/s15-distill-eval10-20261223/comparison.json").read_bytes()
    need(sha256(seeds).hexdigest() == panel.SEED_PIN
         and json.loads(seeds)["seeds"] == list(panel.SEEDS), "Block 1 changed")
    restored = checkpoint.restore(train, runtime, expected_receipt=receipt, device="cpu")
    checkpoint.reopen(restored)
    need(restored.contract == meta and restored.learner.version == version, "Restore mismatch")
    blobs = actor_bytes(restored)
    identity = dict(version=version, checkpoint=panel.read(ck.with_suffix(".json"))["sha256"],
                    receipt=receipt, execution=meta["execution"], runtime=meta["runtime"],
                    qualification=pin, seeds=panel.SEED_PIN, policy="s16.abi2.bf16.greedy.v1",
                    actors={k:sha256(data).hexdigest() for k,data in blobs.items()},
                    code=source_identity(stats, cross))
    identity["panel"] = sha256(panel.encode(identity)).hexdigest()
    guard(root)
    return stats, ck, identity, blobs


def source_identity(stats, cross):
    return {path.name:panel.digest(path) for path in
            map(Path, (__file__, panel.__file__, stats.__file__, cross.__file__))}


class Session:
    def __init__(self, resources, root, runtime):
        from schema15 import overlap_collect as oc
        from schema16 import bridge, exact_search, forest, public_codec, reward_capture
        self.root = root
        folder = Path(resources.enter_context(tempfile.TemporaryDirectory(dir=root)))
        delta, reader = resources.enter_context(reward_capture.isolated_trace())
        launch = oc._launch
        def private_launch(*a, **kw):
            argv, env = launch(*a, **kw)
            need(reward_capture.ENV not in env, "Inherited reward channel")
            return argv, {**env, **delta}
        binary = runtime.bundle/"host"/oc.bundle.seq.bundle.BINARY
        need(binary.resolve(strict=True) == binary, "Unexpected host path")
        self.encoder = forest.require_extension()
        module = public_codec.load()
        need(module is not None, "Missing public codec")
        facts = oc.Facts(search=exact_search.Search(self.encoder, module))
        with patch.object(oc, "_launch", private_launch):
            host = oc.host(folder, binary)
        try:
            self.env = bridge.make_lane(host, reader=reader, fresh=True, mode=1,
                                        facts=facts, audit=True)
        except BaseException:
            host.close()
            raise
        resources.callback(self.env.close)

    def start(self, seed, index, evaluate):
        from schema16.collector import CollectorRows
        need(evaluate is True and seed == panel.SEEDS[index], "Wrong start")
        self.env.public_cache = CollectorRows(self.encoder.fast_encode)
        return self.env.reset(seed)

    def step(self, action):
        return self.env.step(action)


class Scores:
    """Only unwrap the base for inherited telemetry. The ABI sees the entire Decision."""
    def __init__(self, session, actor):
        self.session = session
        self.actor = actor
        self.counts = Counter()

    def predict(self, decisions):
        import numpy as np
        base, = decisions
        d = self.session.env.public_decision
        need(d.base is base and d.validate() is d, "Stale public row")
        result = self.actor.predict([d])
        expected = (1, len(base.menu))
        p = result.probabilities
        need(result.legal.dtype == np.bool_ and result.legal.shape == result.logits.shape == p.shape == expected
             and result.legal.all() and np.isfinite(result.logits).all()
             and np.isfinite(p).all() and (p >= 0).all() and np.isclose(p.sum(), 1, atol=1e-6),
             "Invalid S16 distribution")
        self.counts["macro" if base.macro else "combat"] += 1
        return result

    def select(self, state, base, logits, index):
        from schema16 import offline
        env = self.session.env
        view, decision = env.student.lane.last
        need(decision is env.public_decision and decision.base is base, "Public decision changed")
        chosen, receipt = offline.evaluate(view, decision, logits, grouped=False)
        need(receipt is None and chosen == index, "Greedy drift")
        return chosen


def initialize(root, runtime, identity, blobs):
    global worker
    stats, cross = setup(root)
    from schema16 import native
    need(runtime.identity() == identity["runtime"] and source_identity(stats,cross) == identity["code"],
         "Worker environment changed")
    actors = {}
    for key in panel.KEYS:
        need(sha256(blobs[key]).hexdigest() == identity["actors"][key], "Changed actor bytes")
        actor = native.NativeActor(blobs[key], runtime.library)
        need(actor.bf16 and actor.shape == (4,256,768), "Wrong actor geometry")
        actors[key] = actor
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    worker = (root, runtime, stats, cross, actors, stack, [])


def play(job):
    root, runtime, stats, cross, actors, stack, sessions = worker
    seed, i, arm = job
    class Trace(cross.Trace):
        def observe(self, frame):
            env = self.dual.env
            need(frame is env.frame and not frame.done, "Stale evaluation frame")
            if frame.steps % 128 == 0:
                guard(root)
            self.state = frame.state
            self.d = env.public_decision.base
            return None, None, self.d
    for attempt in range(3):
        guard(root)
        try:
            if not sessions:
                sessions.append(Session(stack, root, runtime))
            trace = Trace(sessions[0])
            scores = Scores(sessions[0], actors[arm])
            row = stats.run_game(trace, scores, seed, i, selector=scores.select)
            return dict(row, seed=seed, fights=trace.fights, last=trace.last, choices=trace.choices,
                        routed=dict(scores.counts), retries=attempt)
        except TimeoutError:
            sessions.clear()
            stack.close()
    raise TimeoutError("Three timeouts on same Block 1 job")


def complete(root, version, workers, runtime, identity, blobs):
    folder = root/f"paired-v{version}"
    folder.mkdir(exist_ok=True)
    panel.safe(folder)
    jobs = panel.jobs(folder)
    missing = []
    for job, path in jobs.items():
        if path.exists():
            panel.check_game(job, panel.read(path), identity)
        else:
            missing.append(job)
    if not missing:
        return
    need(not any((root/name).exists() for name in (f"eval-v{version}.json",f"eval_v{version}_192.json")),
         "Missing games behind published evaluation")
    guard(root)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=initialize,
                             initargs=(root, runtime, identity, blobs)) as pool:
        # Keep at most one wave outstanding if a stop or resource failure occurs.
        for start in range(0, len(missing), workers):
            guard(root)
            wave = missing[start:start+workers]
            for job, row in zip(wave, pool.map(play, wave), strict=True):
                guard(root)
                panel.publish(jobs[job], panel.seal(job, row, identity))
            print(f"v{version} Block 1 games {len(jobs)-len(missing)+start+len(wave)}/{len(jobs)}",
                  flush=True)


def _run(root, version, workers, expected_receipt, runtime, parity):
    root = Path(root).absolute()
    start = perf_counter()
    stats, ck, identity, blobs = prepare(root, version, runtime, expected_receipt, parity)
    if workers is not None:
        complete(root, version, workers, runtime, identity, blobs)
    del blobs
    guard(root)
    report, compact = panel.reports(root, version, ck, identity, stats)
    need(pinned(root/"train", version, runtime, expected_receipt)[0] == ck, "Publication changed")
    guard(root)
    if workers is not None:
        panel.finish(root, version, report, compact, seconds=perf_counter()-start)
    return panel.verify_reports(root, version, report, compact)


def evaluate(root, version, workers=6, *, expected_receipt, runtime, parity=None):
    need(type(workers) is int and 1 <= workers <= 6, "Expected 1..6 CPU workers")
    return _run(root, version, workers, expected_receipt, runtime, parity)


def readback(root, version, *, expected_receipt, runtime, parity=None):
    return _run(root, version, None, expected_receipt, runtime, parity)
