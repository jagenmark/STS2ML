"""Exclusive CPU milestone handoff, called in STS2ML. Owner holds the lease and run lock.

The caller supplies cumulative heartbeat setters, never deltas. Only accept the
return value after final readback. A full set of progress counts is not admission.
No training imports here. Use the same frozen eval1229m and karta16 import paths
in the parent and Windows spawn children. No concurrent evaluator in this process.
"""
from concurrent.futures import wait
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import detail16 as detail
import eval16 as ev
import notes16
import panel16 as p
import reader16
from panel16 import need

_EXCLUSIVE = Lock()


def _initialize(cancel, *args):
    original = ev.guard

    def checked(root):
        if cancel.is_set():
            raise InterruptedError("Parent cancelled evaluation")
        original(root)

    # Dedicated spawned workers live only for this one pool.
    ev.guard = checked
    ev.initialize(*args)


def _wave(pool, jobs, check):
    futures = [pool.submit(ev.play, job) for job in jobs]
    try:
        for future in futures:
            while not future.done():
                check()
                wait([future], timeout=1.0)
            check()
            yield future.result()
    finally:
        for future in futures:
            future.cancel()


def _complete(root, version, workers, runtime, identity, blobs, *, check, notify):
    """Same bounded waves as eval16.complete with cooperative stop and disk readback."""
    folder = root/f"paired-v{version}"
    folder.mkdir(exist_ok=True)
    jobs = p.jobs(p.safe(folder))
    need(len(jobs) == 576, "Unexpected panel")
    seen, missing = set(), []

    def accept(job):
        need(job not in seen, "Duplicate game")
        p.check_game(job,p.read(jobs[job]),identity)
        seen.add(job)

    for i, (job,path) in enumerate(jobs.items()):
        if i % 16 == 0:
            check()
        if path.exists():
            accept(job)
        else:
            missing.append(job)
    need(not missing or not any((root/name).exists() for name in
         (f"eval-v{version}.json",f"eval_v{version}_192.json")), "Incomplete published panel")
    if seen:
        notify(panel=len(seen))
    if not missing:
        return
    check()
    ctx = ev.mp.get_context("spawn")
    cancel = ctx.Event()
    with ev.ProcessPoolExecutor(workers,mp_context=ctx,initializer=_initialize,
                                initargs=(cancel,root,runtime,identity,blobs)) as pool:
        try:
            for start in range(0,len(missing),workers):
                check()
                wave = missing[start:start+workers]
                for job,row in zip(wave,_wave(pool,wave,check),strict=True):
                    check()
                    p.publish(jobs[job],p.seal(job,row,identity))
                    accept(job)
                    notify(panel=len(seen))
        finally:
            # Signal before executor shutdown waits for active jobs. The original
            # worker checks its guard at game start and every 128 host steps.
            cancel.set()
    need(seen == set(jobs), "Incomplete panel")


class _Samples(list):
    """First iteration is score's reduction. Later statistics passes are read-only."""
    def __init__(self, samples, done):
        super().__init__(samples)
        self.done = done
        self.completed = 0

    def __iter__(self):
        if self.completed == len(self):
            yield from super().__iter__()
            return
        need(self.completed == 0, "Inventory iteration restarted")
        for sample in super().__iter__():
            yield sample
            # Only reached when score asks for the NEXT sample, after its baseline,
            # all applicable finite deltas and item filtering succeeded.
            self.completed += 1
            self.done(self.completed)


def _score(original, inventory, infer, check, item_name, done):
    samples = _Samples(inventory.samples,done)
    view = SimpleNamespace(items=inventory.items,counts=inventory.counts,samples=samples)
    result = original(view,infer,check,item_name)
    need(samples.completed == len(samples) == result["macro_sample"]["count"],
         "Incomplete inventory scoring")
    return result


def _arm(root, report, key, runtime, receipt, full, check, progress, notify, pin):
    v = report["version"]
    folder = root/"ema-eval"/f"s16-v{v}-{key}-block1"
    paired, score = detail.paired, full.inventory.score
    hashes = []
    field = "karta_raw" if key == "raw" else "karta_ema"

    def validated(base, current, arm, i, row):
        paired(base,current,arm,i,row)
        need(base == root and current is report and arm == key and i == len(hashes),
             "Unexpected detailed order")
        seed = p.SEEDS[i]
        game = folder/"games"/(seed+".json")
        if not game.exists():
            # Fresh play calls paired before publishing, then again after restore.
            return
        check()
        route = folder/"routes"/(seed+".json")
        cache, payload = detail.read(game), detail.read(route)
        identity = cache["identity"]
        need(cache.pop("checksum") == full.checksum(cache)
             and identity["weights"] == key and identity["receipt"] == receipt
             and identity["panel_sha256"] == pin and identity["sha256"] == report["checkpoint"]
             and identity["actor_sha256"] == report["s16"]["actors"][key]
             and payload["seed"] == seed and payload["checkpoint"] == folder.name
             and p.encode(payload["receipt"]) == p.encode(row)
             and type(row["step_limit"]) is bool and cache["route"] == p.digest(route),
             "Invalid published detailed game")
        hashes.append([p.digest(game),cache["route"]])
        notify(**{field:len(hashes)})

    def done(n):
        check()
        need(len(hashes) == 192, "Premature inventory scoring")
        callback = getattr(progress,"inventory",None)
        if callback is not None:
            callback(key,n)

    def scoring(*args):
        return _score(score,*args,done=done)

    check()
    with patch.object(detail,"paired",validated), patch.object(full.inventory,"score",scoring):
        path, summary_pin = detail.arm(root,report,key,runtime,receipt,full)
    need(path == folder and len(hashes) == 192, "Incomplete Karta arm")
    return folder,summary_pin,sha256(p.encode(hashes)).hexdigest()


def _admit(root, report, receipt, pin, exports, check):
    need(tuple(exports) == detail.arms(report), "Missing or unexpected detailed arm")
    result = {}
    for key,(folder,summary_pin,files_pin) in exports.items():
        check()
        ident = f"s16-v{report['version']}-{key}-block1"
        spec = dict(root=str(root),receipt=receipt,report=pin,summary=summary_pin)
        actual, rows = notes16.routes(ident,spec)
        expected = notes16.verified(actual/"summary.json",summary_pin)
        need(actual == folder and expected["files_sha256"] == files_pin
             and p.encode(rows) == p.encode(detail.read(actual/"receipts.json")),
             "Changed detailed publication")
        result[key] = summary_pin
    check()
    need(p.digest(root/f"eval-v{report['version']}.json") == pin, "Changed panel")
    return dict(eval_sha256=pin,karta=result,report=report)


def evaluate(root, version, *, runtime, expected_receipt, parity, guard, progress, workers=6):
    """progress(panel=..., karta_ema=..., karta_raw=...), optional progress.inventory(key,n)."""
    need(_EXCLUSIVE.acquire(blocking=False), "Concurrent evaluation")
    try:
        return _evaluate(Path(root).absolute(),version,runtime,expected_receipt,parity,
                         guard,progress,workers)
    finally:
        _EXCLUSIVE.release()


def _evaluate(root,v,runtime,receipt,parity,guard,progress,workers):
    need(p.due(v,dict(milestones={})) and v >= 8192, "Not a recurring S16 milestone")
    need(type(workers) is int and 1 <= workers <= 6, "Invalid worker count")
    original = ev.guard
    counts = dict(panel=0,karta_ema=0,karta_raw=0)

    def check():
        guard()
        original(root)

    def bound(path):
        need(path == root, "Unexpected evaluation root")
        check()

    def notify(**change):
        check()
        for k,n in change.items():
            need(counts[k] < n <= (576 if k == "panel" else 192), "Repeated progress")
            counts[k] = n
        progress(**counts)

    def complete(*args):
        _complete(*args,check=check,notify=notify)

    kw = dict(runtime=runtime,expected_receipt=receipt,parity=parity)
    check()
    with patch.object(ev,"guard",bound):
        with patch.object(ev,"complete",complete):
            report = ev.evaluate(root,v,workers,**kw)
        need(counts["panel"] == 576 and report["version"] == v
             and report["s16"]["receipt"] == receipt, "Wrong standard publication")
        path = root/f"eval-v{v}.json"
        pin = p.digest(p.safe(path))
        need(p.encode(ev.readback(root,v,**kw)) == p.encode(report), "Panel readback mismatch")
        # Validate the supervisor's actual milestone fields without writing state.
        state = dict(milestones={},best_raw=None,best_ema5m=None,best_ema=None)
        proposal = reader16.milestone(state,root,report,evaluated_at=None)
        need(proposal["milestones"][f"v{v}"]["report_sha256"] == pin, "Wrong report digest")
        full = detail.reducers()
        with full.torch.no_grad():
            exports = {key:_arm(root,report,key,runtime,receipt,full,check,progress,notify,pin)
                       for key in detail.arms(report)}
        need(counts == dict(panel=576,karta_ema=192,karta_raw=192), "Incomplete evaluation")
        check()
        need(p.encode(ev.readback(root,v,**kw)) == p.encode(report), "Final panel drift")
        answer = _admit(root,report,receipt,pin,exports,check)
        ev.pinned(root/"train",v,runtime,receipt)
        check()
        return answer
