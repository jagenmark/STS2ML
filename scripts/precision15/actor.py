"""Interleaved native actor replay. No simulation, policy sampling or optimizer steps."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
import threading
from time import perf_counter

from common import PIN, check_window, decisions, digest, fidelity, guard, model, np, save
from schema15.coverage_gate import CORPUS
from schema15.export import export_actor
from schema15.native_actor import NativeActor, Prepared, _library

SCOPES = {"bf16": (0, 0), "fc1": (1, 1), "ffn": (3, 1), "attention": (12, 1),
          "trunk": (15, 1), "all": (31, 1), "symmetric": (31, 0)}


def actors(folder, m, scopes):
    lib = folder / "native/int8.dll"
    if digest(lib) != json.loads((folder / "native/build.json").read_bytes())["dll"]:
        raise ValueError("Build hash changed")
    dll = _library(lib)
    dll.probe_config.argtypes = [C.c_int, C.c_int]
    data = export_actor(m.actor, bf16=True)
    if hashlib.sha256(data).hexdigest() != "d69ad6aaa0fcb8fcfe35d4c61f0f9bfa36c12c5ccb20861c334830e107282e54":
        raise ValueError("Unexpected BF16 actor")
    result = {}
    for key in scopes:
        if not dll.probe_config(*SCOPES.get(key, (0, 0))):
            raise RuntimeError("INT8 VNNI unavailable")
        result[key] = NativeActor(data, path=None if key == "bf16" else lib)
    return result


def compare(models, batch):
    expected = models["bf16"].bind(batch).run()
    macro = np.array([bool(r.input.macro) for r in batch.rows])

    def logits(result):
        if not np.array_equal(expected.legal, result.legal):
            raise ValueError("Action mask changed")
        if not np.isfinite(result.logits[result.legal]).all():
            raise ValueError("Invalid policy")
        return np.where(result.legal, result.logits, -np.inf)

    ref = logits(expected)
    scores = {}
    for name, actor in models.items():
        test = logits(actor.bind(batch).run())
        if name == "control":
            np.testing.assert_array_equal(test, ref)
        if name not in ("control", "bf16") and np.array_equal(test, ref):
            raise ValueError(f"No quantization effect for {name}")
        scores[name] = fidelity(ref, test, macro)
        print(name, scores[name]["all"], flush=True)
    return scores


def time_actors(models, batch, workers, rounds=8):
    """One invocation per independent worker, each with a rotated copy of the input order."""
    ready = threading.Barrier(workers + 1, timeout=60)
    done = threading.Barrier(workers + 1, timeout=60)
    order = []
    rng = random.Random(1802)
    for i in range(rounds + 1):
        keys = list(models)
        rng.shuffle(keys)
        order.extend((i, k) for k in keys)
    times = {key: [] for key in models}

    def lane(index):
        j = index * len(batch.rows) // workers
        seq = Prepared(batch.rows[j:] + batch.rows[:j])
        bound = {key: a.bind(seq) for key, a in models.items()}
        for _, name in order:
            ready.wait()
            bound[name].run()
            done.wait()

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(lane, i) for i in range(workers)]
        for i, key in order:
            check_window()
            start = perf_counter()
            ready.wait()
            done.wait()
            elapsed = perf_counter() - start
            if i:
                times[key].append(elapsed)
        for f in futures:
            f.result()
    result = {}
    for key, sec in times.items():
        ratios = np.array(times["bf16"]) / sec
        result[key] = dict(seconds=sec, menus_per_s=workers*len(batch.rows)/median(sec),
                           paired_speedup=median(ratios), faster_rounds=int((ratios > 1).sum()))
        print(workers, key, round(result[key]["menus_per_s"]), round(median(ratios), 3),
              flush=True)
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    smoke = "--smoke" in sys.argv
    guard() if smoke else check_window()
    rows = decisions()
    batch = Prepared(rows[:5] if smoke else rows)
    models = actors(path, model(), ["control", *SCOPES])
    summary = dict(checkpoint=PIN, corpus=CORPUS, native=digest(path/"native/int8.dll"),
                   mean_board=np.mean([r.input.board for r in batch.rows]),
                   mean_menu=np.mean([r.input.menu for r in batch.rows]),
                   fidelity=compare(models, batch))
    if not smoke:
        save(path / "fidelity.json", summary)
        del models["control"]
        for n in (1, 8):
            save(path / f"timing-{n}.json", time_actors(models, batch, n))
