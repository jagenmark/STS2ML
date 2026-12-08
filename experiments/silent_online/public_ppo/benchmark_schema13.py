"""Quick paired OpenBLAS actor benchmark on frozen rows, including six independent processes."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing as mp
import pickle
from time import perf_counter

import settings
import numpy as np
import psutil

import schema12_model as m12
import schema12_native as n12
import schema13_model as m13
import schema13_native as n13
from schema10_features import ADDRESS
from schema13_features import RECORD, ROLE_IDS, decode, record


ARCHIVE = settings.REPO / "artifacts/public-ppo-schema12-v114-main/unblock-v9345"
PAIR = settings.REPO / "artifacts/public-ppo-schema13-fp32/v000.npz"


def initialize(barrier):
    global sync
    sync = barrier


def subset_menu(rows):
    """Expand ten bound single-card choices from a frozen macro prompt into its power set."""
    for board, docs, *_ in rows:
        if board[0] or decode(board)[3]["ids"][0, 0] != ROLE_IDS["phase/card_select"]:
            continue
        singles = [doc for doc in docs if len(doc) == ADDRESS.size + 2 * RECORD.size
                   and int.from_bytes(doc[4:6], "little") == ROLE_IDS["action/select_cards"]]
        if len(singles) >= 10:
            break
    else:
        raise ValueError("Frozen capture lacks a ten-card macro selection")
    unlinked = ADDRESS.pack(-1, -1)
    choices = [unlinked + record("action/skip_select", {}), *singles[:10]]
    children = [doc[-RECORD.size:] for doc in singles[:10]]
    for size in range(2, 11):
        root = unlinked + record("action/select_cards", {"count": size})
        choices.extend(root + b"".join(group) for group in combinations(children, size))
    return board, choices, -0.015 * np.arange(len(choices), dtype=np.float32)


def worker(index, lanes, count):
    with (ARCHIVE / "observations.pkl").open("rb") as stream:
        all_rows = [r for group in pickle.load(stream) for r in group]
    config = (256, 8, 4)
    engines = {}
    for schema, model, native, path in ((12, m12, n12, ARCHIVE / "v9345.migrated.npz"), (13, m13, n13, PAIR)):
        with np.load(path) as archive:
            w = model.load_weights(archive)
            shadow = model.load_weights(archive, ema=True)
        if schema == 13:
            rng = np.random.default_rng(411)
            w["ctx_skip"] = rng.normal(0, 0.0005, w["ctx_skip"].shape).astype(np.float32)
            w["deck_out"] = rng.normal(0, 0.1, m13.RANK).astype(np.float32)
        dll = native.library()
        target = getattr(dll, f"schema{schema}_blas_config")().decode()
        if schema == 13 and target != engines[12][3]:
            raise RuntimeError("Benchmark requires identical BLAS targets")
        expected = model.actor_shapes(256, 4)
        workspace = native.NativeForward(dll, config, expected)
        workspace.bind(shadow, expected)
        workspace(all_rows[:lanes], with_value=True, all_values=True, borrow=True)
        engines[schema] = workspace, w, expected, target
    order = np.random.default_rng(411 + index).permutation(len(all_rows))[:count]
    sequence = [all_rows[i] for i in order]
    batches = [sequence[start:start + lanes] for start in range(0, count, lanes)]
    phases = {i: k.removeprefix("phase/") for k, i in ROLE_IDS.items() if k.startswith("phase/")}
    def phase(row):
        return phases[int(decode(row[0])[3]["ids"][0, 0])]
    labels = [tuple(sorted(set(map(phase, batch)))) for batch in batches]
    big = subset_menu(all_rows)
    trials = []
    for schema in (12, 13, 13, 12):
        workspace, w, expected, _ = engines[schema]
        begin = perf_counter()
        workspace.bind(w, expected)
        refresh_ms = 1000 * (perf_counter() - begin)
        for batch in batches[:4]:
            workspace(batch, with_value=True, all_values=True, borrow=True)
        sync.wait(timeout=30)
        times = []
        start = perf_counter()
        for batch in batches:
            before = perf_counter()
            workspace(batch, with_value=True, all_values=True, borrow=True)
            times.append(1000 * (perf_counter() - before))
        end = perf_counter()
        # Separate the large-menu tail from representative throughput.
        before = perf_counter()
        workspace([big] * lanes, with_value=True, all_values=True, borrow=True)
        large_ms = 1000 * (perf_counter() - before)
        trials.append((schema, start, end, times, refresh_ms, large_ms))
    return labels, trials, target


def benchmark(actors, lanes, count):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(actors)
    with ProcessPoolExecutor(actors, mp_context=ctx, initializer=initialize, initargs=(barrier,)) as pool:
        futures = [pool.submit(worker, i, lanes, count) for i in range(actors)]
        results = [f.result() for f in futures]
    summary = {}
    for schema in (12, 13):
        elapsed = 0
        latency = defaultdict(list)
        for trial in ((0, 3) if schema == 12 else (1, 2)):
            starts, ends = [], []
            for labels, trials, target in results:
                _, start, end, times, refresh, large = trials[trial]
                starts.append(start)
                ends.append(end)
                latency["large_1024"].append(large)
                latency["weight_refresh"].append(refresh)
                latency["all"].extend(times)
                for phases, ms in zip(labels, times, strict=True):
                    for phase in phases:
                        latency[phase].append(ms)
            elapsed += max(ends) - min(starts)
        summary[schema] = dict(decisions_per_second=2 * actors * count / elapsed,
                               latency_ms_p50_p95={k: np.percentile(v, [50, 95]).tolist() for k, v in latency.items()})
    return dict(actors=actors, occupied_lanes=lanes, decisions_per_engine=2 * count * actors,
                relative=summary[13]["decisions_per_second"] / summary[12]["decisions_per_second"],
                blas=target, engines=summary)


if __name__ == "__main__":
    start = perf_counter()
    reports = [benchmark(actors, lanes, 512) for actors, lanes in ((1, 1), (1, 4), (6, 4))]
    print(json.dumps(dict(seconds=perf_counter() - start, affinity=psutil.Process().cpu_affinity(), runs=reports)))
