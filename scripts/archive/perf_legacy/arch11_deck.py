"""Isolate public deck-token replacement and a value-only one-query read."""

import argparse
import ctypes as C
import json
from pathlib import Path
import time

import arch11_cost as cost
import arch11_heads as heads
import arch11_native as native

MODELS = ("small", "silent")
LAYOUTS = ("pooled", "deck_macro", "deck_all")


def replace_deck(row):
    """Replace the deck root and its one attention summary. Do not copy any card twice."""
    from schema10_features import ADDRESS, HEADER
    from schema13_features import ROLE_IDS, decode

    domain, sizes, history, records = decode(row[0])
    start, found = 0, []
    for j, size in enumerate(sizes):
        if records["ids"][start, 0] == ROLE_IDS["deck"]:
            found.append((j, start, int(size) - 1))
        start += int(size)
    if len(found) != 1:
        raise ValueError("Expected one deck")
    j, start, n = found[0]
    end = start + n + 1
    cards = records[start + 1:end]
    if (n < 1 or j + 1 >= len(sizes) or sizes[j+1] != 1
            or records["ids"][end, 0] != ROLE_IDS["pile_attention"]
            or not (cards["ids"][:, 0] == ROLE_IDS["deck_card"]).all()):
        raise ValueError("Unsupported deck representation")
    # This particular archive references only earlier roots. Never silently remap.
    if any(k >= j for v in row[1] for k in ADDRESS.unpack_from(v)):
        raise ValueError("An action address would change")
    header = HEADER.pack(domain, len(sizes) + n - 2, len(history))
    groups = sizes[:j].tobytes() + b"\x01\x00" * n + sizes[j+2:].tobytes()
    board = records[:start].tobytes() + cards.tobytes() + records[end+1:].tobytes()
    raw = header + groups + history.tobytes() + board
    return (raw, *row[1:]), cards


def validate(before, after, deck):
    from schema13_features import ROLE_IDS, decode
    d, g, h, b = decode(before[0])
    e, sizes, past, exposed = decode(after[0])
    i, j = 0, 0
    while b["ids"][i, 0] != ROLE_IDS["deck"]:
        i += int(g[j])
        j += 1
    n = len(deck)
    if (e != d or past.tobytes() != h.tobytes() or sizes[:j].tolist() != g[:j].tolist()
            or sizes[j:j+n].tolist() != [1] * n or sizes[j+n:].tolist() != g[j+2:].tolist()
            or b[:i].tobytes() != exposed[:i].tobytes() or b[i+n+2:].tobytes() != exposed[i+n:].tobytes()
            or b[i+1:i+1+n].tobytes() != exposed[i:i+n].tobytes()
            or before[1] is not after[1] or before[2] is not after[2]):
        raise ValueError("Unexpected change outside the deck")


def layouts(rows):
    all_rows, macro, decks, times = [], [], [], []
    for r in rows:
        t = time.perf_counter_ns()
        new, cards = replace_deck(r)
        times.append((time.perf_counter_ns() - t) / 1000)
        validate(r, new, cards)
        all_rows.append(new)
        macro.append(r if r[0][0] else new)
        decks.append(cards)
    return dict(pooled=rows, deck_macro=macro, deck_all=all_rows), decks, cost.stats(times)


def value_read(lib, spec, rows, decks, guard):
    import numpy as np
    from schema13_model import normalize

    plan = cost.batches(rows, True)
    weights, _ = spec.make_weights(cost.SEED)
    ctx = heads.extract(weights, plan, spec.heads, guard)[2]
    cards = np.concatenate(decks)
    a, b = cards["ids"].T
    # Public vectors available in the pooler, before summary reduction.
    embedded = np.tanh(weights["role"][a] + weights["identity"][b] + cards["fields"] @ weights["fields"])
    rng = np.random.default_rng(cost.SEED + 129)
    wq, wkv, wo = [rng.standard_normal((m, n), dtype=np.float32) / np.float32(m ** .5)
                   for m, n in [(512, 32), (256, 64), (32, 256)]]
    x = np.concatenate((ctx, rng.standard_normal(ctx.shape, dtype=np.float32)), 1)
    kv = normalize(embedded) @ wkv
    offsets = np.cumsum([0, *map(len, decks)], dtype=np.int32)
    sizes = np.asarray(list(map(len, plan)), np.int32)
    result = np.empty_like(ctx)
    matrices = (sizes, offsets, x, embedded, kv, wq, wkv, wo, result)
    if (any(not z.flags.c_contiguous for z in matrices) or ctx.shape != (512, 256)
            or any(z.dtype != np.float32 for z in matrices[2:])):
        raise ValueError("Invalid read arrays")
    ptrs = [z.ctypes.data for z in matrices]
    read = lib.arch11_read
    read.argtypes = [C.c_int] * 4 + [C.c_void_p] * len(ptrs)
    read.restype = C.c_int

    def execute(cached):
        if not read(len(plan), len(rows), len(cards), int(cached), *ptrs):
            raise ValueError("Invalid cross-attention plan")

    q = x @ wq
    expected = []
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        block = kv[start:end]
        scores = block[:, :32] @ q[i] / np.float32(32**.5)
        gates = np.exp(scores - scores.max())
        expected.append((gates / gates.sum()) @ block[:, 32:])
    expected = np.stack(expected) @ wo
    errors = []
    for cached in (False, True):
        execute(cached)
        errors.append(float(np.max(np.abs(result - expected))))
    if not np.isfinite(errors).all() or max(errors) >= 1e-5:
        raise ValueError(f"Value read mismatch {errors}")
    before = result.copy()
    x[:, 256:] *= -1
    execute(True)
    change = float(np.max(np.abs(result - before)))
    if change < 1e-4 or not np.array_equal(ctx, x[:, :256]):
        raise ValueError("Synthetic private channel check failed")
    x[:, 256:] *= -1
    timing = heads.measure(dict(fresh=lambda: execute(False), precomputed=lambda: execute(True)), guard)
    return dict(timing=timing, max_error=max(errors), synthetic_change=change,
                parameters=wq.size + wkv.size + wo.size, deck_kv_bytes=len(cards)*64*4)


def run(folder, mode, selection, mixed):
    import psutil

    start = time.time()
    samples = []

    def guard():
        s = native.guard()
        if samples and s[0] != samples[0][0]:
            raise RuntimeError("Training segment changed")
        samples.append(s)

    guard()
    rows = cost.frozen_rows()
    variants, decks, pack = layouts(rows)
    info = {k: cost.layout_info(v)[0] for k, v in variants.items()}
    result = dict(info=info, deck_lengths=cost.stats(list(map(len, decks))), reframe_us=pack)
    guard()
    if mode == "check":
        spec = cost.SHAPES[selection]
        actor = spec.actor(cost.library(spec, folder), cost.SEED)
        result["parity"] = cost.check(actor, variants["deck_all"], guard)
    elif mode == "value":
        lib, digest = heads.build()
        result["read"] = value_read(lib, cost.SHAPES[selection], rows, decks, guard)
        result["library"] = digest
    else:
        actors, plans = {}, {}
        for key in ("s13", *MODELS):
            if key != "s13":
                ok = json.loads((folder / f"deck-check-{key}.json").read_text())
                if ok["parity"]["rows"] != 512:
                    raise ValueError("Deck parity incomplete")
            spec = cost.SHAPES[key]
            lib = cost.library(spec, folder)
            for layout in (("pooled",) if key == "s13" else LAYOUTS):
                guard()
                name = key + "-" + layout
                # The 4-layer, 4-head control shares the 8-head projections.
                actors[name] = spec.actor(lib, cost.SEED, reader=key == "small" or layout != "pooled")
                plans[name] = cost.batches(variants[layout], mixed)
        result["results"] = cost.paired(actors, plans, selection, guard,
                                        None if mixed else cost.layout_info(rows)[1])
    guard()
    result["meta"] = dict(segment=samples[0][0], minimum_gib=[round(min(v), 3) for v in zip(*(s[1:] for s in samples))],
                          duration=round(time.time() - start, 3), start=start, cpu=psutil.Process().cpu_affinity(),
                          peak_rss_mib=psutil.Process().memory_info().peak_wset / (1024**2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("check", "value", "one", "mix"))
    parser.add_argument("selection", choices=(*MODELS, "a", "b"))
    args = parser.parse_args()
    native.setup()
    folder = args.folder.resolve(strict=True)
    if folder.parent != native.ART or not folder.name.startswith("arch11-shape-"):
        parser.error("Use a private build directory")
    if (args.selection in MODELS) != (args.mode in ("check", "value")):
        parser.error("Check or value uses a model, timing uses an order")
    target = folder / f"deck-{args.mode}-{args.selection}.json"
    if target.exists():
        raise FileExistsError(target)
    result = run(folder, args.mode, args.selection, args.mode == "mix")
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(target.name, result["meta"])
    print(result.get("parity") or result.get("read") or {
        k: round(v["sum_cycles"] / 512e6, 3) for k, v in result["results"].items()})


if __name__ == "__main__":
    main()
