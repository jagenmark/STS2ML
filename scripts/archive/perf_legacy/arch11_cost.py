"""Short guarded ARCH-11 CPU blocks on the previous migration fixture, never a game."""

import argparse
import gc
import json
from pathlib import Path
import pickle
import random
import statistics
import time
from unittest.mock import patch

import psutil

import arch11_native as native

FIXTURE = native.ART / "public-ppo-schema12-v114-main/unblock-v9345/observations.pkl"
FIXTURE_SHA = "200d839e04e07c1f518139ccfae6884734e71f282b36586a5e6a6aa311640c97"
SEED = 4911
SHAPES = {
    "silent": native.Shape(6, 4, 1024),
    "s13": native.Shape(4, 8, 512),
    "draft": native.Shape(6, 8, 1024),
    "mid": native.Shape(5, 4, 512),
    "small": native.Shape(4, 4, 512),
}
LAYOUTS = ("pooled", "hybrid", "expanded")
EXPOSE = ("deck_card", "pile_card", "relic", "potion", "player_power", "enemy_power", "intent",
          "macro_choice", "map_route")
BATCH_MIX = (346, 68, 10)
MIB = 1024 ** 2


def frozen_rows():
    from schema10_features import ADDRESS
    from schema13_features import ROLE_IDS, MODEL_IDS, decode

    raw = FIXTURE.read_bytes()
    if native.sha(raw) != FIXTURE_SHA:
        raise ValueError("Only the trusted migration fixture is supported")
    lanes = pickle.loads(raw)
    if len(lanes) != 8 or any(len(lane) != 64 for lane in lanes):
        raise ValueError("Unexpected capture")
    # Adjacent decisions in a mixed batch come from different lanes.
    rows = [r for frame in zip(*lanes, strict=True) for r in frame]
    for board, choices, priors, _ in rows:
        _, sizes, history, records = decode(board)
        if sum(map(int, sizes)) != len(records) or not choices or len(choices) != len(priors):
            raise ValueError("Corrupt menu")
        for group in (history, records):
            if any(k not in ROLE_IDS.values() for k in set(group["ids"][:, 0])):
                raise ValueError("Unknown role")
            if len(group) and group["ids"][:, 1].max() > max(MODEL_IDS.values()):
                raise ValueError("Unknown identity")
        for choice in choices:
            if any(t < -1 or t >= len(sizes) for t in ADDRESS.unpack_from(choice)):
                raise ValueError("Invalid card or target")
    return rows


def reframe(row, layout):
    """Append singleton views after the original roots. Keep every address and summary."""
    from schema10_features import HEADER
    from schema13_features import ROLE_IDS, decode

    if layout not in LAYOUTS:
        raise ValueError(layout)
    if layout == "pooled" or (layout == "hybrid" and row[0][0]):
        return row
    domain, groups, history, records = decode(row[0])
    ids = {ROLE_IDS[r] for r in EXPOSE}
    # Exclude original roots even if their role is also used for a child.
    keep = [r in ids for r in records["ids"][:, 0]]
    start = 0
    for size in groups:
        keep[start] = False
        start += int(size)
    appended = records[keep]
    if not len(appended):
        return row
    header = HEADER.pack(domain, len(groups) + len(appended), len(history))
    raw = header + groups.tobytes() + b"\x01\x00" * len(appended)
    return (raw + row[0][HEADER.size + groups.nbytes:] + appended.tobytes(), *row[1:])


def validate_layout(before, after):
    from schema13_features import decode

    for a, b in zip(before, after, strict=True):
        d, sizes, history, records = decode(a[0])
        e, lengths, past, exposed = decode(b[0])
        if (d != e or sizes.tobytes() != lengths[:len(sizes)].tobytes() or past.tobytes() != history.tobytes()
                or records.tobytes() != exposed[:len(records)].tobytes() or any(v != 1 for v in lengths[len(sizes):])
                or len(exposed) - len(records) != len(lengths) - len(sizes)
                or a[1] is not b[1] or a[2] is not b[2]):
            raise ValueError("Changed original bindings or observation")


def stats(data):
    import numpy as np
    return dict(n=len(data), mean=round(statistics.fmean(data), 5), p50=round(float(np.median(data)), 5),
                p95=round(float(np.percentile(data, 95)), 5), maximum=round(float(max(data)), 5))


def layout_info(rows):
    from schema13_features import decode, ROLE_IDS

    names = {v: k.removeprefix("phase/") for k, v in ROLE_IDS.items()}
    desc = [decode(r[0]) for r in rows]
    labels = [names[rec["ids"][0, 0]] for _, _, _, rec in desc]
    lengths = [len(g) for _, g, _, _ in desc]
    return dict(tokens=stats(lengths), tokens_squared=statistics.fmean(v * v for v in lengths),
                menus={k: stats([n for n, label in zip(lengths, labels) if label == k]) for k in sorted(set(labels))},
                choices=stats([len(r[1]) for r in rows]), total_board_bytes=sum(len(r[0]) for r in rows),
                records=stats([len(b) for _, _, _, b in desc]),
                history=stats([len(h) for _, _, h, _ in desc])), labels


def pack(rows, layout):
    cost, output = [], []
    for row in rows:
        start = time.perf_counter_ns()
        v = reframe(row, layout)
        cost.append((time.perf_counter_ns() - start) / 1000)
        output.append(v)
    validate_layout(rows, output)
    return output, stats(cost)


def batches(rows, mixed):
    if not mixed:
        return [[r] for r in rows]
    sizes = [k for k, n in enumerate(BATCH_MIX, 1) for _ in range(n)]
    random.Random(SEED).shuffle(sizes)
    if sum(sizes) != len(rows):
        raise ValueError("Unexpected batch plan")
    result, start = [], 0
    for size in sizes:
        result.append(rows[start:start + size])
        start += size
    return result


def library(spec, folder):
    import schema13_native as n13
    dll = native.CONTROL if spec.ffn == 512 else folder / "arch11_ffn1024.dll"
    if native.sha(dll.read_bytes()) != (native.CONTROL_SHA if spec.ffn == 512 else native.WIDE_SHA):
        raise ValueError("Review native DLL hash")
    if spec.ffn == 512:
        lib = n13._library("native", (str(dll),))
    else:
        lib = native.wide_library(dll)
    if b"SINGLE_THREADED" not in lib.schema13_blas_config():
        raise ValueError("Expected one BLAS thread")
    return lib


def forward(actor, batch):
    if not 1 <= len(batch) <= 3:
        raise ValueError("Use the full-speed 1–3 row calls")
    return actor(batch, with_value=True, all_values=True, borrow=True)


def check(actor, rows, guard):
    """Validate both public values, legal masking and probabilities, including after rebind."""
    import numpy as np
    import schema13_model as model

    def prob(x):
        a = np.exp(x.astype(np.float64) - x.max(axis=1, keepdims=True))
        return a / a.sum(axis=1, keepdims=True)

    def verify(batch):
        # The production configuration validator admits only 32-channel heads.
        # The reference algebra, including its FFN, already follows the actual arrays.
        with patch.object(model, "configuration", return_value=actor.configuration[:2]):
            ref = model.infer_numpy(actor.weights, batch, all_values=True)
        out = forward(actor, batch)
        if not all(np.isfinite(v).all() for v in (*ref, *out)):
            raise ValueError("Non-finite reference or native output")
        if not np.array_equal(ref[0] <= -1e6, out[0] <= -1e6):
            raise ValueError("Native mask mismatch")
        errors = [np.max(np.abs(prob(ref[0]) - prob(out[0]))),
                  *[np.max(np.abs(a - b)) for a, b in zip(ref[1:], out[1:], strict=True)]]
        if errors[0] > 2e-5 or max(errors[1:]) >= 1e-5:
            raise ValueError(f"Native mismatch {errors}")
        return errors

    maxima = np.zeros(3)
    for start in range(0, len(rows), 3):
        if start % 48 == 0:
            guard()
        maxima = np.maximum(maxima, verify(rows[start:start + 3]))
    # Include largest menus, longest sequence and singleton calls.
    extra = [rows[0], max(rows, key=lambda r: len(r[1])),
             max(rows, key=lambda r: int.from_bytes(r[0][1:3], "little"))]
    for row in extra:
        maxima = np.maximum(maxima, verify([row]))
    old = actor.weights
    changed = dict(old, qkv0=-old["qkv0"])
    expected = {key: old[key].shape for key in actor.names}
    before = [a.copy() for a in forward(actor, extra)]
    actor.bind(changed, expected)
    maxima = np.maximum(maxima, verify(extra))
    if np.array_equal(before[0], forward(actor, extra)[0]):
        raise ValueError("Rebind did not change logits")
    actor.bind(old, expected)
    if any(not np.array_equal(a, b) for a, b in zip(before, forward(actor, extra), strict=True)):
        raise ValueError("Rebind failed to restore original outputs")
    return dict(rows=len(rows), max_probability=maxima[0], max_value=maxima[1], max_macro=maxima[2],
                checked_rebind=True)


def thread_cycles():
    """Query the current thread. A Windows cycle count is not a wall clock."""
    import ctypes as C

    query = C.WinDLL("kernel32", use_last_error=True).QueryThreadCycleTime
    query.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
    query.restype = C.c_int
    value = C.c_uint64()

    def read():
        if not query(-2, C.byref(value)):  # GetCurrentThread pseudo-handle
            raise C.WinError(C.get_last_error())
        return value.value

    return read


def rotation(i, order, actors):
    names = list(actors)
    pivot = i % len(names)
    sequence = names[pivot:] + names[:pivot]
    return sequence if order == "a" else sequence[::-1]


def timing(folder, rows, layout, order, mixed, guard):
    actors, seen = {}, set()
    for name, spec in SHAPES.items():
        guard()
        # The two pairs differing only in head count have identical packed matrices.
        key = spec.layers, spec.ffn
        actors[name] = spec.actor(library(spec, folder), SEED, reader=key in seen)
        seen.add(key)
    data, pack_us = pack(rows, layout)
    info, labels = layout_info(data)
    plan = batches(data, mixed)
    result = paired(actors, dict.fromkeys(actors, plan), order, guard, None if mixed else labels)
    return dict(results=result, info=info, reframe_us=pack_us)


def paired(actors, plans, order, guard, labels):
    import numpy as np

    plan = next(iter(plans.values()))
    for key, act in actors.items():
        if list(map(len, plan)) != list(map(len, plans[key])):
            raise ValueError("Unmatched row count")
        for batch in plans[key][-24:]:
            forward(act, batch)
    measurements = {name: [] for name in actors}
    sums = {name: 0. for name in actors}
    cycles = thread_cycles()
    gc.collect()
    gc.disable()
    try:
        # Keep the same rows within a block. Reverse model order in pass B.
        for i in range(0, len(plan), 24):
            guard()
            for name in rotation(i // 24, order, actors):
                actor = actors[name]
                for batch in plans[name][i:i + 24]:
                    c = cycles()
                    t = time.perf_counter_ns()
                    logits, value, macro = forward(actor, batch)
                    us = (time.perf_counter_ns() - t) / 1000
                    ticks = cycles() - c
                    measurements[name].append((us, ticks))
                    sums[name] += float(logits[0, 0]) + float(value[0]) + float(macro[0])
    finally:
        gc.enable()
    results = {}
    for name, record in measurements.items():
        wall, ticks = zip(*record, strict=True)
        if not np.isfinite(sums[name]) or min(ticks) <= 0 or len(record) != len(plan):
            raise ValueError("Invalid forward block")
        menus = {}
        if labels is not None:
            for label in sorted(set(labels)):
                keep = [r for r, k in zip(record, labels, strict=True) if k == label]
                menus[label] = dict(wall_us=stats([r[0] for r in keep]), cycles=stats([r[1] for r in keep]))
        results[name] = dict(calls=len(plan), rows=sum(map(len, plan)), status=actors[name].panel_status,
                             sum_us=round(sum(wall), 4), sum_cycles=sum(ticks), checksum=round(sums[name], 8),
                             wall_us=stats(wall), cycles=stats(ticks), menus=menus, samples=record)
    return results


def run(folder, mode, selection, order, mixed):
    import numpy as np

    start = time.time()
    samples = []

    def guard():
        current = native.guard()
        if samples and samples[0][0] != current[0]:
            raise RuntimeError("Training segment changed")
        samples.append(current)

    guard()
    rows = frozen_rows()
    proc = psutil.Process()
    meta = dict(seed=SEED, cpu=proc.cpu_affinity())
    if mode == "check":
        spec = SHAPES[selection]
        dll = library(spec, folder)
        mem0 = proc.memory_info().private
        actor = spec.actor(dll, SEED)
        for batch in batches(rows, True)[:24]:
            forward(actor, batch)
        mem1 = proc.memory_info().private
        weights = sum(a.nbytes for a in actor.arrays)
        panels = spec.layers * (4 * 256**2 + 2 * 256 * spec.ffn) * 4
        meta.update(shape=spec.key, actor_params=weights // 4, actor_mib=weights / MIB,
                    all_params=sum(a.size for a in actor.weights.values() if a.dtype == np.float32),
                    panels_mib=panels / MIB, status=actor.panel_status, private_warm_mib=(mem1 - mem0) / MIB,
                    blas=dll.schema13_blas_config().decode())
        results = {}
        for layout in ("pooled", "expanded"):
            guard()
            data, _ = pack(rows, layout)
            results[layout] = check(actor, data, guard)
            del data
        out = dict(results=results)
    else:
        for name in SHAPES:
            check_file = folder / f"check-{name}-a.json"
            checked = json.loads(check_file.read_text())
            if checked["meta"]["shape"] != SHAPES[name].key or checked["meta"]["seed"] != SEED:
                raise ValueError("Review parity configuration")
        out = timing(folder, rows, selection, order, mixed, guard)
    guard()
    meta.update(segment=samples[0][0], minimum_gib=[round(min(v), 3) for v in zip(*(s[1:] for s in samples))],
                start=start, duration=round(time.time() - start, 3), peak_rss_mib=proc.memory_info().peak_wset / MIB)
    return dict(meta=meta, **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "check", "time"))
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("selection", nargs="?", choices=(*SHAPES, *LAYOUTS))
    parser.add_argument("order", nargs="?", choices=("a", "b"), default="a")
    parser.add_argument("--mix", action="store_true")
    args = parser.parse_args()
    native.setup()
    native.guard()
    if args.mode == "build":
        if args.folder or args.selection or args.mix:
            parser.error("Build always uses a new private directory")
        dll = native.build()
        if native.sha(dll.read_bytes()) != native.WIDE_SHA:
            raise RuntimeError(f"Review private compiler output {dll}")
        print(dll.parent)
        return
    if not args.folder or not args.selection:
        parser.error("Supply a private build folder and the shape to check or layout to time")
    folder = args.folder.resolve(strict=True)
    if folder.parent != native.ART or not folder.name.startswith("arch11-shape-"):
        parser.error("Use a private build under artifacts")
    if args.mode == "check":
        if args.selection not in SHAPES or args.order != "a" or args.mix:
            parser.error("Check one named shape before timing")
        kind = "check"
    else:
        if args.selection not in LAYOUTS:
            parser.error("Time one layout across all shapes")
        kind = "mix" if args.mix else "one"
    target = folder / f"{kind}-{args.selection}-{args.order}.json"
    if target.exists():
        raise FileExistsError(target)
    result = run(folder, args.mode, args.selection, args.order, args.mix)
    with target.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(target.name, result["meta"]["duration"], result["meta"]["minimum_gib"])
    if args.mode == "check":
        print(result["results"])
    else:
        print({k: (round(v["wall_us"]["p95"]), round(v["sum_cycles"] / 512e6, 3))
               for k, v in result["results"].items()})


if __name__ == "__main__":
    main()
