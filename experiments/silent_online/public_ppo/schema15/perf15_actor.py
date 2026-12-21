"""Private CPU-only actor attribution for PERF-15. Importing the cost model needs no ML runtime."""

import argparse
from collections import Counter
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch


PHASES = (
    "validate",
    "tags",
    "id",
    "scatter",
    "numeric",
    "prior",
    "fuse",
    "gather",
    "history",
    "first_norm",
    "first_qkv",
    "context",
    "policy",
)

MATRICES = {
    "tag": "id",
    "numeric": "num",
    "prior1": "prior1",
    "prior2": "prior2",
    "history": "history",
    "qkv": "blocks[0].qkv",
    "project": "blocks[0].proj",
    "fc1": "blocks[0].fc1",
    "fc2": "blocks[0].fc2",
    "query": "query",
    "kv": "kv",
    "read": "read",
    "sibling_qkv": "sibling_qkv",
    "sibling_proj": "sibling_proj",
    "hidden": "hidden[0]",
}


def cost(curve, n):
    """Approximate hot-panel cost. Linear extrapolation uses whole 12-row panels."""
    q, remainder = divmod(n, 12)
    return q * curve[11] + (curve[remainder - 1] if remainder else 0)


def price(ledger, histograms):
    """Model ideal skipping, zero key or gather cost, no change to remaining rows."""
    answers = {}
    for family, counts in histograms.items():
        names = ("prior1", "prior2") if family == "prior" else (family,)
        curves = [ledger["panel_cycles"][k] for k in names]
        total = live = rows = misses = 0
        for key, times in counts.items():
            n, m = map(int, key.split(","))
            if not 0 <= m <= n or times < 0:
                raise ValueError("Invalid projected row histogram")
            rows += times * n
            misses += times * m
            total += times * sum(cost(c, n) for c in curves)
            live += times * sum(cost(c, m) for c in curves)
        answers[family] = dict(
            rows=rows,
            misses=misses,
            row_share_saved=1 - misses / rows if rows else 0,
            projected_share_saved=1 - live / total if total else 0,
        )
    return answers


def tail_tax(ledger, sizes):
    """Compare measured panels to linear pricing at all-full panel efficiency."""
    actual = ideal = partial = panels = 0
    for name, hist in sizes.items():
        curve = ledger["panel_cycles"][name]
        for n, count in hist.items():
            n = int(n)
            partial += count * int(n % 12 != 0)
            panels += count * ((n + 11) // 12)
            actual += count * cost(curve, n)
            ideal += count * n / 12 * curve[-1]
    return dict(panels=panels, partial=partial, ideal_saving=1 - ideal / actual if actual else 0)


# Insert section boundaries into a temporary copy. Accumulate cycles only on
# this single calling thread. Never substitute this DLL in the scorer queue.
CLOCK = """
static unsigned long long perf_count[PHASE_COUNT]{}, perf_start;
static bool perf_first;
static unsigned long long perf_now() {
    unsigned long long ticks = 0;
    QueryThreadCycleTime(GetCurrentThread(), &ticks);
    return ticks;
}
static void perf_mark(int scope) {
    auto t = perf_now();
    perf_count[scope] += t - perf_start;
    perf_start = t;
}
API void perf_read(unsigned long long *out) {
    std::copy_n(perf_count, PHASE_COUNT, out);
    std::fill_n(perf_count, PHASE_COUNT, 0);
}
"""

# Read a contiguous strip of exported embedding channels as fixed input.
# This is a separate shape calibration, outside the forward timings.
PANELS = """
API void perf_panels(const Actor *a, double *out) {
    const Linear *layers[] = {LAYER_LIST};
    std::vector<float> x(12*1024), y(12*1024), pairs(Pairs);
    for (size_t j=0; j<x.size(); ++j) x[j] = a->embedding[j%64];
    for (auto layer: layers) {
        for (int step=0; step<12; ++step) {
            int n = (step*5+7)%12+1;
            for (int k=0; k<4; ++k)
                project(*layer, n, x.data(), y.data(), pairs.data());
            auto t = perf_now();
            constexpr int repeats = 64;
            for (int k=0; k<repeats; ++k) {
                project(*layer, n, x.data(), y.data(), pairs.data());
                asm volatile("" ::: "memory");
            }
            out[n-1] = double(perf_now()-t)/repeats;
        }
        out += 12;
    }
    // Price the short AVX-512 exponentials separately from query/key dot products.
    // Start from zero. The normal fast path has no sum/maximum rescaling here.
    for (int n=1; n<=64; ++n) {
        float scores[64]{};
        auto t = perf_now();
        constexpr int repeats = 4096;
        for (int k=0; k<repeats; ++k) {
            exponentiate(scores, n, 1.f);
            asm volatile("" ::: "memory");
        }
        out[n-1] = double(perf_now()-t)/repeats;
    }
}
"""


def instrument(src):
    def edit(pattern, replacement):
        nonlocal src
        if src.count(pattern) != 1:
            raise ValueError(f"Unknown actor source at {pattern}")
        src = src.replace(pattern, replacement)

    def cut(phase, before):
        edit(before, f"perf_mark({PHASES.index(phase)});\n    " + before)

    key = "static void records("
    edit(key, CLOCK.replace("PHASE_COUNT", str(len(PHASES))) + key)
    # Bind one row at a time as in ScoreQueue. Ignore the size query.
    key = "size_t need = 0;"
    edit(key, "perf_start = perf_now();\n    " + key)
    cut("validate", "records(a, r, base, tmp);")
    cut("tags", "project(a.id, n, tmp, base);")
    cut("id", "scatter(r, a.scales, tmp);")
    cut("scatter", "project(a.num, n, tmp, tmp+n*128);")
    cut("numeric", "if (r.priors) {")
    cut("prior", "for (bool enemy : {true, false})")
    cut("fuse", "gather(a, r, base, board, actions, tmp);")
    cut("gather", "project(a.history, h, tmp, values);")
    cut("history", "for (int group : {History, Past})")
    key = "for (auto &block : a.blocks)"
    edit(key, f"perf_mark({PHASES.index('gather')}); perf_first = true;\n    " + key)
    key = "project(qkv, n, tmp, q, pairs);"
    edit(
        key,
        f"""if (perf_first) perf_mark({PHASES.index("first_norm")});
    {key}
    if (perf_first) {{ perf_mark({PHASES.index("first_qkv")}); perf_first = false; }}""",
    )
    cut("context", "norm(a.final_norm, n, board, board);")
    key = "for (int i = 0; i < m; ++i) probs[i] /= sum;"
    edit(key, key + f"\n    perf_mark({PHASES.index('policy')});")
    return src + PANELS.replace("LAYER_LIST", ",".join("&a->" + m for m in MATRICES.values()))


def build(path):
    from schema15 import native_build

    path = path.resolve()
    if any(path.iterdir()):
        raise FileExistsError("Expected an empty private actor probe directory")
    src = native_build.HERE / "schema15_native.cpp"
    (path / "contract.h").write_text(native_build.contract(), encoding="ascii")
    (path / src.name).write_text(instrument(src.read_text(encoding="utf8")), encoding="utf8")
    lib = path / "probe.dll"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-march=x86-64-v4",
            "-mavx512bf16",
            "-fno-math-errno",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-maybe-uninitialized",
            "-Wno-uninitialized",
            "-shared",
            "-static",
            "-s",
            "-Wl,--no-insert-timestamp",
            src.name,
            "-lbcrypt",
            "-o",
            lib.name,
        ],
        cwd=path,
        check=True,
    )
    return lib


def capture():
    from schema15 import route_replay as panel
    from schema15.native_actor import NativeActor

    original = NativeActor.predict
    rows = []
    exports = []

    def spy(self, staged):
        # The pinned replay presents reference and route-only in pairs.
        result = original(self, staged)
        rows.append(staged[0])
        return result

    def snapshot(*args):
        data = real_snapshot(*args)
        exports.append(data)
        return data

    from schema15.overlap_runner import snapshot as real_snapshot

    with (
        patch.object(NativeActor, "predict", spy),
        patch("schema15.overlap_runner.snapshot", snapshot),
    ):
        replay = panel.replay()
    if len(rows) != replay["counts"]["decisions"] * 2 or len(exports) != 1:
        raise ValueError("Unexpected replay pairing")
    scored = [row for row in rows[1::2] if row.input.menu > 1]
    return exports[0], scored, replay


def sizes(shapes):
    """Translate a joint scorer-submission histogram to the actual projection calls."""
    hist = {k: Counter() for k in MATRICES}
    exp_counts = Counter()
    total = used = 0
    for key, count in shapes.items():
        records, priors, b, m, h = map(int, key.split(","))
        if min(b, m) < 2 or min(h, priors, count) < 0 or max(b, m, h, priors) > records:
            raise ValueError("Invalid actor dimensions or forced menu")
        for layer, n in zip(
            MATRICES,
            (records, records, priors, priors, h, b, b, b, b, m, b - 1, m, m, m, m),
            strict=True,
        ):
            hist[layer][n] += count * (4 if layer in ("qkv", "project", "fc1", "fc2") else 1)
        for queries, keys, layers in ((b, b, 4), (m, b - 1, 1), (m, m, 1)):
            total += count * layers * queries * ((keys + 15) // 16) * 16
            used += count * layers * queries * keys
            for start in range(0, keys, 64):
                exp_counts[min(keys - start, 64)] += count * layers * queries * 4
    if not total:
        raise ValueError("Empty actor histogram")
    return hist, 1 - used / total, exp_counts


def live_price(ledger, shapes):
    """Estimate vector-tail loss using uncontented calibration, before any queue effects."""
    hist, masked, exps = sizes(shapes)
    curve = ledger["exp_cycles"]
    passes = ledger["passes"]
    norm = sum(sum(row["cycles"].values()) for row in passes) / (len(passes) * ledger["scored"])
    exp_overhead = sum(
        times * (curve[n - 1] - n / width * curve[width - 1])
        for n, times in exps.items()
        for width in (((n + 15) // 16) * 16,)
    ) / sum(shapes.values())
    return dict(
        **tail_tax(ledger, hist),
        masked_exp_fraction=masked,
        exp_tail_share=exp_overhead / norm,
        exp_overhead_cycles=exp_overhead,
        by_layer={k: tail_tax(ledger, {k: v}) for k, v in hist.items()},
    )


def measure(data, rows, lib, passes):
    from schema15.native_actor import NativeActor, Prepared, DLL

    ref = NativeActor(data)
    prof = NativeActor(data, path=lib)
    if not ref.bf16 or ref.shape != (4, 256, 768) or passes < 3:
        raise ValueError("Expected production shape and at least three passes")
    pairs = [Prepared([row]) for row in rows]
    bindings = [[actor.bind(pair) for pair in pairs] for actor in (ref, prof)]
    dll = prof.dll
    dll.perf_read.argtypes = [C.POINTER(C.c_ulonglong)]
    dll.perf_read.restype = None
    dll.perf_panels.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
    dll.perf_panels.restype = None
    phases = (C.c_ulonglong * len(PHASES))()
    samples = []
    digest = sha256()
    for iteration in range(passes + 1):
        times = {}
        dll.perf_read(phases)
        for index in (iteration % 2, 1 - iteration % 2):
            start = perf_counter_ns()
            cpu = thread_time_ns()
            for binding in bindings[index]:
                binding.run()
            times["probe" if index else "baseline"] = dict(
                cpu_ns=thread_time_ns() - cpu, wall_ns=perf_counter_ns() - start
            )
        dll.perf_read(phases)
        if min(phases) <= 0:
            raise ValueError("Missing counter")
        for a, b in zip(*bindings, strict=True):
            for name in ("logits", "probabilities", "legal"):
                val = getattr(a.output, name).tobytes()
                if val != getattr(b.output, name).tobytes():
                    raise ValueError(f"Native {name} mismatch")
                if not iteration:
                    digest.update(val)
        if iteration:
            samples.append(dict(**times, cycles=dict(zip(PHASES, phases, strict=True))))
    panel = (C.c_double * (len(MATRICES) * 12 + 64))()
    curves = []
    for _ in range(7):
        dll.perf_panels(prof.handle, panel)
        curves.append(list(panel))
    panel_cycles = {
        k: [median(v[i * 12 + j] for v in curves) for j in range(12)]
        for i, k in enumerate(MATRICES)
    }
    exp_cycles = [median(v[j] for v in curves) for j in range(-64, 0)]
    shapes = Counter()
    for row in rows:
        a = row.input
        h = sum(k in (3, 4) for k in row.nodes["kind"])
        shapes[f"{a.records},{a.priors},{a.board},{a.menu},{h}"] += 1
    hist, masked, exp_counts = sizes(shapes)
    out = dict(
        dll_sha256=sha256(DLL.read_bytes()).hexdigest(),
        probe_sha256=sha256(lib.read_bytes()).hexdigest(),
        actor_output_sha256=digest.hexdigest(),
        scored=len(rows),
        logits=sum(row.input.menu for row in rows),
        passes=samples,
        panel_cycles=panel_cycles,
        shapes=hist,
        masked_exp_fraction=masked,
        exp_counts=exp_counts,
        exp_cycles=exp_cycles,
    )
    cycles = {k: sum(s["cycles"][k] for s in samples) for k in PHASES}
    out["shares"] = {k: v / sum(cycles.values()) for k, v in cycles.items()}
    # Compare against fractional all-full vectors at the corresponding tile size.
    total_cycles = sum(cycles.values()) / passes
    out["exp_price_share"] = (
        sum(times * exp_cycles[n - 1] for n, times in exp_counts.items()) / total_cycles
    )
    out["exp_tail_share"] = (
        sum(
            times * (exp_cycles[n - 1] - n / width * exp_cycles[width - 1])
            for n, times in exp_counts.items()
            for width in (((n + 15) // 16) * 16,)
        )
        / total_cycles
    )
    for key in ("baseline", "probe"):
        for clock in ("cpu_ns", "wall_ns"):
            out[key + "_" + clock[:-3] + "_us"] = sum(s[key][clock] for s in samples) / (
                1000 * passes * len(rows)
            )
    out["tail"] = tail_tax(out, hist)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.work is None:
        # Windows locks DLLs until the last loader exits. The short-lived child
        # compiles and measures. Only its parent owns the temporary directory.
        with tempfile.TemporaryDirectory() as work:
            subprocess.run(
                [sys.executable, __file__, "--work", work, "--passes", str(args.passes)], check=True
            )
        raise SystemExit
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    candidate = build(args.work)
    data, rows, replay = capture()
    report = measure(data, rows, candidate, args.passes)
    report["replay"] = replay
    print(json.dumps(report, indent=2, allow_nan=False))
