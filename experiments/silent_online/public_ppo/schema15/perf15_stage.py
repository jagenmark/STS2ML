"""Private native timing build and single CPU shadow batch for PERF-15.

Collect actual native cache counters without changing replacement policy,
thresholds, staging or any value read by the scorer.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
import multiprocessing as mp
import struct
from unittest.mock import patch

from . import overlap_collect as oc, overlap_runner as runner
from .collection_audit import destination, exclusive, LIVE, STUDENT
from .collection_probe import Overlay, replace
from .perf15_cache import Probe
from .manifest import HERE, execution_fingerprint
from .route_odds import RouteRows


# All access occurs under the GIL inside a worker-local extension.
COUNTERS = """
// windows.h defines legacy pointer macros that collide with the route summary.
#undef near
#undef far
using ClockWord = unsigned long long;
static ClockWord meter[32]{};
static ClockWord ticks() {
    ULONG64 t = 0;
    QueryThreadCycleTime(GetCurrentThread(), &t);
    return t;
}
static PyObject *results(PyObject *, PyObject *) {
    return PyBytes_FromStringAndSize(reinterpret_cast<char *>(meter), sizeof(meter));
}
struct AuditStage {
    ClockWord begin = ticks();
    ~AuditStage() {
        meter[0] += ticks() - begin;
        ++meter[1];
    }
};
"""

LABELS = (
    "cycles",
    "scores",
    "validate_cycles",
    "pack_cycles",
    "prior_hit",
    "prior_miss",
    "validate_hit",
    "validate_miss",
    "csr_hit",
    "csr_miss",
    "parts_hit",
    "parts_miss",
    "large_csr_cycles",
    "large_parts_cycles",
    "large_rows",
    "large_roots",
    "board_roots",
    "board_rows",
    "csr_hit_rows",
    "parts_hit_rows",
    "large_pool_rows",
    "large_pool_csr_cycles",
    "large_pool_parts_cycles",
    "cold_clock_cycles",
    "parts_cycles",
)


def instrument(cpp, stage):
    def edit(src, pattern, after):
        if src.count(pattern) != 1:
            raise ValueError(f"Unknown native source around {pattern}")
        return src.replace(pattern, after)

    cpp = edit(
        cpp,
        "#include <Python.h>",
        "#define NOMINMAX\n#include <Python.h>\n#include <windows.h>\n" + COUNTERS,
    )
    cpp = edit(
        cpp,
        "PyMethodDef methods[] = {",
        'PyMethodDef methods[] = {\n    {"audit_results", results, METH_NOARGS, nullptr},',
    )
    cpp = edit(
        cpp,
        "if (p.values != values) {",
        "++meter[p.values == values ? 4 : 5]; if (p.values != values) {",
    )
    cpp = edit(
        cpp,
        "if (!entry.local) entry.local =",
        "++meter[entry.local ? 6 : 7]; if (!entry.local) entry.local =",
    )
    cpp = edit(
        cpp,
        "b.cached(row,specs,cache->get(row));\n    }\n    for (Py_ssize_t i = 0; i < size(menu);",
        """
        auto& cached = cache->get(row);
        bool hit = !cached.payload.empty();
        ++meter[hit ? 8 : 9];
        auto start = b.layouts.size();
        auto a = ticks();
        b.cached(row,specs,cached);
        auto elapsed = ticks() - a;
        auto rows = b.layouts.size() - start;
        if(hit) meter[18] += rows;
        if(rows > 64) {
            meter[12] += elapsed;
            Ref label(ATTR(row,role));
            if(is(label,"deck_pool")) meter[21] += elapsed;
        }
    }
    for (Py_ssize_t i = 0; i < size(menu);""",
    )
    stage = edit(
        stage,
        "Obj prepare_actor(Obj, Obj args) try {",
        """
Obj prepare_actor(Obj, Obj args) try {
    auto x = ticks();
    meter[23] += ticks() - x;
    AuditStage measure;
""",
    )
    stage = edit(
        stage,
        "Ref checked(validate(nullptr,params));",
        """
    auto before = ticks();
    Ref checked(validate(nullptr,params));
    meter[2] += ticks() - before;
""",
    )
    stage = edit(
        stage,
        "Ref csr(pack(nullptr,pack_args));",
        """
    before = ticks();
    Ref csr(pack(nullptr,pack_args));
    meter[3] += ticks() - before;
""",
    )
    stage = edit(
        stage, "if (parts.empty()) {", "++meter[parts.empty() ? 11 : 10]; if (parts.empty()) {"
    )
    stage = edit(
        stage,
        "s.root(row,kind,w);",
        """
        auto start = s.nodes.size();
        auto a = ticks();
        s.root(row,kind,w);
        auto elapsed = ticks() - a;
        meter[24] += elapsed;
        auto rows = s.nodes.size() - start;
        ++meter[16];
        meter[17] += rows;
        if(rows > 64) {
            meter[13] += elapsed;
            meter[14] += rows;
            ++meter[15];
            Ref label(ATTR(row,role));
            if(is(label,"deck_pool")) {
                meter[20] += rows;
                meter[22] += elapsed;
            }
        }
""",
    )
    stage = edit(
        stage,
        "int start=int(nodes.size());",
        "meter[19] += parts.size(); int start=int(nodes.size());",
    )
    return cpp, stage


def build(name):
    from .perf14_build import stage

    stage(name, False)
    paths = [runner.ROOT / name / "schema15" / f for f in ("native.cpp", "native_stage.h")]
    for path, text in zip(paths, instrument(*(p.read_text("utf8") for p in paths)), strict=True):
        path.write_text(text, encoding="utf8")


def wire_counts(reply, counts):
    """Mirror only the public table traversal before consume resolves references."""
    for state in (reply, reply.get("combat_state")):
        if not isinstance(state, dict):
            continue
        for key in (
            "draw_pile",
            "discard_pile",
            "play_pile",
            "exhaust_pile",
            "public_combat_history",
            "deck",
            "relics",
        ):
            source = state.get("player") if key in ("deck", "relics") else state
            if not isinstance(source, dict) or type(source.get(key)) is not list:
                continue
            tally = counts[key]
            for entry in source[key]:
                kind = (
                    "hit"
                    if type(entry) is int
                    else "definition"
                    if type(entry) is list
                    else "inline"
                )
                tally[kind] += 1


def worker(conn, cancel, folder, group, shape, streams):
    original = oc.Student._observe
    previous = {}
    counts = defaultdict(Counter)
    wire = defaultdict(Counter)
    meter = Probe()
    host = oc.host

    def open_host(*args, **kwargs):
        h = host(*args, **kwargs)
        rows = h._rows
        clone = getattr(rows, "_clone", None)
        if clone is not None:
            try:
                rows._clone = lambda obj: meter.timed("clone", clone, obj)
            except AttributeError:
                pass

        def consume(reply):
            wire_counts(reply, wire)
            return rows.consume(reply)

        h._rows = Overlay(rows, consume=consume)
        return h

    def capture(student, *args, **kwargs):
        result = original(student, *args, **kwargs)
        job = result[1]
        if job is not None:
            _, position, d, staged = job
            earlier = previous.pop(student.lane, None)
            if staged is not None:
                owners = {}
                if earlier and earlier[:2] == (student._trajectory, position - 1):
                    owners = earlier[2]
                roots = {}
                index = 0
                ends = staged.nodes["end"]
                for root in d.board:
                    end = int(ends[index])
                    n = end - index
                    if n > 64:
                        role = counts[root.role]
                        role.update(roots=1, rows=n, repeated=n * int(id(root) in owners))
                        roots[id(root)] = root
                    index = end
                previous[student.lane] = student._trajectory, position, roots
        return result

    with ExitStack() as stack:
        replace(stack, oc, "FastRows", RouteRows)
        replace(stack, oc, "host", open_host)
        replace(stack, oc.Student, "_observe", capture)
        oc.worker(conn, cancel, folder, group, shape, streams)
    raw = struct.unpack("=32Q", oc.kernels().audit_results())
    totals = dict(zip(LABELS, raw[: len(LABELS)], strict=True))
    if totals["large_rows"] != sum(v["rows"] for v in counts.values()):
        raise ValueError("Mismatched large-root count")
    (folder / f"native-{group}.json").write_text(
        json.dumps(dict(totals=totals, large=counts, wire=wire, clone=meter.report())),
        encoding="utf8",
    )


def collect(name):
    import torch
    from schema14_curriculum import Bank
    from .packed_model import PackedSchema15Model
    from .native_actor import DLL

    if HERE.resolve().parent.parent != runner.ROOT.resolve() or not hasattr(
        oc.kernels(), "audit_results"
    ):
        raise ValueError("Use the disposable instrumentation package")
    proof = json.loads((DLL.parent / "report-4x256x768.json").read_bytes())
    if (
        proof["execution_fingerprint"] != execution_fingerprint()
        or proof["dll_sha256"] != sha256(DLL.read_bytes()).hexdigest()
    ):
        raise ValueError("Unqualified stage probe")
    with exclusive(), patch.object(runner, "worker", worker):
        if (LIVE / "supervisor.pid").exists() or (LIVE / "STOP").exists():
            raise ValueError("Live learner active or intentionally paused")
        folder = destination(runner.ROOT, name)
        runner.environment()
        preflight = runner.restart_gate()
        folder.mkdir()
        torch.set_num_threads(1)
        torch.manual_seed(515)
        shape = runner.SHAPES[1]
        model = PackedSchema15Model(shape, bf16=True)
        runner.initialize(model, STUDENT)
        actor = runner.snapshot(model, shape, 0)
        monitor = runner.Monitor(mp.get_context("spawn").Event())
        with monitor, runner.Groups(folder, shape, monitor, Bank(None, 0), {}) as groups:
            batch = groups.collect(0, actor, runner.PER_LANE, 1024)
            try:
                meta = dict(
                    preflight=preflight,
                    seconds=batch.seconds,
                    shard_bytes=batch.bytes,
                    native=proof["dll_sha256"],
                    fingerprint=execution_fingerprint(),
                    min_free_gib=monitor.minimum,
                    metrics=batch.metrics,
                )
                for lane in range(24):
                    for j in range(0, runner.PER_LANE, 1024):
                        batch.pop((lane, j))
            finally:
                batch.close()
        meta["workers"] = [json.loads((folder / f"native-{g}.json").read_bytes()) for g in range(8)]
        print(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    (build if args.build else collect)(args.name)
