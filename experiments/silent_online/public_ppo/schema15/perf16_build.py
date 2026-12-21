"""Stage the pinned PERF-15 route-only sources and a private deck-pool switch."""

import argparse
from hashlib import sha256
import subprocess

from . import manifest, perf14_build

BASE = "94c81265e64763a771b3c124f836e95872516dd5"
ROUTE = "93efdf4de9244d4c154ad30d3077c3400152b7faa6f306244755a9eab8d6f824"
SOURCES = ("deck_cache.h", "perf16_build.py", "perf16_benchmark.py")


def edit(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Unexpected PERF-15 source near {old!r}")
    return src.replace(old, new)


def transform(cpp, stage):
    cpp = edit(
        cpp, "struct Cache {", '#include "deck_cache.h"\nstruct Cache {\n    DeckCache deck;'
    )
    cpp = edit(
        cpp,
        "        b.cached(row,specs,cache->get(row));",
        """        auto& ordinary = cache->get(row);
        if (use_deck_cache) cache->deck.pack(b, row, specs, ordinary);
        else b.cached(row, specs, ordinary);""",
    )
    cpp = edit(
        cpp,
        "PyMethodDef methods[] = {",
        """Obj deck_cache_stats(Obj, Obj capsule) try {
    const DeckCounts& d = capsule == Py_None ? deck_totals : cache_ptr(capsule)->deck;
    return Py_BuildValue("(KKKK)", d.csr_hits, d.csr_stores, d.parts_hits, d.parts_stores);
} ENTRY_END

PyMethodDef methods[] = {
    {"deck_cache_enabled", deck_cache_enabled, METH_O, nullptr},
    {"deck_cache_stats", deck_cache_stats, METH_O, nullptr},""",
    )
    stage = edit(
        stage,
        "auto& parts=cache->get(row).parts;",
        """auto& ordinary = cache->get(row).parts;
        auto& deck = cache->deck;
        const bool pooled = use_deck_cache && deck.row == row;
        auto& parts = pooled ? deck.parts : ordinary;""",
    )
    stage = edit(
        stage,
        "if (plan.size()<=64) parts.swap(plan);\n            return;\n        }",
        """if (pooled) {
                check(plan.size() == deck.ends.size(), "Inconsistent deck traversal");
                ++deck.parts_stores;
                ++deck_totals.parts_stores;
            }
            if (pooled || plan.size() <= 64) parts.swap(plan);
            return;
        }
        if (pooled) { ++deck.parts_hits; ++deck_totals.parts_hits; }""",
    )
    return cpp, stage


def build(name):
    perf14_build.stage(name, False)
    target = perf14_build.ROOT / name / "schema15"
    # Restore the baseline before the separate temperature experiment. Never
    # depend on an archived live folder or alter anything in the source tree.
    for file in (
        "live.py",
        "overlap_collect.py",
        "overlap_runner.py",
        "packed_learner.py",
        "s15_main.py",
    ):
        data = subprocess.check_output(["git", "show", f"{BASE}:./{file}"], cwd=manifest.HERE)
        (target / file).write_bytes(data)
    files = (
        *manifest.EXECUTION_FILES,
        "__init__.py",
        "perf14_build.py",
        "route_odds.h",
        "route_odds.py",
    )
    hashes = {f: sha256((target / f).read_text("utf8").encode()).hexdigest() for f in files}
    if manifest.digest(hashes) != ROUTE:
        raise ValueError("Unexpected route-only execution fingerprint")
    paths = (target / "native.cpp", target / "native_stage.h")
    for path, src in zip(paths, transform(*(p.read_text("utf8") for p in paths)), strict=True):
        path.write_text(src, encoding="utf8")
    for file in SOURCES:
        if not (target / file).is_file():
            raise FileNotFoundError(file)
    with (target / "__init__.py").open("a", encoding="utf8") as init:
        print(f"manifest.EXECUTION_FILES += {SOURCES!r}", file=init)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    build(parser.parse_args().name)
