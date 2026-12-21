"""Materialize a versioned qualification build. The v51 runtime and proof stay intact."""

import argparse
import shutil

from . import manifest
from .collection_audit import destination
from .native_actor import DLL
from .overlap_runner import ROOT


def stage(name, combat):
    src = manifest.HERE
    folder = destination(ROOT, name)
    folder.mkdir()
    target = folder / "schema15"
    target.mkdir()
    for path in src.iterdir():
        if path.is_file():
            shutil.copyfile(path, target / path.name)
    shutil.copytree(src / "tests", target / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    for filename in (
        "schema10_ids.json",
        "schema10_ids_v0114.json",
        "schema14_vocab_content.json",
        "schema14_event_rules.py",
        "schema14_public.py",
        "schema14_actions.py",
    ):
        shutil.copyfile(src.parent / filename, folder / filename)
    for binary in (DLL, DLL.parent / "fp32" / DLL.name):
        output = target / binary.relative_to(src)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(binary, output)

    # Extend only the private build's CPython method table. Keep the public manifest,
    # native actor DLL and all restore gates unchanged. Bind every added source.
    files = ["__init__.py", "perf14_build.py", "route_odds.h", "route_odds.py"]
    methods = ["route_plan", "route_odds"]
    if combat:
        files += ["combat_projection.h", "combat_projection.py", "perf14_benchmark.py"]
        methods.append("combat_project")
    for filename in files:
        if not (target / filename).is_file():
            raise FileNotFoundError(filename)
    cpp = target / "native.cpp"
    source = cpp.read_text(encoding="utf8")
    marker = "PyMethodDef methods[] = {"
    if source.count(marker) != 1:
        raise ValueError("Unexpected kernel layout")
    includes = [f'#include "{f}"' for f in files if f.endswith(".h")]
    entries = [f'    {{"{m}", {m}, METH_VARARGS, nullptr}},' for m in methods]
    cpp.write_text(
        source.replace(marker, "\n".join([*includes, marker, *entries])), encoding="utf8"
    )
    with (target / "__init__.py").open("a", encoding="utf8") as init:
        print("\nfrom . import manifest", file=init)
        print(f"manifest.EXECUTION_FILES += {tuple(files)!r}", file=init)
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--combat", action="store_true")
    args = parser.parse_args()
    stage(args.name, args.combat)
