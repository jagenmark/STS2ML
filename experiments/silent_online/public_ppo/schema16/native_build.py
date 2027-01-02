"""Build the separate S16 DLL into a new directory outside the checkout.

The private compilation unit shares S15's exact loading, CSR, attention, memo
and queue implementations. Two checked hooks apply the FP32 additions. The
original files and DLL remain untouched, and no ABI 1 symbols are exported.
"""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

from . import native
from .base import manifest
from .observation import ACTION_INDEX, CONTEXT_INDEX, contract

if "." in __package__:
    from ..schema15 import native_build as legacy
else:
    from schema15 import native_build as legacy


PIN = "93d94a2331375ca2e3cc9774f41a2d1174547afa8cfef0a363eff7a6b1a5d15f"


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"S15 native interface changed near {old!r}")
    return source.replace(old, new)


def _specialize(source):
    if hashlib.sha256(source.encode()).hexdigest() != PIN:
        raise ValueError("Requalify changed S15 kernels before building S16")
    core, dispatcher = source.split("// The size query validates", 1)
    core = _once(core, '#define API extern "C" __declspec(dllexport)', "#define API")
    core = _once(core, "static bool policy(", "template<class Hook>\nstatic bool policy(")
    core = _once(core, "ProjectionMemo *memo = nullptr)", "ProjectionMemo *memo, Hook &side)")
    gathered = "gather(a, r, base, board, actions, tmp);"
    core = _once(core, gathered, gathered + "\n    side.inject(board);")
    check = "if (!std::isfinite(logits[i]))"
    core = _once(core, check, "side.adjust(i, board, logits[i]);\n        " + check)
    # The outer owner embeds an unmodified S15 Input as its first member.
    # Compile both entry points against that same extended type. The original
    # size query, error paths, revalidation, worker and cache all stay intact.
    dispatch = "// The size query validates" + dispatcher
    dispatch = dispatch.replace("schema15_", "schema16_").replace("r.menu", "r.base.menu")
    dispatch = _once(dispatch, "input->menu", "input->base.menu")
    dispatch = _once(dispatch, '"S15_SCORE_PRIORITY"', '"S16_SCORE_PRIORITY"')
    return core + "\n#undef API\n", dispatch


def build(directory):
    folder = Path(directory).resolve(strict=True)
    if (
        not folder.is_dir()
        or folder.is_relative_to(manifest.HERE.resolve().parents[3])
        or any(p.lower().startswith("public-ppo-schema") for p in folder.parts)
    ):
        raise ValueError("Build into an existing isolated directory outside the checkout")
    library = folder / native.filename()
    if library.exists():
        raise FileExistsError(library)
    core, dispatch = _specialize((manifest.HERE / "schema15_native.cpp").read_text(encoding="utf8"))
    header = legacy.contract() + "\n" + "\n".join(
        (
            f"constexpr int Context = {len(CONTEXT_INDEX)}, ActionFields = {len(ACTION_INDEX)};",
            f"constexpr int ABI16 = {native.ABI};",
            "constexpr Byte manifest16[] = {" + ",".join(map(str, bytes.fromhex(contract()))) + "};",
        )
    )
    with tempfile.TemporaryDirectory(dir=folder, prefix="s16-compile-") as tmp:
        path = Path(tmp)
        for name, data in (("contract.h", header), ("core.inc", core), ("dispatch.inc", dispatch)):
            (path / name).write_text(data, encoding="utf-8")
        target = path / library.name
        subprocess.run(
            [
                "g++", "-std=c++20", "-O3", "-march=x86-64-v4", "-mavx512bf16",
                "-fno-math-errno", "-Wall", "-Wextra", "-Werror",
                "-Wno-maybe-uninitialized", "-Wno-uninitialized",
                "-shared", "-static", "-s", "-Wl,--no-insert-timestamp",
                "-I", path, "-I", manifest.HERE,
                Path(__file__).with_name("schema16_native.cpp").resolve(),
                "-lbcrypt", "-o", target,
            ],
            cwd=path, check=True,
        )
        with target.open("rb") as src, library.open("xb") as dst:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                dst.write(chunk)
    return library


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = build(parser.parse_args().directory)
    print(result, hashlib.sha256(result.read_bytes()).hexdigest())
