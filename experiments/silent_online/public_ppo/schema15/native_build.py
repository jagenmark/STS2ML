"""Build the isolated ABI 1 DLL with Rtools45. Run with the CPU Python."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "schema15"

from .export import _bytes, _layout
from .manifest import LAYOUTS, VOCAB
from .model import SHAPES
from .packed_batch import scale_table

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[3] / "artifacts/s15-phase2b-qual/native"


def contract():
    """Only the six exact canonical headers are valid, including all tensor spans."""
    tables = []
    layouts = []
    for shape in SHAPES:
        for reduced in (False, True):
            header, entries, size = _layout(shape, reduced)
            name = f"header{len(tables)}"
            tables.append(f"constexpr unsigned char {name}[] = {{{','.join(map(str, header))}}};")
            offset = entries["scales"][2]
            layouts.append(f"{{{name},sizeof({name}),{size},{offset}}}")
    scales = hashlib.sha256(_bytes(scale_table("cpu"))).digest()
    rules = [
        (
            len(r.fields),
            r.fields.index(r.designated) if r.designated else -1,
            int(r.designated == "payable_cost"),
        )
        for r in LAYOUTS
    ]
    return "\n".join(
        [
            *tables,
            "constexpr Contract contracts[] = {" + ",".join(layouts) + "};",
            "constexpr unsigned char scale_hash[] = {" + ",".join(map(str, scales)) + "};",
            "constexpr Rule rules[] = {" + ",".join(f"{{{n},{j},{k}}}" for n, j, k in rules) + "};",
            f"constexpr int tag_limit = {len(VOCAB)};",
        ]
    )


def build(*, fp32_only=False):
    folder = DEST / "fp32" if fp32_only else DEST
    folder.mkdir(parents=True, exist_ok=True)
    lib = folder / "schema15_native.dll"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        (path / "contract.h").write_text(contract(), encoding="ascii")
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-march=x86-64-v4",
                *(["-DFP32_ONLY"] if fp32_only else ["-mavx512bf16"]),
                "-fno-math-errno",
                "-Wall",
                "-Wextra",
                "-Werror",
                # GCC's AVX-512 headers use undefined merge operands for full masks.
                "-Wno-maybe-uninitialized",
                "-Wno-uninitialized",
                "-shared",
                "-static",
                "-s",
                "-Wl,--no-insert-timestamp",
                "-I",
                path,
                HERE / "schema15_native.cpp",
                "-lbcrypt",
                "-o",
                path / lib.name,
            ],
            cwd=path,
            check=True,
        )
        (path / lib.name).replace(lib)
    return lib


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-only", action="store_true", help="AVX-512 without BF16")
    print(build(**vars(parser.parse_args())))
