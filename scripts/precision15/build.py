"""Build the experimental actor without installing it. Run under the CPU venv."""
import ctypes as C
from pathlib import Path
import subprocess
import sys

from common import guard, np, save
from schema15.native_build import HERE, contract
from schema15.overlap_runner import digest


def build(path):
    guard()
    path.mkdir(exist_ok=True)
    src = (HERE / "schema15_native.cpp").read_text(encoding="utf-8")
    for before, after in (
        ("#include <vector>", "#include <vector>\n#include <memory>"),
        ("struct Linear {", '#include "int8.h"\nstruct Linear {'),
        ("    bool reduced;", "    bool reduced;\n    std::shared_ptr<Quant8> quant;"),
        ("int(t.entry.rows), t.entry.type == 2};",
         "int(t.entry.rows), t.entry.type == 2, quantize(prefix, t)};"),
        ("    if (l.reduced) return panels<true, Accumulate>",
         "    if (l.quant) return project8<Accumulate>(*l.quant,l.in,l.out,l.bias,n,x,y);\n"
         "    if (l.reduced) return panels<true, Accumulate>"),
    ):
        if src.count(before) != 1:
            raise ValueError(f"Native source drift at {before}")
        src = src.replace(before, after)
    (path / "contract.h").write_text(contract(), encoding="ascii")
    (path / "probe.cpp").write_text(src, encoding="utf-8")
    lib = path / "int8.dll"
    if lib.exists():
        raise FileExistsError(lib)
    cmd = ["g++", "-std=c++20", "-O3", "-march=x86-64-v4", "-mavx512bf16", "-mavx512vnni",
           "-fno-math-errno", "-Wall", "-Wextra", "-Werror", "-Wno-maybe-uninitialized",
           "-Wno-uninitialized", "-shared", "-static", "-s", "-Wl,--no-insert-timestamp",
           "-I", str(HERE), "-I", str(Path(__file__).resolve().parent),
           "probe.cpp", "-lbcrypt", "-o", lib.name]
    subprocess.run(cmd, cwd=path, check=True)
    return lib


def verify(lib):
    """Compare native output with an independent integer reference including tails."""
    dll = C.CDLL(str(lib))
    dll.probe_linear.argtypes = [C.c_void_p]*4 + [C.c_int]*4
    rng = np.random.default_rng(1801)
    peak = 0.
    count = 0
    for affine in (0, 1):
        if not dll.probe_config(31, affine):
            raise RuntimeError("Missing VNNI")
        for n in [*range(1, 13), 35, 48, 49, 97]:
            k = (256, 768, 1024)[n % 3]
            w = rng.standard_normal((64, k), dtype=np.float32) * np.float32(.03)
            w.view(np.uint32)[:] &= np.uint32(0xffff0000)
            w[0] = 0
            packed = (w.view(np.uint32) >> 16).astype(np.uint16)
            packed = packed.reshape(2, 32, k//2, 2).transpose(0, 2, 1, 3).copy()
            ws = np.abs(w).max(1, keepdims=True) / 127
            ws[ws == 0] = 1
            wi = np.rint(w / ws).astype(np.int32)
            x = rng.standard_normal((n, k), dtype=np.float32)
            if n > 2:
                x[0] = 0
                x[1] = np.abs(x[1])
                x[2] = -np.abs(x[2])
            bias = rng.standard_normal(64, dtype=np.float32)
            hi = np.maximum(0, x.max(1, keepdims=True))
            lo = np.minimum(0, x.min(1, keepdims=True))
            xs = (hi-lo)/255 if affine else np.maximum(hi, -lo)/127
            xs[xs == 0] = 1
            zp = np.rint(-lo*(1/xs)) if affine else 128
            xi = (np.clip(np.rint(x*(1/xs)) + zp, 0, 255) - zp).astype(np.int32)
            y = rng.standard_normal((n, 64), dtype=np.float32)
            ref = (xi @ wi.T).astype(np.float32) * (xs * ws.T) + bias
            if n % 2:
                ref += y
            ok = dll.probe_linear(*(v.ctypes.data for v in (packed, bias, x, y)), n, k, 64, n % 2)
            if ok != 1:
                raise RuntimeError("Linear test failed")
            np.testing.assert_allclose(y, ref, rtol=2e-6, atol=2e-6)
            peak = max(peak, float(np.max(np.abs(y - ref))))
            count += 1
    return dict(cases=count, max_abs=peak, dll=digest(lib))


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    lib = build(path)
    result = verify(lib)
    print(result)
    save(path / "build.json", result)
