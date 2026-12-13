"""Private CPU-only shape probe. Never build in the actor or live runtime trees."""

import ctypes as C
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
PPO = ROOT / "experiments/silent_online/public_ppo"
ART = ROOT / "artifacts"
MAIN = ART / "public-ppo-schema13-v114-main"
CONTROL = ROOT / "perf04-runs/perf04_shared.dll"
BLAS = ART / "tools/schema10-actor-openblas/blas-build-SKYLAKEX/lib/libopenblas.a"
TOOLS = Path("C:/rtools45/x86_64-w64-mingw32.static.posix")
CONTROL_SHA = "a2eb00c97a7a1de334f2b5dd0a5f707ecaafef57d98f5846bf105cb9a61ec1b2"
BLAS_SHA = "79f7695039e7f3140bb7b3c81e77c561d88e775dcf0142ef4473268193035303"
ABI = 0x0A110400
WIDE_SHA = "0d75285947d99788c1a020ad7bb1104b6577c41e2fa02070f0d921e02def9c66"
GIB = 2 ** 30
SOURCES = {
    "schema10_actor.c": "d1feeb3c1092935aa79228f4430c06d41abebc66ca5c9e590cd128170a093985",
    "schema11_actor.c": "97e62ad82cb5eb149fc419d43dec66a6381ab9da0facc7bfcb005b1e259143a0",
    "schema12_actor.c": "0dfc1c3d89fd68f1a5808bb4ce9e77214d8b496058fbebf33e635fb80efa5f12",
    "schema13_actor.c": "e42957230f29422c505ba7df5e60b4a572be15b1d0cec30d82f9e8182de9540a",
    "schema13_token_panels.h": "763af17e0341c730e13a0c312f96123fc01845fe57b8dca0ccee711a832f8c82",
    "schema13_shared_panels.h": "4924e86491491ceb0c1224792b926f162ba91b2f98e3202b2f6a7924ab4209c2",
}


def changes(ffn):
    """Sizes in multiples of D. QKV + attention output + up + down share a panel."""
    if ffn not in (768, 1024):
        raise ValueError("Expected 3D or 4D private FFN")
    ratio = ffn // 256
    panel = 4 + 2 * ratio
    arena = 5 + ratio
    abi = ABI if ffn == 1024 else 0x0A110300
    return {
        "schema10_actor.c": [
            ("input_floats = 3 * token_floats", f"input_floats = {ratio} * token_floats", 1),
            ("input_floats = 2 * token_floats", f"input_floats = {ratio} * token_floats", 1),
            ("needed = 7 * token_floats", f"needed = {arena} * token_floats", 1),
            ("hidden + 2 * token_floats", f"hidden + {ratio} * token_floats", 1),
            ("UP, total_tokens, 2 * width, width", f"UP, total_tokens, {ratio} * width, width", 1),
            ("j < 2 * token_floats", f"j < {ratio} * token_floats", 1),
            ("DOWN, total_tokens, width, 2 * width", f"DOWN, total_tokens, width, {ratio} * width", 1),
        ],
        "schema11_actor.c": [
            ("actor->layers * 8 * width", f"actor->layers * {panel} * width", 2),
            ("3 * width, width, 2 * width, width", f"3 * width, width, {ratio} * width, width", 1),
            ("width, width, width, 2 * width}", f"width, width, width, {ratio} * width}}", 1),
            ("{0, 3, 4, 6}", f"{{0, 3, 4, {4 + ratio}}}", 1),
            ("8 * layer + offsets", f"{panel} * layer + offsets", 1),
        ],
        "schema12_actor.c": [("(size_t)7 * total_tokens", f"(size_t){arena} * total_tokens", 1)],
        "schema13_actor.c": [("return 0x000D0001;", f"return 0x{abi:08X};", 1)],
        "schema13_token_panels.h": [(" * 512", f" * {ffn}", 3), ("channels[512]", f"channels[{ffn}]", 1)],
        "schema13_shared_panels.h": [("STS2ML-s13-v1-", f"STS2ML-arch11-x{ratio}-", 1)],
    }


def sha(data):
    return hashlib.sha256(data).hexdigest()


def setup():
    """Limit this process only, before imports of numerical libraries."""
    if sys.platform != "win32" or "numpy" in sys.modules:
        raise RuntimeError("Run as a fresh Windows CLI process")
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    psutil.Process().cpu_affinity([max(psutil.Process().cpu_affinity())])
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[var] = "1"
    for var in list(os.environ):
        if var.startswith("PUBLIC_"):
            del os.environ[var]
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_COMMIT_SMITH="1", PUBLIC_SCHEMA13_FASTWIRE="1",
                      PUBLIC_PATCH_RUNTIME=str(ART / "public-ppo-schema13-v114-fast18b"),
                      PUBLIC_SCHEMA13_INFERENCE="native")
    sys.path.insert(0, str(PPO))


def guard():
    for path in (MAIN / "STOP", ART / "batch-walltime-ab/gpu-reserved.json", ROOT / "perf04-runs/main01.lock"):
        if path.exists():
            raise RuntimeError(f"Yield to {path.name}")
    journal = MAIN / "ram.jsonl"
    with journal.open("rb") as stream:
        stream.seek(max(0, journal.stat().st_size - 8192))
        sample = json.loads(stream.read().splitlines()[-1])
    free = min(psutil.virtual_memory().available, sample["available"]) / GIB
    commit = sample["commit_free"] / GIB
    disk = shutil.disk_usage(ROOT).free / GIB
    if (time.time() - journal.stat().st_mtime > 30 or sample["groups"]["dotnet"]["count"] != 24
            or free < 5.5 or commit < 8 or disk < 15):
        raise RuntimeError(f"Defer CPU probe, RAM {free:.2f}, commit {commit:.2f}, disk {disk:.2f} GiB")
    if psutil.Process().nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS:
        raise RuntimeError("Unexpected priority")
    return sample["segment"], free, commit, disk


def private_source(name, *, ffn=1024):
    src = (PPO / name).read_text(encoding="utf-8")
    if sha(src.encode()) != SOURCES[name]:
        raise RuntimeError(f"Review changed source {name}")
    for old, new, expected in (changes(ffn)[name] if ffn != 512 else ()):
        if src.count(old) != expected:
            raise RuntimeError(f"Unexpected match count for {old!r} in {name}")
        src = src.replace(old, new)
    return src


def build(*, actor_source=private_source, basename="arch11_ffn1024", base="0x1d7ca0000"):
    """Only create a never-used, private output. No cleanup of other runs."""
    guard()
    if sha(BLAS.read_bytes()) != BLAS_SHA or sha(CONTROL.read_bytes()) != CONTROL_SHA:
        raise RuntimeError("Review native dependencies")
    files = {name: actor_source(name) for name in SOURCES}
    if not basename.isidentifier() or not base.startswith("0x") or not base[2:].isalnum():
        raise ValueError("Invalid private build name")
    folder = Path(tempfile.mkdtemp(prefix="arch11-shape-", dir=ART))
    for name, src in files.items():
        (folder / name).write_text(src, encoding="utf-8", newline="\n")
    dll = folder / f"{basename}.dll"
    args = [TOOLS / "bin/gcc.exe", "-std=c17", "-O3", "-march=x86-64-v3", "-fno-math-errno",
            "-Wall", "-Wextra", "-Werror", "-s", "-I", TOOLS / "include", "-shared", "-static",
            f"-Wl,--no-insert-timestamp,--image-base,{base}", "-DPREPACK_SGEMM",
            "-DSCHEMA13_TOKEN_PANELS", "-DSCHEMA13_SHARED_PANELS", "-D_WIN32_WINNT=0x0A00",
            "-o", dll, folder / "schema13_actor.c", BLAS, "-lbcrypt"]
    subprocess.run(args, cwd=folder, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                   check=True, timeout=30)
    guard()
    return dll


def wide_library(path, abi=ABI):
    import schema13_native as native

    dll = native.open_library(13, path)
    for method, args, restype in (
        ("abi_version", [], C.c_int), ("deck_roles", [C.c_void_p, C.POINTER(C.c_int), C.c_int], C.c_int),
        ("pool_roles", [C.c_void_p, C.POINTER(C.c_int)], None), ("max_batch", [], C.c_int),
        ("pack_weights", [C.c_void_p, C.POINTER(C.c_void_p)], C.c_int),
        ("panel_status", [C.c_void_p], C.c_int), ("value_bins", [], C.c_int), ("value_max", [], C.c_float),
    ):
        fn = getattr(dll, "schema13_" + method)
        fn.argtypes, fn.restype = args, restype
    dll.max_batch = dll.schema13_max_batch()
    if (dll.schema13_abi_version(), dll.max_batch, dll.schema13_value_bins(), dll.schema13_value_max()) != (
            abi, 4, native.VALUE_BINS, native.VALUE_MAX):
        raise RuntimeError("Unexpected private ABI")
    return dll


@dataclass(frozen=True)
class Shape:
    layers: int
    heads: int
    ffn: int

    def __post_init__(self):
        if self.ffn not in (512, 768, 1024) or self.heads not in (4, 8) or self.layers not in (4, 5, 6):
            raise ValueError("Unsupported shape")

    @property
    def key(self):
        return f"L{self.layers}H{self.heads}F{self.ffn}"

    def make_weights(self, seed):
        import numpy as np
        import schema13_model as model

        # Shared input, candidate and critic heads. Never read a trained checkpoint.
        w = model.initialize(seed, 256, 8, self.layers)
        w["heads"] = np.array(self.heads)
        expected = model.actor_shapes(256, self.layers)
        if self.ffn != 512:
            rng = np.random.default_rng([seed, self.ffn])
            for i in range(self.layers):
                for name, size in ((f"up{i}", (256, self.ffn)), (f"down{i}", (self.ffn, 256))):
                    expected[name] = size
                    w[name] = rng.standard_normal(size, dtype=np.float32) * np.float32(0.08)
        return w, expected

    def actor(self, dll, seed, *, reader=False):
        import schema13_native as native

        if self.ffn == 768 or dll.schema13_abi_version() != (ABI if self.ffn == 1024 else 0x000D0001):
            raise ValueError("Wrong packed weight layout")
        w, expected = self.make_weights(seed)
        actor = native.NativeForward(dll, (256, self.heads, self.layers), expected)
        actor.bind(w, expected)
        if actor.panel_status != ("reader" if reader else "publisher"):
            raise RuntimeError(f"Unexpected panel binding {actor.panel_status}")
        return actor
