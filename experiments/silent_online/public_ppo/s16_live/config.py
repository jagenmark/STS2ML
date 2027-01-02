"""Paths, runtime environment configuration, and native worker extension loader for Schema 16."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[4]
PUBLIC_PPO = REPO_ROOT / "experiments" / "silent_online" / "public_ppo"
SCRIPTS_DIR = REPO_ROOT / "scripts"
DEFAULT_LIVE_ROOT = REPO_ROOT.parent / "STS2ML-s16-live-main"
CPU_PYTHON = REPO_ROOT / ".venv" / "cpu" / "Scripts" / "python.exe"
ROCM_PYTHON = REPO_ROOT / ".venv" / "rocm" / "Scripts" / "python.exe"

# Model & training hyperparameters (Production 19 + Win20).
SHAPE = (4, 256, 768)
MICRO_ROWS = 512
EFFECTIVE_ROWS = 8192
ROWS_PER_UPDATE = 98304
PER_LANE_ROWS = 4096
PRACTICE_LANES = 6
SHUFFLE_CHUNK = 8
EPOCHS = 2
LEARNING_RATE = 0.000125
MACRO_LAMBDA = 0.98
COMBAT_LAMBDA = 0.95
MACRO_ENTROPY = 0.025
COMBAT_ENTROPY = 0.01
WIN_BCE_COEF = 0.25
CHECKPOINT_EVERY = 64
MILESTONE_STEP = 512
ORIGIN_S15_VERSION = 8704
ORIGIN_S15_RECEIPT = "6d9177303369af15880789a7786817c13f965524b3f57f299a71617de85fb77c"
EXPECTED_EXECUTION = "297274607a0e14888bfb73103ada63bb6889c5b9eb994ca953fb5b0c16f6e218"


def ensure_import_paths() -> None:
    """Put public_ppo and scripts on sys.path once (idempotent)."""
    for folder in (str(PUBLIC_PPO), str(SCRIPTS_DIR)):
        if folder not in sys.path:
            sys.path.insert(0, folder)


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def restore_inherited_acl(*paths: Path) -> None:
    """Restore inherited Windows directory ACLs on files created inside 0o700 temp dirs."""
    if os.name != "nt":
        return
    import subprocess

    for path in paths:
        if path.exists():
            subprocess.run(
                ["icacls", str(path), "/reset", "/Q"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )


def atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically in the same directory, preserving inherited Windows ACLs."""
    raw = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def runtime_dir(live_root: Path = DEFAULT_LIVE_ROOT) -> Path:
    return live_root / "runtime"


def runtime_env(live_root: Path = DEFAULT_LIVE_ROOT, *, gap: str = "gap-v10") -> dict[str, str]:
    """Build clean environment variables pointing at permanent runtime binaries."""
    rt = runtime_dir(live_root).resolve(strict=True)
    dll = next(rt.glob("schema16_native-*.dll")).resolve(strict=True)
    codec = next(rt.glob("_s16_public-*.pyd")).resolve(strict=True)
    host = (rt / "host").resolve(strict=True)
    parity = (Path(__file__).with_name("parity-346c704e.json")).resolve(strict=True)
    return {
        "STS2_S14_BANK": "silent-mix-v2",
        "STS2_S14_HUMAN": "human-mix-v3",
        "STS2_S14_GAP": gap,
        "STS2_S14_NATIVE_BF16": "1",
        "STS2_S14_GROUP_CACHE": "1",
        "S15_EARLY_SEND": "1",
        "S16_DISPATCH": "early",
        "S16_HOST": str(host),
        "S16_ABI2": str(dll),
        "S16_ABI2_SHA256": sha256_file(dll),
        "S16_PUBLIC_CODEC": str(codec),
        "S16_PUBLIC_CODEC_SHA256": sha256_file(codec),
        "S16_EVAL_PARITY": str(parity),
        "S16_EVAL_PARITY_DIGEST": "7be75a3f633ce73bada854b1e56bcb5852e846dcb5b8b9a46be5fc1a523a9893",
        "S16_RUNTIME_DIR": str(rt),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def apply_runtime_env(live_root: Path = DEFAULT_LIVE_ROOT, *, gap: str = "gap-v10") -> dict[str, str]:
    env = runtime_env(live_root, gap=gap)
    os.environ.update(env)
    return env


def load_runtime(live_root: Path = DEFAULT_LIVE_ROOT):
    """Load the Schema 16 native actor DLL and headless C# host bundle."""
    ensure_import_paths()
    env = apply_runtime_env(live_root)
    from schema16 import checkpoint, native

    library = native.Library(Path(env["S16_ABI2"]), env["S16_ABI2_SHA256"])
    runtime = checkpoint.Runtime(library, Path(env["S16_HOST"]))
    runtime.identity()
    return runtime


def free_disk_gib(path: Path = REPO_ROOT) -> float:
    return shutil.disk_usage(path).free / (1 << 30)


def free_ram_commit_gib() -> tuple[float, float]:
    import ctypes

    status = (ctypes.c_ulonglong * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot sample Windows memory headroom")
    return status[2] / (1 << 30), status[4] / (1 << 30)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load native helper {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def install_worker_variants(rt_dir: Path):
    """Install the three compiled worker speedups (visibility, loop, IR codec) from runtime/variants."""
    ensure_import_paths()
    from schema15 import overlap_collect as oc
    import schema14_env as env

    variants_root = rt_dir / "variants"
    wrap = lambda conn: conn  # noqa: E731
    with contextlib.ExitStack() as stack:
        vis_dir = variants_root / "n10vis1"
        if (vis_dir / "_visibility.pyd").is_file():
            vis_mod = _load_module("_visibility", vis_dir / "_visibility.pyd")
            publish = vis_mod.bind(env._public, env._FIELDS, oc.overlap_extension()._RowCache)
            stack.enter_context(patch.object(env, "_public", publish))

        loop_dir = variants_root / "n10loop1"
        if (loop_dir / "receipt.json").is_file():
            rec = json.loads((loop_dir / "receipt.json").read_bytes())
            loop_mod = _load_module("_s16_loop", loop_dir / rec["binary"])
            drive_mod = _load_module("_loop_overlay", loop_dir / "drive.py")
            stack.enter_context(
                patch.object(oc, "pipeline", drive_mod.pipeline_for(oc, loop_mod.drive, None))
            )

        ir_dir = variants_root / "n10ir35"
        if (ir_dir / "receipt.json").is_file():
            rec = json.loads((ir_dir / "receipt.json").read_bytes())
            shim = _load_module("_ir_bootstrap", ir_dir / "collector_ir.py")
            wrap = stack.enter_context(
                shim.worker_scope(
                    encoder_sha256=rec["input"]["encoder"],
                    adapter_sha256=rec["sources"]["adapter.py"],
                    dll_sha256=rec["sha256"],
                )
            )
        yield wrap
