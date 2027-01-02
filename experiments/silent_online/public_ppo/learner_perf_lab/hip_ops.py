"""Opt-in HIP kernel fusion binding, offline gfx1201 compiler, and exact CPU/PyTorch fallbacks.

SAFETY & DESIGN:
- Importing this module NEVER initializes HIP, loads amdhip64_7.dll, or probes any GPU.
- Offline compilation targets gfx1201 explicitly using amdclang++ + clang-offload-bundler
  from the local ROCm SDK wheel with ZERO MSVC / Windows Kits dependency.
- Runtime execution uses ctypes against amdhip64_7.dll (hipModuleLoadData / hipModuleLaunchKernel)
  on the caller's exact PyTorch device and current HIP stream.
- All backward parameter reductions are deterministic 2-stage sums (zero float atomics).
- Unsupported dtypes, layouts, shapes, or non-contiguous tensors fail closed (ValueError)
  when fallback=False, or dispatch cleanly to exact PyTorch reference when fallback=True.
- Never modifies schema15/, schema16/, fast_learner.py, or live training files.
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Any

import torch
from torch.nn import functional as F

if __package__ and "." in __package__:
    from ..schema15.manifest import LAYOUTS
    from ..schema15.model import Policy
    from ..schema15.packed_batch import PublicBatch, scale_table
    from ..schema15.packed_model import _BF16Product, _BF16ProductCached, _board_read, _sdpa, packed_attention, project
else:
    from schema15.manifest import LAYOUTS
    from schema15.model import Policy
    from schema15.packed_batch import PublicBatch, scale_table
    from schema15.packed_model import _BF16Product, _BF16ProductCached, _board_read, _sdpa, packed_attention, project

HERE = Path(__file__).resolve().parent
HIP_SOURCE = HERE / "hip_kernels.hip"
DEFAULT_ARCH = "gfx1201"
DEFAULT_BUILD_DIR = Path(tempfile.gettempdir()) / "sts2ml-hip-fusion-lab"
N_LAYOUTS = len(LAYOUTS)

# HIP launch extra parameter tags (from hip/hip_runtime_api.h lines 669-671)
_HIP_LAUNCH_PARAM_BUFFER_POINTER = ctypes.c_void_p(1)
_HIP_LAUNCH_PARAM_BUFFER_SIZE = ctypes.c_void_p(2)
_HIP_LAUNCH_PARAM_END = ctypes.c_void_p(3)

EXPECTED_KERNELS = (
    "fused_sparse_scatter_f32",
    "fused_bias_gelu_f32_to_f32_fwd",
    "fused_bias_gelu_f32_to_bf16_fwd",
    "fused_bias_gelu_vec4_to_f32_fwd",
    "fused_bias_gelu_vec4_to_bf16_fwd",
    "fused_bias_gelu_bwd_f32_stage1",
    "fused_bias_gelu_bwd_bf16_stage1",
    "reduce_partials_f32_stage2",
    "layernorm_d256_fwd",
    "fused_res_bias_layernorm_d256_fwd",
    "fused_res_layernorm_d256_fwd",
    "fused_layernorm_gelu_d256_fwd",
    "layernorm_d256_bwd_stage1",
    "fused_res_bias_layernorm_d256_bwd_stage1",
    "fused_res_layernorm_d256_bwd_stage1",
    "fused_layernorm_gelu_d256_bwd_stage1",
)

# Exact parameter byte sizes verified against llvm-readobj --notes for gfx1201
KERNEL_KERNARG_FORMATS = {
    "fused_sparse_scatter_f32": ("<7Q3i", 68),
    "fused_bias_gelu_f32_to_f32_fwd": ("<4Q2i", 40),
    "fused_bias_gelu_f32_to_bf16_fwd": ("<4Q2i", 40),
    "fused_bias_gelu_vec4_to_f32_fwd": ("<4Q2i", 40),
    "fused_bias_gelu_vec4_to_bf16_fwd": ("<4Q2i", 40),
    "fused_bias_gelu_bwd_f32_stage1": ("<4Q3i", 44),
    "fused_bias_gelu_bwd_bf16_stage1": ("<4Q3i", 44),
    "reduce_partials_f32_stage2": ("<2Q2i", 24),
    "layernorm_d256_fwd": ("<6Qfi", 56),
    "fused_res_bias_layernorm_d256_fwd": ("<9Qfi", 80),
    "fused_res_layernorm_d256_fwd": ("<8Qfi", 72),
    "fused_layernorm_gelu_d256_fwd": ("<7Qfi", 64),
    "layernorm_d256_bwd_stage1": ("<8Q2i", 72),
    "fused_res_bias_layernorm_d256_bwd_stage1": ("<10Q2i", 88),
    "fused_res_layernorm_d256_bwd_stage1": ("<9Q2i", 80),
    "fused_layernorm_gelu_d256_bwd_stage1": ("<9Q2i", 80),
}


@dataclass(frozen=True)
class KernelMetadata:
    name: str
    vgpr_count: int
    sgpr_count: int
    vgpr_spill_count: int
    sgpr_spill_count: int
    group_segment_fixed_size: int
    private_segment_fixed_size: int
    kernarg_segment_size: int
    wavefront_size: int


def find_rocm_sdk_root() -> Path:
    """Locate the local ROCm SDK root purely from the filesystem (no GPU probing)."""
    env_root = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    candidates = []
    if env_root:
        candidates.append(Path(env_root))
    repo_root = HERE.parents[3]
    candidates.append(repo_root / ".venv" / "rocm" / "Lib" / "site-packages" / "_rocm_sdk_core")
    for cand in candidates:
        if (cand / "lib" / "llvm" / "bin" / "amdclang++.exe").is_file():
            return cand.resolve()
        if (cand / "lib" / "llvm" / "bin" / "amdclang++").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate ROCm SDK with amdclang++ (checked ROCM_PATH, HIP_PATH, .venv/rocm)."
    )


def _source_digest() -> str:
    return hashlib.sha256(HIP_SOURCE.read_bytes()).hexdigest()[:16]


def hsaco_path(arch: str = DEFAULT_ARCH, build_dir: Path | None = None) -> Path:
    root = Path(build_dir or os.environ.get("STS2_HIP_BUILD_DIR", DEFAULT_BUILD_DIR))
    return root / f"hip_kernels-{arch}-{_source_digest()}.hsaco"


def compile_hip_hsaco(
    *,
    arch: str = DEFAULT_ARCH,
    build_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Compile hip_kernels.hip offline to a raw ELF64 AMDGPU .hsaco code object.

    Requires NO MSVC, NO host C++ stdlib, and NO GPU access.
    Refuses to write build artifacts inside the git checkout.
    """
    if not arch.startswith("gfx"):
        raise ValueError(f"Expected AMDGPU arch like gfx1201, got {arch!r}")
    root = Path(build_dir or os.environ.get("STS2_HIP_BUILD_DIR", DEFAULT_BUILD_DIR)).resolve()
    repo_root = HERE.parents[3].resolve()
    if root.is_relative_to(repo_root):
        raise ValueError(f"Refusing to write HIP build artifacts inside checkout: {root}")
    root.mkdir(parents=True, exist_ok=True)
    dest = hsaco_path(arch, root)
    if dest.is_file() and not force:
        return dest

    rocm = find_rocm_sdk_root()
    exe_suffix = ".exe" if os.name == "nt" else ""
    amdclang = rocm / "lib" / "llvm" / "bin" / f"amdclang++{exe_suffix}"
    bundler = rocm / "lib" / "llvm" / "bin" / f"clang-offload-bundler{exe_suffix}"
    bitcode = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"
    if not bitcode.is_dir():
        raise FileNotFoundError(f"Missing AMDGPU bitcode directory: {bitcode}")

    with tempfile.TemporaryDirectory(dir=root, prefix=f"build-{arch}-") as work:
        bundle = Path(work) / "kernels.bundle"
        raw = Path(work) / "kernels.hsaco"
        subprocess.run(
            [
                str(amdclang),
                "-x", "hip",
                "-std=c++20",
                "--cuda-device-only",
                f"--offload-arch={arch}",
                "-fno-gpu-rdc",
                "-nogpuinc",
                f"--rocm-path={rocm}",
                f"--hip-device-lib-path={bitcode}",
                "-O3",
                "-Wall", "-Wextra", "-Werror",
                str(HIP_SOURCE.resolve()),
                "-o", str(bundle),
            ],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [
                str(bundler),
                "-unbundle",
                "-type=o",
                f"-targets=hipv4-amdgcn-amd-amdhsa--{arch}",
                f"-input={bundle}",
                f"-output={raw}",
            ],
            cwd=work,
            check=True,
        )
        data = raw.read_bytes()
        if len(data) < 64 or data[:4] != b"\x7fELF":
            raise RuntimeError(f"Unbundled output is not a valid ELF64 code object ({len(data)} bytes)")
        tmp_dest = root / (dest.name + f".{os.getpid()}.tmp")
        tmp_dest.write_bytes(data)
        tmp_dest.replace(dest)
    return dest


def inspect_hsaco_metadata(path: Path) -> dict[str, KernelMetadata]:
    """Parse AMDGPU kernel metadata from a compiled .hsaco using llvm-readobj (CPU-only)."""
    rocm = find_rocm_sdk_root()
    exe_suffix = ".exe" if os.name == "nt" else ""
    readobj = rocm / "lib" / "llvm" / "bin" / f"llvm-readobj{exe_suffix}"
    proc = subprocess.run(
        [str(readobj), "--notes", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    meta: dict[str, KernelMetadata] = {}
    cur: dict[str, Any] = {}
    in_kernels = False
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if line == "amdhsa.kernels:":
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if line.startswith("- .args:") or line == "amdhsa.target:":
            if "name" in cur:
                nm = str(cur["name"])
                meta[nm] = KernelMetadata(
                    name=nm,
                    vgpr_count=int(cur.get("vgpr_count", 0)),
                    sgpr_count=int(cur.get("sgpr_count", 0)),
                    vgpr_spill_count=int(cur.get("vgpr_spill_count", 0)),
                    sgpr_spill_count=int(cur.get("sgpr_spill_count", 0)),
                    group_segment_fixed_size=int(cur.get("group_segment_fixed_size", 0)),
                    private_segment_fixed_size=int(cur.get("private_segment_fixed_size", 0)),
                    kernarg_segment_size=int(cur.get("kernarg_segment_size", 0)),
                    wavefront_size=int(cur.get("wavefront_size", 0)),
                )
            cur = {}
            if line == "amdhsa.target:":
                break
        for key in (
            "name",
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "group_segment_fixed_size",
            "private_segment_fixed_size",
            "kernarg_segment_size",
            "wavefront_size",
        ):
            prefix = f".{key}:"
            if line.startswith(prefix):
                cur[key] = line[len(prefix):].strip()
    if "name" in cur:
        nm = str(cur["name"])
        meta[nm] = KernelMetadata(
            name=nm,
            vgpr_count=int(cur.get("vgpr_count", 0)),
            sgpr_count=int(cur.get("sgpr_count", 0)),
            vgpr_spill_count=int(cur.get("vgpr_spill_count", 0)),
            sgpr_spill_count=int(cur.get("sgpr_spill_count", 0)),
            group_segment_fixed_size=int(cur.get("group_segment_fixed_size", 0)),
            private_segment_fixed_size=int(cur.get("private_segment_fixed_size", 0)),
            kernarg_segment_size=int(cur.get("kernarg_segment_size", 0)),
            wavefront_size=int(cur.get("wavefront_size", 0)),
        )
    return meta


# ---------------------------------------------------------------------------
# Lazy HIP Runtime Loader (NEVER touched unless a HIP tensor op is called!)
# ---------------------------------------------------------------------------

class _HipRuntime:
    """Thin ctypes wrapper around amdhip64_7.dll for launching precompiled .hsaco kernels."""

    def __init__(self, arch: str = DEFAULT_ARCH):
        if not torch.version.hip:
            raise RuntimeError("PyTorch was not built with ROCm/HIP support")
        rocm = find_rocm_sdk_root()
        dll_candidates = [
            rocm / "bin" / "amdhip64_7.dll",
            rocm / "bin" / "amdhip64_6.dll",
            rocm / "lib" / "libamdhip64.so",
        ]
        dll_path = next((p for p in dll_candidates if p.is_file()), None)
        if dll_path is None:
            raise FileNotFoundError(f"Could not find amdhip64 runtime library under {rocm}")
        if os.name == "nt":
            self._dll_dir_handle = os.add_dll_directory(str(dll_path.parent))
        self.lib = ctypes.CDLL(str(dll_path))
        self.lib.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.hipModuleLoadData.restype = ctypes.c_int
        self.lib.hipModuleUnload.argtypes = [ctypes.c_void_p]
        self.lib.hipModuleUnload.restype = ctypes.c_int
        self.lib.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.hipModuleGetFunction.restype = ctypes.c_int
        self.lib.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.hipModuleLaunchKernel.restype = ctypes.c_int
        self.lib.hipGetErrorString.argtypes = [ctypes.c_int]
        self.lib.hipGetErrorString.restype = ctypes.c_char_p

        self.arch = arch
        self._hsaco_bytes = compile_hip_hsaco(arch=arch).read_bytes()
        self._modules: dict[int, ctypes.c_void_p] = {}
        self._funcs: dict[tuple[int, str], ctypes.c_void_p] = {}
        atexit.register(self._unload_all)

    def _check(self, err: int, what: str) -> None:
        if err != 0:
            msg = self.lib.hipGetErrorString(err)
            text = msg.decode("utf-8", errors="replace") if msg else f"code {err}"
            raise RuntimeError(f"{what} failed: {text} ({err})")

    def _get_func(self, device: torch.device, name: str) -> ctypes.c_void_p:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, name)
        fn = self._funcs.get(key)
        if fn is not None:
            return fn
        mod = self._modules.get(dev_idx)
        if mod is None:
            with torch.cuda.device(dev_idx):
                mod = ctypes.c_void_p()
                buf = ctypes.create_string_buffer(self._hsaco_bytes, len(self._hsaco_bytes))
                self._check(self.lib.hipModuleLoadData(ctypes.byref(mod), buf), "hipModuleLoadData")
                self._modules[dev_idx] = mod
        fn = ctypes.c_void_p()
        self._check(
            self.lib.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii")),
            f"hipModuleGetFunction({name})",
        )
        self._funcs[key] = fn
        return fn

    def launch(
        self,
        device: torch.device,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared_mem: int,
        *args: Any,
    ) -> None:
        fmt, expected_size = KERNEL_KERNARG_FORMATS[name]
        packed = struct.pack(fmt, *args)
        if len(packed) != expected_size:
            raise RuntimeError(f"Kernarg size mismatch for {name}: {len(packed)} != {expected_size}")
        arg_buf = ctypes.create_string_buffer(packed, len(packed))
        arg_size = ctypes.c_size_t(len(packed))
        extra = (ctypes.c_void_p * 5)(
            _HIP_LAUNCH_PARAM_BUFFER_POINTER,
            ctypes.cast(arg_buf, ctypes.c_void_p),
            _HIP_LAUNCH_PARAM_BUFFER_SIZE,
            ctypes.cast(ctypes.byref(arg_size), ctypes.c_void_p),
            _HIP_LAUNCH_PARAM_END,
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        fn = self._get_func(device, name)
        self._check(
            self.lib.hipModuleLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                shared_mem,
                stream,
                None,
                extra,
            ),
            f"hipModuleLaunchKernel({name})",
        )

    def _unload_all(self) -> None:
        for dev_idx, mod in list(self._modules.items()):
            try:
                self.lib.hipModuleUnload(mod)
            except Exception:
                pass
        self._modules.clear()
        self._funcs.clear()


_RUNTIME_CACHE: dict[str, _HipRuntime] = {}


def _get_runtime(arch: str = DEFAULT_ARCH) -> _HipRuntime:
    rt = _RUNTIME_CACHE.get(arch)
    if rt is None:
        rt = _HipRuntime(arch)
        _RUNTIME_CACHE[arch] = rt
    return rt


@lru_cache(maxsize=4)
def _flag_bits(device: str = "cpu") -> torch.Tensor:
    return torch.arange(5, device=device, dtype=torch.uint8)


def _is_aligned16(t: torch.Tensor | None) -> bool:
    return t is None or (t.data_ptr() % 16 == 0)


def _rows_and_grid(n_rows: int, *, max_blocks: int = 64, align: int = 4) -> tuple[int, int]:
    """Choose deterministic rows_per_block and grid_size with grid_size <= max_blocks."""
    if n_rows <= 0:
        return align, 0
    raw = (n_rows + max_blocks - 1) // max_blocks
    rows_per_block = max(align, ((raw + align - 1) // align) * align)
    grid = (n_rows + rows_per_block - 1) // rows_per_block
    return rows_per_block, grid


# ---------------------------------------------------------------------------
# Reference / Oracle implementations (exact PyTorch FP32/BF16 semantics)
# ---------------------------------------------------------------------------

def scatter_reference(sparse, *, validate: bool = False) -> torch.Tensor:
    """Exact PyTorch reference matching schema15 SparseSlice.scatter(), including empty cases."""
    n_rows = int(sparse.flags.numel())
    nnz = int(sparse.values.numel())
    if validate:
        _validate_sparse_host(sparse)
    dense = sparse.values.new_zeros((n_rows, 128), dtype=torch.float32)
    if n_rows == 0:
        return dense
    if nnz > 0:
        rows = (
            sparse.rows.to(torch.long)
            if sparse.rows is not None
            else torch.repeat_interleave(sparse.offsets.diff(), output_size=nnz).to(torch.long)
        )
        j = sparse.ordinals.to(torch.long)
        s = scale_table(str(sparse.values.device))[sparse.layout_id.to(torch.long)[rows], j]
        x = sparse.values
        view = dense[:, :120].view(-1, 40, 3)
        view[rows, j, 0] = 1.0
        view[rows, j, 1] = (x / s).clamp(-4.0, 4.0)
        view[rows, j, 2] = x.abs().log1p().copysign(x) * 0.125
    bits = _flag_bits(str(sparse.flags.device))
    dense[:, 120:125] = ((sparse.flags[:, None] >> bits) & 1).to(torch.float32)
    return dense


def _validate_sparse_host(sparse) -> None:
    offsets = sparse.offsets
    layout_id = sparse.layout_id
    flags = sparse.flags
    ordinals = sparse.ordinals
    values = sparse.values
    dev = values.device
    if any(t.device != dev for t in (offsets, layout_id, flags, ordinals)):
        raise ValueError("SparseSlice tensors must reside on the same device")
    if offsets.dtype != torch.int32 or offsets.ndim != 1 or not offsets.is_contiguous():
        raise ValueError("SparseSlice.offsets must be contiguous 1D int32")
    if layout_id.dtype != torch.uint16 or layout_id.ndim != 1 or not layout_id.is_contiguous():
        raise ValueError("SparseSlice.layout_id must be contiguous 1D uint16")
    if flags.dtype != torch.uint8 or flags.ndim != 1 or not flags.is_contiguous():
        raise ValueError("SparseSlice.flags must be contiguous 1D uint8")
    if ordinals.dtype != torch.uint8 or ordinals.ndim != 1 or not ordinals.is_contiguous():
        raise ValueError("SparseSlice.ordinals must be contiguous 1D uint8")
    if values.dtype != torch.float32 or values.ndim != 1 or not values.is_contiguous():
        raise ValueError("SparseSlice.values must be contiguous 1D float32")
    n_rows = flags.numel()
    nnz = values.numel()
    if layout_id.numel() != n_rows or offsets.numel() != n_rows + 1 or ordinals.numel() != nnz:
        raise ValueError("SparseSlice shape mismatch")
    # Value-level host check (only called explicitly or on CPU to avoid GPU sync)
    if not values.is_cuda:
        off_cpu = offsets.tolist()
        if off_cpu[0] != 0 or off_cpu[-1] != nnz:
            raise ValueError("Invalid CSR offset endpoints")
        for r in range(n_rows):
            s, e = off_cpu[r], off_cpu[r + 1]
            if e < s:
                raise ValueError("Non-monotone CSR offsets")
            if e > s:
                row_ords = ordinals[s:e].tolist()
                if any(o >= 40 for o in row_ords):
                    raise ValueError("CSR ordinal >= 40")
                if len(row_ords) != len(set(row_ords)):
                    raise ValueError("Duplicate CSR ordinals in row")
        if n_rows and int(layout_id.to(torch.int32).max().item()) >= N_LAYOUTS:
            raise ValueError(f"layout_id out of range (>= {N_LAYOUTS})")


def bias_gelu_reference(x: torch.Tensor, bias: torch.Tensor, *, out_bf16: bool = False) -> torch.Tensor:
    y = F.gelu(x + bias, approximate="none")
    return y.bfloat16() if out_bf16 else y


def layernorm_d256_reference(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    lin_bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    fuse_gelu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if residual is not None:
        t = x + residual
        if lin_bias is not None:
            t = t + lin_bias
        res_out = t
    elif lin_bias is not None:
        raise ValueError("lin_bias requires residual in layernorm_d256")
    else:
        t = x
        res_out = None
    if fuse_gelu and residual is not None:
        raise ValueError("fuse_gelu with residual is not supported")
    y = F.layer_norm(t, (256,), gamma, beta, eps=eps)
    if fuse_gelu:
        y = F.gelu(y, approximate="none")
    return y, res_out


# ---------------------------------------------------------------------------
# 1. Opt-in Fused HIP Sparse Scatter
# ---------------------------------------------------------------------------

def hip_scatter(
    sparse,
    *,
    use_hip: bool = True,
    fallback: bool = True,
    arch: str = DEFAULT_ARCH,
    validate: bool = False,
) -> torch.Tensor:
    """Fused CSR sparse-to-dense scatter (wave32/row, LDS write-once coalesced float4)."""
    x = sparse.values
    can_hip = (
        use_hip
        and x.is_cuda
        and bool(torch.version.hip)
        and x.dtype == torch.float32
        and x.ndim == 1
        and x.is_contiguous()
        and sparse.offsets.dtype == torch.int32
        and sparse.offsets.ndim == 1
        and sparse.offsets.is_contiguous()
        and sparse.layout_id.dtype == torch.uint16
        and sparse.layout_id.ndim == 1
        and sparse.layout_id.is_contiguous()
        and sparse.flags.dtype == torch.uint8
        and sparse.flags.ndim == 1
        and sparse.flags.is_contiguous()
        and sparse.ordinals.dtype == torch.uint8
        and sparse.ordinals.ndim == 1
        and sparse.ordinals.is_contiguous()
        and all(t.device == x.device for t in (sparse.offsets, sparse.layout_id, sparse.flags, sparse.ordinals))
        and sparse.layout_id.numel() == sparse.flags.numel()
        and sparse.offsets.numel() == sparse.flags.numel() + 1
        and sparse.ordinals.numel() == x.numel()
    )
    if not can_hip:
        if not fallback:
            _validate_sparse_host(sparse)
            raise ValueError("Unsupported SparseSlice layout/device/dtype for HIP scatter")
        return scatter_reference(sparse, validate=validate)

    n_rows = int(sparse.flags.numel())
    if n_rows == 0:
        return torch.empty((0, 128), dtype=torch.float32, device=x.device)

    dense = torch.empty((n_rows, 128), dtype=torch.float32, device=x.device)
    st = scale_table(str(x.device))
    rt = _get_runtime(arch)
    grid_x = (n_rows + 3) // 4
    rt.launch(
        x.device,
        "fused_sparse_scatter_f32",
        (grid_x, 1, 1),
        (128, 1, 1),
        0,  # static __shared__ in kernel
        sparse.offsets.data_ptr(),
        sparse.layout_id.data_ptr(),
        sparse.flags.data_ptr(),
        sparse.ordinals.data_ptr(),
        x.data_ptr(),
        st.data_ptr(),
        dense.data_ptr(),
        n_rows,
        int(x.numel()),
        N_LAYOUTS,
    )
    return dense


# ---------------------------------------------------------------------------
# 2. Opt-in Fused HIP Bias + Exact GELU (+ optional BF16 RNE output/grad)
# ---------------------------------------------------------------------------

class _FusedBiasGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor, out_bf16: bool, arch: str):
        n_rows, cols = x.shape
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        if n_rows == 0 or cols == 0:
            ctx.save_for_backward(torch.empty((n_rows, cols), dtype=torch.float32, device=x.device))
            ctx.meta = (n_rows, cols, out_bf16, arch)
            return torch.empty((n_rows, cols), dtype=out_dtype, device=x.device)
        need_pre = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        pre_out = torch.empty_like(x) if need_pre else None
        y_out = torch.empty((n_rows, cols), dtype=out_dtype, device=x.device)
        rt = _get_runtime(arch)
        use_vec4 = (cols % 4 == 0) and _is_aligned16(x) and _is_aligned16(bias) and _is_aligned16(pre_out) and _is_aligned16(y_out)
        if use_vec4:
            cols4 = cols // 4
            kname = "fused_bias_gelu_vec4_to_bf16_fwd" if out_bf16 else "fused_bias_gelu_vec4_to_f32_fwd"
            grid_x = (n_rows * cols4 + 255) // 256
            arg_cols = cols4
        else:
            kname = "fused_bias_gelu_f32_to_bf16_fwd" if out_bf16 else "fused_bias_gelu_f32_to_f32_fwd"
            grid_x = (n_rows * cols + 255) // 256
            arg_cols = cols
        rt.launch(
            x.device,
            kname,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            x.data_ptr(),
            bias.data_ptr(),
            0 if pre_out is None else pre_out.data_ptr(),
            y_out.data_ptr(),
            n_rows,
            arg_cols,
        )
        if need_pre:
            ctx.save_for_backward(pre_out)
        ctx.meta = (n_rows, cols, out_bf16, arch)
        return y_out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        n_rows, cols, out_bf16, arch = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_db = ctx.needs_input_grad[1]
        if n_rows == 0 or cols == 0:
            dx = torch.empty((n_rows, cols), dtype=torch.bfloat16 if out_bf16 else torch.float32, device=grad_out.device) if need_dx else None
            db = torch.zeros((cols,), dtype=torch.float32, device=grad_out.device) if need_db else None
            return dx, db, None, None
        (pre,) = ctx.saved_tensors
        g = grad_out.contiguous()
        if g.dtype != torch.float32:
            raise ValueError(f"hip_bias_gelu backward expects float32 grad_out, got {g.dtype}")
        dpre_dtype = torch.bfloat16 if out_bf16 else torch.float32
        dpre = torch.empty((n_rows, cols), dtype=dpre_dtype, device=g.device)
        rows_per_block, grid_y = _rows_and_grid(n_rows, max_blocks=64, align=8)
        grid_x = (cols + 31) // 32
        partials = (
            torch.empty((grid_y, cols), dtype=torch.float32, device=g.device)
            if (need_db and grid_y > 1)
            else (torch.empty((cols,), dtype=torch.float32, device=g.device) if need_db else None)
        )
        rt = _get_runtime(arch)
        kname = "fused_bias_gelu_bwd_bf16_stage1" if out_bf16 else "fused_bias_gelu_bwd_f32_stage1"
        rt.launch(
            g.device,
            kname,
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            g.data_ptr(),
            pre.data_ptr(),
            dpre.data_ptr(),
            0 if partials is None else partials.data_ptr(),
            n_rows,
            cols,
            rows_per_block,
        )
        db = None
        if need_db:
            if grid_y == 1:
                db = partials
            else:
                db = torch.empty((cols,), dtype=torch.float32, device=g.device)
                rt.launch(
                    g.device,
                    "reduce_partials_f32_stage2",
                    ((cols + 255) // 256, 1, 1),
                    (256, 1, 1),
                    0,
                    partials.data_ptr(),
                    db.data_ptr(),
                    grid_y,
                    cols,
                )
        return (dpre if need_dx else None), db, None, None


def _validate_bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> None:
    if x.ndim != 2 or bias.ndim != 1 or x.size(1) != bias.size(0):
        raise ValueError(f"Invalid shapes for bias_gelu: x={tuple(x.shape)}, bias={tuple(bias.shape)}")
    if x.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError(f"bias_gelu requires float32, got x={x.dtype}, bias={bias.dtype}")
    if x.device != bias.device:
        raise ValueError("bias_gelu tensors must reside on the same device")
    if not x.is_contiguous() or not bias.is_contiguous():
        raise ValueError("bias_gelu requires contiguous tensors")


def hip_bias_gelu(
    x: torch.Tensor,
    bias: torch.Tensor,
    *,
    out_bf16: bool = False,
    use_hip: bool = True,
    fallback: bool = True,
    arch: str = DEFAULT_ARCH,
) -> torch.Tensor:
    """Fused x + bias + exact GELU (+ optional BF16 RNE output cast).

    When out_bf16=True and called under HIP, backward returns dpre in BF16 directly
    so fc1's BF16 master-grad backward GEMM avoids an extra FP32->BF16 cast pass!
    """
    can_hip = (
        use_hip
        and x.is_cuda
        and bool(torch.version.hip)
        and x.ndim == 2
        and bias.ndim == 1
        and x.size(1) == bias.size(0)
        and x.dtype == torch.float32
        and bias.dtype == torch.float32
        and x.device == bias.device
        and x.is_contiguous()
        and bias.is_contiguous()
    )
    if not can_hip:
        if not fallback:
            _validate_bias_gelu(x, bias)
            raise ValueError("Unsupported device/layout for HIP bias_gelu")
        return bias_gelu_reference(x, bias, out_bf16=out_bf16)
    return _FusedBiasGeluFn.apply(x, bias, out_bf16, arch)


class _FusedLinearBF16BiasGeluFn(torch.autograd.Function):
    """fc1 = BF16_MM(x, w.T) -> fused(bias + exact GELU + BF16 RNE) with zero intermediate casts."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, w_bf16: torch.Tensor | None, bias: torch.Tensor, arch: str):
        x_b = x.bfloat16()
        wb = w_bf16 if w_bf16 is not None else weight.detach().bfloat16()
        pre_raw = torch.mm(x_b, wb.t(), out_dtype=torch.float32)
        n_rows, cols = pre_raw.shape
        need_pre = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[3])
        if n_rows == 0 or cols == 0:
            ctx.save_for_backward(x_b, wb, torch.empty((n_rows, cols), dtype=torch.float32, device=x.device))
            ctx.meta = (n_rows, cols, arch)
            return torch.empty((n_rows, cols), dtype=torch.bfloat16, device=x.device)
        pre_out = torch.empty_like(pre_raw) if need_pre else None
        y_bf16 = torch.empty((n_rows, cols), dtype=torch.bfloat16, device=x.device)
        rt = _get_runtime(arch)
        use_vec4 = (
            cols % 4 == 0
            and _is_aligned16(pre_raw)
            and _is_aligned16(bias)
            and _is_aligned16(pre_out)
            and _is_aligned16(y_bf16)
        )
        if use_vec4:
            cols4 = cols // 4
            kname = "fused_bias_gelu_vec4_to_bf16_fwd"
            grid_x = (n_rows * cols4 + 255) // 256
            arg_cols = cols4
        else:
            kname = "fused_bias_gelu_f32_to_bf16_fwd"
            grid_x = (n_rows * cols + 255) // 256
            arg_cols = cols
        rt.launch(
            x.device,
            kname,
            (grid_x, 1, 1),
            (256, 1, 1),
            0,
            pre_raw.data_ptr(),
            bias.data_ptr(),
            0 if pre_out is None else pre_out.data_ptr(),
            y_bf16.data_ptr(),
            n_rows,
            arg_cols,
        )
        if need_pre:
            ctx.save_for_backward(x_b, wb, pre_out)
        ctx.meta = (n_rows, cols, arch)
        return y_bf16

    @staticmethod
    def backward(ctx, grad_y_f32: torch.Tensor):
        n_rows, cols, arch = ctx.meta
        need_dx, need_dw, _, need_db, _ = ctx.needs_input_grad
        x_b, wb, pre = ctx.saved_tensors
        if n_rows == 0 or cols == 0:
            dx = torch.zeros((n_rows, wb.size(1)), dtype=torch.float32, device=x_b.device) if need_dx else None
            dw = torch.zeros_like(wb, dtype=torch.float32) if need_dw else None
            db = torch.zeros((cols,), dtype=torch.float32, device=x_b.device) if need_db else None
            return dx, dw, None, db, None
        g = grad_y_f32.contiguous()
        if g.dtype != torch.float32:
            raise ValueError(f"fused fc1 backward expects float32 grad_y, got {g.dtype}")
        dpre_bf16 = torch.empty((n_rows, cols), dtype=torch.bfloat16, device=g.device)
        rows_per_block, grid_y = _rows_and_grid(n_rows, max_blocks=64, align=8)
        grid_x = (cols + 31) // 32
        partials = (
            torch.empty((grid_y, cols), dtype=torch.float32, device=g.device)
            if (need_db and grid_y > 1)
            else (torch.empty((cols,), dtype=torch.float32, device=g.device) if need_db else None)
        )
        rt = _get_runtime(arch)
        rt.launch(
            g.device,
            "fused_bias_gelu_bwd_bf16_stage1",
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            g.data_ptr(),
            pre.data_ptr(),
            dpre_bf16.data_ptr(),
            0 if partials is None else partials.data_ptr(),
            n_rows,
            cols,
            rows_per_block,
        )
        db = None
        if need_db:
            if grid_y == 1:
                db = partials
            else:
                db = torch.empty((cols,), dtype=torch.float32, device=g.device)
                rt.launch(
                    g.device,
                    "reduce_partials_f32_stage2",
                    ((cols + 255) // 256, 1, 1),
                    (256, 1, 1),
                    0,
                    partials.data_ptr(),
                    db.data_ptr(),
                    grid_y,
                    cols,
                )
        dx = torch.mm(dpre_bf16, wb, out_dtype=torch.float32) if need_dx else None
        dw = torch.mm(dpre_bf16.t(), x_b, out_dtype=torch.float32) if need_dw else None
        return dx, dw, None, db, None


class _PrecastBF16MMNoBiasFn(torch.autograd.Function):
    """Consume an already-BF16 activation (from fused fc1) and return FP32 GEMM output (bias fused downstream)."""

    @staticmethod
    def forward(ctx, x_bf16: torch.Tensor, weight: torch.Tensor, w_bf16: torch.Tensor | None):
        wb = w_bf16 if w_bf16 is not None else weight.detach().bfloat16()
        ctx.save_for_backward(x_bf16, wb)
        return torch.mm(x_bf16, wb.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf16, wb = ctx.saved_tensors
        g_b = grad_out.bfloat16()
        dx = torch.mm(g_b, wb, out_dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.mm(g_b.t(), x_bf16, out_dtype=torch.float32) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def _project_nobias(layer, x: torch.Tensor) -> torch.Tensor:
    if layer.bf16 and x.is_cuda:
        w_bf16 = getattr(layer, "_bf16_w", None)
        return _PrecastBF16MMNoBiasFn.apply(x.bfloat16(), layer.weight, w_bf16)
    if layer.bf16:
        return F.linear(x.bfloat16().float(), layer.weight.bfloat16().float())
    return F.linear(x, layer.weight)


def _project_precast_nobias(layer, x_bf16: torch.Tensor) -> torch.Tensor:
    if layer.bf16 and x_bf16.is_cuda:
        w_bf16 = getattr(layer, "_bf16_w", None)
        return _PrecastBF16MMNoBiasFn.apply(x_bf16, layer.weight, w_bf16)
    if layer.bf16:
        return F.linear(x_bf16.float(), layer.weight.bfloat16().float())
    return F.linear(x_bf16.float(), layer.weight)


# ---------------------------------------------------------------------------
# 3. Opt-in Fused HIP LayerNorm (D=256, wave32/row)
#    Variants: plain LN, res + LN, res + lin_bias + LN, LN + GELU
# ---------------------------------------------------------------------------

class _FusedLayerNormD256Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        residual: torch.Tensor | None,
        lin_bias: torch.Tensor | None,
        eps: float,
        fuse_gelu: bool,
        arch: str,
    ):
        n_rows = x.size(0)
        has_res = residual is not None
        has_bias = lin_bias is not None
        need_bwd = any(ctx.needs_input_grad[:5])
        y_out = torch.empty_like(x)
        res_out = torch.empty_like(x) if has_res else None
        ln_saved = torch.empty_like(x) if (fuse_gelu and need_bwd) else None
        if n_rows == 0:
            mean = torch.empty((0,), dtype=torch.float32, device=x.device)
            rstd = torch.empty((0,), dtype=torch.float32, device=x.device)
            ctx.save_for_backward(x, gamma, mean, rstd, *([ln_saved] if ln_saved is not None else []))
            ctx.meta = (has_res, has_bias, fuse_gelu, arch)
            if has_res:
                return y_out, res_out
            return y_out

        mean = torch.empty((n_rows,), dtype=torch.float32, device=x.device) if need_bwd else None
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device) if need_bwd else None
        rt = _get_runtime(arch)
        grid_x = (n_rows + 3) // 4
        if has_res and has_bias:
            rt.launch(
                x.device,
                "fused_res_bias_layernorm_d256_fwd",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                x.data_ptr(),
                residual.data_ptr(),
                lin_bias.data_ptr(),
                gamma.data_ptr(),
                beta.data_ptr(),
                res_out.data_ptr(),
                y_out.data_ptr(),
                0 if mean is None else mean.data_ptr(),
                0 if rstd is None else rstd.data_ptr(),
                float(eps),
                n_rows,
            )
        elif has_res:
            rt.launch(
                x.device,
                "fused_res_layernorm_d256_fwd",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                x.data_ptr(),
                residual.data_ptr(),
                gamma.data_ptr(),
                beta.data_ptr(),
                res_out.data_ptr(),
                y_out.data_ptr(),
                0 if mean is None else mean.data_ptr(),
                0 if rstd is None else rstd.data_ptr(),
                float(eps),
                n_rows,
            )
        elif fuse_gelu:
            rt.launch(
                x.device,
                "fused_layernorm_gelu_d256_fwd",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                x.data_ptr(),
                gamma.data_ptr(),
                beta.data_ptr(),
                0 if ln_saved is None else ln_saved.data_ptr(),
                y_out.data_ptr(),
                0 if mean is None else mean.data_ptr(),
                0 if rstd is None else rstd.data_ptr(),
                float(eps),
                n_rows,
            )
        else:
            rt.launch(
                x.device,
                "layernorm_d256_fwd",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                x.data_ptr(),
                gamma.data_ptr(),
                beta.data_ptr(),
                y_out.data_ptr(),
                0 if mean is None else mean.data_ptr(),
                0 if rstd is None else rstd.data_ptr(),
                float(eps),
                n_rows,
            )

        if need_bwd:
            saved_x = res_out if has_res else x
            if fuse_gelu:
                ctx.save_for_backward(saved_x, gamma, mean, rstd, ln_saved)
            else:
                ctx.save_for_backward(saved_x, gamma, mean, rstd)
        ctx.meta = (has_res, has_bias, fuse_gelu, arch)
        if has_res:
            return y_out, res_out
        return y_out

    @staticmethod
    def backward(ctx, *grad_outputs):
        has_res, has_bias, fuse_gelu, arch = ctx.meta
        need_dx, need_dg, need_db, need_dres, need_dbi = ctx.needs_input_grad[:5]
        grad_out = grad_outputs[0].contiguous()
        grad_res_out = grad_outputs[1].contiguous() if (has_res and grad_outputs[1] is not None) else None
        if grad_out.dtype != torch.float32 or (grad_res_out is not None and grad_res_out.dtype != torch.float32):
            raise ValueError("layernorm_d256 backward requires float32 gradients")
        n_rows = grad_out.size(0)
        if n_rows == 0:
            z256 = torch.zeros((256,), dtype=torch.float32, device=grad_out.device)
            z_x = torch.empty_like(grad_out)
            return (
                z_x if need_dx else None,
                z256.clone() if need_dg else None,
                z256.clone() if need_db else None,
                z_x.clone() if (has_res and need_dres) else None,
                z256.clone() if (has_bias and need_dbi) else None,
                None,
                None,
                None,
            )
        if fuse_gelu:
            saved_x, gamma, mean, rstd, ln_saved = ctx.saved_tensors
        else:
            saved_x, gamma, mean, rstd = ctx.saved_tensors
            ln_saved = None

        dx_out = torch.empty_like(grad_out)
        rows_per_block, grid_x = _rows_and_grid(n_rows, max_blocks=64, align=4)
        part_dg = torch.empty((grid_x, 256), dtype=torch.float32, device=grad_out.device)
        part_db = torch.empty((grid_x, 256), dtype=torch.float32, device=grad_out.device)
        part_dbi = torch.empty((grid_x, 256), dtype=torch.float32, device=grad_out.device) if has_bias else None

        rt = _get_runtime(arch)
        if has_res and has_bias:
            rt.launch(
                grad_out.device,
                "fused_res_bias_layernorm_d256_bwd_stage1",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                grad_out.data_ptr(),
                0 if grad_res_out is None else grad_res_out.data_ptr(),
                saved_x.data_ptr(),
                gamma.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                dx_out.data_ptr(),
                part_dg.data_ptr(),
                part_db.data_ptr(),
                part_dbi.data_ptr(),
                n_rows,
                rows_per_block,
            )
        elif has_res:
            rt.launch(
                grad_out.device,
                "fused_res_layernorm_d256_bwd_stage1",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                grad_out.data_ptr(),
                0 if grad_res_out is None else grad_res_out.data_ptr(),
                saved_x.data_ptr(),
                gamma.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                dx_out.data_ptr(),
                part_dg.data_ptr(),
                part_db.data_ptr(),
                n_rows,
                rows_per_block,
            )
        elif fuse_gelu:
            rt.launch(
                grad_out.device,
                "fused_layernorm_gelu_d256_bwd_stage1",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                grad_out.data_ptr(),
                saved_x.data_ptr(),
                ln_saved.data_ptr(),
                gamma.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                dx_out.data_ptr(),
                part_dg.data_ptr(),
                part_db.data_ptr(),
                n_rows,
                rows_per_block,
            )
        else:
            rt.launch(
                grad_out.device,
                "layernorm_d256_bwd_stage1",
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                grad_out.data_ptr(),
                saved_x.data_ptr(),
                gamma.data_ptr(),
                mean.data_ptr(),
                rstd.data_ptr(),
                dx_out.data_ptr(),
                part_dg.data_ptr(),
                part_db.data_ptr(),
                n_rows,
                rows_per_block,
            )

        def _finish(part: torch.Tensor) -> torch.Tensor:
            if grid_x == 1:
                return part[0]
            out = torch.empty((256,), dtype=torch.float32, device=part.device)
            rt.launch(
                part.device,
                "reduce_partials_f32_stage2",
                (1, 1, 1),
                (256, 1, 1),
                0,
                part.data_ptr(),
                out.data_ptr(),
                grid_x,
                256,
            )
            return out

        dgamma = _finish(part_dg) if need_dg else None
        dbeta = _finish(part_db) if need_db else None
        dbias = _finish(part_dbi) if (has_bias and need_dbi) else None
        return (
            dx_out if need_dx else None,
            dgamma,
            dbeta,
            dx_out if (has_res and need_dres) else None,
            dbias,
            None,
            None,
            None,
        )


def _validate_layernorm_d256(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    residual: torch.Tensor | None,
    lin_bias: torch.Tensor | None,
    fuse_gelu: bool,
) -> None:
    if x.ndim != 2 or x.size(1) != 256:
        raise ValueError(f"layernorm_d256 requires shape (N, 256), got {tuple(x.shape)}")
    if gamma.shape != (256,) or beta.shape != (256,):
        raise ValueError("layernorm_d256 requires gamma/beta shape (256,)")
    if x.dtype != torch.float32 or gamma.dtype != torch.float32 or beta.dtype != torch.float32:
        raise ValueError("layernorm_d256 requires float32 tensors")
    if not x.is_contiguous() or not gamma.is_contiguous() or not beta.is_contiguous():
        raise ValueError("layernorm_d256 requires contiguous tensors")
    if gamma.device != x.device or beta.device != x.device:
        raise ValueError("layernorm_d256 tensors must reside on the same device")
    if residual is not None:
        if residual.shape != x.shape or residual.dtype != torch.float32 or not residual.is_contiguous() or residual.device != x.device:
            raise ValueError("layernorm_d256 residual must match x shape/dtype/device and be contiguous")
    elif lin_bias is not None:
        raise ValueError("lin_bias requires residual in layernorm_d256")
    if lin_bias is not None:
        if lin_bias.shape != (256,) or lin_bias.dtype != torch.float32 or not lin_bias.is_contiguous() or lin_bias.device != x.device:
            raise ValueError("layernorm_d256 lin_bias must be contiguous float32 (256,) on same device")
    if fuse_gelu and residual is not None:
        raise ValueError("fuse_gelu with residual is not supported")


def hip_layernorm_d256(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    lin_bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    fuse_gelu: bool = False,
    use_hip: bool = True,
    fallback: bool = True,
    arch: str = DEFAULT_ARCH,
):
    """Fused LayerNorm (D=256) with optional Residual+LinearBias or GELU fusion.

    Returns y if residual is None, else (y, res_out) where res_out = x + residual (+ lin_bias).
    """
    can_hip = (
        use_hip
        and x.is_cuda
        and bool(torch.version.hip)
        and x.ndim == 2
        and x.size(1) == 256
        and gamma.shape == (256,)
        and beta.shape == (256,)
        and x.dtype == torch.float32
        and gamma.dtype == torch.float32
        and beta.dtype == torch.float32
        and x.is_contiguous()
        and gamma.is_contiguous()
        and beta.is_contiguous()
        and gamma.device == x.device
        and beta.device == x.device
        and _is_aligned16(x)
        and _is_aligned16(gamma)
        and _is_aligned16(beta)
        and (residual is None or (residual.shape == x.shape and residual.dtype == torch.float32 and residual.is_contiguous() and residual.device == x.device and _is_aligned16(residual)))
        and (lin_bias is None or (residual is not None and lin_bias.shape == (256,) and lin_bias.dtype == torch.float32 and lin_bias.is_contiguous() and lin_bias.device == x.device and _is_aligned16(lin_bias)))
        and not (fuse_gelu and residual is not None)
    )
    if not can_hip:
        if not fallback:
            _validate_layernorm_d256(x, gamma, beta, residual, lin_bias, fuse_gelu)
            raise ValueError("Unsupported device/alignment/layout for HIP layernorm_d256")
        y, res_out = layernorm_d256_reference(
            x, gamma, beta, residual=residual, lin_bias=lin_bias, eps=eps, fuse_gelu=fuse_gelu
        )
        return (y, res_out) if residual is not None else y
    return _FusedLayerNormD256Fn.apply(x, gamma, beta, residual, lin_bias, eps, fuse_gelu, arch)


# ---------------------------------------------------------------------------
# 4. Opt-in Fused Policy / Forward Wrappers (keeping fast_learner.py untouched!)
# ---------------------------------------------------------------------------

def hip_fused_fuse(actor, b: PublicBatch, dense: torch.Tensor, *, use_hip: bool = True) -> torch.Tensor:
    """Fast tree fusion using embedding_bag + fused LayerNorm+GELU on levels 0,1,3,4."""
    if b.tags.size(0) and b.tags.size(1):
        emb = F.embedding_bag(b.tags, actor.embedding.weight, mode="sum", padding_idx=0)
    elif b.tags.size(0):
        emb = actor.embedding.weight.new_zeros((b.tags.size(0), actor.embedding.embedding_dim))
    else:
        emb = actor.embedding.weight.new_zeros((0, actor.embedding.embedding_dim))
    ids = actor.id_proj(emb)
    if b.tag_index is not None:
        ids = ids.index_select(0, b.tag_index)
    base = ids + actor.num_proj(dense)
    if len(b.prior):
        p = actor.static_proj(b.prior).index_select(0, b.prior_index)
        base = base.index_add(0, b.prior_dst, p)
    chunks = base.split([len(level.records) for level in b.levels]) if b.tag_index is not None else None
    roots = []
    fn_w, fn_b, fn_eps = actor.fuse_norm.weight, actor.fuse_norm.bias, actor.fuse_norm.eps
    for start in (0, 3):
        values_prev = None
        for i in range(start, start + 3):
            level = b.levels[i]
            x = chunks[i] if chunks is not None else base.index_select(0, level.records)
            if len(level.target_rows):
                x = x.index_add(0, level.target_rows, roots[0].index_select(0, level.target_link))
            if values_prev is not None and len(values_prev):
                prev = b.levels[i - 1]
                v = values_prev
                if prev.children is not None:
                    v = v.index_select(0, prev.children)
                x = x.index_add(0, prev.parents, v * prev.weights[:, None])
            is_root = (i == start + 2)
            # Levels 0,1 and 3,4 are immediately passed to F.gelu() in the next iteration!
            out = hip_layernorm_d256(
                x, fn_w, fn_b, eps=fn_eps, fuse_gelu=(not is_root), use_hip=use_hip
            )
            if is_root:
                roots.append(out)
            else:
                values_prev = out
    return torch.cat(roots)


def hip_fused_encode(actor, b: PublicBatch, fused: torch.Tensor, *, use_hip: bool = True) -> torch.Tensor:
    """Encoder with fused residual+bias+LayerNorm and fused fc1 bias+GELU+BF16 cast."""
    sources = [actor.cls.expand(len(b.macro), -1), fused.index_select(0, b.live)]
    if len(b.history):
        h = F.gelu(actor.history(fused.index_select(0, b.history))) * b.history_scale[:, None]
        pooled = h.new_zeros((b.memory.total - len(b.live), h.size(1)))
        sources.append(pooled.index_add_(0, b.history_group, h))
    x = torch.cat(sources).index_select(0, b.board_order)
    if not actor.blocks:
        return hip_layernorm_d256(x, actor.final_norm.weight, actor.final_norm.bias, eps=actor.final_norm.eps, use_hip=use_hip)

    normed = hip_layernorm_d256(
        x, actor.blocks[0].norm1.weight, actor.blocks[0].norm1.bias, eps=actor.blocks[0].norm1.eps, use_hip=use_hip
    )
    can_hip_fc1 = use_hip and x.is_cuda and bool(torch.version.hip)
    for bi, block in enumerate(actor.blocks):
        qkv = project(block.attn.qkv, normed)
        mix = packed_attention(qkv, b.board, siblings=False)
        attn_raw = _project_nobias(block.attn.proj, mix)
        norm2_out, x = hip_layernorm_d256(
            attn_raw, block.norm2.weight, block.norm2.bias,
            residual=x, lin_bias=block.attn.proj.bias, eps=block.norm2.eps, use_hip=use_hip,
        )
        if can_hip_fc1 and block.fc1.bf16 and block.fc2.bf16:
            w1_b = getattr(block.fc1, "_bf16_w", None)
            h_bf16 = _FusedLinearBF16BiasGeluFn.apply(norm2_out, block.fc1.weight, w1_b, block.fc1.bias, DEFAULT_ARCH)
            fc2_raw = _project_precast_nobias(block.fc2, h_bf16)
        else:
            fc1_raw = _project_nobias(block.fc1, norm2_out)
            h = hip_bias_gelu(fc1_raw, block.fc1.bias, out_bf16=False, use_hip=use_hip)
            fc2_raw = _project_nobias(block.fc2, h)
        next_norm = actor.blocks[bi + 1].norm1 if bi + 1 < len(actor.blocks) else actor.final_norm
        normed, x = hip_layernorm_d256(
            fc2_raw, next_norm.weight, next_norm.bias,
            residual=x, lin_bias=block.fc2.bias, eps=next_norm.eps, use_hip=use_hip,
        )
    return normed


def hip_fused_policy(actor, b: PublicBatch, dense: torch.Tensor | None = None, *, use_hip: bool = True) -> Policy:
    """Opt-in HIP-fused replacement for fast_policy preserving masks, ordering, and public boundary."""
    if dense is None:
        dense = hip_scatter(b.sparse, use_hip=use_hip)
    fused = hip_fused_fuse(actor, b, dense, use_hip=use_hip)
    x = hip_fused_encode(actor, b, fused, use_hip=use_hip)
    actions = fused.index_select(0, b.actions)
    context = x.index_select(0, b.board.offsets[:-1]) + actor.mode(b.mode)
    aligned = x[b.refs.clamp_min(0)].masked_fill((b.refs < 0).unsqueeze(-1), 0)
    tail = torch.cat((aligned.flatten(1), context.index_select(0, b.owner)), 1)
    q = project(actor.query, torch.cat((actions, tail), 1))
    non_cls = (
        b.non_cls
        if b.non_cls is not None
        else torch.arange(b.memory.total, device=x.device)
        + torch.repeat_interleave(b.memory.offsets.diff(), output_size=b.memory.total)
        + 1
    )
    kv = project(actor.kv, x.index_select(0, non_cls))
    if q.is_cuda and torch.version.hip:
        read = _board_read(q, kv, b.menu, b.memory)
    else:
        grid = _sdpa(b.menu.rectangle(q), *b.memory.rectangle(kv).chunk(2, -1), b.memory.valid)
        read = grid.flatten(0, 1).index_select(0, b.menu.slots)
    residual = actions + project(actor.read, read)
    sib_normed = hip_layernorm_d256(
        residual, actor.sibling_norm.weight, actor.sibling_norm.bias, eps=actor.sibling_norm.eps, use_hip=use_hip
    )
    sib_qkv = project(actor.sibling.qkv, sib_normed)
    sib_mix = packed_attention(sib_qkv, b.menu, siblings=True)
    sib_raw = _project_nobias(actor.sibling.proj, sib_mix)
    post, _ = hip_layernorm_d256(
        sib_raw, actor.post_norm.weight, actor.post_norm.bias,
        residual=residual, lin_bias=actor.sibling.proj.bias, eps=actor.post_norm.eps, use_hip=use_hip,
    )
    features = torch.cat((post, tail), 1)
    n_actions = len(actions)
    if len(b.action_routes[0]) == n_actions:
        scores = actor.combat[2](actor.combat[1](project(actor.combat[0], features))).squeeze(1)
    elif len(b.action_routes[1]) == n_actions:
        scores = actor.macro[2](actor.macro[1](project(actor.macro[0], features))).squeeze(1)
    else:
        scores = x.new_empty(n_actions)
        for ids, head in zip(b.action_routes, (actor.combat, actor.macro), strict=True):
            if len(ids):
                hidden = project(head[0], features.index_select(0, ids))
                scores.index_copy_(0, ids, head[2](head[1](hidden)).squeeze(1))
    if b.score_source is not None:
        scores = scores.index_select(0, b.score_source)
    logits = x.new_full((b.legal.numel(),), -torch.inf)
    logits.index_copy_(0, b.menu.slots, scores + b.event_bias)
    return Policy(logits.view_as(b.legal), context, features)


def hip_fused_forward(model, batch, dense: torch.Tensor | None = None, *, use_hip: bool = True):
    """Opt-in HIP-fused forward keeping strict actor(public) / critic(context, private) boundary."""
    b = batch.public
    with torch.autocast(b.tags.device.type, enabled=False):
        policy = hip_fused_policy(model.actor, b, dense, use_hip=use_hip)
        c = model.critic
        private = (
            torch.zeros_like(policy.context)
            if batch.private is None
            else c.fut_out(c.pool(*batch.private))
        )
        x = torch.cat((policy.context, private), 1)
        n_rows = len(x)
        if len(b.routes[0]) == n_rows:
            value = c.value_combat(x)
            continuation = c.continuation_combat(x)
        elif len(b.routes[1]) == n_rows:
            value = c.value_macro(x)
            continuation = torch.zeros_like(value)
        else:
            value = x.new_empty((n_rows, 56))
            continuation = torch.zeros_like(value)
            for ids, head in zip(b.routes, (c.value_combat, c.value_macro), strict=True):
                if len(ids):
                    selected = x.index_select(0, ids)
                    value.index_copy_(0, ids, head(selected))
                    if head is c.value_combat:
                        continuation.index_copy_(0, ids, c.continuation_combat(selected))
        return policy, (value, continuation)
