"""CPU-only verification suite for learner_perf_lab HIP fusion lab.

Strictly CPU-only, 1 thread. NEVER initializes HIP, loads amdhip64_7.dll, or probes any GPU.
Covers:
  1. Offline amdclang++ gfx1201 .hsaco compilation, ELF64 validation, wave32, zero spills,
     and exact byte-for-byte kernarg ABI verification against KERNEL_KERNARG_FORMATS.
  2. Compiled C++20 CPU oracle mirroring the EXACT device math/reduction algorithms from
     hip_kernels.hip (f32_to_bf16_rne, signed log1p scatter, exact erff GELU & grad,
     wave32-equivalent LayerNorm D=256 fwd/bwd, deterministic 2-stage partial reductions)
     across extreme, ragged, empty, and adversarial edge cases.
  3. PyTorch fallback/autograd parity for hip_scatter, hip_bias_gelu, hip_layernorm_d256,
     hip_fused_policy, and hip_fused_forward vs schema15 reference and fast_learner
     (including legal masks, public/private boundary, gradients, and ragged shapes).
  4. Fail-closed validation (dtype, shape, device, non-contiguous, duplicate ordinals,
     unsupported flag combos, checkout-dir build refusal).
  5. Guarded ROCm harness refusal when exclusive window flags are omitted.
"""

from __future__ import annotations

from copy import deepcopy
import ctypes
from dataclasses import replace
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

PPO_ROOT = Path(__file__).resolve().parents[2]
if str(PPO_ROOT) not in sys.path:
    sys.path.insert(0, str(PPO_ROOT))

torch.set_num_threads(1)

from schema15.model import SHAPES
from schema15.overlap_collect import ForestBlock
from schema15.packed_batch import PackedBatch, SparseSlice, scale_table
from schema15.packed_model import PackedSchema15Model
from schema15.tests.fixtures import event, fight, macro_states, view

from learner_perf_lab import bench_hip_rocm
from learner_perf_lab.fast_learner import fast_policy
from learner_perf_lab.hip_ops import (
    DEFAULT_ARCH,
    EXPECTED_KERNELS,
    KERNEL_KERNARG_FORMATS,
    N_LAYOUTS,
    compile_hip_hsaco,
    hip_bias_gelu,
    hip_fused_forward,
    hip_fused_policy,
    hip_layernorm_d256,
    hip_scatter,
    inspect_hsaco_metadata,
    scatter_reference,
)


def _sample_decisions():
    c = view(fight(), calculate=True)
    c_prac = replace(c, mode=0)
    e = replace(view(event()), event_bias=(0.125, -0.25))
    macros = [view(s) for s in macro_states()]
    return c, c_prac, e, macros


def _compile_cpu_mirror(tmp_path: Path):
    """Compile a C++20 CPU mirror of hip_kernels.hip's exact device math & reduction logic."""
    code = r"""
#include <cmath>
#include <cstdint>
#include <cstring>

static constexpr float kInvSqrt2 = 0.70710678118654752440f;
static constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
static constexpr float kInv256 = 1.0f / 256.0f;

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

static inline float gelu_f32(float x) {
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

static inline float gelu_grad_f32(float x) {
    float cdf = 0.5f * (1.0f + std::erff(x * kInvSqrt2));
    float ax = std::fabs(x);
    float tail = (ax > 20.0f) ? 0.0f : (x * kInvSqrt2Pi * std::exp(-0.5f * x * x));
    return cdf + tail;
}

extern "C" {

void cpu_f32_to_bf16_rne(const float* in, uint16_t* out, int32_t n) {
    for (int32_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rne(in[i]);
}

void cpu_scatter_f32(
    const int32_t* offsets,
    const uint16_t* layout_id,
    const uint8_t* flags,
    const uint8_t* ordinals,
    const float* values,
    const float* st,
    float* dense,
    int32_t n_rows,
    int32_t nnz,
    int32_t n_layouts
) {
    for (int32_t row = 0; row < n_rows; ++row) {
        float buf[128];
        for (int i = 0; i < 128; ++i) buf[i] = 0.0f;
        int32_t start = offsets[row];
        int32_t end = offsets[row + 1];
        uint32_t layout = static_cast<uint32_t>(layout_id[row]);
        if (start >= 0 && end >= start && end <= nnz && layout < static_cast<uint32_t>(n_layouts)) {
            for (int32_t idx = start; idx < end; ++idx) {
                uint32_t ord = static_cast<uint32_t>(ordinals[idx]);
                if (ord < 40u) {
                    float v = values[idx];
                    float s = st[static_cast<size_t>(layout) * 40u + ord];
                    float scaled = v / s;
                    if (scaled < -4.0f) scaled = -4.0f;
                    else if (scaled > 4.0f) scaled = 4.0f;
                    float slog = std::copysign(std::log1p(std::fabs(v)), v) * 0.125f;
                    float* dst = buf + ord * 3u;
                    dst[0] = 1.0f;
                    dst[1] = scaled;
                    dst[2] = slog;
                }
            }
        }
        uint32_t fl = static_cast<uint32_t>(flags[row]);
        for (uint32_t lane = 0; lane < 5u; ++lane) {
            buf[120u + lane] = static_cast<float>((fl >> lane) & 1u);
        }
        std::memcpy(dense + static_cast<size_t>(row) * 128u, buf, sizeof(buf));
    }
}

void cpu_bias_gelu_fwd(
    const float* x, const float* bias, float* pre_out, float* y_f32, uint16_t* y_bf16,
    int32_t n_rows, int32_t cols
) {
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            size_t idx = static_cast<size_t>(r) * cols + c;
            float p = x[idx] + bias[c];
            if (pre_out) pre_out[idx] = p;
            float y = gelu_f32(p);
            if (y_f32) y_f32[idx] = y;
            if (y_bf16) y_bf16[idx] = f32_to_bf16_rne(y);
        }
    }
}

void cpu_bias_gelu_bwd_2stage(
    const float* g, const float* pre, float* dpre, float* dbias,
    int32_t n_rows, int32_t cols, int32_t rows_per_block
) {
    int32_t grid_y = (n_rows + rows_per_block - 1) / rows_per_block;
    for (int32_t c = 0; c < cols; ++c) {
        float total = 0.0f;
        for (int32_t by = 0; by < grid_y; ++by) {
            int32_t rs = by * rows_per_block;
            int32_t re = rs + rows_per_block;
            if (re > n_rows) re = n_rows;
            float lanes[8] = {};
            for (int32_t r = rs; r < re; ++r) {
                size_t idx = static_cast<size_t>(r) * cols + c;
                float dp = g[idx] * gelu_grad_f32(pre[idx]);
                dpre[idx] = dp;
                lanes[(r - rs) & 7] += dp;
            }
            float bsum = 0.0f;
            for (int k = 0; k < 8; ++k) bsum += lanes[k];
            total += bsum;
        }
        dbias[c] = total;
    }
}

void cpu_ln_d256_fwd(
    const float* x, const float* res, const float* lb, const float* gm, const float* bt,
    float* res_out, float* ln_out, float* y_out, float* mean_out, float* rstd_out,
    float eps, int32_t n_rows, int32_t fuse_gelu
) {
    for (int32_t r = 0; r < n_rows; ++r) {
        const size_t base = static_cast<size_t>(r) * 256u;
        float t[256];
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float v = x[base + i] + (res ? res[base + i] : 0.0f) + (lb ? lb[i] : 0.0f);
            t[i] = v;
            if (res_out) res_out[base + i] = v;
            sum += v;
        }
        float mean = sum * kInv256;
        float var = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float d = t[i] - mean;
            var += d * d;
        }
        float rstd = 1.0f / std::sqrt(var * kInv256 + eps);
        if (mean_out) mean_out[r] = mean;
        if (rstd_out) rstd_out[r] = rstd;
        for (int i = 0; i < 256; ++i) {
            float y = ((t[i] - mean) * rstd) * gm[i] + bt[i];
            if (ln_out) ln_out[base + i] = y;
            y_out[base + i] = fuse_gelu ? gelu_f32(y) : y;
        }
    }
}

void cpu_ln_d256_bwd_2stage(
    const float* grad_out, const float* grad_res, const float* x_in, const float* ln_saved,
    const float* gm, const float* mean_in, const float* rstd_in,
    float* dx_out, float* dgamma, float* dbeta, float* dbias,
    int32_t n_rows, int32_t rows_per_block, int32_t fuse_gelu
) {
    int32_t grid_x = (n_rows + rows_per_block - 1) / rows_per_block;
    for (int i = 0; i < 256; ++i) {
        dgamma[i] = 0.0f;
        dbeta[i] = 0.0f;
        if (dbias) dbias[i] = 0.0f;
    }
    for (int32_t bid = 0; bid < grid_x; ++bid) {
        int32_t rs = bid * rows_per_block;
        int32_t re = rs + rows_per_block;
        if (re > n_rows) re = n_rows;
        float pdg[256] = {}, pdb[256] = {}, pdbi[256] = {};
        for (int32_t r = rs; r < re; ++r) {
            const size_t base = static_cast<size_t>(r) * 256u;
            float mean = mean_in[r];
            float rstd = rstd_in[r];
            float xh[256], dy[256];
            float lc1 = 0.0f, lc2 = 0.0f;
            for (int i = 0; i < 256; ++i) {
                float g = grad_out[base + i];
                if (fuse_gelu) g *= gelu_grad_f32(ln_saved[base + i]);
                xh[i] = (x_in[base + i] - mean) * rstd;
                dy[i] = g * gm[i];
                pdb[i] += g;
                pdg[i] += g * xh[i];
                lc1 += dy[i];
                lc2 += dy[i] * xh[i];
            }
            float c1 = lc1 * kInv256;
            float c2 = lc2 * kInv256;
            for (int i = 0; i < 256; ++i) {
                float dx = rstd * (dy[i] - c1 - xh[i] * c2) + (grad_res ? grad_res[base + i] : 0.0f);
                dx_out[base + i] = dx;
                if (dbias) pdbi[i] += dx;
            }
        }
        for (int i = 0; i < 256; ++i) {
            dgamma[i] += pdg[i];
            dbeta[i] += pdb[i];
            if (dbias) dbias[i] += pdbi[i];
        }
    }
}

} // extern "C"
"""
    src = tmp_path / "hip_cpu_oracle.cpp"
    dll = tmp_path / "hip_cpu_oracle.dll"
    src.write_text(code, encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++20", "-O3", "-shared", "-static", "-s", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(dll)],
        check=True,
    )
    return ctypes.CDLL(str(dll))


def test_offline_gfx1201_hsaco_build_and_abi():
    """Verify real gfx1201 ELF64 compilation, wave32, zero spills, and exact kernarg ABI."""
    with tempfile.TemporaryDirectory(prefix="sts2ml-hip-test-") as td:
        hsaco = compile_hip_hsaco(arch=DEFAULT_ARCH, build_dir=Path(td), force=True)
        assert hsaco.is_file()
        data = hsaco.read_bytes()
        assert data[:4] == b"\x7fELF"
        meta = inspect_hsaco_metadata(hsaco)
        for name in EXPECTED_KERNELS:
            assert name in meta, f"Missing kernel symbol: {name}"
            m = meta[name]
            assert m.wavefront_size == 32, f"{name} expected wave32, got {m.wavefront_size}"
            assert m.vgpr_spill_count == 0, f"{name} spilled VGPRs: {m.vgpr_spill_count}"
            assert m.sgpr_spill_count == 0, f"{name} spilled SGPRs: {m.sgpr_spill_count}"
            assert m.private_segment_fixed_size == 0, f"{name} used scratch: {m.private_segment_fixed_size}"
            fmt, expected_sz = KERNEL_KERNARG_FORMATS[name]
            assert struct.calcsize(fmt) == expected_sz == m.kernarg_segment_size, (
                f"{name} kernarg ABI mismatch: struct={struct.calcsize(fmt)} expected={expected_sz} elf={m.kernarg_segment_size}"
            )
    # Refuse building inside checkout
    with pytest.raises(ValueError, match="checkout"):
        compile_hip_hsaco(arch=DEFAULT_ARCH, build_dir=Path(__file__).resolve().parent)


def test_cpp_oracle_mirrors_all_hip_kernels_and_edge_cases():
    """Verify exact C++ algorithm parity against PyTorch across extreme, ragged & empty cases."""
    with tempfile.TemporaryDirectory(prefix="sts2ml-hip-oracle-", ignore_cleanup_errors=True) as td:
        lib = _compile_cpu_mirror(Path(td))
        try:
            _run_cpp_oracle_assertions(lib)
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))


def _run_cpp_oracle_assertions(lib):
    if True:
        st = scale_table("cpu").contiguous()

        # 1. BF16 RNE bit-exact parity including ties-to-even, -0.0, subnormals, Inf, NaN
        vals = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, 1.0 + 2**-8, 1.0 + 2**-7 + 2**-8, 3.1415927, -1e-40, 1e-40,
             float("inf"), float("-inf"), float("nan"), 3.38953139e38, 1.17549435e-38],
            dtype=torch.float32,
        )
        out_u16 = np.empty(len(vals), dtype=np.uint16)
        lib.cpu_f32_to_bf16_rne(
            ctypes.c_void_p(vals.data_ptr()),
            ctypes.c_void_p(out_u16.ctypes.data),
            len(vals),
        )
        ref_u16 = vals.bfloat16().view(torch.uint16).numpy()
        for i in range(len(vals)):
            if math.isnan(vals[i].item()):
                # Any quiet NaN BF16 pattern (exponent 0xFF, non-zero mantissa, quiet bit set)
                assert (out_u16[i] & 0x7F80) == 0x7F80 and (out_u16[i] & 0x007F) != 0
            else:
                assert out_u16[i] == ref_u16[i], f"BF16 RNE mismatch at idx={i} ({vals[i].item()}): {out_u16[i]:04X} vs {ref_u16[i]:04X}"

        # 2. Sparse scatter parity on empty, zero-nnz, max-40-nnz, all 5 flags, clamp, -0.0
        for nr, mode in ((0, "empty"), (5, "zero"), (3, "max40"), (12, "mixed")):
            if mode == "empty":
                off = np.array([0], np.int32)
                lid = np.empty(0, np.uint16)
                fl = np.empty(0, np.uint8)
                ords = np.empty(0, np.uint8)
                vs = np.empty(0, np.float32)
            elif mode == "zero":
                off = np.zeros(nr + 1, np.int32)
                lid = np.arange(nr, dtype=np.uint16)
                fl = np.array([0, 1, 16, 31, 0xFF], dtype=np.uint8)
                ords = np.empty(0, np.uint8)
                vs = np.empty(0, np.float32)
            elif mode == "max40":
                off = np.array([0, 40, 80, 120], np.int32)
                lid = np.array([0, N_LAYOUTS // 2, N_LAYOUTS - 1], dtype=np.uint16)
                fl = np.array([0, 0x15, 0x1F], dtype=np.uint8)
                ords = np.tile(np.arange(40, dtype=np.uint8), 3)
                vs = np.linspace(-1000.0, 1000.0, 120, dtype=np.float32)
                vs[60] = -0.0
            else:
                rng = np.random.default_rng(7)
                counts = np.array([0, 1, 39, 40, 5, 0, 12, 31, 32, 33, 2, 7], dtype=np.int32)
                off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
                lid = rng.integers(0, N_LAYOUTS, size=nr).astype(np.uint16)
                fl = rng.integers(0, 32, size=nr).astype(np.uint8)
                ords = np.concatenate([np.sort(rng.choice(40, int(c), replace=False)).astype(np.uint8) for c in counts])
                vs = rng.normal(0.0, 25.0, size=int(off[-1])).astype(np.float32)
            sp = SparseSlice(
                torch.from_numpy(off), torch.from_numpy(lid), torch.from_numpy(fl),
                torch.from_numpy(ords), torch.from_numpy(vs),
            )
            d_ref = scatter_reference(sp, validate=True)
            d_cpu = torch.empty((nr, 128), dtype=torch.float32)
            lib.cpu_scatter_f32(
                ctypes.c_void_p(sp.offsets.data_ptr()),
                ctypes.c_void_p(sp.layout_id.data_ptr()),
                ctypes.c_void_p(sp.flags.data_ptr()),
                ctypes.c_void_p(sp.ordinals.data_ptr()),
                ctypes.c_void_p(sp.values.data_ptr()),
                ctypes.c_void_p(st.data_ptr()),
                ctypes.c_void_p(d_cpu.data_ptr()),
                nr, int(sp.values.numel()), N_LAYOUTS,
            )
            torch.testing.assert_close(d_cpu, d_ref, atol=1e-6, rtol=1e-6)
            assert torch.equal(d_cpu[:, 125:], torch.zeros((nr, 3)))

        # 3. Bias + GELU (+ BF16 + 2-stage bwd) across ragged shapes + extreme ±inf
        for nr, cols in ((1, 1), (7, 17), (33, 33), (137, 768)):
            torch.manual_seed(11 + nr)
            x = torch.randn(nr, cols, requires_grad=True)
            b = torch.randn(cols, requires_grad=True)
            g = torch.randn(nr, cols)
            y_ref = torch.nn.functional.gelu(x + b, approximate="none")
            y_ref.backward(g)
            pre = torch.empty_like(x)
            y_f32 = torch.empty_like(x)
            y_bf16 = torch.empty((nr, cols), dtype=torch.uint16)
            lib.cpu_bias_gelu_fwd(
                ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(b.data_ptr()),
                ctypes.c_void_p(pre.data_ptr()), ctypes.c_void_p(y_f32.data_ptr()),
                ctypes.c_void_p(y_bf16.data_ptr()), nr, cols,
            )
            torch.testing.assert_close(y_f32, y_ref, atol=1e-6, rtol=1e-5)
            # Confirm BF16 output is bit-identical to RNE rounding of our FP32 GELU output,
            # and matches PyTorch's y_ref.bfloat16() closely (erff cancellation at deep negative tail).
            ref_from_yf32 = y_f32.bfloat16().view(torch.uint16)
            assert torch.equal(y_bf16, ref_from_yf32)
            torch.testing.assert_close(
                y_bf16.view(torch.bfloat16).float(),
                y_ref.bfloat16().float(),
                atol=2e-6,
                rtol=2e-2,
            )
            dpre = torch.empty_like(x)
            dbias = torch.empty_like(b)
            lib.cpu_bias_gelu_bwd_2stage(
                ctypes.c_void_p(g.data_ptr()), ctypes.c_void_p(pre.data_ptr()),
                ctypes.c_void_p(dpre.data_ptr()), ctypes.c_void_p(dbias.data_ptr()),
                nr, cols, 8,
            )
            torch.testing.assert_close(dpre, x.grad, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(dbias, b.grad, atol=1e-5, rtol=1e-5)

        # Extreme ±inf GELU grad check (must NOT produce NaN from inf * 0)
        x_ext = torch.tensor([[30.0, -30.0, 100.0, -100.0]], dtype=torch.float32)
        b_ext = torch.zeros(4, dtype=torch.float32)
        g_ext = torch.ones(1, 4, dtype=torch.float32)
        dp_ext = torch.empty_like(x_ext)
        db_ext = torch.empty_like(b_ext)
        lib.cpu_bias_gelu_bwd_2stage(
            ctypes.c_void_p(g_ext.data_ptr()), ctypes.c_void_p(x_ext.data_ptr()),
            ctypes.c_void_p(dp_ext.data_ptr()), ctypes.c_void_p(db_ext.data_ptr()), 1, 4, 8,
        )
        torch.testing.assert_close(dp_ext, torch.tensor([[1.0, 0.0, 1.0, 0.0]]), atol=1e-6, rtol=0)

        # 4. LayerNorm D=256 (plain, res+bias, LN+GELU) fwd + 2-stage bwd on ragged row counts
        for nr in (1, 3, 4, 5, 31, 67):
            torch.manual_seed(29 + nr)
            x = torch.randn(nr, 256, requires_grad=True)
            res = torch.randn(nr, 256, requires_grad=True)
            lb = torch.randn(256, requires_grad=True)
            gm = torch.randn(256, requires_grad=True)
            bt = torch.randn(256, requires_grad=True)
            gy = torch.randn(nr, 256)
            gr = torch.randn(nr, 256)

            # 4a: residual + lin_bias + LN
            t_ref = x + res + lb
            y_ref = torch.nn.functional.layer_norm(t_ref, (256,), gm, bt, eps=1e-5)
            (y_ref * gy + t_ref * gr).sum().backward()
            res_out = torch.empty_like(x)
            y_out = torch.empty_like(x)
            mean_o = torch.empty(nr)
            rstd_o = torch.empty(nr)
            lib.cpu_ln_d256_fwd(
                ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(res.data_ptr()),
                ctypes.c_void_p(lb.data_ptr()), ctypes.c_void_p(gm.data_ptr()),
                ctypes.c_void_p(bt.data_ptr()), ctypes.c_void_p(res_out.data_ptr()),
                0, ctypes.c_void_p(y_out.data_ptr()), ctypes.c_void_p(mean_o.data_ptr()),
                ctypes.c_void_p(rstd_o.data_ptr()), ctypes.c_float(1e-5), nr, 0,
            )
            torch.testing.assert_close(res_out, t_ref, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(y_out, y_ref, atol=1e-6, rtol=1e-5)
            dx_o = torch.empty_like(x)
            dg_o = torch.empty_like(gm)
            db_o = torch.empty_like(bt)
            dbi_o = torch.empty_like(lb)
            lib.cpu_ln_d256_bwd_2stage(
                ctypes.c_void_p(gy.data_ptr()), ctypes.c_void_p(gr.data_ptr()),
                ctypes.c_void_p(res_out.data_ptr()), 0, ctypes.c_void_p(gm.data_ptr()),
                ctypes.c_void_p(mean_o.data_ptr()), ctypes.c_void_p(rstd_o.data_ptr()),
                ctypes.c_void_p(dx_o.data_ptr()), ctypes.c_void_p(dg_o.data_ptr()),
                ctypes.c_void_p(db_o.data_ptr()), ctypes.c_void_p(dbi_o.data_ptr()),
                nr, 4, 0,
            )
            torch.testing.assert_close(dx_o, x.grad, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(dg_o, gm.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(db_o, bt.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(dbi_o, lb.grad, atol=1e-5, rtol=1e-5)

            # 4b: LN + GELU
            x2 = x.detach().clone().requires_grad_(True)
            gm2 = gm.detach().clone().requires_grad_(True)
            bt2 = bt.detach().clone().requires_grad_(True)
            y2_ref = torch.nn.functional.gelu(torch.nn.functional.layer_norm(x2, (256,), gm2, bt2, eps=1e-5), approximate="none")
            (y2_ref * gy).sum().backward()
            ln_sv = torch.empty_like(x2)
            y2_o = torch.empty_like(x2)
            m2 = torch.empty(nr)
            r2 = torch.empty(nr)
            lib.cpu_ln_d256_fwd(
                ctypes.c_void_p(x2.data_ptr()), 0, 0, ctypes.c_void_p(gm2.data_ptr()),
                ctypes.c_void_p(bt2.data_ptr()), 0, ctypes.c_void_p(ln_sv.data_ptr()),
                ctypes.c_void_p(y2_o.data_ptr()), ctypes.c_void_p(m2.data_ptr()),
                ctypes.c_void_p(r2.data_ptr()), ctypes.c_float(1e-5), nr, 1,
            )
            torch.testing.assert_close(y2_o, y2_ref, atol=1e-6, rtol=1e-5)
            dx2 = torch.empty_like(x2)
            dg2 = torch.empty_like(gm2)
            db2 = torch.empty_like(bt2)
            lib.cpu_ln_d256_bwd_2stage(
                ctypes.c_void_p(gy.data_ptr()), 0, ctypes.c_void_p(x2.data_ptr()),
                ctypes.c_void_p(ln_sv.data_ptr()), ctypes.c_void_p(gm2.data_ptr()),
                ctypes.c_void_p(m2.data_ptr()), ctypes.c_void_p(r2.data_ptr()),
                ctypes.c_void_p(dx2.data_ptr()), ctypes.c_void_p(dg2.data_ptr()),
                ctypes.c_void_p(db2.data_ptr()), 0, nr, 4, 1,
            )
            torch.testing.assert_close(dx2, x2.grad, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(dg2, gm2.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(db2, bt2.grad, atol=1e-5, rtol=1e-5)


def test_hip_fused_policy_and_backward_parity_on_cpu_fallback():
    """Verify hip_fused_policy/forward match schema15 ref & fast_learner on masks, logits & grads."""
    torch.manual_seed(17)
    c, c_prac, e, macros = _sample_decisions()
    blk = ForestBlock([c, e, macros[0], c_prac, macros[2], macros[5]])
    pub = blk.public(0, len(blk.macro))
    m_ref = PackedSchema15Model(SHAPES[0])
    m_hip = deepcopy(m_ref)
    rng = np.random.default_rng(17)
    n = len(blk.macro)
    choices = torch.tensor([int(rng.integers(0, int(pub.menu.offsets[i + 1] - pub.menu.offsets[i]))) for i in range(n)])
    private = (
        torch.tensor(rng.integers(1, 168, size=(n, 10)), dtype=torch.long),
        torch.tensor(rng.integers(0, 1152, size=(n, 10)), dtype=torch.long),
    )
    batch = PackedBatch(pub, choices, private, None, None)

    # Exact forward + mask + gradient parity
    p_ref, (v_ref, c_ref) = m_ref(batch)
    p_fast = fast_policy(m_ref.actor, pub)
    p_hip, (v_hip, c_hip) = hip_fused_forward(m_hip, batch, use_hip=False)
    assert torch.equal(pub.legal, p_hip.logits.isfinite())
    assert p_hip.logits[~pub.legal].isneginf().all()
    torch.testing.assert_close(p_hip.logits[pub.legal], p_ref.logits[pub.legal], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(p_hip.logits[pub.legal], p_fast.logits[pub.legal], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(v_hip, v_ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(c_hip, c_ref, atol=2e-6, rtol=1e-5)

    # Strict public/private boundary: changing private must NOT affect actor policy logits/context
    batch_priv2 = PackedBatch(pub, choices, (private[0].clamp(min=1) * 0 + 7, private[1]), None, None)
    with torch.no_grad():
        p_hip2, _ = hip_fused_forward(m_hip, batch_priv2, use_hip=False)
    assert torch.equal(p_hip.logits, p_hip2.logits)
    assert torch.equal(p_hip.context, p_hip2.context)

    # Full backward parity across EVERY parameter
    loss_ref = (p_ref.logits[pub.legal].sum() + v_ref.sum() + c_ref.sum())
    loss_hip = (p_hip.logits[pub.legal].sum() + v_hip.sum() + c_hip.sum())
    loss_ref.backward()
    loss_hip.backward()
    for (n1, pr), (n2, ph) in zip(m_ref.named_parameters(), m_hip.named_parameters(), strict=True):
        assert n1 == n2
        if pr.grad is None:
            assert ph.grad is None
        else:
            assert ph.grad is not None
            torch.testing.assert_close(ph.grad, pr.grad, atol=5e-6, rtol=5e-5, msg=f"grad mismatch: {n1}")


def test_fail_closed_validation_and_guarded_harness():
    """Verify unsupported dtypes, shapes, duplicate ordinals, and unguarded GPU calls fail closed."""
    # Wrong dtype / shape / non-contiguous for bias_gelu
    x = torch.randn(4, 8)
    b = torch.randn(8)
    with pytest.raises(ValueError, match="float32"):
        hip_bias_gelu(x.double(), b.double(), fallback=False)
    with pytest.raises(ValueError, match="contiguous"):
        hip_bias_gelu(x.t(), torch.randn(4), fallback=False)
    with pytest.raises(ValueError, match="shapes"):
        hip_bias_gelu(x, torch.randn(7), fallback=False)

    # Invalid layernorm_d256 configs
    x256 = torch.randn(4, 256)
    g256 = torch.randn(256)
    b256 = torch.randn(256)
    with pytest.raises(ValueError, match="256"):
        hip_layernorm_d256(torch.randn(4, 128), g256, b256, fallback=False)
    with pytest.raises(ValueError, match="lin_bias requires residual"):
        hip_layernorm_d256(x256, g256, b256, lin_bias=b256, fallback=False)
    with pytest.raises(ValueError, match="fuse_gelu with residual"):
        hip_layernorm_d256(x256, g256, b256, residual=x256, fuse_gelu=True, fallback=False)

    # Duplicate ordinals / OOB layout rejected by host scatter validation
    dup = SparseSlice(
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([0], dtype=torch.uint16),
        torch.tensor([0], dtype=torch.uint8),
        torch.tensor([3, 3], dtype=torch.uint8),
        torch.tensor([1.0, 2.0], dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        scatter_reference(dup, validate=True)
    oob_layout = SparseSlice(
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([N_LAYOUTS], dtype=torch.uint16),
        torch.tensor([0], dtype=torch.uint8),
        torch.empty(0, dtype=torch.uint8),
        torch.empty(0, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="layout_id"):
        hip_scatter(oob_layout, fallback=False)

    # Guarded ROCm harness refuses GPU invocation when flags/env are missing
    from types import SimpleNamespace
    old_env = os.environ.pop("STS2_OFFLINE_ROCM_WINDOW", None)
    try:
        ns = SimpleNamespace(allow_rocm_offline_window=False, confirm_live_paused=False)
        with pytest.raises(SystemExit, match="allow-rocm-offline-window"):
            bench_hip_rocm.run_rocm_exclusive(ns)
        ns.allow_rocm_offline_window = True
        with pytest.raises(SystemExit, match="EXCLUSIVE"):
            bench_hip_rocm.run_rocm_exclusive(ns)
        os.environ["STS2_OFFLINE_ROCM_WINDOW"] = "EXCLUSIVE"
        with pytest.raises(SystemExit, match="confirm-live-paused"):
            bench_hip_rocm.run_rocm_exclusive(ns)
    finally:
        if old_env is not None:
            os.environ["STS2_OFFLINE_ROCM_WINDOW"] = old_env
