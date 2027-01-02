// Pure HIP device kernels targeting AMD Radeon RX 9070 XT (gfx1201, RDNA4 wave32).
//
// Build offline WITHOUT MSVC or host C++ stdlib headers via:
//   amdclang++ -x hip --cuda-device-only --offload-arch=gfx1201 -fno-gpu-rdc
//              -nogpuinc --rocm-path=<ROCM> --hip-device-lib-path=<BITCODE>
//              -O3 -Wall -Wextra -Werror hip_kernels.hip -o bundle
//   clang-offload-bundler -unbundle -type=o
//              -targets=hipv4-amdgcn-amd-amdhsa--gfx1201 -input=bundle -output=hip_kernels.hsaco
//
// Design guarantees:
//   - No NVIDIA-only intrinsics or headers.
//   - No floating-point atomics: all backward parameter reductions use a deterministic
//     2-stage partial-sum reduction in fixed ascending block order.
//   - Exact IEEE-754 math (no -ffast-math): exact erff GELU, log1pf/copysignf signed log,
//     round-to-nearest-even FP32 -> BF16 conversion preserving Inf/NaN.
//   - Native RDNA4 wave32 (32 threads/wave) register-resident reductions and coalesced
//     128-bit float4 global transactions.

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __restrict__ __restrict

typedef signed int int32_t;
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef signed long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t;

struct __attribute__((aligned(16))) float4_t {
    float x, y, z, w;
};

struct __attribute__((aligned(8))) u16x4_t {
    uint16_t x, y, z, w;
};

extern "C" {
__device__ float __ocml_log1p_f32(float);
__device__ float __ocml_erf_f32(float);
__device__ float __ocml_exp_f32(float);
__device__ float __ocml_rsqrt_f32(float);
__device__ float __ocml_fabs_f32(float);
__device__ float __ocml_copysign_f32(float, float);
}

static constexpr float kInvSqrt2 = 0.70710678118654752440f;
static constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
static constexpr float kInv256 = 1.0f / 256.0f;

__device__ static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        // Preserve Inf exactly; quiet signaling NaN to match PyTorch/c10::BFloat16.
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ static inline float gelu_f32(float x) {
    return 0.5f * x * (1.0f + __ocml_erf_f32(x * kInvSqrt2));
}

__device__ static inline float gelu_grad_f32(float x) {
    float cdf = 0.5f * (1.0f + __ocml_erf_f32(x * kInvSqrt2));
    // For |x| > 20, exp(-0.5 * x^2) underflows to 0.0f in FP32; guarding avoids inf * 0 = NaN.
    float ax = __ocml_fabs_f32(x);
    float tail = (ax > 20.0f) ? 0.0f : (x * kInvSqrt2Pi * __ocml_exp_f32(-0.5f * x * x));
    return cdf + tail;
}

__device__ static inline float wave32_sum_f32(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        int u = __builtin_bit_cast(int, v);
        int r = __builtin_amdgcn_ds_bpermute(static_cast<int>((lane ^ mask) << 2u), u);
        v += __builtin_bit_cast(float, r);
    }
    return v;
}

__device__ static inline void block_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

// ============================================================================
// 1. Fused CSR sparse-to-dense scatter (wave32 per row, LDS write-once float4)
//    Output shape: (n_rows, 128) float32
//    Slots [0..119]: 40 * (presence=1.0, clamp(x/scale, -4, 4), copysign(log1p(|x|), x)*0.125)
//    Slots [120..124]: 5 flag bits from flags[row]
//    Slots [125..127]: strictly 0.0f
//
//    Block size: 128 threads = 4 wave32s (4 rows/block), LDS = 2048 bytes.
//    Grid: (ceil(n_rows / 4), 1, 1)
// ============================================================================
extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_sparse_scatter_f32(
    const int32_t* __restrict__ offsets,
    const uint16_t* __restrict__ layout_id,
    const uint8_t* __restrict__ flags,
    const uint8_t* __restrict__ ordinals,
    const float* __restrict__ values,
    const float* __restrict__ scale_table,
    float* __restrict__ dense,
    int32_t n_rows,
    int32_t nnz,
    int32_t n_layouts
) {
    __shared__ __attribute__((aligned(16))) float lds[4][128];

    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const int32_t row = static_cast<int32_t>(__builtin_amdgcn_workgroup_id_x() * 4u + wave);

    // Zero all 128 floats in LDS using one float4 store per lane (4 * 32 = 128).
    float4_t z = {0.0f, 0.0f, 0.0f, 0.0f};
    reinterpret_cast<float4_t*>(lds[wave])[lane] = z;
    block_sync();

    if (row < n_rows) {
        int32_t start = offsets[row];
        int32_t end = offsets[row + 1];
        uint32_t layout = static_cast<uint32_t>(layout_id[row]);
        if (start >= 0 && end >= start && end <= nnz && layout < static_cast<uint32_t>(n_layouts)) {
            int32_t count = end - start;
            const float* row_scales = scale_table + static_cast<size_t>(layout) * 40u;
            for (int32_t k = static_cast<int32_t>(lane); k < count; k += 32) {
                int32_t idx = start + k;
                uint32_t ord = static_cast<uint32_t>(ordinals[idx]);
                if (ord < 40u) {
                    float v = values[idx];
                    float s = row_scales[ord];
                    float scaled = v / s;
                    if (scaled < -4.0f) {
                        scaled = -4.0f;
                    } else if (scaled > 4.0f) {
                        scaled = 4.0f;
                    }
                    float slog = __ocml_copysign_f32(__ocml_log1p_f32(__ocml_fabs_f32(v)), v) * 0.125f;
                    float* dst = lds[wave] + ord * 3u;
                    dst[0] = 1.0f;
                    dst[1] = scaled;
                    dst[2] = slog;
                }
            }
        }
        if (lane < 5u) {
            uint32_t fl = static_cast<uint32_t>(flags[row]);
            lds[wave][120u + lane] = static_cast<float>((fl >> lane) & 1u);
        }
    }
    block_sync();

    if (row < n_rows) {
        float4_t val = reinterpret_cast<const float4_t*>(lds[wave])[lane];
        reinterpret_cast<float4_t*>(dense + static_cast<size_t>(row) * 128u)[lane] = val;
    }
}

// ============================================================================
// 2. Fused Bias + Exact GELU (+ optional FP32 -> BF16 RNE output cast)
//    Targets encoder fc1: (12k-20k, 768) in target_pass, training fwd & bwd.
//    When pre_out == nullptr (inference / target_pass), skips saving pre_out.
// ============================================================================
template <bool OUT_BF16>
__device__ static inline void bias_gelu_fwd_scalar_impl(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_out,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t cols
) {
    const int64_t idx = static_cast<int64_t>(__builtin_amdgcn_workgroup_id_x()) * 256 +
                        __builtin_amdgcn_workitem_id_x();
    const int64_t total = static_cast<int64_t>(n_rows) * static_cast<int64_t>(cols);
    if (idx >= total) {
        return;
    }
    int32_t col = static_cast<int32_t>(idx % cols);
    float p = x[idx] + bias[col];
    if (pre_out != nullptr) {
        pre_out[idx] = p;
    }
    float y = gelu_f32(p);
    if constexpr (OUT_BF16) {
        reinterpret_cast<uint16_t*>(y_out)[idx] = f32_to_bf16_rne(y);
    } else {
        reinterpret_cast<float*>(y_out)[idx] = y;
    }
}

extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fused_bias_gelu_f32_to_f32_fwd(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_out,
    float* __restrict__ y_out,
    int32_t n_rows,
    int32_t cols
) {
    bias_gelu_fwd_scalar_impl<false>(x, bias, pre_out, y_out, n_rows, cols);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fused_bias_gelu_f32_to_bf16_fwd(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_out,
    uint16_t* __restrict__ y_out,
    int32_t n_rows,
    int32_t cols
) {
    bias_gelu_fwd_scalar_impl<true>(x, bias, pre_out, y_out, n_rows, cols);
}

// Fast vectorized path when cols % 4 == 0 (always true for fc1 cols=768 / 512).
// Grid: (ceil((n_rows * (cols / 4)) / 256), 1, 1), block: 256.
template <bool OUT_BF16>
__device__ static inline void bias_gelu_fwd_vec4_impl(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_out,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t cols4
) {
    const int64_t idx4 = static_cast<int64_t>(__builtin_amdgcn_workgroup_id_x()) * 256 +
                         __builtin_amdgcn_workitem_id_x();
    const int64_t total4 = static_cast<int64_t>(n_rows) * static_cast<int64_t>(cols4);
    if (idx4 >= total4) {
        return;
    }
    int32_t col4 = static_cast<int32_t>(idx4 % cols4);
    float4_t xv = reinterpret_cast<const float4_t*>(x)[idx4];
    float4_t bv = reinterpret_cast<const float4_t*>(bias)[col4];
    float4_t p = {xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w};
    if (pre_out != nullptr) {
        reinterpret_cast<float4_t*>(pre_out)[idx4] = p;
    }
    float4_t y = {gelu_f32(p.x), gelu_f32(p.y), gelu_f32(p.z), gelu_f32(p.w)};
    if constexpr (OUT_BF16) {
        u16x4_t yb = {
            f32_to_bf16_rne(y.x),
            f32_to_bf16_rne(y.y),
            f32_to_bf16_rne(y.z),
            f32_to_bf16_rne(y.w),
        };
        reinterpret_cast<u16x4_t*>(y_out)[idx4] = yb;
    } else {
        reinterpret_cast<float4_t*>(y_out)[idx4] = y;
    }
}

extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fused_bias_gelu_vec4_to_f32_fwd(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_out,
    float* __restrict__ y_out,
    int32_t n_rows,
    int32_t cols4
) {
    bias_gelu_fwd_vec4_impl<false>(x, bias, pre_out, y_out, n_rows, cols4);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fused_bias_gelu_vec4_to_bf16_fwd(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_out,
    uint16_t* __restrict__ y_out,
    int32_t n_rows,
    int32_t cols4
) {
    bias_gelu_fwd_vec4_impl<true>(x, bias, pre_out, y_out, n_rows, cols4);
}

// Backward stage 1: computes dpre (FP32 or BF16 RNE) and deterministic dbias partial sums.
// Block: 256 threads laid out virtually as (tx=32 cols, ty=8 row lanes).
// Grid: (ceil(cols / 32), grid_y, 1). Each y-block reduces rows [r_start, r_end).
template <bool OUT_BF16>
__device__ static inline void bias_gelu_bwd_stage1_impl(
    const float* __restrict__ grad_out,
    const float* __restrict__ pre,
    void* __restrict__ dpre_out,
    float* __restrict__ dbias_partials,
    int32_t n_rows,
    int32_t cols,
    int32_t rows_per_block
) {
    __shared__ float s_sum[8][32];
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t tx = tid & 31u;
    const uint32_t ty = tid >> 5u;
    const int32_t col = static_cast<int32_t>(__builtin_amdgcn_workgroup_id_x() * 32u + tx);
    const int32_t by = static_cast<int32_t>(__builtin_amdgcn_workgroup_id_y());
    const int32_t r_start = by * rows_per_block;
    int32_t r_end = r_start + rows_per_block;
    if (r_end > n_rows) {
        r_end = n_rows;
    }

    float acc = 0.0f;
    if (col < cols) {
        for (int32_t r = r_start + static_cast<int32_t>(ty); r < r_end; r += 8) {
            size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + col;
            float dp = grad_out[idx] * gelu_grad_f32(pre[idx]);
            if constexpr (OUT_BF16) {
                reinterpret_cast<uint16_t*>(dpre_out)[idx] = f32_to_bf16_rne(dp);
            } else {
                reinterpret_cast<float*>(dpre_out)[idx] = dp;
            }
            acc += dp;
        }
    }
    s_sum[ty][tx] = acc;
    block_sync();

    if (ty == 0u && col < cols && dbias_partials != nullptr) {
        float total = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            total += s_sum[k][tx];
        }
        dbias_partials[static_cast<size_t>(by) * static_cast<size_t>(cols) + col] = total;
    }
}

extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fused_bias_gelu_bwd_f32_stage1(
    const float* __restrict__ grad_out,
    const float* __restrict__ pre,
    float* __restrict__ dpre_out,
    float* __restrict__ dbias_partials,
    int32_t n_rows,
    int32_t cols,
    int32_t rows_per_block
) {
    bias_gelu_bwd_stage1_impl<false>(grad_out, pre, dpre_out, dbias_partials, n_rows, cols, rows_per_block);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void fused_bias_gelu_bwd_bf16_stage1(
    const float* __restrict__ grad_out,
    const float* __restrict__ pre,
    uint16_t* __restrict__ dpre_out,
    float* __restrict__ dbias_partials,
    int32_t n_rows,
    int32_t cols,
    int32_t rows_per_block
) {
    bias_gelu_bwd_stage1_impl<true>(grad_out, pre, dpre_out, dbias_partials, n_rows, cols, rows_per_block);
}

// Deterministic stage-2 partial reduction: sums partials[0..n_parts-1, col] in ascending order.
// Block: 256, grid: (ceil(cols / 256), 1, 1).
extern "C" __attribute__((amdgpu_flat_work_group_size(256, 256)))
__global__ void reduce_partials_f32_stage2(
    const float* __restrict__ partials,
    float* __restrict__ out,
    int32_t n_parts,
    int32_t cols
) {
    int32_t col = static_cast<int32_t>(__builtin_amdgcn_workgroup_id_x() * 256u +
                                       __builtin_amdgcn_workitem_id_x());
    if (col >= cols) {
        return;
    }
    float total = 0.0f;
    for (int32_t b = 0; b < n_parts; ++b) {
        total += partials[static_cast<size_t>(b) * static_cast<size_t>(cols) + col];
    }
    out[col] = total;
}

// ============================================================================
// 3. Fused LayerNorm (D=256) with optional Residual+LinearBias or GELU fusion.
//    Wave32 per row: 32 lanes * 8 floats (2 x float4) = EXACTLY 256 floats!
//    Zero shared memory in forward; pure warp-shuffle reduction.
//    Block: 128 threads = 4 wave32s (4 rows/block), grid: (ceil(n_rows / 4), 1, 1).
// ============================================================================
template <bool HAS_RESIDUAL, bool HAS_BIAS, bool FUSE_GELU>
__device__ static inline void layernorm_d256_fwd_impl(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ lin_bias,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ res_out,
    float* __restrict__ ln_out,
    float* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int32_t n_rows
) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const int32_t row = static_cast<int32_t>(__builtin_amdgcn_workgroup_id_x() * 4u + wave);
    if (row >= n_rows) {
        return;
    }
    const size_t base4 = static_cast<size_t>(row) * 64u;
    const uint32_t i0 = lane;
    const uint32_t i1 = lane + 32u;

    float4_t a = reinterpret_cast<const float4_t*>(x)[base4 + i0];
    float4_t b = reinterpret_cast<const float4_t*>(x)[base4 + i1];

    if constexpr (HAS_RESIDUAL) {
        float4_t ra = reinterpret_cast<const float4_t*>(residual)[base4 + i0];
        float4_t rb = reinterpret_cast<const float4_t*>(residual)[base4 + i1];
        a.x += ra.x; a.y += ra.y; a.z += ra.z; a.w += ra.w;
        b.x += rb.x; b.y += rb.y; b.z += rb.z; b.w += rb.w;
    }
    if constexpr (HAS_BIAS) {
        float4_t ba = reinterpret_cast<const float4_t*>(lin_bias)[i0];
        float4_t bb = reinterpret_cast<const float4_t*>(lin_bias)[i1];
        a.x += ba.x; a.y += ba.y; a.z += ba.z; a.w += ba.w;
        b.x += bb.x; b.y += bb.y; b.z += bb.z; b.w += bb.w;
    }
    if constexpr (HAS_RESIDUAL || HAS_BIAS) {
        if (res_out != nullptr) {
            reinterpret_cast<float4_t*>(res_out)[base4 + i0] = a;
            reinterpret_cast<float4_t*>(res_out)[base4 + i1] = b;
        }
    }

    float lsum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    float mean = wave32_sum_f32(lsum, lane) * kInv256;

    float ax = a.x - mean, ay = a.y - mean, az = a.z - mean, aw = a.w - mean;
    float bx = b.x - mean, by = b.y - mean, bz = b.z - mean, bw = b.w - mean;
    float lvar = ((ax * ax + ay * ay) + (az * az + aw * aw)) +
                 ((bx * bx + by * by) + (bz * bz + bw * bw));
    float var = wave32_sum_f32(lvar, lane) * kInv256;
    float rstd = __ocml_rsqrt_f32(var + eps);

    if (lane == 0u) {
        if (mean_out != nullptr) mean_out[row] = mean;
        if (rstd_out != nullptr) rstd_out[row] = rstd;
    }

    float4_t ga = reinterpret_cast<const float4_t*>(gamma)[i0];
    float4_t gb = reinterpret_cast<const float4_t*>(gamma)[i1];
    float4_t bea = reinterpret_cast<const float4_t*>(beta)[i0];
    float4_t beb = reinterpret_cast<const float4_t*>(beta)[i1];

    float4_t ya = {
        (ax * rstd) * ga.x + bea.x,
        (ay * rstd) * ga.y + bea.y,
        (az * rstd) * ga.z + bea.z,
        (aw * rstd) * ga.w + bea.w,
    };
    float4_t yb = {
        (bx * rstd) * gb.x + beb.x,
        (by * rstd) * gb.y + beb.y,
        (bz * rstd) * gb.z + beb.z,
        (bw * rstd) * gb.w + beb.w,
    };

    if constexpr (FUSE_GELU) {
        if (ln_out != nullptr) {
            reinterpret_cast<float4_t*>(ln_out)[base4 + i0] = ya;
            reinterpret_cast<float4_t*>(ln_out)[base4 + i1] = yb;
        }
        ya = {gelu_f32(ya.x), gelu_f32(ya.y), gelu_f32(ya.z), gelu_f32(ya.w)};
        yb = {gelu_f32(yb.x), gelu_f32(yb.y), gelu_f32(yb.z), gelu_f32(yb.w)};
    }

    reinterpret_cast<float4_t*>(y_out)[base4 + i0] = ya;
    reinterpret_cast<float4_t*>(y_out)[base4 + i1] = yb;
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void layernorm_d256_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int32_t n_rows
) {
    layernorm_d256_fwd_impl<false, false, false>(
        x, nullptr, nullptr, gamma, beta, nullptr, nullptr, y_out, mean_out, rstd_out, eps, n_rows);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_res_bias_layernorm_d256_fwd(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ lin_bias,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ res_out,
    float* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int32_t n_rows
) {
    layernorm_d256_fwd_impl<true, true, false>(
        x, residual, lin_bias, gamma, beta, res_out, nullptr, y_out, mean_out, rstd_out, eps, n_rows);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_res_layernorm_d256_fwd(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ res_out,
    float* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int32_t n_rows
) {
    layernorm_d256_fwd_impl<true, false, false>(
        x, residual, nullptr, gamma, beta, res_out, nullptr, y_out, mean_out, rstd_out, eps, n_rows);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_layernorm_gelu_d256_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ ln_out,
    float* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    float eps,
    int32_t n_rows
) {
    layernorm_d256_fwd_impl<false, false, true>(
        x, nullptr, nullptr, gamma, beta, nullptr, ln_out, y_out, mean_out, rstd_out, eps, n_rows);
}

// Backward stage 1 for LayerNorm (D=256), with optional Residual+Bias or GELU fusion.
// Block: 128 threads = 4 wave32s. LDS = 4 * 256 * 4B = 4096 bytes (reused across dgamma/dbeta/dbias).
// Grid: (grid_x, 1, 1); each block processes [r_start, r_end) deterministically.
template <bool HAS_RES_GRAD, bool HAS_BIAS, bool FUSE_GELU>
__device__ static inline void layernorm_d256_bwd_stage1_impl(
    const float* __restrict__ grad_out,
    const float* __restrict__ grad_res_out,
    const float* __restrict__ x_in,
    const float* __restrict__ ln_saved,
    const float* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx_out,
    float* __restrict__ part_dgamma,
    float* __restrict__ part_dbeta,
    float* __restrict__ part_dbias,
    int32_t n_rows,
    int32_t rows_per_block
) {
    __shared__ __attribute__((aligned(16))) float lds[4][256];

    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t i0 = lane;
    const uint32_t i1 = lane + 32u;
    const int32_t bid = static_cast<int32_t>(__builtin_amdgcn_workgroup_id_x());
    const int32_t r_start = bid * rows_per_block;
    int32_t r_end = r_start + rows_per_block;
    if (r_end > n_rows) {
        r_end = n_rows;
    }

    float4_t ga = reinterpret_cast<const float4_t*>(gamma)[i0];
    float4_t gb = reinterpret_cast<const float4_t*>(gamma)[i1];

    float4_t dg_a = {0.0f, 0.0f, 0.0f, 0.0f}, dg_b = {0.0f, 0.0f, 0.0f, 0.0f};
    float4_t db_a = {0.0f, 0.0f, 0.0f, 0.0f}, db_b = {0.0f, 0.0f, 0.0f, 0.0f};
    float4_t dbi_a = {0.0f, 0.0f, 0.0f, 0.0f}, dbi_b = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t r = r_start + static_cast<int32_t>(wave); r < r_end; r += 4) {
        const size_t base4 = static_cast<size_t>(r) * 64u;
        float mean = mean_in[r];
        float rstd = rstd_in[r];

        float4_t xa = reinterpret_cast<const float4_t*>(x_in)[base4 + i0];
        float4_t xb = reinterpret_cast<const float4_t*>(x_in)[base4 + i1];
        float4_t gya = reinterpret_cast<const float4_t*>(grad_out)[base4 + i0];
        float4_t gyb = reinterpret_cast<const float4_t*>(grad_out)[base4 + i1];

        if constexpr (FUSE_GELU) {
            float4_t la = reinterpret_cast<const float4_t*>(ln_saved)[base4 + i0];
            float4_t lb = reinterpret_cast<const float4_t*>(ln_saved)[base4 + i1];
            gya.x *= gelu_grad_f32(la.x); gya.y *= gelu_grad_f32(la.y);
            gya.z *= gelu_grad_f32(la.z); gya.w *= gelu_grad_f32(la.w);
            gyb.x *= gelu_grad_f32(lb.x); gyb.y *= gelu_grad_f32(lb.y);
            gyb.z *= gelu_grad_f32(lb.z); gyb.w *= gelu_grad_f32(lb.w);
        }

        float4_t xha = {(xa.x - mean) * rstd, (xa.y - mean) * rstd, (xa.z - mean) * rstd, (xa.w - mean) * rstd};
        float4_t xhb = {(xb.x - mean) * rstd, (xb.y - mean) * rstd, (xb.z - mean) * rstd, (xb.w - mean) * rstd};

        db_a.x += gya.x; db_a.y += gya.y; db_a.z += gya.z; db_a.w += gya.w;
        db_b.x += gyb.x; db_b.y += gyb.y; db_b.z += gyb.z; db_b.w += gyb.w;

        dg_a.x += gya.x * xha.x; dg_a.y += gya.y * xha.y; dg_a.z += gya.z * xha.z; dg_a.w += gya.w * xha.w;
        dg_b.x += gyb.x * xhb.x; dg_b.y += gyb.y * xhb.y; dg_b.z += gyb.z * xhb.z; dg_b.w += gyb.w * xhb.w;

        float4_t dya = {gya.x * ga.x, gya.y * ga.y, gya.z * ga.z, gya.w * ga.w};
        float4_t dyb = {gyb.x * gb.x, gyb.y * gb.y, gyb.z * gb.z, gyb.w * gb.w};

        float lc1 = ((dya.x + dya.y) + (dya.z + dya.w)) + ((dyb.x + dyb.y) + (dyb.z + dyb.w));
        float lc2 = ((dya.x * xha.x + dya.y * xha.y) + (dya.z * xha.z + dya.w * xha.w)) +
                    ((dyb.x * xhb.x + dyb.y * xhb.y) + (dyb.z * xhb.z + dyb.w * xhb.w));

        float c1 = wave32_sum_f32(lc1, lane) * kInv256;
        float c2 = wave32_sum_f32(lc2, lane) * kInv256;

        float4_t dxa = {
            rstd * (dya.x - c1 - xha.x * c2),
            rstd * (dya.y - c1 - xha.y * c2),
            rstd * (dya.z - c1 - xha.z * c2),
            rstd * (dya.w - c1 - xha.w * c2),
        };
        float4_t dxb = {
            rstd * (dyb.x - c1 - xhb.x * c2),
            rstd * (dyb.y - c1 - xhb.y * c2),
            rstd * (dyb.z - c1 - xhb.z * c2),
            rstd * (dyb.w - c1 - xhb.w * c2),
        };

        if constexpr (HAS_RES_GRAD) {
            if (grad_res_out != nullptr) {
                float4_t gra = reinterpret_cast<const float4_t*>(grad_res_out)[base4 + i0];
                float4_t grb = reinterpret_cast<const float4_t*>(grad_res_out)[base4 + i1];
                dxa.x += gra.x; dxa.y += gra.y; dxa.z += gra.z; dxa.w += gra.w;
                dxb.x += grb.x; dxb.y += grb.y; dxb.z += grb.z; dxb.w += grb.w;
            }
        }
        if constexpr (HAS_BIAS) {
            dbi_a.x += dxa.x; dbi_a.y += dxa.y; dbi_a.z += dxa.z; dbi_a.w += dxa.w;
            dbi_b.x += dxb.x; dbi_b.y += dxb.y; dbi_b.z += dxb.z; dbi_b.w += dxb.w;
        }

        reinterpret_cast<float4_t*>(dx_out)[base4 + i0] = dxa;
        reinterpret_cast<float4_t*>(dx_out)[base4 + i1] = dxb;
    }

    const size_t part_base4 = static_cast<size_t>(bid) * 64u;

    // Reduce dgamma across the 4 wave32s
    reinterpret_cast<float4_t*>(lds[wave])[i0] = dg_a;
    reinterpret_cast<float4_t*>(lds[wave])[i1] = dg_b;
    block_sync();
    if (wave == 0u) {
        float4_t s0 = reinterpret_cast<const float4_t*>(lds[0])[i0];
        float4_t s1 = reinterpret_cast<const float4_t*>(lds[1])[i0];
        float4_t s2 = reinterpret_cast<const float4_t*>(lds[2])[i0];
        float4_t s3 = reinterpret_cast<const float4_t*>(lds[3])[i0];
        float4_t oa = {((s0.x + s1.x) + (s2.x + s3.x)), ((s0.y + s1.y) + (s2.y + s3.y)),
                       ((s0.z + s1.z) + (s2.z + s3.z)), ((s0.w + s1.w) + (s2.w + s3.w))};
        s0 = reinterpret_cast<const float4_t*>(lds[0])[i1];
        s1 = reinterpret_cast<const float4_t*>(lds[1])[i1];
        s2 = reinterpret_cast<const float4_t*>(lds[2])[i1];
        s3 = reinterpret_cast<const float4_t*>(lds[3])[i1];
        float4_t ob = {((s0.x + s1.x) + (s2.x + s3.x)), ((s0.y + s1.y) + (s2.y + s3.y)),
                       ((s0.z + s1.z) + (s2.z + s3.z)), ((s0.w + s1.w) + (s2.w + s3.w))};
        reinterpret_cast<float4_t*>(part_dgamma)[part_base4 + i0] = oa;
        reinterpret_cast<float4_t*>(part_dgamma)[part_base4 + i1] = ob;
    }

    // Reduce dbeta across the 4 wave32s
    block_sync();
    reinterpret_cast<float4_t*>(lds[wave])[i0] = db_a;
    reinterpret_cast<float4_t*>(lds[wave])[i1] = db_b;
    block_sync();
    if (wave == 0u) {
        float4_t s0 = reinterpret_cast<const float4_t*>(lds[0])[i0];
        float4_t s1 = reinterpret_cast<const float4_t*>(lds[1])[i0];
        float4_t s2 = reinterpret_cast<const float4_t*>(lds[2])[i0];
        float4_t s3 = reinterpret_cast<const float4_t*>(lds[3])[i0];
        float4_t oa = {((s0.x + s1.x) + (s2.x + s3.x)), ((s0.y + s1.y) + (s2.y + s3.y)),
                       ((s0.z + s1.z) + (s2.z + s3.z)), ((s0.w + s1.w) + (s2.w + s3.w))};
        s0 = reinterpret_cast<const float4_t*>(lds[0])[i1];
        s1 = reinterpret_cast<const float4_t*>(lds[1])[i1];
        s2 = reinterpret_cast<const float4_t*>(lds[2])[i1];
        s3 = reinterpret_cast<const float4_t*>(lds[3])[i1];
        float4_t ob = {((s0.x + s1.x) + (s2.x + s3.x)), ((s0.y + s1.y) + (s2.y + s3.y)),
                       ((s0.z + s1.z) + (s2.z + s3.z)), ((s0.w + s1.w) + (s2.w + s3.w))};
        reinterpret_cast<float4_t*>(part_dbeta)[part_base4 + i0] = oa;
        reinterpret_cast<float4_t*>(part_dbeta)[part_base4 + i1] = ob;
    }

    // Reduce optional dbias across the 4 wave32s
    if constexpr (HAS_BIAS) {
        if (part_dbias != nullptr) {
            block_sync();
            reinterpret_cast<float4_t*>(lds[wave])[i0] = dbi_a;
            reinterpret_cast<float4_t*>(lds[wave])[i1] = dbi_b;
            block_sync();
            if (wave == 0u) {
                float4_t s0 = reinterpret_cast<const float4_t*>(lds[0])[i0];
                float4_t s1 = reinterpret_cast<const float4_t*>(lds[1])[i0];
                float4_t s2 = reinterpret_cast<const float4_t*>(lds[2])[i0];
                float4_t s3 = reinterpret_cast<const float4_t*>(lds[3])[i0];
                float4_t oa = {((s0.x + s1.x) + (s2.x + s3.x)), ((s0.y + s1.y) + (s2.y + s3.y)),
                               ((s0.z + s1.z) + (s2.z + s3.z)), ((s0.w + s1.w) + (s2.w + s3.w))};
                s0 = reinterpret_cast<const float4_t*>(lds[0])[i1];
                s1 = reinterpret_cast<const float4_t*>(lds[1])[i1];
                s2 = reinterpret_cast<const float4_t*>(lds[2])[i1];
                s3 = reinterpret_cast<const float4_t*>(lds[3])[i1];
                float4_t ob = {((s0.x + s1.x) + (s2.x + s3.x)), ((s0.y + s1.y) + (s2.y + s3.y)),
                               ((s0.z + s1.z) + (s2.z + s3.z)), ((s0.w + s1.w) + (s2.w + s3.w))};
                reinterpret_cast<float4_t*>(part_dbias)[part_base4 + i0] = oa;
                reinterpret_cast<float4_t*>(part_dbias)[part_base4 + i1] = ob;
            }
        }
    }
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void layernorm_d256_bwd_stage1(
    const float* __restrict__ grad_out,
    const float* __restrict__ x_in,
    const float* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx_out,
    float* __restrict__ part_dgamma,
    float* __restrict__ part_dbeta,
    int32_t n_rows,
    int32_t rows_per_block
) {
    layernorm_d256_bwd_stage1_impl<false, false, false>(
        grad_out, nullptr, x_in, nullptr, gamma, mean_in, rstd_in,
        dx_out, part_dgamma, part_dbeta, nullptr, n_rows, rows_per_block);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_res_bias_layernorm_d256_bwd_stage1(
    const float* __restrict__ grad_out,
    const float* __restrict__ grad_res_out,
    const float* __restrict__ res_saved,
    const float* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx_out,
    float* __restrict__ part_dgamma,
    float* __restrict__ part_dbeta,
    float* __restrict__ part_dbias,
    int32_t n_rows,
    int32_t rows_per_block
) {
    layernorm_d256_bwd_stage1_impl<true, true, false>(
        grad_out, grad_res_out, res_saved, nullptr, gamma, mean_in, rstd_in,
        dx_out, part_dgamma, part_dbeta, part_dbias, n_rows, rows_per_block);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_res_layernorm_d256_bwd_stage1(
    const float* __restrict__ grad_out,
    const float* __restrict__ grad_res_out,
    const float* __restrict__ res_saved,
    const float* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx_out,
    float* __restrict__ part_dgamma,
    float* __restrict__ part_dbeta,
    int32_t n_rows,
    int32_t rows_per_block
) {
    layernorm_d256_bwd_stage1_impl<true, false, false>(
        grad_out, grad_res_out, res_saved, nullptr, gamma, mean_in, rstd_in,
        dx_out, part_dgamma, part_dbeta, nullptr, n_rows, rows_per_block);
}

extern "C" __attribute__((amdgpu_flat_work_group_size(128, 128)))
__global__ void fused_layernorm_gelu_d256_bwd_stage1(
    const float* __restrict__ grad_out,
    const float* __restrict__ x_in,
    const float* __restrict__ ln_saved,
    const float* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx_out,
    float* __restrict__ part_dgamma,
    float* __restrict__ part_dbeta,
    int32_t n_rows,
    int32_t rows_per_block
) {
    layernorm_d256_bwd_stage1_impl<false, false, true>(
        grad_out, nullptr, x_in, ln_saved, gamma, mean_in, rstd_in,
        dx_out, part_dgamma, part_dbeta, nullptr, n_rows, rows_per_block);
}
