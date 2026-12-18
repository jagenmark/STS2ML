/* Public inference. ABI 6 uses BF16 pairs in the 32-channel panels.
   The schema14_native.py binding checks tensor extents and index ranges.
   Caller owns the thread-local workspace. No borrowed pointers survive a call. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <openblas/cblas.h>
#ifdef S14_VECTOR
#include "schema14_vector.h"
#endif

#define API __declspec(dllexport)
typedef const float *const *Weights;

#ifdef S14_BF16
#if !defined(S14_VECTOR) || !defined(S14_MODE)
#error "BF16 requires mode panels"
#endif
API int schema14_abi_version(void) { return 0x000E0006; }
/* Probe before initialization or any vector entry point. GCC checks OS state too. */
API __attribute__((target("arch=x86-64"))) int schema14_bf16_supported(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("x86-64-v4") && __builtin_cpu_supports("avx512bf16");
}
#elif defined(S14_MODE)
API int schema14_abi_version(void) { return 0x000E0005; }
#elif defined(S14_VECTOR)
API int schema14_abi_version(void) { return 0x000E0004; }
#else
API int schema14_abi_version(void) { return 0x000E0003; }
#endif
API void schema14_init(void) { openblas_set_num_threads(1); }

static void linear(int rows, int in, int out, const float *x, Weights w, float *y)
{
#ifdef S14_VECTOR
    if (out % 32 == 0)
        panels32(rows, out, in, x, w[0], y);
    else
#endif
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in,
                1.f, x, in, w[0], in, 0.f, y, out);
    for (int i = 0; i < rows; ++i, y += out)
        for (int j = 0; j < out; ++j)
            y[j] += w[1][j];
}

static void gelu(float *x, size_t count)
{
#ifdef S14_VECTOR
    /* Linear interpolation on |x|/2048 grid. The normal CDF has
       |second derivative| < .243, hence interpolation error < 7.3e-9
       before FP32 rounding. Beyond six sigma the correction is < 1e-9. */
    static _Thread_local float cdf[12290];
    if (!cdf[0])
        for (int i = 0; i <= 12289; ++i)
            cdf[i] = (float)(.5 * erfc(i / (2048. * sqrt(2.))));
    for (; count >= 16; count -= 16, x += 16) {
        __m512 v = _mm512_loadu_ps(x);
        __m512 pos = _mm512_mul_ps(_mm512_min_ps(_mm512_abs_ps(v), _mm512_set1_ps(6.f)),
                                    _mm512_set1_ps(2048.f));
        __m512i index = _mm512_cvttps_epi32(pos);
        __m512 low = _mm512_i32gather_ps(index, cdf, 4);
        __m512 high = _mm512_i32gather_ps(index, cdf+1, 4);
        __m512 tail = _mm512_fmadd_ps(_mm512_sub_ps(pos, _mm512_cvtepi32_ps(index)),
                                      _mm512_sub_ps(high, low), low);
        __mmask16 positive = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GE_OQ);
        __m512 factor = _mm512_mask_sub_ps(tail, positive, _mm512_set1_ps(1.f), tail);
        _mm512_storeu_ps(x, _mm512_mul_ps(v, factor));
    }
#endif
    for (size_t j = 0; j < count; ++j)
        x[j] = .5f * x[j] * (1.f + erff(x[j] * .7071067811865475f));
}

/* One four-pointer group per head, combat first. Batch contiguous runs
   without reordering packed rows or applying offsets to legal actions. */
API int schema14_policy(int d, int n, Weights w, const float *x,
                        const uint8_t *macro, float *logits, float *hidden, size_t capacity)
{
#ifdef S14_BF16
    if (d != 256) return 0;
#endif
    if (d < 1 || d > 4096 || n < 1 || !x || !w || !macro || !logits)
        return 0;
    if (!hidden || capacity < (size_t)n * 2 * d)
        return 0;
    for (int start = 0; start < n;) {
        int end = start + 1;
        while (end < n && macro[end] == macro[start])
            ++end;
        Weights head = w + (macro[start] ? 4 : 0);
        linear(end-start, 4*d, 2*d, x + (size_t)start*4*d, head, hidden);
        gelu(hidden, (size_t)(end-start)*2*d);
        linear(end-start, 2*d, 1, hidden, head+2, logits+start);
        start = end;
    }
    return 1;
}

static void embed(int d, int terms, const int64_t *ids, const float *coeff,
                  const float *table, float *out)
{
#ifdef S14_VECTOR
    if (d == 256) {
        __m512 sums[16];
        for (int j = 0; j < 16; ++j) sums[j] = _mm512_setzero_ps();
        for (int i = 0; i < terms; ++i) {
            if (coeff[i] == 0.f) continue;
            const float *row = table + ids[i]*256;
            __m512 factor = _mm512_set1_ps(coeff[i]);
#pragma GCC unroll 16
            for (int j = 0; j < 16; ++j)
                sums[j] = _mm512_fmadd_ps(_mm512_loadu_ps(row+j*16), factor, sums[j]);
        }
        for (int j = 0; j < 16; ++j) _mm512_storeu_ps(out+j*16, sums[j]);
        return;
    }
#endif
    memset(out, 0, d * sizeof(float));
    for (int i = 0; i < terms; ++i) {
        if (coeff[i] == 0.f)
            continue;
        const float *row = table + ids[i]*d;
        for (int j = 0; j < d; ++j)
            out[j] += row[j] * coeff[i];
    }
}

static void norm(int rows, int d, const float *x, Weights w, float *out)
{
    for (int i = 0; i < rows; ++i, x += d, out += d) {
#ifdef S14_VECTOR
        if (d == 256) {
            __m512d sum = _mm512_setzero_pd(), var = _mm512_setzero_pd();
            for (int j = 0; j < d; j += 8)
                sum = _mm512_add_pd(sum, _mm512_cvtps_pd(_mm256_loadu_ps(x+j)));
            __m512d m = _mm512_set1_pd(_mm512_reduce_add_pd(sum) / d);
            for (int j = 0; j < d; j += 8) {
                __m512d a = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x+j)), m);
                var = _mm512_fmadd_pd(a, a, var);
            }
            __m512d scale = _mm512_set1_pd(1. / sqrt(_mm512_reduce_add_pd(var)/d + 1e-5));
            for (int j = 0; j < d; j += 8) {
                __m512d a = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x+j)), m);
                __m256 z = _mm512_cvtpd_ps(_mm512_mul_pd(a, scale));
                _mm256_storeu_ps(out+j, _mm256_fmadd_ps(z, _mm256_loadu_ps(w[0]+j),
                                                        _mm256_loadu_ps(w[1]+j)));
            }
            continue;
        }
#endif
        double mean = 0, variance = 0;
        for (int j = 0; j < d; ++j)
            mean += x[j];
        mean /= d;
        for (int j = 0; j < d; ++j)
            variance += (x[j]-mean) * (x[j]-mean);
        double inv = 1. / sqrt(variance/d + 1e-5);
        for (int j = 0; j < d; ++j)
            out[j] = (float)((x[j]-mean)*inv) * w[0][j] + w[1][j];
    }
}

static void normalize_scores(int count, float *scores)
{
    float peak = -INFINITY, total = 0.f;
    for (int i = 0; i < count; ++i)
        if (scores[i] > peak) peak = scores[i];
    int start = 0;
#ifdef S14_VECTOR
    for (; start < count; start += 16) {
        int left = count-start < 16 ? count-start : 16;
        __mmask16 mask = (1u << left)-1;
        __m512 diff = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, scores+start), _mm512_set1_ps(peak));
        __m512 y = exp_nonpositive16(_mm512_maskz_mov_ps(mask, diff));
        unsigned tail = mask & _mm512_cmp_ps_mask(diff, _mm512_set1_ps(-87.f), _CMP_LT_OQ);
        _mm512_mask_storeu_ps(scores+start, mask, y);
        if (tail) {
            float delta[16];
            _mm512_storeu_ps(delta, diff);
            for (; tail; tail &= tail-1) {
                int j = __builtin_ctz(tail);
                scores[start+j] = expf(delta[j]);
            }
        }
        for (int j = 0; j < left; ++j) total += scores[start+j];
    }
#endif
    for (int i = start; i < count; ++i)
        total += (scores[i] = expf(scores[i] - peak));
    for (int i = 0; i < count; ++i)
        scores[i] /= total;
}

/* One head at a time, tiling queries to keep scratch bounded even on large menus. */
static void attend(int queries, int width, int count, int stride, const float *q,
                   const float *keys, const float *values, float *scores, float *out,
                   int query_stride, int out_stride)
{
#ifdef S14_VECTOR
    /* Every query uses the same reduction, including partial tiles and duplicate
       public cards. OpenBLAS changes kernel for a short tail of the query axis. */
    if (width == 64 || width == 256) {
        const float scale = 1.f/sqrtf((float)width);
        for (int i = 0; i < queries; ++i, q += query_stride, out += out_stride) {
            for (int j = 0; j < count; ++j) {
                const float *k = keys + j*stride;
                __m512 sum = _mm512_setzero_ps();
                for (int c = 0; c < width; c += 16)
                    sum = _mm512_fmadd_ps(_mm512_loadu_ps(q+c), _mm512_loadu_ps(k+c), sum);
                scores[j] = scale * _mm512_reduce_add_ps(sum);
            }
            normalize_scores(count, scores);
            for (int c = 0; c < width; c += 64) {
                __m512 v0 = _mm512_setzero_ps(), v1 = v0, v2 = v0, v3 = v0;
                for (int j = 0; j < count; ++j) {
                    const float *v = values + j*stride + c;
                    __m512 a = _mm512_set1_ps(scores[j]);
                    v0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(v), v0);
                    v1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(v+16), v1);
                    v2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(v+32), v2);
                    v3 = _mm512_fmadd_ps(a, _mm512_loadu_ps(v+48), v3);
                }
                _mm512_storeu_ps(out+c, v0);
                _mm512_storeu_ps(out+c+16, v1);
                _mm512_storeu_ps(out+c+32, v2);
                _mm512_storeu_ps(out+c+48, v3);
            }
        }
        return;
    }
#endif
    for (int i = 0; i < queries; i += 64) {
        int n = queries-i < 64 ? queries-i : 64;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, count, width,
                    1.f/sqrtf((float)width), q+(size_t)i*query_stride, query_stride,
                    keys, stride, 0.f, scores, count);
        for (int j = 0; j < n; ++j)
            normalize_scores(count, scores+j*count);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, width, count,
                    1.f, scores, count, values, stride, 0.f, out+(size_t)i*out_stride, out_stride);
    }
}

/* One observation. Shape is D, heads, blocks, FFN, T, F, N, A.
   Weight order is feature, cls, six pairs per block, final_norm, query, kv, read, history. */
API int schema14_encode(const int *shape, Weights weights,
                        const int64_t *ids, const float *coeff, const uint8_t *valid, const int64_t *age,
                        const int64_t *actions, const float *action_coeff, const int64_t *refs,
                        float *context, float *candidates, float *x, size_t capacity)
{
    const int d = shape[0], heads = shape[1], layers = shape[2], ffn = shape[3];
    int t = shape[4];
    const int f = shape[5], n = shape[6], a = shape[7];
#ifdef S14_BF16
    if (d != 256 || ffn != 512) return 0;
#endif
    if (d < 1 || d > 4096 || heads < 1 || d % heads || layers < 1 || layers > 256 ||
        ffn < 1 || ffn > 16384 || t < 1 || t > 65535 || f < 1 || n < 1 || a < 1)
        return 0;
    while (t && !valid[t-1]) --t;
    if (!t) return 0;
    int base = 0, commands = 0;
    for (int i = 0; i < t; ++i) {
        if (!valid[i] || age[i] > 65535 || age[i] < -65535) return 0;
        if (!age[i]) {
            if (base != i) return 0;
            ++base;
        } else if (age[i] > 0) {
            if (base+commands != i) return 0;
            ++commands;
        }
    }
    const int enemies = t-base-commands;
    const int head = d/heads;
    const size_t raw = (size_t)t+1;
    const size_t panel = raw * (ffn > 3*d ? ffn : 3*d);
    const size_t scratch = ((size_t)n > raw ? (size_t)n : raw)*d;
    if (!x || capacity < raw*d + 2*scratch + panel + 64*raw) return 0;
    float *tmp = x+raw*d, *mix = tmp+scratch, *buf = mix+scratch, *scores = buf+panel;
    memcpy(x, weights[1], d*sizeof(float));
    for (int i = 0; i < t; ++i)
        embed(d, f, ids+(size_t)i*f, coeff+(size_t)i*f, weights[0], x+(i+1)*d);

    if (t > base) {
        linear(t-base, d, d, x+(base+1)*d, weights+2+12*layers+8, tmp);
        gelu(tmp, (size_t)(t-base)*d);
        t = base;
        int offset = 0;
        for (int group = 0; group < 2; ++group) {
            int count = group ? enemies : commands;
            if (!count) continue;
            float *summary = x+(++t)*d;
            memset(summary, 0, d*sizeof(float));
            for (int i = 0; i < count; ++i, ++offset) {
                float factor = (float)(1./sqrt(fabs((double)age[base+offset])*count));
                for (int k = 0; k < d; ++k)
                    summary[k] += factor*tmp[offset*d+k];
            }
        }
    }
    const int rows = t+1;
    const size_t size = (size_t)rows*d;
    Weights w = weights+2;
    for (int layer = 0; layer < layers; ++layer, w += 12) {
        norm(rows, d, x, w, tmp);
        linear(rows, d, 3*d, tmp, w+2, buf);
        for (int j = 0; j < d; j += head)
            attend(rows, head, rows, 3*d, buf+j, buf+d+j, buf+2*d+j, scores, mix+j, 3*d, d);
        linear(rows, d, d, mix, w+4, tmp);
        for (size_t j = 0; j < size; ++j)
            x[j] += tmp[j];
        norm(rows, d, x, w+6, tmp);
        linear(rows, d, ffn, tmp, w+8, buf);
        gelu(buf, (size_t)rows*ffn);
        linear(rows, ffn, d, buf, w+10, tmp);
        for (size_t j = 0; j < size; ++j)
            x[j] += tmp[j];
    }
    norm(rows, d, x, w, x);
#ifdef S14_MODE
    /* ABI 5 has an eleventh shape field and a final unpanelled [2,D] table.
       Only the normalized CLS changes, before both query and candidate assembly. */
    if (shape[10] != 0 && shape[10] != 1) return 0;
    const float *mode = w[10] + shape[10]*d;
    for (int j = 0; j < d; ++j)
        context[j] = x[j] + mode[j];
#else
    memcpy(context, x, d*sizeof(float));
#endif
    linear(t, d, 2*d, x+d, w+4, buf);
    for (int i = 0; i < n; ++i, candidates += 4*d, refs += 2) {
        embed(d, a, actions+(size_t)i*a, action_coeff+(size_t)i*a, weights[0], candidates);
        for (int j = 0; j < 2; ++j) {
            float *dst = candidates+(j+1)*d;
            if (refs[j] == -1)
                memset(dst, 0, d*sizeof(float));
            else
                memcpy(dst, x+(refs[j]+1)*d, d*sizeof(float));
        }
        memcpy(candidates+3*d, context, d*sizeof(float));
    }
    candidates -= (size_t)n*4*d;
    linear(n, 4*d, d, candidates, w+2, tmp);
    attend(n, d, t, 2*d, tmp, buf, buf+d, scores, mix, d, d);
    linear(n, d, d, mix, w+6, tmp);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j)
            candidates[(size_t)i*4*d+j] += tmp[(size_t)i*d+j];
    return 1;
}

/* Fused entry point for one freshly encoded public menu. Python checks array
   shapes, dtypes and contiguity. Check all indirect reads here before use. */
API int schema14_single(const int *shape, Weights trunk, Weights policy,
                        const int64_t *ids, const float *coeff, const uint8_t *valid,
                        const int64_t *age, const int64_t *actions, const float *action_coeff,
                        const int64_t *refs, float *logits, float *work, size_t capacity)
{
    const int d = shape[0], t = shape[4], f = shape[5], n = shape[6], a = shape[7];
    const int vocab = shape[8], macro = shape[9];
    if (t <= 0 || t > 65535 || d < 1 || d > 4096 || f <= 0 || n <= 0 || a <= 0 ||
        vocab < 2 || (macro != 0 && macro != 1) || !work || !trunk || !policy || !logits)
        return 0;
    for (size_t j = 0; j < (size_t)t*f; ++j)
        if ((uint64_t)ids[j] >= (uint64_t)vocab || !isfinite(coeff[j])) return 0;
    for (size_t j = 0; j < (size_t)n*a; ++j)
        if ((uint64_t)actions[j] >= (uint64_t)vocab || !isfinite(action_coeff[j])) return 0;
    for (size_t j = 0; j < (size_t)n*2; ++j) {
        int64_t r = refs[j];
        if (r != -1 && (r < 0 || r >= t || !valid[r] || age[r])) return 0;
    }
    const size_t reserved = d + (size_t)n*4*d;
    if (capacity < reserved + (size_t)n*2*d) return 0;
    float *candidates = work+d, *scratch = work+reserved;
    if (!schema14_encode(shape, trunk, ids, coeff, valid, age, actions, action_coeff, refs,
                         work, candidates, scratch, capacity-reserved)) return 0;
    Weights head = policy + 4*macro;
    linear(n, 4*d, 2*d, candidates, head, scratch);
    gelu(scratch, (size_t)n*2*d);
    linear(n, 2*d, 1, scratch, head+2, logits);
    for (int j = 0; j < n; ++j)
        if (!isfinite(logits[j])) return 0;
    return 1;
}
