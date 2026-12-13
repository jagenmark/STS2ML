/* S14-05 public FP32 inference. All row-major weights retain Torch [out,in].
   The schema14_native.py binding checks tensor extents and index ranges.
   No persistent workspace or borrowed pointers survive a call. */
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

#ifdef S14_VECTOR
API int schema14_abi_version(void) { return 0x000E0002; }
#else
API int schema14_abi_version(void) { return 0x000E0001; }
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
                        const uint8_t *macro, float *logits)
{
    if (d < 1 || d > 4096 || n < 1 || !x || !w || !macro || !logits)
        return 0;
    float *hidden = malloc((size_t)n * 2 * d * sizeof(float));
    if (!hidden)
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
    free(hidden);
    return 1;
}

static void embed(int d, int terms, const int64_t *ids, const float *coeff,
                  const float *table, float *out)
{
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

/* One head, one query, O(record count) temporary space. Keys and values
   are strided views of fused QKV or KV. A CLS key, when present, is valid. */
static void attend(int width, int count, int stride, const float *q,
                   const float *keys, const float *values, const uint8_t *valid,
                   int cls, float *scores, float *out)
{
    cblas_sgemv(CblasRowMajor, CblasNoTrans, count, width, 1.f/sqrtf((float)width),
                keys, stride, q, 1, 0.f, scores, 1);
    float peak = -INFINITY, total = 0.f;
    for (int i = 0; i < count; ++i) {
        if (i >= cls && !valid[i-cls])
            scores[i] = -INFINITY;
        if (scores[i] > peak) peak = scores[i];
    }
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
    cblas_sgemv(CblasRowMajor, CblasTrans, count, width, 1.f, values, stride,
                scores, 1, 0.f, out, 1);
}

/* One observation. Shape is D, heads, blocks, FFN, T, F, N, A.
   Weight order is feature, cls, six pairs per block, final_norm, query, kv, read. */
API int schema14_encode(const int *shape, Weights weights,
                        const int64_t *ids, const float *coeff, const uint8_t *valid,
                        const int64_t *actions, const float *action_coeff, const int64_t *refs,
                        float *context, float *candidates)
{
    const int d = shape[0], heads = shape[1], layers = shape[2], ffn = shape[3];
    const int t = shape[4], f = shape[5], n = shape[6], a = shape[7];
    if (d < 1 || d > 4096 || heads < 1 || d % heads || layers < 1 || layers > 256 ||
        ffn < 1 || ffn > 16384 || t < 1 || t > 65535 || f < 1 || n < 1 || a < 1)
        return 0;
    const int rows = t+1, head = d/heads;
    const size_t size = (size_t)rows*d;
    /* Reuse the QKV panel for FFN activations and the action KV projection. */
    const size_t panel = (size_t)rows * (ffn > 3*d ? ffn : 3*d);
    const size_t scratch = (size_t)(n > rows ? n : rows)*d;
    float *x = malloc((size + 2*scratch + panel + rows) * sizeof(float));
    if (!x)
        return 0;
    float *tmp = x+size, *mix = tmp+scratch, *buf = mix+scratch, *scores = buf+panel;
    memcpy(x, weights[1], d*sizeof(float));
    for (int i = 0; i < t; ++i)
        embed(d, f, ids+(size_t)i*f, coeff+(size_t)i*f, weights[0], x+(i+1)*d);

    Weights w = weights+2;
    for (int layer = 0; layer < layers; ++layer, w += 12) {
        norm(rows, d, x, w, tmp);
        linear(rows, d, 3*d, tmp, w+2, buf);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < d; j += head)
                attend(head, rows, 3*d, buf+i*3*d+j, buf+d+j, buf+2*d+j,
                       valid, 1, scores, mix+i*d+j);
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
    memcpy(context, x, d*sizeof(float));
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
    for (int i = 0; i < n; ++i)
        attend(d, t, 2*d, tmp+(size_t)i*d, buf, buf+d, valid, 0, scores, mix+(size_t)i*d);
    linear(n, d, d, mix, w+6, tmp);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j)
            candidates[(size_t)i*4*d+j] += tmp[(size_t)i*d+j];
    free(x);
    return 1;
}
