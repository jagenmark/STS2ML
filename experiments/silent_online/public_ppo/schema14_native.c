/* S14-05 public FP32 inference. All row-major weights retain Torch [out,in].
   The schema14_native.py binding checks tensor extents and index ranges.
   No persistent workspace or borrowed pointers survive a call. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <openblas/cblas.h>

#define API __declspec(dllexport)
typedef const float *const *Weights;

API int schema14_abi_version(void) { return 0x000E0001; }
API void schema14_init(void) { openblas_set_num_threads(1); }

static void linear(int rows, int in, int out, const float *x, Weights w, float *y)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in,
                1.f, x, in, w[0], in, 0.f, y, out);
    for (int i = 0; i < rows; ++i, y += out)
        for (int j = 0; j < out; ++j)
            y[j] += w[1][j];
}

static void gelu(float *x, size_t count)
{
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
        peak = fmaxf(peak, scores[i]);
    }
    for (int i = 0; i < count; ++i)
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
    float *x = malloc((3*size + panel + rows) * sizeof(float));
    if (!x)
        return 0;
    float *tmp = x+size, *mix = tmp+size, *buf = mix+size, *scores = buf+panel;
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
        linear(1, 4*d, d, candidates, w+2, tmp);
        attend(d, t, 2*d, tmp, buf, buf+d, valid, 0, scores, mix);
        linear(1, d, d, mix, w+6, tmp);
        for (int j = 0; j < d; ++j)
            candidates[j] += tmp[j];
    }
    free(x);
    return 1;
}
