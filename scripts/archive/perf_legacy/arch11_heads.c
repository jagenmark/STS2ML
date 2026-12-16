/* ARCH-11 standalone CPU probe. No actor, simulator or checkpoint ABI. */
#include <math.h>
#include <openblas/cblas.h>

#define API __declspec(dllexport)
#define MAX_ROWS 64
#define MAX_HIDDEN 512

API void arch11_init(void) { openblas_set_num_threads(1); }

static float expected(const float *z, int bins, float low, float high)
{
    float top = z[0], sum = 0, den = 0;
    for (int i = 1; i < bins; ++i)
        top = fmaxf(top, z[i]);
    for (int i = 0; i < bins; ++i) {
        float a = expf(z[i] - top);
        sum += a * (low + (i + 0.5f) * ((high - low) / bins));
        den += a;
    }
    return sum / den;
}

/* Each block has a selected domain and number of rows. A zero hidden
   width selects the current 2 x 59 public critic and uses a combat bitmask. */
API int arch11_run(int blocks, int total, int width, int hidden, int outputs,
                   const int *plan, const float *x, const float *a, const float *b,
                   const float *c, const float *d, float *result)
{
    if (blocks <= 0 || total <= 0 || (width != 256 && width != 512 && width != 1024) ||
        (hidden != 0 && hidden != 128 && hidden != 256 && hidden != 512) ||
        (outputs != 1 && outputs != 2 && outputs != 128) || (!hidden && width != 256))
        return 0;
    float h[MAX_ROWS * MAX_HIDDEN], z[MAX_ROWS * 128];
    int row = 0;
    for (int i = 0; i < blocks; ++i) {
        int kind = plan[2*i], n = plan[2*i+1];
        if (n < 1 || n > MAX_ROWS || row > total - n || kind < 0 ||
            (hidden ? kind > 1 : (n > 3 || kind >= (1 << n))))
            return 0;
        if (!hidden) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, 118, 256,
                        1.f, x + row * 256, 256, a, 256, 0.f, z, 118);
            for (int j = 0; j < n; ++j) {
                float *p = z + 118*j;
                for (int k = 0; k < 118; ++k)
                    p[k] += b[k];
                float macro = expected(p, 59, -2.f, 14.f);
                result[2*(row+j)] = macro;
                result[2*(row+j)+1] = (kind >> j) & 1 ? expected(p+59, 59, -2.f, 14.f) : macro;
            }
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, hidden, width,
                        1.f, x + row * width, width, a + kind * width * hidden, hidden, 0.f, h, hidden);
            for (int j = 0; j < n; ++j) {
                float score = 0.f;
                for (int k = 0; k < hidden; ++k) {
                    float v = h[j*hidden+k] + b[kind*hidden+k];
                    float act = hidden == 128 ? (v > 0.f ? v : 0.f)
                                               : .5f * v * (1.f + erff(v * .7071067811865475f));
                    if (outputs == 1)
                        score += act * c[kind*hidden+k];
                    else
                        h[j*hidden+k] = act;
                }
                if (outputs == 1)
                    result[row+j] = score + d[kind];
            }
            if (outputs != 1) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, outputs, hidden,
                            1.f, h, hidden, c + kind * hidden * outputs, outputs, 0.f, z, outputs);
                for (int j = 0; j < n; ++j) {
                    float *p = z + j*outputs;
                    for (int k = 0; k < outputs; ++k)
                        p[k] += d[kind * outputs + k];
                    if (outputs == 128)
                        result[row+j] = expected(p, 128, -2.5f, 8.f);
                    else {
                        result[2*(row+j)] = p[0];
                        result[2*(row+j)+1] = p[1];
                    }
                }
            }
        }
        row += n;
    }
    return row == total;
}

/* Value-only read. One query per decision and one key/value pair per
   visible deck card. The 512 input is [public context, synthetic private].
   The output belongs to the critic. No candidate logits are supplied. */
API int arch11_read(int batches, int rows, int cards, int cached, const int *sizes,
                    const int *offsets, const float *x, const float *deck, const float *kv_in,
                    const float *wq, const float *wkv, const float *wo, float *out)
{
    if (batches < 1 || rows < 1 || cards < 1 || offsets[0] != 0 || offsets[rows] != cards)
        return 0;
    float norm[3 * MAX_ROWS * 256], fresh[3 * MAX_ROWS * 64];
    float q[3 * 32], mix[3 * 32], scores[MAX_ROWS];
    int row = 0;
    for (int i = 0; i < batches; ++i) {
        int n = sizes[i];
        if (n < 1 || n > 3 || row > rows - n)
            return 0;
        for (int j = row; j < row + n; ++j)
            if (offsets[j] < 0 || offsets[j+1] > cards || offsets[j+1] <= offsets[j]
                    || offsets[j+1] - offsets[j] > MAX_ROWS)
                return 0;
        int first = offsets[row], count = offsets[row+n] - first;
        const float *kv = kv_in + first * 64;
        if (!cached) {
            for (int j = 0; j < count; ++j) {
                const float *src = deck + (first+j)*256;
                float *v = norm + 256*j, mean = 0.f, var = 0.f;
                for (int k = 0; k < 256; ++k)
                    mean += src[k];
                mean /= 256.f;
                for (int k = 0; k < 256; ++k) {
                    v[k] = src[k] - mean;
                    var += v[k] * v[k];
                }
                float inv = 1.f / sqrtf(var / 256.f + 1e-5f);
                for (int k = 0; k < 256; ++k)
                    v[k] *= inv;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, 64, 256,
                        1.f, norm, 256, wkv, 64, 0.f, fresh, 64);
            kv = fresh;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, 32, 512,
                    1.f, x + row * 512, 512, wq, 32, 0.f, q, 32);
        for (int j = 0; j < n; ++j) {
            int length = offsets[row+j+1] - offsets[row+j];
            const float *start = kv + (offsets[row+j] - first) * 64;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, length, 32,
                        1.f/sqrtf(32.f), q + 32*j, 32, start, 64, 0.f, scores, length);
            float max = scores[0], sum = 0.f;
            for (int k = 1; k < length; ++k)
                max = fmaxf(max, scores[k]);
            for (int k = 0; k < length; ++k)
                sum += (scores[k] = expf(scores[k] - max));
            for (int k = 0; k < length; ++k)
                scores[k] /= sum;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 1, 32, length,
                        1.f, scores, length, start + 32, 64, 0.f, mix + 32*j, 32);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, 256, 32,
                    1.f, mix, 32, wo, 256, 0.f, out + row * 256, 256);
        row += n;
    }
    return row == rows;
}
