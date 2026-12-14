// Private gfx1201 public actor. Same FP32 contraction order as the AVX-512
// actor, including its double-precision LayerNorm reduction and CDF table.
// The host supplies validated, compact rows. No simulator state or private ID
// crosses the boundary. All matrices here have 256 channels per projection.
#define KERNEL extern "C" __global__ void
#define INLINE __device__ __forceinline__

INLINE float gelu(float v, const float *cdf) {
    float r = fminf(fabsf(v), 6.f) * 2048.f;
    int i = (int)r;
    float tail = fmaf(r - (float)i, cdf[i+1] - cdf[i], cdf[i]);
    return v * (v >= 0.f ? 1.f - tail : tail);
}

INLINE float soft_exp(float x) {
    if (x < -87.f) return expf(x);
    float n = nearbyintf(x * 1.4426950408889634f);
    float r = fmaf(-n, 0.693359375f, x);
    r = fmaf(-n, -0.00021219444005469f, r);
    float p = fmaf(r, 1.f/5040, 1.f/720);
    p = fmaf(r, p, 1.f/120);
    p = fmaf(r, p, 1.f/24);
    p = fmaf(r, p, 1.f/6);
    p = fmaf(r, p, .5f);
    p = fmaf(r, p, 1.f);
    p = fmaf(r, p, 1.f);
    return p * __int_as_float(((int)n + 127) << 23);
}

// Pairs of half-open offsets pack public, history and action records
// together without reordering features within a record.
KERNEL embed(const int *offsets, const int *ids, const float *coeff,
             const float *table, float *out) {
    int row = blockIdx.x, k = threadIdx.x;
    float sum = 0.f;
    for (int j = offsets[2*row]; j < offsets[2*row+1]; ++j)
        if (coeff[j] != 0.f)
            sum = fmaf(table[ids[j]*256 + k], coeff[j], sum);
    out[row*256 + k] = sum;
}

// One combined row per CLS, live token, history group or enemy group.
// Negative starts refer to CLS. Zero counts identify ordinary live rows.
KERNEL combine(const int *spans, const float *cls, const float *base,
               const float *hist, const float *scale, float *out) {
    int row = blockIdx.x, k = threadIdx.x;
    int first = spans[row*2], count = spans[row*2+1];
    float v = 0.f;
    if (first < 0) v = cls[k];
    else if (!count) v = base[first*256 + k];
    // The pinned C17 actor rounds the product before accumulating history.
    else for (int j = first; j < first+count; ++j)
        v += hist[j*256 + k] * scale[j];
    out[row*256 + k] = v;
}

// Preserve the eight double accumulators of the native normalization.
INLINE double sum8(double value) {
    value += __shfl_xor(value, 4, 8);
    value += __shfl_xor(value, 2, 8);
    return value + __shfl_xor(value, 1, 8);
}

KERNEL norm(const float *x, const float *weight, const float *bias, float *out, int rows) {
    int row = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8, k = threadIdx.x % 8;
    if (row >= rows) return;
    int first = row * 256 + k;
    double mean = 0., var = 0.;
    for (int c = 0; c < 256; c += 8) mean += (double)x[first+c];
    mean = sum8(mean) / 256.;
    for (int c = 0; c < 256; c += 8) {
        double d = (double)x[first+c] - mean;
        var = fma(d, d, var);
    }
    double scale = 1. / sqrt(sum8(var) / 256. + 1.e-5);
    for (int c = 0; c < 256; c += 8) {
        float z = (float)(((double)x[first+c] - mean) * scale);
        out[first+c] = fmaf(z, weight[k+c], bias[k+c]);
    }
}

// A lane computes eight outputs for one column. K is strictly increasing.
// Weights arrive transposed once per publication. Fuse bias, residual and
// activation only at their original FP32 rounding boundaries.
template<int K, int N, int Post>
INLINE void linear(int rows, const float *x, const float *w,
                   const float *bias, const float *extra, float *out) {
    int r = blockIdx.y * 8;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float acc[8] = {};
    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        float b = w[k*N+c];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            acc[i] = fmaf(x[min(r+i,rows-1)*K+k], b, acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (r+i >= rows) break;
        int j = (r+i)*N+c;
        float v = acc[i] + bias[c];
        if (Post == 1) v = gelu(v, extra);
        if (Post == 2) v = extra[j] + v;
        out[j] = v;
    }
}

#define FC(Name,K,N,P) KERNEL Name(int rows, const float *x, const float *w, \
    const float *bias, const float *extra, float *out) { linear<K,N,P>(rows,x,w,bias,extra,out); }
FC(history, 256, 256, 1)
FC(qkv, 256, 768, 0)
FC(project, 256, 256, 2)
FC(up, 256, 512, 1)
FC(down, 512, 256, 2)
FC(query, 1024, 256, 0)
FC(kv, 256, 512, 0)
FC(readout, 256, 256, 0)

// For self-attention the spans include CLS. Query readout excludes CLS and
// uses the corresponding action's owning menu. One 16-lane tile sums one dot.
template<int D, int Stride>
INLINE void attention(const int *spans, const float *query, const float *keys,
                      float *out, float *scores) {
    int row = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    int first = spans[2*row], count = spans[2*row+1];
    int col = tid % 16;
    constexpr int qstride = Stride == 768 ? 768 : 256;
    constexpr int key_offset = Stride == 768 ? 256 : 0;
    const float *q = query + row*qstride + head*D;
    const float *k = keys + first*Stride + head*D + key_offset;
    for (int p = tid / 16; p < count; p += blockDim.x/16) {
        float s = 0.f;
        #pragma unroll
        for (int c = col; c < D; c += 16) s = fmaf(q[c], k[p*Stride+c], s);
        s += __shfl_xor(s, 8, 16);
        s += __shfl_xor(s, 4, 16);
        s += __shfl_xor(s, 2, 16);
        s += __shfl_xor(s, 1, 16);
        if (!col) scores[p] = s * (D == 64 ? .125f : .0625f);
    }
    __syncthreads();
    float peak = -__builtin_inff();
    for (int p = 0; p < count; ++p) peak = fmaxf(peak, scores[p]);
    __syncthreads();
    for (int p = tid; p < count; p += blockDim.x)
        scores[p] = soft_exp(scores[p] - peak);
    __syncthreads();
    float sum = 0.f;
    for (int p = 0; p < count; ++p) sum += scores[p];
    __syncthreads();
    // Round one FP32 quotient even on targets whose fast reciprocal is not exact.
    for (int p = tid; p < count; p += blockDim.x)
        scores[p] = (float)((double)scores[p] / (double)sum);
    __syncthreads();
    for (int c = tid; c < D; c += blockDim.x) {
        float v = 0.f;
        for (int p = 0; p < count; ++p) v = fmaf(scores[p], k[p*Stride+256+c], v);
        out[row*256+head*D+c] = v;
    }
}

KERNEL attend(const int *spans, const float *qkv, float *out) {
    __shared__ float scores[512];
    attention<64,768>(spans, qkv, qkv, out, scores);
}

KERNEL cross_read(const int *spans, const float *q, const float *kv, float *out) {
    __shared__ float scores[512];
    attention<256,512>(spans, q, kv, out, scores);
}

KERNEL gather(const int *refs, const float *actions, const float *x, float *choices) {
    int i = blockIdx.x, k = threadIdx.x;
    choices[1024*i+k] = actions[256*i+k];
    for (int j = 0; j < 3; ++j) {
        int r = refs[3*i+j];
        choices[1024*i+256*(j+1)+k] = r < 0 ? 0.f : x[256*r+k];
    }
}

KERNEL add_read(float *choices, const float *read) {
    int i = blockIdx.x, k = threadIdx.x;
    choices[1024*i+k] += read[256*i+k];
}
