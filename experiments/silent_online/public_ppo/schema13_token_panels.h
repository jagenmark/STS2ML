/* Optional FP32 path for the 256-wide Schema 13 transformer on AVX-512.
   The same depth blocks and FMA order as the prepacked SKYLAKEX kernel
   keep the residual additions at the original rounding boundaries. */
static void pack_token_weights(int depth, int cols, const float *weights, float *packed)
{
    for (int c = 0; c < cols; c += 32)
        for (int k = 0; k < depth; ++k)
            memcpy(packed + (size_t)c * depth + k * 32,
                   weights + (size_t)k * cols + c, 32 * sizeof(float));
}

/* Each inner step loads one contiguous 32-float weight slice and reuses
   it across up to twelve tokens. Specialize the row count at compile time
   so the partial sums stay in ZMM registers, including the last tile. */
__attribute__((target("avx512f"),always_inline))
static inline void token_panel(int n, int cols, int depth, const float *a, int stride,
                               const float *b, float *out, int add,
                               const int *channels, int count)
{
    for (int c = 0; c < cols; c += 32) {
        __m512 lo[12], hi[12];
        for (int i = 0; i < n; ++i)
            lo[i] = hi[i] = _mm512_setzero_ps();
        const float *base = b + (size_t)c * depth;
        for (int t = 0; t < count; ++t) {
            int k = channels ? channels[t] : t;
            const float *src = base + (size_t)k * 32;
            __m512 b0 = _mm512_load_ps(src), b1 = _mm512_load_ps(src + 16);
#pragma GCC unroll 12
            for (int i = 0; i < n; ++i) {
                __m512 x = _mm512_set1_ps(a[i * stride + k]);
                lo[i] = _mm512_fmadd_ps(x, b0, lo[i]);
                hi[i] = _mm512_fmadd_ps(x, b1, hi[i]);
            }
        }
#pragma GCC unroll 12
        for (int i = 0; i < n; ++i) {
            float *dst = out + i * cols + c;
            _mm512_storeu_ps(dst, add ? _mm512_add_ps(_mm512_loadu_ps(dst), lo[i]) : lo[i]);
            _mm512_storeu_ps(dst + 16, add ? _mm512_add_ps(_mm512_loadu_ps(dst + 16), hi[i]) : hi[i]);
        }
    }
}

/* Schema 13 checks that all weights are finite. For the down projection
   skip only +0.0f inputs shared by every row of this tile after ReLU.
   Keep the surviving channels in original order and retain the original
   depth boundaries, including residual additions for empty tiles. */
__attribute__((target("avx512f")))
static int active_channels(const float *a, int n, int depth, int *channels)
{
    const __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7,
                                            8, 9, 10, 11, 12, 13, 14, 15);
    int count = 0;
    for (int k = 0; k < depth; k += 16) {
        __m512i bits = _mm512_loadu_si512(a + k);
        for (int i = 1; i < n; ++i)
            bits = _mm512_or_si512(bits, _mm512_loadu_si512(a + i * 512 + k));
        __mmask16 live = _mm512_cmpneq_epi32_mask(bits, _mm512_setzero_si512());
        __m512i indices = _mm512_add_epi32(_mm512_set1_epi32(k), lanes);
        _mm512_mask_compressstoreu_epi32(channels + count, live, indices);
        count += __builtin_popcount(live);
    }
    return count;
}

__attribute__((target("avx512f")))
static void token_gemm(int rows, int cols, int depth, const float *a, int stride,
                       const float *b, float *out, int add)
{
    while (rows > 0) {
        /* Balance the last two tiles instead of leaving a one-token tail. */
        int n = rows >= 24 ? 12 : rows > 12 ? (rows + 1) / 2 : rows;
        int channels[512];
        int sparse = stride == 512 && depth <= 512 && depth % 16 == 0;
        int count = sparse ? active_channels(a, n, depth, channels) : depth;
#define PANEL(N) case N: \
    if (sparse) token_panel(N, cols, depth, a, 512, b, out, add, channels, count); \
    else token_panel(N, cols, depth, a, stride, b, out, add, NULL, depth); \
    break
        switch (n) {
            PANEL(1); PANEL(2); PANEL(3); PANEL(4); PANEL(5); PANEL(6);
            PANEL(7); PANEL(8); PANEL(9); PANEL(10); PANEL(11); PANEL(12);
        }
#undef PANEL
        rows -= n;
        out += n * cols;
        a += n * stride;
    }
}
