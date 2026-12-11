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
                               const float *b, float *out, int add)
{
    for (int c = 0; c < cols; c += 32) {
        __m512 lo[12], hi[12];
        for (int i = 0; i < n; ++i)
            lo[i] = hi[i] = _mm512_setzero_ps();
        const float *src = b + (size_t)c * depth;
        for (int k = 0; k < depth; ++k, src += 32) {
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

__attribute__((target("avx512f")))
static void token_gemm(int rows, int cols, int depth, const float *a, int stride,
                       const float *b, float *out, int add)
{
    while (rows > 0) {
        /* Balance the last two tiles instead of leaving a one-token tail. */
        int n = rows >= 24 ? 12 : rows > 12 ? (rows + 1) / 2 : rows;
#define PANEL(N) case N: token_panel(N, cols, depth, a, stride, b, out, add); break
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
