/* Private v4 build. Keep the S13 source and its live binary unchanged.
   exp_nonpositive16 below comes from schema10_actor.c. Mask invalid keys
   separately and preserve the scalar exponential in the extreme tail. */
#include <immintrin.h>
static __m512 exp_nonpositive16(__m512 input)
{
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 x = _mm512_max_ps(input, _mm512_set1_ps(-87.0f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-0.00021219444005469f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0f / 5040), _mm512_set1_ps(1.0f / 720));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(r, p, one);
    p = _mm512_fmadd_ps(r, p, one);
    __m512i exponent = _mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127));
    return _mm512_mul_ps(p, _mm512_castsi512_ps(_mm512_slli_epi32(exponent, 23)));
}

/* Each inner step loads one contiguous 32-word weight slice and reuses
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
        const float *base = b + (size_t)c * depth;
        for (int k = 0; k < depth; ++k) {
            const float *src = base + (size_t)k * 32;
            __m512 b0 = _mm512_loadu_ps(src), b1 = _mm512_loadu_ps(src + 16);
#pragma GCC unroll 12
            for (int i = 0; i < n; ++i) {
                __m512 x = _mm512_set1_ps(a[i * stride + k]);
#ifdef S14_BF16
                lo[i] = _mm512_dpbf16_ps(lo[i], (__m512bh)x, (__m512bh)b0);
                hi[i] = _mm512_dpbf16_ps(hi[i], (__m512bh)x, (__m512bh)b1);
#else
                lo[i] = _mm512_fmadd_ps(x, b0, lo[i]);
                hi[i] = _mm512_fmadd_ps(x, b1, hi[i]);
#endif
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

static void panels32(int rows, int cols, int depth, const float *x, const float *w, float *out)
{
#ifdef S14_BF16
    /* One word holds two adjacent depth elements. The largest projection
       consumes 4*d = 1024 floats per row. Both entry points check d and ffn. */
    float pairs[12*512] __attribute__((aligned(64)));
    while (rows > 0) {
        int count = rows < 12 ? rows : 12;
        for (int k = 0; k < count*depth; k += 32) {
            __m512bh v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x+k+16), _mm512_loadu_ps(x+k));
            _mm512_store_ps(pairs+k/2, (__m512)v);
        }
#define TILE(n) case n: token_panel(n, cols, depth/2, pairs, depth/2, w, out, 0); break
        switch (count) {
            TILE(1); TILE(2); TILE(3); TILE(4); TILE(5); TILE(6);
            TILE(7); TILE(8); TILE(9); TILE(10); TILE(11); TILE(12);
        }
#undef TILE
        rows -= count;
        x += count*depth;
        out += count*cols;
    }
#else
    while (rows >= 12) {
        token_panel(12, cols, depth, x, depth, w, out, 0);
        rows -= 12;
        x += 12*depth;
        out += 12*cols;
    }
#define REM(n) case n: token_panel(n, cols, depth, x, depth, w, out, 0); break
    switch (rows) {
        REM(1); REM(2); REM(3); REM(4); REM(5); REM(6);
        REM(7); REM(8); REM(9); REM(10); REM(11);
    }
#undef REM
#endif
}
