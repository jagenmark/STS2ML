// Standalone probe only. This file is inserted before Linear in a private build.
// The production ABI verifies the original BF16 actor before any conversion.
struct Quant8 {
    std::vector<int8_t, AlignedAlloc<int8_t>> packed;
    std::vector<int32_t, AlignedAlloc<int32_t>> sums;
    AlignedFloats scales;
    bool affine;

    Quant8(const float *w, int in, int out, bool use_affine)
        : packed(in*out), sums(out), scales(out), affine(use_affine) {
        if (in % 32 || in > 1024 || out % 32 || in <= 0 || out <= 0)
            throw "unsupported INT8 dimensions";
        for (int c = 0; c < out; ++c) {
            int tile = c / 32 * 32, lane = c % 32;
            auto at = [&](int k) {
                uint32_t bits;
                std::memcpy(&bits, w + tile * (in/2) + k/2*32 + lane, 4);
                bits = (k % 2 ? bits : bits << 16) & 0xffff0000u;
                float f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            float peak = 0;
            for (int k = 0; k < in; ++k) peak = std::max(peak, std::abs(at(k)));
            scales[c] = peak > 0 ? peak / 127.f : 1.f;
            for (int k = 0; k < in; ++k) {
                int v = int(std::nearbyint(at(k) / scales[c]));
                if (v < -127 || v > 127) throw "weight overflow";
                packed[tile*in + k/4*128 + lane*4 + k%4] = int8_t(v);
                sums[c] += v;
            }
        }
    }
};

// Configuration is consumed at load. Scoring only reads immutable actor data.
static thread_local int mask8 = 0;
static thread_local bool affine8 = false;
API int probe_config(int mask, int affine) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512vnni")) return 0;
    mask8 = mask;
    affine8 = affine;
    return 1;
}

static std::shared_ptr<Quant8> quantize(const std::string &name, const Tensor &t) {
    if (t.entry.type != 2) return {};
    int group = name.starts_with("blocks.") ?
        (name.ends_with("fc1") ? 1 : name.ends_with("fc2") ? 2 :
         name.ends_with("qkv") ? 4 : 8) : 16;
    if (!(mask8 & group)) return {};
    return std::make_shared<Quant8>(t.words.data(), t.entry.cols, t.entry.rows, affine8);
}

template<int N, bool Add>
static inline void strip8(const Quant8 &q, int in, int out, const float *bias, int c,
                          const int *x, const float *xs, const int *zp, float *y) {
    __m512i lo[N]{}, hi[N]{};
    auto w = q.packed.data() + size_t(c)*in;
    const int depth = in/4;
    for (int k = 0; k < depth; ++k, w += 128) {
        __m512i a = _mm512_load_si512(w), b = _mm512_load_si512(w+64);
#pragma GCC unroll 12
        for (int i = 0; i < N; ++i) {
            __m512i v = _mm512_set1_epi32(x[i*depth+k]);
            lo[i] = _mm512_dpbusd_epi32(lo[i], v, a);
            hi[i] = _mm512_dpbusd_epi32(hi[i], v, b);
        }
    }
    for (int h = 0; h < 2; ++h) {
        int col = c+h*16;
        auto sum = _mm512_load_si512(q.sums.data()+col);
        auto scale = _mm512_load_ps(q.scales.data()+col);
        auto base = _mm512_loadu_ps(bias+col);
#pragma GCC unroll 12
        for (int i = 0; i < N; ++i) {
            auto dot = _mm512_sub_epi32(h ? hi[i] : lo[i],
                                         _mm512_mullo_epi32(_mm512_set1_epi32(zp[i]),sum));
            auto r = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),
                                     _mm512_mul_ps(_mm512_set1_ps(xs[i]),scale),base);
            auto dst = y + i*out + col;
            if constexpr (Add) r = _mm512_add_ps(_mm512_loadu_ps(dst),r);
            _mm512_storeu_ps(dst,r);
        }
    }
}

template<bool Add>
static void project8(const Quant8 &q, int in, int out, const float *bias, int n,
                     const float *x, float *y) {
    alignas(64) int bytes[48*256];
    float xs[48];
    int zp[48];
    while (n > 0) {
        int rows = std::min(n,48);
        for (int i = 0; i < rows; ++i) {
            const float *src = x + i*in;
            __m512 mx = _mm512_setzero_ps(), mn = mx;
            for (int k = 0; k < in; k += 16) {
                auto v = _mm512_loadu_ps(src+k);
                mx = _mm512_max_ps(mx,v);
                mn = _mm512_min_ps(mn,v);
            }
            float top = _mm512_reduce_max_ps(mx), bottom = _mm512_reduce_min_ps(mn);
            float scale = q.affine ? (top-bottom)/255.f : std::max(top,-bottom)/127.f;
            xs[i] = scale > 0 ? scale : 1.f;
            float inv = 1.f / xs[i];
            zp[i] = q.affine ? int(std::nearbyint(-bottom*inv)) : 128;
            auto mul = _mm512_set1_ps(inv);
            auto offset = _mm512_set1_epi32(zp[i]);
            for (int k = 0; k < in; k += 16) {
                auto v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src+k),mul));
                v = _mm512_max_epi32(_mm512_add_epi32(v,offset),_mm512_setzero_si512());
                _mm_store_si128((__m128i *)(bytes+(i*in+k)/4),_mm512_cvtusepi32_epi8(v));
            }
        }
        for (int c = 0; c < out; c += 32) {
            for (int i = 0; i < rows; i += 12) {
#define RUN8(N) case N: strip8<N,Add>(q,in,out,bias,c,bytes+i*(in/4),xs+i,zp+i,y+i*out); break
                switch (std::min(12,rows-i)) {
                    RUN8(1); RUN8(2); RUN8(3); RUN8(4); RUN8(5); RUN8(6);
                    RUN8(7); RUN8(8); RUN8(9); RUN8(10); RUN8(11); RUN8(12);
                }
#undef RUN8
            }
        }
        x += rows*in;
        y += rows*out;
        n -= rows;
    }
}

// Exercise the same weight reorder, zero-point correction and residual path as the actor.
API int probe_linear(const float *packed, const float *bias, const float *x,
                     float *y, int n, int in, int out, int add) try {
    Quant8 q(packed,in,out,affine8);
    if (add) project8<true>(q,in,out,bias,n,x,y);
    else project8<false>(q,in,out,bias,n,x,y);
    return 1;
} catch (...) { return 0; }
