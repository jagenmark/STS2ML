// Public actor only. Model storage is immutable after load. The caller owns
// every input, output and arena, so concurrent lanes can share one actor.
#define _WIN32_WINNT 0x0A00
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

template<class T>
struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() noexcept = default;
    template<class U> AlignedAlloc(const AlignedAlloc<U>&) noexcept {}
    template<class U> struct rebind { using other = AlignedAlloc<U>; };
    T *allocate(size_t n) {
        return static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t{64}));
    }
    void deallocate(T *p, size_t) noexcept {
        ::operator delete(p, std::align_val_t{64});
    }
    template<class U> bool operator==(const AlignedAlloc<U>&) const noexcept { return true; }
    template<class U> bool operator!=(const AlignedAlloc<U>&) const noexcept { return false; }
};
using AlignedFloats = std::vector<float, AlignedAlloc<float>>;

#define API extern "C" __declspec(dllexport)
using Byte = unsigned char;
constexpr int D = 256, T = 64;
struct Contract { const Byte *header; size_t length, body, scales; };
struct Rule { int fields, designated, cost; };
#include "contract.h"

struct Header {
    char magic[8];
    uint32_t abi, endian, length, width, layers, heads, head_dim, ffn, numeric,
             prior, hidden, vocab, limit, scorer, reduced, count;
    Byte manifest[32], frozen[32];
};
struct Entry {
    char name[64];
    uint32_t type, rank, rows, cols;
    uint64_t start, bytes;
};
static_assert(sizeof(Header) == 136 && sizeof(Entry) == 96);

API int schema15_abi() { return 1; }

API __attribute__((target("arch=x86-64"))) int schema15_cpu() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("x86-64-v4")) return 0;
#ifdef FP32_ONLY
    return 1;
#else
    return __builtin_cpu_supports("avx512bf16") ? 3 : 0;
#endif
}

static bool digest(const Byte *data, size_t size, const Byte *expected) {
    BCRYPT_ALG_HANDLE alg;
    Byte result[32];
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0)) return false;
    auto status = BCryptHash(alg, nullptr, 0, const_cast<Byte *>(data), size, result, 32);
    BCryptCloseAlgorithmProvider(alg, 0);
    return !status && !memcmp(result, expected, 32);
}

struct Tensor {
    Entry entry;
    AlignedFloats words;

    Tensor(const Byte *data, int index) {
        memcpy(&entry, data + sizeof(Header) + index * sizeof(Entry), sizeof(Entry));
        auto src = data + entry.start;
        const int stride = entry.type == 2 ? 2 : 4;
        for (size_t j = 0; j < entry.bytes; j += stride) {
            uint32_t bits = 0;
            memcpy(&bits, src + j, stride);
            if (stride == 2) bits <<= 16;
            if ((bits & 0x7f800000) == 0x7f800000) throw "nonfinite tensor";
        }
        words.resize(entry.bytes / 4);
        // Keep tables, vectors and final scorers row-major. Pack other matrices
        // in 32-output panels, pairing adjacent input channels only for BF16.
        if (entry.rank != 2 || entry.rows % 32 || !strcmp(entry.name, "embedding.weight")
            || !strcmp(entry.name, "scales")) {
            memcpy(words.data(), src, entry.bytes);
            return;
        }
        int depth = entry.cols * stride / 4;
        for (int c = 0; c < int(entry.rows); c += 32)
            for (int k = 0; k < depth; ++k)
                for (int j = 0; j < 32; ++j)
                    memcpy(&words[c * depth + k * 32 + j], src + 4*((c+j)*depth+k), 4);
    }
};

struct Linear {
    const float *w, *bias;
    int in, out;
    bool reduced;
};
struct Block {
    Linear norm1, qkv, proj, norm2, fc1, fc2;
};
struct Actor {
    std::vector<Tensor> tensors;
    std::vector<Block> blocks;
    const float *embedding, *cls, *mode, *scales;
    Linear id, num, prior1, prior2, fuse, history, final_norm, query, kv, read,
           sibling_norm, sibling_qkv, sibling_proj, post_norm, hidden[2], score[2];
    // Precomputed linear projections for fast sparse record encoding:
    // emb_proj[vocab, D] = embedding @ W_id^T; num_wt[128, D] = W_num^T;
    // base_bias[D] = id.bias + num.bias.
    AlignedFloats emb_proj, num_wt, base_bias;

    const Tensor &get(const std::string &name) const {
        for (auto &t : tensors) if (name == t.entry.name) return t;
        throw "missing tensor";
    }
    Linear linear(const std::string &prefix) const {
        auto &t = get(prefix + ".weight");
        return {t.words.data(), get(prefix + ".bias").words.data(), int(t.entry.cols),
                int(t.entry.rows), t.entry.type == 2};
    }
    Actor(const Byte *data, const Header &h) {
        tensors.reserve(h.count);
        for (unsigned i = 0; i < h.count; ++i) tensors.emplace_back(data, i);
        embedding = get("embedding.weight").words.data();
        cls = get("cls").words.data();
        mode = get("mode.weight").words.data();
        scales = get("scales").words.data();
        id = linear("id_proj");
        num = linear("num_proj");
        prior1 = linear("static_proj.0");
        prior2 = linear("static_proj.2");
        fuse = linear("fuse_norm");
        history = linear("history");
        for (unsigned i = 0; i < h.layers; ++i) {
            auto p = "blocks." + std::to_string(i) + ".";
            blocks.push_back({linear(p+"norm1"), linear(p+"attn.qkv"), linear(p+"attn.proj"),
                              linear(p+"norm2"), linear(p+"fc1"), linear(p+"fc2")});
        }
        final_norm = linear("final_norm");
        query = linear("query");
        kv = linear("kv");
        read = linear("read");
        sibling_norm = linear("sibling_norm");
        sibling_qkv = linear("sibling.qkv");
        sibling_proj = linear("sibling.proj");
        post_norm = linear("post_norm");
        hidden[0] = linear("combat.0");
        hidden[1] = linear("macro.0");
        score[0] = linear("combat.2");
        score[1] = linear("macro.2");

        // Precompute id_proj(embedding[v]) in FP32 for direct tag accumulation.
        emb_proj.resize(size_t(h.vocab) * D);
        for (int v = 0; v < int(h.vocab); ++v) {
            const float *e = embedding + size_t(v) * id.in;
            float *out = emb_proj.data() + size_t(v) * D;
            for (int c = 0; c < D; c += 32) {
                __m512 lo = _mm512_setzero_ps(), hi = _mm512_setzero_ps();
                const float *w = id.w + c * id.in;
                for (int k = 0; k < id.in; ++k, w += 32) {
                    __m512 ev = _mm512_set1_ps(e[k]);
                    lo = _mm512_fmadd_ps(ev, _mm512_load_ps(w), lo);
                    hi = _mm512_fmadd_ps(ev, _mm512_load_ps(w + 16), hi);
                }
                _mm512_store_ps(out + c, lo);
                _mm512_store_ps(out + c + 16, hi);
            }
        }
        // Transpose FP32 num_proj.weight from 32-output panels to [128, D] row-major
        // so sparse numeric projection touches only present channels in L2 cache.
        num_wt.resize(size_t(num.in) * D);
        for (int c = 0; c < D; c += 32) {
            const float *w = num.w + c * num.in;
            for (int k = 0; k < num.in; ++k, w += 32) {
                float *dst = num_wt.data() + size_t(k) * D + c;
                _mm512_store_ps(dst, _mm512_load_ps(w));
                _mm512_store_ps(dst + 16, _mm512_load_ps(w + 16));
            }
        }
        base_bias.resize(D);
        for (int c = 0; c < D; c += 16) {
            _mm512_store_ps(base_bias.data() + c,
                            _mm512_add_ps(_mm512_loadu_ps(id.bias + c),
                                          _mm512_loadu_ps(num.bias + c)));
        }
    }
};

API const char *schema15_load(const Byte *data, size_t size, Actor **out) try {
    if (!data || !out) return "missing export";
    *out = nullptr;
    for (auto &c : contracts) {
        if (size != c.body + 32 || memcmp(data, c.header, c.length)) continue;
        Header h;
        memcpy(&h, data, sizeof(h));
        if (!(schema15_cpu() & (1 << h.reduced))) return "unsupported precision";
        if (!digest(data, c.body, data + c.body)) return "checksum mismatch";
        if (!digest(data + c.scales, sizeof(float)*40*std::size(rules), scale_hash))
            return "invalid scale table";
        *out = new Actor(data, h);
        return nullptr;
    }
    return "ABI, manifest or tensor directory mismatch";
} catch (const char *why) { return why; }
  catch (...) { return "actor allocation failed"; }

API void schema15_free(Actor *actor) { delete actor; }

// At most 24 accumulators. Each pair of 16-wide weight vectors is reused
// across twelve tokens. Specialize partial tiles to avoid padding small menus.
#ifndef FP32_ONLY
template<int N>
static inline void pack_bf16_k_major(int depth, const float *x, float *dst) {
    const int half = depth / 2;
    for (int i = 0; i < N; ++i) {
        const float *xi = x + size_t(i) * depth;
        for (int k = 0; k < half; k += 16) {
            auto v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(xi + 2 * k + 16),
                                         _mm512_loadu_ps(xi + 2 * k));
            float tmp16[16];
            _mm512_storeu_ps(tmp16, (__m512)v);
#pragma GCC unroll 16
            for (int u = 0; u < 16; ++u) dst[(k + u) * N + i] = tmp16[u];
        }
    }
}

template<int N, bool Accumulate>
static inline void strip_bf16(const Linear &l, int c, const float *px, float *y) {
    const int depth = l.in / 2;
    __m512 lo[N]{}, hi[N]{};
    const float *w = l.w + size_t(c) * depth;
    for (int k = 0; k < depth; ++k, w += 32, px += N) {
        __m512 a = _mm512_load_ps(w), b = _mm512_load_ps(w + 16);
#pragma GCC unroll 12
        for (int i = 0; i < N; ++i) {
            __m512 v = _mm512_set1_ps(px[i]);
            lo[i] = _mm512_dpbf16_ps(lo[i], (__m512bh)v, (__m512bh)a);
            hi[i] = _mm512_dpbf16_ps(hi[i], (__m512bh)v, (__m512bh)b);
        }
    }
    __m512 blo = _mm512_loadu_ps(l.bias + c), bhi = _mm512_loadu_ps(l.bias + c + 16);
#pragma GCC unroll 12
    for (int i = 0; i < N; ++i) {
        auto dst = y + size_t(i) * l.out + c;
        __m512 rlo = _mm512_add_ps(lo[i], blo);
        __m512 rhi = _mm512_add_ps(hi[i], bhi);
        if constexpr (Accumulate) {
            rlo = _mm512_add_ps(_mm512_loadu_ps(dst), rlo);
            rhi = _mm512_add_ps(_mm512_loadu_ps(dst + 16), rhi);
        }
        _mm512_storeu_ps(dst, rlo);
        _mm512_storeu_ps(dst + 16, rhi);
    }
}
#endif

template<int N, bool Reduced, bool Accumulate = false>
static void panel(const Linear &l, const float *x, float *y, float *pairs) {
    int depth = l.in;
#ifndef FP32_ONLY
    if constexpr (Reduced) {
        pack_bf16_k_major<N>(depth, x, pairs);
        for (int c = 0; c < l.out; c += 32) strip_bf16<N, Accumulate>(l, c, pairs, y);
        return;
    }
#else
    (void)pairs;
#endif
    for (int c = 0; c < l.out; c += 32) {
        __m512 lo[N]{}, hi[N]{};
        const float *w = l.w + c*depth;
        for (int k = 0; k < depth; ++k, w += 32) {
            __m512 a = _mm512_load_ps(w), b = _mm512_load_ps(w+16);
#pragma GCC unroll 12
            for (int i = 0; i < N; ++i) {
                __m512 v = _mm512_set1_ps(x[i*depth+k]);
                lo[i] = _mm512_fmadd_ps(v, a, lo[i]);
                hi[i] = _mm512_fmadd_ps(v, b, hi[i]);
            }
        }
        __m512 blo = _mm512_loadu_ps(l.bias+c), bhi = _mm512_loadu_ps(l.bias+c+16);
#pragma GCC unroll 12
        for (int i = 0; i < N; ++i) {
            auto dst = y + i*l.out + c;
            __m512 rlo = _mm512_add_ps(lo[i], blo);
            __m512 rhi = _mm512_add_ps(hi[i], bhi);
            if constexpr (Accumulate) {
                rlo = _mm512_add_ps(_mm512_loadu_ps(dst), rlo);
                rhi = _mm512_add_ps(_mm512_loadu_ps(dst+16), rhi);
            }
            _mm512_storeu_ps(dst, rlo);
            _mm512_storeu_ps(dst+16, rhi);
        }
    }
}

template<bool Reduced, bool Accumulate = false>
static void panels(const Linear &l, int n, const float *x, float *y, float *pairs) {
#ifndef FP32_ONLY
    if constexpr (Reduced) {
        if (n > 12) {
            const int half = l.in / 2;
            while (n > 0) {
                const int take = std::min(n, 48);
                const int full = take / 12;
                const int rem = take - full * 12;
                for (int p = 0; p < full; ++p)
                    pack_bf16_k_major<12>(l.in, x + size_t(p * 12) * l.in,
                                          pairs + size_t(p * 12) * half);
                if (rem) {
                    const float *xr = x + size_t(full * 12) * l.in;
                    float *pr = pairs + size_t(full * 12) * half;
#define PACK_REM(R) case R: pack_bf16_k_major<R>(l.in, xr, pr); break
                    switch (rem) {
                        PACK_REM(1); PACK_REM(2); PACK_REM(3); PACK_REM(4); PACK_REM(5);
                        PACK_REM(6); PACK_REM(7); PACK_REM(8); PACK_REM(9); PACK_REM(10); PACK_REM(11);
                    }
#undef PACK_REM
                }
                for (int c = 0; c < l.out; c += 32) {
                    for (int p = 0; p < full; ++p)
                        strip_bf16<12, Accumulate>(l, c, pairs + size_t(p * 12) * half,
                                                   y + size_t(p * 12) * l.out);
                    if (rem) {
                        const float *pr = pairs + size_t(full * 12) * half;
                        float *yr = y + size_t(full * 12) * l.out;
#define RUN_REM(R) case R: strip_bf16<R, Accumulate>(l, c, pr, yr); break
                        switch (rem) {
                            RUN_REM(1); RUN_REM(2); RUN_REM(3); RUN_REM(4); RUN_REM(5);
                            RUN_REM(6); RUN_REM(7); RUN_REM(8); RUN_REM(9); RUN_REM(10); RUN_REM(11);
                        }
#undef RUN_REM
                    }
                }
                n -= take;
                x += size_t(take) * l.in;
                y += size_t(take) * l.out;
            }
            return;
        }
    }
#endif
    for (; n > 0; n -= 12) {
#define TILE(N) case N: panel<N,Reduced,Accumulate>(l, x, y, pairs); return
        switch (n) {
            TILE(1); TILE(2); TILE(3); TILE(4); TILE(5); TILE(6);
            TILE(7); TILE(8); TILE(9); TILE(10); TILE(11);
            default: panel<12,Reduced,Accumulate>(l, x, y, pairs);
        }
#undef TILE
        x += 12*l.in;
        y += 12*l.out;
    }
}

template<bool Accumulate = false>
static void project(const Linear &l, int n, const float *x, float *y, float *pairs = nullptr) {
#ifndef FP32_ONLY
    if (l.reduced) return panels<true, Accumulate>(l, n, x, y, pairs);
#endif
    panels<false, Accumulate>(l, n, x, y, pairs);
}

// Evaluate the Gaussian CDF for exact GELU (not the tanh variant). Each
// coefficient fits in one register. Expand the upper tail about the nearest
// half-unit, with |delta| <= 1/4. The degree-eight truncation error is bounded
// by phi(0) * E[Z^8] * (1/4)^9 / 9! < 4.5e-10 for a standard normal Z.
struct Gaussian {
    alignas(64) float c[9][16];
    Gaussian() {
        for (int i = 0; i < 16; ++i) {
            double x = i * 0.5;
            c[0][i] = 0.5 * std::erfc(x / std::sqrt(2.0));
            double prev = 0, cur = -std::exp(-0.5*x*x) / std::sqrt(2*std::acos(-1.0));
            for (int k = 1; k <= 8; ++k) {
                c[k][i] = cur;
                double next = (-x*cur - (k-1)*prev/k) / (k+1);
                prev = cur;
                cur = next;
            }
        }
    }
};

static void gelu(float *x, int n) {
    static const Gaussian table;
    // All callers pass whole rows of width 128, 256, 512 or 768.
    for (int j = 0; j < n; j += 16) {
        __m512 v = _mm512_loadu_ps(x+j);
        __m512 a = _mm512_abs_ps(v);
        __m512 z = _mm512_min_ps(a, _mm512_set1_ps(7.5f));
        __m512i i = _mm512_cvtps_epi32(z+z);
        __m512 r = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(i), _mm512_set1_ps(0.5f), z);
        __m512 p = _mm512_permutexvar_ps(i, _mm512_load_ps(table.c[8]));
#pragma GCC unroll 8
        for (int k = 7; k >= 0; --k)
            p = _mm512_fmadd_ps(p, r, _mm512_permutexvar_ps(i, _mm512_load_ps(table.c[k])));
        p = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a, z, _CMP_LE_OQ), p);
        auto pos = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GE_OQ);
        _mm512_storeu_ps(x+j, v * _mm512_mask_sub_ps(p, pos, _mm512_set1_ps(1.f), p));
    }
}

static void add(float *dst, const float *x, int count, float factor = 1.f) {
    if (factor == 1.f) {
        for (int j = 0; j < count; j += 16)
            _mm512_storeu_ps(dst+j, _mm512_add_ps(_mm512_loadu_ps(dst+j), _mm512_loadu_ps(x+j)));
    } else {
        __m512 f = _mm512_set1_ps(factor);
        for (int j = 0; j < count; j += 16)
            _mm512_storeu_ps(dst+j, _mm512_fmadd_ps(f, _mm512_loadu_ps(x+j), _mm512_loadu_ps(dst+j)));
    }
}

static void norm(const Linear &l, int n, const float *x, float *y) {
    for (int i = 0; i < n; ++i, x += D, y += D) {
        __m512 v[16];
        __m512 sum0 = _mm512_setzero_ps(), sum1 = sum0;
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) {
            v[m] = _mm512_loadu_ps(x + 16*m);
            if (m & 1) sum1 = _mm512_add_ps(sum1, v[m]);
            else sum0 = _mm512_add_ps(sum0, v[m]);
        }
        __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)) / D);
        __m512 var0 = _mm512_setzero_ps(), var1 = var0;
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) {
            v[m] = _mm512_sub_ps(v[m], mean);
            if (m & 1) var1 = _mm512_fmadd_ps(v[m], v[m], var1);
            else var0 = _mm512_fmadd_ps(v[m], v[m], var0);
        }
        __m512 inv = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(var0, var1)) / D + 1e-5f));
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) {
            __m512 a = _mm512_mul_ps(v[m], inv);
            _mm512_storeu_ps(y + 16*m, _mm512_fmadd_ps(a, _mm512_loadu_ps(l.w + 16*m),
                                                       _mm512_loadu_ps(l.bias + 16*m)));
        }
    }
}

// Range reduction as in schema14_vector.h. Keep scalar exp for subnormal
// tails and preserve the original order of the FP32 denominator and V sums.
static void exponentiate(float *scores, int count, float peak) {
    for (int j = 0; j < count; j += 16) {
        __mmask16 mask = (1u << std::min(count-j, 16))-1;
        auto x = _mm512_maskz_sub_ps(mask, _mm512_maskz_loadu_ps(mask, scores+j),
                                     _mm512_set1_ps(peak));
        auto tail = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.f), _CMP_LT_OQ);
        auto n = _mm512_roundscale_ps(x * _mm512_set1_ps(1.4426950408889634f),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        auto r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
        r = _mm512_fmadd_ps(n, _mm512_set1_ps(0.00021219444005469f), r);
        auto p = _mm512_set1_ps(1.f/5040);
        for (float c : {1.f/720, 1.f/120, 1.f/24, 1.f/6, 0.5f, 1.f, 1.f})
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
        _mm512_mask_storeu_ps(scores+j, mask, _mm512_scalef_ps(p, n));
        if (tail) {
            float delta[16];
            _mm512_storeu_ps(delta, x);
            for (; tail; tail &= tail-1) {
                int k = __builtin_ctz(tail);
                scores[j+k] = std::exp(delta[k]);
            }
        }
    }
}

// Horizontal reduction of 16 independent keys in parallel (preserves GCC AVX-512 reduction order).
static inline __m512 reduce8(__m512 a, __m512 b) {
    return _mm512_add_ps(_mm512_shuffle_f32x4(a, b, 0xee),
                         _mm512_shuffle_f32x4(a, b, 0x44));
}
static inline __m512 reduce4(__m512 a, __m512 b) {
    return _mm512_add_ps(_mm512_shuffle_f32x4(a, b, 0xdd),
                         _mm512_shuffle_f32x4(a, b, 0x88));
}
static inline __m512 reduce2(__m512 a, __m512 b) {
    return _mm512_add_ps(_mm512_shuffle_ps(a, b, 0x44), _mm512_shuffle_ps(a, b, 0xee));
}
static inline __m512 reduce1(__m512 a, __m512 b) {
    return _mm512_add_ps(_mm512_shuffle_ps(a, b, 0x88), _mm512_shuffle_ps(a, b, 0xdd));
}
static __attribute__((noinline)) void parallel_keys16(
    const float *query, const float *keys, int ks, float *dst) {
    __m512 s[16]{};
#pragma GCC unroll 4
    for (int d = 0; d < 64; d += 16) {
        __m512 qv = _mm512_loadu_ps(query + d);
#pragma GCC unroll 16
        for (int j = 0; j < 16; ++j)
            s[j] = _mm512_fmadd_ps(qv, _mm512_loadu_ps(keys + j * ks + d), s[j]);
    }
    __m512 r[4];
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i)
        r[i] = reduce4(reduce8(s[4 * i], s[4 * i + 1]), reduce8(s[4 * i + 2], s[4 * i + 3]));
    __m512 out = reduce1(reduce2(r[0], r[1]), reduce2(r[2], r[3]));
    const auto transpose = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_permutexvar_ps(transpose, out), _mm512_set1_ps(0.125f)));
}

// Horizontal sum of four __m512 vectors into four floats scaled by 0.125f.
static inline __m128 hsum4_scaled(__m512 s0, __m512 s1, __m512 s2, __m512 s3) {
    __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(s0), _mm512_extractf32x8_ps(s0, 1));
    __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(s1), _mm512_extractf32x8_ps(s1, 1));
    __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(s2), _mm512_extractf32x8_ps(s2, 1));
    __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(s3), _mm512_extractf32x8_ps(s3, 1));
    __m256 h01 = _mm256_hadd_ps(a0, a1);
    __m256 h23 = _mm256_hadd_ps(a2, a3);
    __m256 h = _mm256_hadd_ps(h01, h23);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    return _mm_mul_ps(sum, _mm_set1_ps(0.125f));
}

// All attention paths share one 64x64 tile. The running maximum, denominator
// and unnormalized value sum are rescaled before adding each new key tile.
static void attend(int nq, int nk, const float *q, int qs, const float *kv, int ks,
                   float *out, float *tile) {
    auto peak = tile + T*T, total = peak + T;
    std::fill_n(out, nq*D, 0.f);
    for (int h = 0; h < D; h += T) {
        for (int a = 0; a < nq; a += T) {
            int rows = std::min(T, nq-a);
            std::fill_n(peak, rows, -INFINITY);
            std::fill_n(total, rows, 0.f);
            for (int b = 0; b < nk; b += T) {
                int keys = std::min(T, nk-b);
                auto k = kv + b*ks + h;
                for (int i = 0; i < rows; ++i) {
                    auto query = q + (a+i)*qs + h;
                    auto scores = tile + i*T;
                    __m512 vmax16 = _mm512_set1_ps(peak[i]);
                    int j = 0;
                    for (; j + 15 < keys; j += 16) {
                        parallel_keys16(query, k + j * ks, ks, scores + j);
                        vmax16 = _mm512_max_ps(vmax16, _mm512_loadu_ps(scores + j));
                    }
                    __m512 q0 = _mm512_loadu_ps(query);
                    __m512 q1 = _mm512_loadu_ps(query + 16);
                    __m512 q2 = _mm512_loadu_ps(query + 32);
                    __m512 q3 = _mm512_loadu_ps(query + 48);
                    __m128 vmax = _mm_set1_ps(_mm512_reduce_max_ps(vmax16));
                    for (; j + 3 < keys; j += 4) {
                        const float *k0 = k + j*ks, *k1 = k0 + ks, *k2 = k1 + ks, *k3 = k2 + ks;
                        __m512 s0 = _mm512_mul_ps(q0, _mm512_loadu_ps(k0));
                        __m512 s1 = _mm512_mul_ps(q0, _mm512_loadu_ps(k1));
                        __m512 s2 = _mm512_mul_ps(q0, _mm512_loadu_ps(k2));
                        __m512 s3 = _mm512_mul_ps(q0, _mm512_loadu_ps(k3));
                        s0 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k0+16), s0);
                        s1 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k1+16), s1);
                        s2 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k2+16), s2);
                        s3 = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k3+16), s3);
                        s0 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k0+32), s0);
                        s1 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k1+32), s1);
                        s2 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k2+32), s2);
                        s3 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k3+32), s3);
                        s0 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k0+48), s0);
                        s1 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k1+48), s1);
                        s2 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k2+48), s2);
                        s3 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k3+48), s3);
                        __m128 sc = hsum4_scaled(s0, s1, s2, s3);
                        _mm_storeu_ps(scores + j, sc);
                        vmax = _mm_max_ps(vmax, sc);
                    }
                    __m128 m2 = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
                    float next = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
                    for (; j < keys; ++j) {
                        auto key = k + j*ks;
                        __m512 s = _mm512_mul_ps(q0, _mm512_loadu_ps(key));
                        s = _mm512_fmadd_ps(q1, _mm512_loadu_ps(key+16), s);
                        s = _mm512_fmadd_ps(q2, _mm512_loadu_ps(key+32), s);
                        s = _mm512_fmadd_ps(q3, _mm512_loadu_ps(key+48), s);
                        scores[j] = _mm512_reduce_add_ps(s) * 0.125f;
                        next = std::max(next, scores[j]);
                    }
                    float scale = b ? std::exp(peak[i]-next) : 0.f;
                    peak[i] = next;
                    float tot = total[i] * scale;
                    exponentiate(scores, keys, next);
                    auto y = out + (a+i)*D + h;
                    __m512 s0, s1, s2, s3;
                    if (b) {
                        __m512 vs = _mm512_set1_ps(scale);
                        s0 = _mm512_mul_ps(_mm512_loadu_ps(y), vs);
                        s1 = _mm512_mul_ps(_mm512_loadu_ps(y+16), vs);
                        s2 = _mm512_mul_ps(_mm512_loadu_ps(y+32), vs);
                        s3 = _mm512_mul_ps(_mm512_loadu_ps(y+48), vs);
                    } else {
                        s0 = s1 = s2 = s3 = _mm512_setzero_ps();
                    }
                    int vj = 0;
                    for (; vj + 1 < keys; vj += 2) {
                        float w0 = scores[vj], w1 = scores[vj+1];
                        tot += w0 + w1;
                        __m512 vw0 = _mm512_set1_ps(w0), vw1 = _mm512_set1_ps(w1);
                        const float *v0 = k + vj*ks + D, *v1 = v0 + ks;
                        s0 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0), s0);
                        s1 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0+16), s1);
                        s2 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0+32), s2);
                        s3 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0+48), s3);
                        s0 = _mm512_fmadd_ps(vw1, _mm512_loadu_ps(v1), s0);
                        s1 = _mm512_fmadd_ps(vw1, _mm512_loadu_ps(v1+16), s1);
                        s2 = _mm512_fmadd_ps(vw1, _mm512_loadu_ps(v1+32), s2);
                        s3 = _mm512_fmadd_ps(vw1, _mm512_loadu_ps(v1+48), s3);
                    }
                    if (vj < keys) {
                        float w0 = scores[vj];
                        tot += w0;
                        __m512 vw0 = _mm512_set1_ps(w0);
                        const float *v0 = k + vj*ks + D;
                        s0 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0), s0);
                        s1 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0+16), s1);
                        s2 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0+32), s2);
                        s3 = _mm512_fmadd_ps(vw0, _mm512_loadu_ps(v0+48), s3);
                    }
                    total[i] = tot;
                    _mm512_storeu_ps(y, s0);
                    _mm512_storeu_ps(y+16, s1);
                    _mm512_storeu_ps(y+32, s2);
                    _mm512_storeu_ps(y+48, s3);
                }
            }
            for (int i = 0; i < rows; ++i) {
                auto y = out + (a+i)*D + h;
                __m512 inv = _mm512_set1_ps(1.f / total[i]);
                _mm512_storeu_ps(y, _mm512_mul_ps(_mm512_loadu_ps(y), inv));
                _mm512_storeu_ps(y+16, _mm512_mul_ps(_mm512_loadu_ps(y+16), inv));
                _mm512_storeu_ps(y+32, _mm512_mul_ps(_mm512_loadu_ps(y+32), inv));
                _mm512_storeu_ps(y+48, _mm512_mul_ps(_mm512_loadu_ps(y+48), inv));
            }
        }
    }
}

enum Kind { Child, Live, Enemy, History, Past, Action };
struct Node {
    int end, tag_end, prior, target, kind;
    float weight;
};
struct Input {
    int records, fields, tags, priors, board, menu, mode, macro;
    const Node *nodes;
    const int *offset;
    const uint16_t *layout;
    const Byte *flags, *ordinal;
    const float *values;
    const int *ids;
    const float *frozen;
    const int *refs;
    const float *bias;
};

// Nodes are in CSR preorder. A subtree ends at the exclusive index 'end'.
// Enemy links and references are owner-local, never batch-wide addresses.
static bool valid(const Input &r, const float *scales) {
    constexpr int limit = 1000000; // Keep all signed channel offsets in range.
    if (r.records < 2 || r.records > limit || r.fields < 0 || r.fields > 40*r.records ||
        r.tags < r.records || r.priors < 0 || r.priors > r.records ||
        r.board < 2 || r.board > r.records || r.menu < 1 || r.menu > r.records ||
        unsigned(r.mode) > 1 || unsigned(r.macro) > 1 || !r.nodes || !r.offset ||
        !r.layout || !r.flags || !r.ids || !r.refs || !r.bias ||
        (r.fields && (!r.ordinal || !r.values)) || (r.priors && !r.frozen) ||
        r.offset[0] || r.offset[r.records] != r.fields) return false;
    int ends[3], depth = 0, tag = 0, live = 0, actions = 0;
    bool history[2]{}, enemy = false;
    for (int i = 0; i < r.records; ++i) {
        const Node &node = r.nodes[i];
        while (depth && ends[depth-1] == i) --depth;
        if (depth > 2 || node.end <= i || node.end > (depth ? ends[depth-1] : r.records) ||
            node.prior < -1 || node.prior >= r.priors || node.tag_end <= tag ||
            node.tag_end > r.tags || !std::isfinite(node.weight) || node.weight <= 0 ||
            node.weight > 1 || node.target < -1 || node.target >= r.records) return false;
        if (depth) {
            if (node.kind != Child || (node.target >= 0 &&
                (enemy || r.nodes[node.target].kind != Enemy))) return false;
        } else {
            if (node.target != -1 || node.kind < Live || node.kind > Action ||
                (actions && node.kind != Action)) return false;
            enemy = node.kind == Enemy;
            if (node.kind == Action) ++actions;
            else if (node.kind >= History) history[node.kind-History] = true;
            else ++live;
        }
        ends[depth++] = node.end;
        for (; tag < node.tag_end; ++tag)
            if (r.ids[tag] <= 0 || r.ids[tag] > tag_limit) return false;
        int lid = r.layout[i], mask = r.flags[i];
        if (lid >= int(std::size(rules)) || mask > 16 || r.offset[i+1] < r.offset[i] ||
            r.offset[i+1] > r.fields) return false;
        auto rule = rules[lid];
        if ((rule.designated < 0 && mask) || (!rule.cost && mask > 1 && mask != 16))
            return false;
        int last = -1;
        bool present = false, zero = false;
        for (int j = r.offset[i]; j < r.offset[i+1]; ++j) {
            int k = r.ordinal[j];
            if (k <= last || k >= rule.fields || !scales[40*lid+k] || !std::isfinite(r.values[j]))
                return false;
            last = k;
            if (k == rule.designated) { present = true; zero = r.values[j] == 0; }
        }
        if (rule.designated >= 0 && (present == (mask == 16) || zero != bool(mask & 1)))
            return false;
    }
    if (tag != r.tags || 1+live+history[0]+history[1] != r.board || actions != r.menu)
        return false;
    for (int j = 0; j < 128*r.priors; ++j) if (!std::isfinite(r.frozen[j])) return false;
    for (int j = 0; j < actions; ++j) {
        int a = r.refs[2*j], b = r.refs[2*j+1];
        if (a < 0 || a > live || b < 0 || b > live || (a && a == b) ||
            !std::isfinite(r.bias[j])) return false;
    }
    return true;
}

constexpr int Pairs = 48*512, Tile = T*T + 2*T;
static size_t workspace(const Input &r) {
    // Fused records, board and action residuals stay live. Overlay projection
    // buffers, history, encoder and policy temporaries at stage boundaries.
    int temp = std::max({2*r.records, 5*r.board, 9*r.menu, 6*r.menu + 2*(r.board-1)});
    return Pairs + Tile + size_t(D)*(r.records + r.board + r.menu + temp);
}

static void fuse(const Actor &a, const Input &r, int i, float *base) {
    auto &node = r.nodes[i];
    float *x = base + i*D;
    if (node.target >= 0) add(x, base + node.target*D, D);
    for (int j = i+1; j < node.end; j = r.nodes[j].end) {
        fuse(a, r, j, base);
        gelu(base+j*D, D);
        add(x, base+j*D, D, r.nodes[j].weight);
    }
    norm(a.fuse, 1, x, x);
}

static void scatter(const Input &r, const float *scales, float *dense) {
    std::fill_n(dense, 128*r.records, 0.f);
    for (int i = 0; i < r.records; ++i, dense += 128) {
        for (int j = r.offset[i]; j < r.offset[i+1]; ++j) {
            float x = r.values[j];
            int k = r.ordinal[j];
            dense[3*k] = 1.f;
            dense[3*k+1] = std::clamp(x/scales[r.layout[i]*40+k], -4.f, 4.f);
            dense[3*k+2] = std::copysign(std::log1p(std::abs(x))*0.125f, x);
        }
        for (int j = 0; j < 5; ++j) dense[120+j] = (r.flags[i] >> j) & 1;
    }
}

API const char *schema15_scatter(const Actor *a, const Input *r, float *dense, size_t count) {
    if (!a || !r || !dense || !valid(*r, a->scales) || count != size_t(r->records)*128)
        return "invalid owner or CSR";
    scatter(*r, a->scales, dense);
    return nullptr;
}

static inline float fast_log1p_pos(float a) {
    // Exact range-reduced rational-transform log1p for a >= 0. Max error < 1 ULP.
    if (a < 1e-4f) return a * (1.f - 0.5f * a);
    float u = 1.f + a;
    uint32_t bits;
    memcpy(&bits, &u, 4);
    // Roll exponent at sqrt(2) (mantissa 0x3504f3 -> add 0x800000 - 0x3504f3 = 0x4afb0d)
    // so m in [sqrt(0.5), sqrt(2)] and |z| = |(m-1)/(m+1)| <= 0.17157.
    int e = int((bits + 0x004afb0du) >> 23) - 127;
    bits -= uint32_t(e) << 23;
    float m;
    memcpy(&m, &bits, 4);
    float z = (m - 1.f) / (m + 1.f);
    float z2 = z * z;
    float p = 1.f / 9.f;
    p = std::fma(p, z2, 1.f / 7.f);
    p = std::fma(p, z2, 1.f / 5.f);
    p = std::fma(p, z2, 1.f / 3.f);
    p = std::fma(p, z2, 1.f);
    return std::fma(float(e), 0.6931471805599453f, 2.f * z * p);
}

static inline void project_record_one(const Actor &a, const Input &r, int i,
                                      const __m512 bias_v[16], float *dst) {
    const float *emb = a.emb_proj.data();
    const float *nw = a.num_wt.data();
    __m512 y[16];
#pragma GCC unroll 16
    for (int m = 0; m < 16; ++m) y[m] = bias_v[m];

    const int tag_begin = i ? r.nodes[i - 1].tag_end : 0;
    const int tag_end = r.nodes[i].tag_end;
    for (int tag = tag_begin; tag < tag_end; ++tag) {
        const float *ep = emb + size_t(r.ids[tag]) * D;
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) y[m] = _mm512_add_ps(y[m], _mm512_load_ps(ep + 16 * m));
    }

    const float *row_scales = a.scales + size_t(r.layout[i]) * 40;
    const int f_end = r.offset[i + 1];
    for (int j = r.offset[i]; j < f_end; ++j) {
        const float x = r.values[j];
        const int k = r.ordinal[j];
        const float v1 = std::clamp(x / row_scales[k], -4.f, 4.f);
        const float v2 = std::copysign(fast_log1p_pos(std::abs(x)) * 0.125f, x);
        __m512 bv1 = _mm512_set1_ps(v1), bv2 = _mm512_set1_ps(v2);
        const float *w0 = nw + size_t(3 * k) * D;
        const float *w1 = w0 + D, *w2 = w1 + D;
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) {
            y[m] = _mm512_add_ps(y[m], _mm512_load_ps(w0 + 16 * m));
            y[m] = _mm512_fmadd_ps(bv1, _mm512_load_ps(w1 + 16 * m), y[m]);
            y[m] = _mm512_fmadd_ps(bv2, _mm512_load_ps(w2 + 16 * m), y[m]);
        }
    }

    for (unsigned mask = r.flags[i] & 31u; mask; mask &= mask - 1) {
        const float *wf = nw + size_t(120 + __builtin_ctz(mask)) * D;
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) y[m] = _mm512_add_ps(y[m], _mm512_load_ps(wf + 16 * m));
    }

#pragma GCC unroll 16
    for (int m = 0; m < 16; ++m) _mm512_storeu_ps(dst + 16 * m, y[m]);
}

static void records(const Actor &a, const Input &r, float *base, float *tmp) {
    const int n = r.records;
    const float *bb = a.base_bias.data();
    __m512 bias_v[16];
#pragma GCC unroll 16
    for (int m = 0; m < 16; ++m) bias_v[m] = _mm512_load_ps(bb + 16 * m);

    for (int i = 0; i < n; ++i)
        project_record_one(a, r, i, bias_v, base + size_t(i) * D);
    if (r.priors) {
        project(a.prior1, r.priors, r.frozen, tmp);
        gelu(tmp, r.priors*128);
        auto p = tmp + r.priors*128;
        project(a.prior2, r.priors, tmp, p);
        for (int i = 0; i < n; ++i)
            if (r.nodes[i].prior >= 0) add(base+i*D, p+r.nodes[i].prior*D, D);
    }
    for (bool enemy : {true, false})
        for (int i = 0; i < n; i = r.nodes[i].end)
            if ((r.nodes[i].kind == Enemy) == enemy) fuse(a, r, i, base);
}

static void gather(const Actor &a, const Input &r, float *base, float *board,
                   float *actions, float *tmp) {
    std::copy_n(a.cls, D, board);
    int slot = 1, m = 0, h = 0;
    for (int i = 0; i < r.records; i = r.nodes[i].end) {
        auto kind = r.nodes[i].kind;
        auto dst = kind == Action ? actions + m++*D :
                   kind >= History ? tmp + h++*D : board + slot++*D;
        std::copy_n(base+i*D, D, dst);
    }
    if (!h) return;
    auto values = tmp+h*D;
    project(a.history, h, tmp, values);
    gelu(values, h*D);
    for (int group : {History, Past}) {
        int j = 0;
        bool used = false;
        for (int i = 0; i < r.records; i = r.nodes[i].end) {
            int kind = r.nodes[i].kind;
            if (kind == group) {
                if (!used) std::fill_n(board+slot*D, D, 0.f);
                used = true;
                add(board+slot*D, values+j*D, D, r.nodes[i].weight);
            }
            if (kind == History || kind == Past) ++j;
        }
        slot += used;
    }
}

static void self_attention(const Linear &pre, const Linear &qkv, const Linear &proj,
                           int n, float *x, float *tmp, float *pairs, float *tile) {
    auto q = tmp+n*D, mix = q+3*n*D;
    norm(pre, n, x, tmp);
    project(qkv, n, tmp, q, pairs);
    attend(n, n, q, 3*D, q+D, 3*D, mix, tile);
    project<true>(proj, n, mix, x, pairs);
}

#include "memo_records.h"

static bool policy(const Actor &a, const Input &r, float *arena, float *logits, float *probs,
                   ProjectionMemo *memo = nullptr) {
    int n = r.board, m = r.menu;
    auto pairs = arena, tile = pairs+Pairs, base = tile+Tile;
    auto board = base+r.records*D, actions = board+n*D, tmp = actions+m*D;
    if (memo) memo->records(a, r, base, tmp);
    else records(a, r, base, tmp);
    gather(a, r, base, board, actions, tmp);
    for (auto &block : a.blocks) {
        self_attention(block.norm1, block.qkv, block.proj, n, board, tmp, pairs, tile);
        for (int row = 0; row < n; row += 48) {
            int chunk = std::min(48, n - row);
            float *bptr = board + row * D;
            float *ffn_norm = tmp;
            float *ffn_hid = tmp + chunk * D;
            norm(block.norm2, chunk, bptr, ffn_norm);
            project(block.fc1, chunk, ffn_norm, ffn_hid, pairs);
            gelu(ffn_hid, chunk * block.fc1.out);
            project<true>(block.fc2, chunk, ffn_hid, bptr, pairs);
        }
    }
    norm(a.final_norm, n, board, board);
    add(board, a.mode+r.mode*D, D);
    auto features = tmp;
    for (int i = 0; i < m; ++i) {
        auto row = features + i*4*D;
        std::copy_n(actions+i*D, D, row);
        for (int j = 0; j < 2; ++j) {
            int ref = r.refs[i*2+j];
            auto dst = row+(j+1)*D;
            if (ref) std::copy_n(board+ref*D, D, dst);
            else std::fill_n(dst, D, 0.f);
        }
        std::copy_n(board, D, row+3*D);
    }
    tmp += 4*m*D;
    auto kv = tmp+m*D, mix = kv+2*(n-1)*D;
    project(a.query, m, features, tmp, pairs);
    project(a.kv, n-1, board+D, kv, pairs);
    attend(m, n-1, tmp, D, kv, 2*D, mix, tile);
    project<true>(a.read, m, mix, actions, pairs);
    self_attention(a.sibling_norm, a.sibling_qkv, a.sibling_proj, m, actions, tmp, pairs, tile);
    for (int i = 0; i < m; ++i)
        norm(a.post_norm, 1, actions+i*D, features+i*4*D);
    project(a.hidden[r.macro], m, features, tmp, pairs);
    gelu(tmp, m*D);
    auto &head = a.score[r.macro];
    float peak = -INFINITY, sum = 0.f;
    for (int i = 0; i < m; ++i) {
        __m512 s = _mm512_setzero_ps();
        for (int j = 0; j < D; j += 16)
            s = _mm512_fmadd_ps(_mm512_loadu_ps(tmp+i*D+j), _mm512_loadu_ps(head.w+j), s);
        logits[i] = _mm512_reduce_add_ps(s) + head.bias[0] + r.bias[i];
        if (!std::isfinite(logits[i])) return false;
        peak = std::max(peak, logits[i]);
    }
    for (int i = 0; i < m; ++i) sum += (probs[i] = std::exp(logits[i]-peak));
    for (int i = 0; i < m; ++i) probs[i] /= sum;
    return true;
}

// The size query validates the complete batch before the binding reserves
// scratch. Recheck mutable caller-owned arrays at each inference boundary.
API const char *schema15_run(const Actor *a, int count, const Input *batch, int width,
                             size_t *capacity, float *arena, float *logits, float *probs,
                             Byte *legal) {
    if (!a || !batch || !capacity || count < 1 || width < 1) return "invalid batch";
    size_t need = 0;
    for (int i = 0; i < count; ++i) {
        auto &r = batch[i];
        if (r.menu > width || !valid(r, a->scales)) return "invalid owner or CSR";
        need = std::max(need, workspace(r)*sizeof(float));
    }
    if (!arena) { *capacity = need; return nullptr; }
    if (*capacity < need || !logits || !probs || !legal) return "invalid workspace";
    for (int i = 0; i < count; ++i, logits += width, probs += width, legal += width) {
        auto &r = batch[i];
        if (!policy(*a, r, arena, logits, probs)) return "nonfinite policy";
        std::fill_n(legal, r.menu, 1);
        std::fill(legal+r.menu, legal+width, 0);
        std::fill(logits+r.menu, logits+width, -INFINITY);
        std::fill(probs+r.menu, probs+width, 0.f);
    }
    return nullptr;
}

// Single-producer overlap. The caller retains the immutable actor, input and
// output until wait returns. A single native worker owns all its scratch.
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>

struct Scorer {
    const Actor *actor;
    std::mutex lock;
    std::condition_variable cv;
    bool stopping = false, busy = false;
    const Input *input = nullptr;
    float *output = nullptr;
    const char *error = nullptr;
    long long elapsed = 0;
    bool profile;
    ProjectionMemo cache;
    std::thread thread;

    Scorer(const Actor *a, bool measure): actor(a), profile(measure), thread([this] { work(); }) {}
    ~Scorer() {
        {
            std::lock_guard guard(lock);
            stopping = true;
        }
        cv.notify_one();
        thread.join();
    }
    void work() {
        using Clock = std::chrono::steady_clock;
        // A delayed score stalls every simulator in its group. In the
        // dedicated overlap window, favor this short-lived thread only.
        char flag[2]{};
        if (GetEnvironmentVariableA("S15_SCORE_PRIORITY", flag, 2)==1 && flag[0]=='1')
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        AlignedFloats arena;
        std::vector<float> probs;
        std::unique_lock guard(lock);
        for (;;) {
            cv.wait(guard, [this] { return busy || stopping; });
            if (!busy) return;
            guard.unlock();
            auto start = profile ? Clock::now() : Clock::time_point{};
            try {
                auto &r = *input;
                if (!valid(r, actor->scales)) error = "invalid owner or CSR";
                else {
                    if (arena.size() < workspace(r)) arena.resize(workspace(r));
                    if (probs.size() < size_t(r.menu)) probs.resize(r.menu);
                    error = policy(*actor, r, arena.data(), output, probs.data(), &cache)
                          ? nullptr : "nonfinite policy";
                }
            } catch (...) { error = "score allocation failed"; }
            if (profile)
                elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            guard.lock();
            busy = false;
            cv.notify_one();
        }
    }
};

API Scorer *schema15_queue(const Actor *actor, int profile) try {
    return actor ? new Scorer(actor, profile != 0) : nullptr;
} catch (...) { return nullptr; }

API const char *schema15_submit(Scorer *s, const Input *input, float *out, int width) {
    if (!s || !input || !out || width != input->menu) return "invalid score buffers";
    std::lock_guard guard(s->lock);
    if (s->busy || s->input) return "outstanding score";
    s->input = input;
    s->output = out;
    s->busy = true;
    s->cv.notify_one();
    return nullptr;
}

API const char *schema15_wait(Scorer *s) {
    if (!s) return "missing scorer";
    std::unique_lock guard(s->lock);
    if (!s->input) return "no score outstanding";
    s->cv.wait(guard, [s] { return !s->busy; });
    s->input = nullptr;
    return s->error;
}

API int schema15_cached_counts(Scorer *s, uint64_t *out) {
    if (!s || !out) return 0;
    std::lock_guard guard(s->lock);
    if (s->busy || s->input) return 0;
    out[0] = s->cache.records_seen;
    out[1] = s->cache.records_hit;
    out[2] = s->cache.priors_seen;
    out[3] = s->cache.priors_hit;
    return 1;
}

API long long schema15_close(Scorer *s) {
    if (!s) return 0;
    schema15_wait(s);
    auto elapsed = s->elapsed;
    delete s;
    return elapsed;
}
