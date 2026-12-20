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
#include <string>
#include <vector>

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
    std::vector<float> words;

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
template<int N, bool Reduced>
static void panel(const Linear &l, const float *x, float *y, float *pairs) {
    int depth = l.in;
#ifndef FP32_ONLY
    if constexpr (Reduced) {
        for (int j = 0; j < N*depth; j += 32) {
            auto v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x+j+16), _mm512_loadu_ps(x+j));
            _mm512_storeu_ps(pairs+j/2, (__m512)v);
        }
        x = pairs;
        depth /= 2;
    }
#else
    (void)pairs;
#endif
    for (int c = 0; c < l.out; c += 32) {
        __m512 lo[N]{}, hi[N]{};
        const float *w = l.w + c*depth;
        for (int k = 0; k < depth; ++k, w += 32) {
            __m512 a = _mm512_loadu_ps(w), b = _mm512_loadu_ps(w+16);
#pragma GCC unroll 12
            for (int i = 0; i < N; ++i) {
                __m512 v = _mm512_set1_ps(x[i*depth+k]);
#ifndef FP32_ONLY
                if constexpr (Reduced) {
                    lo[i] = _mm512_dpbf16_ps(lo[i], (__m512bh)v, (__m512bh)a);
                    hi[i] = _mm512_dpbf16_ps(hi[i], (__m512bh)v, (__m512bh)b);
                } else
#endif
                {
                    lo[i] = _mm512_fmadd_ps(v, a, lo[i]);
                    hi[i] = _mm512_fmadd_ps(v, b, hi[i]);
                }
            }
        }
#pragma GCC unroll 12
        for (int i = 0; i < N; ++i) {
            auto dst = y + i*l.out + c;
            _mm512_storeu_ps(dst, _mm512_add_ps(lo[i], _mm512_loadu_ps(l.bias+c)));
            _mm512_storeu_ps(dst+16, _mm512_add_ps(hi[i], _mm512_loadu_ps(l.bias+c+16)));
        }
    }
}

template<bool Reduced>
static void panels(const Linear &l, int n, const float *x, float *y, float *pairs) {
    for (; n > 0; n -= 12) {
#define TILE(N) case N: panel<N,Reduced>(l, x, y, pairs); return
        switch (n) {
            TILE(1); TILE(2); TILE(3); TILE(4); TILE(5); TILE(6);
            TILE(7); TILE(8); TILE(9); TILE(10); TILE(11);
            default: panel<12,Reduced>(l, x, y, pairs);
        }
#undef TILE
        x += 12*l.in;
        y += 12*l.out;
    }
}

static void project(const Linear &l, int n, const float *x, float *y, float *pairs = nullptr) {
#ifndef FP32_ONLY
    if (l.reduced) return panels<true>(l, n, x, y, pairs);
#endif
    panels<false>(l, n, x, y, pairs);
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
    for (int j = 0; j < count; ++j) dst[j] += factor*x[j];
}

static void norm(const Linear &l, int n, const float *x, float *y) {
    for (int i = 0; i < n; ++i, x += D, y += D) {
        __m512 sum = _mm512_setzero_ps(), var = sum;
        for (int j = 0; j < D; j += 16) sum += _mm512_loadu_ps(x+j);
        __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(sum)/D);
        for (int j = 0; j < D; j += 16) {
            __m512 a = _mm512_loadu_ps(x+j) - mean;
            var = _mm512_fmadd_ps(a, a, var);
        }
        __m512 inv = _mm512_set1_ps(1.f/std::sqrt(_mm512_reduce_add_ps(var)/D + 1e-5f));
        for (int j = 0; j < D; j += 16) {
            __m512 a = (_mm512_loadu_ps(x+j) - mean)*inv;
            _mm512_storeu_ps(y+j, _mm512_fmadd_ps(a, _mm512_loadu_ps(l.w+j),
                                                   _mm512_loadu_ps(l.bias+j)));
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
                    float next = peak[i];
                    for (int j = 0; j < keys; ++j) {
                        auto key = k + j*ks;
                        __m512 s = _mm512_setzero_ps();
                        for (int d = 0; d < T; d += 16)
                            s = _mm512_fmadd_ps(_mm512_loadu_ps(query+d), _mm512_loadu_ps(key+d), s);
                        scores[j] = _mm512_reduce_add_ps(s) * 0.125f;
                        next = std::max(next, scores[j]);
                    }
                    float scale = b ? std::exp(peak[i]-next) : 0.f;
                    peak[i] = next;
                    total[i] *= scale;
                    exponentiate(scores, keys, next);
                    auto y = out + (a+i)*D + h;
                    __m512 sums[4];
                    for (int d = 0; d < 4; ++d)
                        sums[d] = _mm512_loadu_ps(y+16*d)*_mm512_set1_ps(scale);
                    for (int j = 0; j < keys; ++j) {
                        float weight = scores[j];
                        total[i] += weight;
                        auto value = k + j*ks + D;
                        for (int d = 0; d < 4; ++d)
                            sums[d] = _mm512_fmadd_ps(_mm512_set1_ps(weight),
                                                      _mm512_loadu_ps(value+16*d), sums[d]);
                    }
                    for (int d = 0; d < 4; ++d) _mm512_storeu_ps(y+16*d, sums[d]);
                }
            }
            for (int i = 0; i < rows; ++i) {
                auto y = out + (a+i)*D + h;
                for (int d = 0; d < T; ++d) y[d] /= total[i];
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

constexpr int Pairs = 12*512, Tile = T*T + 2*T;
static size_t workspace(const Input &r) {
    if (r.menu == 1) return 0;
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

static void records(const Actor &a, const Input &r, float *base, float *tmp) {
    int n = r.records;
    std::fill_n(tmp, n*64, 0.f);
    for (int i = 0, tag = 0; i < n; ++i)
        for (; tag < r.nodes[i].tag_end; ++tag)
            add(tmp+i*64, a.embedding+r.ids[tag]*64, 64);
    project(a.id, n, tmp, base);
    scatter(r, a.scales, tmp);
    project(a.num, n, tmp, tmp+n*128);
    add(base, tmp+n*128, n*D);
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
    project(proj, n, mix, tmp, pairs);
    add(x, tmp, n*D);
}

static bool policy(const Actor &a, const Input &r, float *arena, float *logits, float *probs) {
    if (r.menu == 1) {
        logits[0] = 0.f;
        probs[0] = 1.f;
        return true;
    }
    int n = r.board, m = r.menu;
    auto pairs = arena, tile = pairs+Pairs, base = tile+Tile;
    auto board = base+r.records*D, actions = board+n*D, tmp = actions+m*D;
    records(a, r, base, tmp);
    gather(a, r, base, board, actions, tmp);
    for (auto &block : a.blocks) {
        self_attention(block.norm1, block.qkv, block.proj, n, board, tmp, pairs, tile);
        norm(block.norm2, n, board, tmp);
        project(block.fc1, n, tmp, tmp+n*D, pairs);
        gelu(tmp+n*D, n*block.fc1.out);
        project(block.fc2, n, tmp+n*D, tmp, pairs);
        add(board, tmp, n*D);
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
    project(a.read, m, mix, tmp, pairs);
    add(actions, tmp, m*D);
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
        std::vector<float> arena, probs;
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
                    error = policy(*actor, r, arena.data(), output, probs.data())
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

API long long schema15_close(Scorer *s) {
    if (!s) return 0;
    schema15_wait(s);
    auto elapsed = s->elapsed;
    delete s;
    return elapsed;
}
