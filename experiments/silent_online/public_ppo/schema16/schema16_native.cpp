// Private S15 kernels and data contracts, specialized only in the temporary
// build directory. Exported symbols and actor/owner layouts belong to S16.
#include "core.inc"
#include <bitset>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>

#define API extern "C" __declspec(dllexport)
namespace s16 {

struct Header {
    char magic[8];
    uint32_t version, endian, context, actions;
    uint64_t base_bytes;
    Byte manifest[32];
};
static_assert(sizeof(Header) == 64 && sizeof(::Input) == 112 && D == 256);

struct Actor {
    std::unique_ptr<::Actor> legacy;
    const float *scales;
    AlignedFloats context, actions;
    bool use_context = false, use_actions = false;
};

// One row for context followed by one per legal action, or no rows on
// combat. Indices address the value column and imply its presence column.
struct Input {
    ::Input base;
    int rows, fields;
    const int *offset;
    const uint16_t *index;
    const float *values;
};
static_assert(sizeof(Input) == 144);

API int schema16_abi() { return ABI16; }
API __attribute__((target("arch=x86-64"))) int schema16_cpu() { return schema15_cpu(); }

static bool read_weights(AlignedFloats &dst, const Byte *data, size_t count) {
    dst.resize(count);
    memcpy(dst.data(), data, count * sizeof(float));
    bool nonzero = false;
    for (float value : dst) {
        if (!std::isfinite(value)) throw "nonfinite adapter tensor";
        nonzero |= value != 0.f;
    }
    return nonzero;
}

API const char *schema16_load(const Byte *data, size_t size, Actor **out) try {
    if (!data || !out) return "missing S16 export";
    *out = nullptr;
    constexpr size_t n_context = 2 * Context * D, n_actions = 2 * ActionFields * (D + 1);
    constexpr size_t outer = sizeof(Header) + (n_context + n_actions) * sizeof(float) + 32;
    if (size < outer) return "truncated S16 export";
    Header h;
    memcpy(&h, data, sizeof(h));
    if (memcmp(h.magic, "S16ACTR", 8) || h.version != ABI16 || h.endian != 0x01020304 ||
        h.context != Context || h.actions != ActionFields || h.base_bytes != size - outer ||
        memcmp(h.manifest, manifest16, 32)) return "S16 ABI, manifest or layout mismatch";
    if (!digest(data, size - 32, data + size - 32)) return "S16 checksum mismatch";
    const auto body = data + sizeof(h);
    auto actor = std::make_unique<Actor>();
    ::Actor *base = nullptr;
    if (const char *why = schema15_load(body, h.base_bytes, &base)) return why;
    actor->legacy.reset(base);
    actor->scales = base->scales;
    const auto ctx = body + h.base_bytes;
    actor->use_context = read_weights(actor->context, ctx, n_context);
    actor->use_actions = read_weights(actor->actions, ctx + n_context * sizeof(float), n_actions);
    *out = actor.release();
    return nullptr;
} catch (const char *why) { return why; }
  catch (...) { return "S16 actor allocation failed"; }

API void schema16_free(Actor *actor) { delete actor; }

static bool valid(const Input &r, const float *scales) {
    if (!::valid(r.base, scales)) return false;
    if (!r.base.macro)
        return !r.rows && !r.fields && !r.offset && !r.index && !r.values;
    if (r.rows != r.base.menu + 1 || !r.offset || r.fields < 0 ||
        r.fields > Context + ActionFields * r.base.menu || r.offset[0] ||
        r.offset[r.rows] != r.fields || (r.fields && (!r.index || !r.values))) return false;
    for (int i = 0; i < r.rows; ++i) {
        const int n = i ? ActionFields : Context;
        const int start = r.offset[i], end = r.offset[i+1];
        if (end < start || end > r.fields || end - start > n) return false;
        int previous = -1;
        for (int j = start; j < end; ++j) {
            const int k = r.index[j];
            // asinh(FLT_MAX) / 4 < 23
            if (k >= n || k <= previous || !(std::abs(r.values[j]) < 23.f)) return false;
            previous = k;
        }
    }
    return true;
}

static size_t workspace(const Input &r) { return ::workspace(r.base); }

struct Side {
    const Actor &a;
    const Input &r;
    std::bitset<ActionFields> ready;
    float coeff[2 * ActionFields];

    void inject(float *board) {
        if (!r.base.macro || !a.use_context) return;
        __m512 sum[D/16]{};
        const float *weights = a.context.data();
        // Transposed FP32 context weights. Presence is added even at zero.
        for (int i = 0; i < r.offset[1]; ++i) {
            const float *row = weights + size_t(r.index[i]) * D;
            const auto v = _mm512_set1_ps(r.values[i]);
#pragma GCC unroll 16
            for (int j = 0; j < D/16; ++j) {
                sum[j] = _mm512_fmadd_ps(v, _mm512_load_ps(row + j*16), sum[j]);
                sum[j] = _mm512_add_ps(sum[j], _mm512_load_ps(row + Context*D + j*16));
            }
        }
        const auto scale = _mm512_set1_ps(std::sqrt(float(Context)));
        for (int j = 0; j < D/16; ++j)
            _mm512_storeu_ps(board + j*16, _mm512_add_ps(_mm512_loadu_ps(board + j*16),
                                                         _mm512_div_ps(sum[j], scale)));
    }

    float coefficient(const float *context, int index) const {
        const float *w = a.actions.data() + size_t(index) * (D+1);
        __m512 sum = _mm512_setzero_ps();
        for (int j = 0; j < D; j += 16) {
            const auto q = _mm512_mul_ps(_mm512_loadu_ps(context+j), _mm512_set1_ps(1.f/16));
            sum = _mm512_fmadd_ps(q, _mm512_loadu_ps(w+j), sum);
        }
        return _mm512_reduce_add_ps(sum) + w[D];
    }

    void adjust(int i, const float *context, float &logit) {
        if (!r.base.macro || !a.use_actions) return;
        float delta = 0;
        for (int j = r.offset[i+1]; j < r.offset[i+2]; ++j) {
            const int k = r.index[j];
            if (!ready[k]) {
                coeff[k] = coefficient(context, k);
                coeff[k + ActionFields] = coefficient(context, k + ActionFields);
                ready.set(k);
            }
            delta += r.values[j] * coeff[k] + coeff[k + ActionFields];
        }
        logit += delta / std::sqrt(float(ActionFields));
    }
};

static bool policy(const Actor &actor, const Input &input, float *arena, float *logits,
                   float *probs, ProjectionMemo *memo = nullptr) {
    Side side{actor, input, {}, {}};
    return ::policy(*actor.legacy, input.base, arena, logits, probs, memo, side);
}

// Same guarded batch, single-producer queue and exact record memo as ABI 1.
#include "dispatch.inc"

}  // namespace s16
