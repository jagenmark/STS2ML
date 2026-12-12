/* Packed schema 10 actor forward pass. NumPy and the learner use the same wire format. */
#include <openblas/cblas.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef SCHEMA13_SHARED_PANELS
#include "schema13_shared_panels.h"
#endif

#ifdef SCHEMA13_TOKEN_MEMO
#include "schema13_token_memo.h"
#endif

#define API __declspec(dllexport)
#ifndef MAX_BATCH
#define MAX_BATCH 2
#endif
#define HEADER_BYTES 5
#define ADDRESS_BYTES 4
#define PADDING -1000000.0f
#define EMBEDDING_SLOTS 2048
#ifdef SCHEMA13_TOKEN_PANELS
#define FIRST_LAYER_SLOTS 128
#endif

typedef struct {
    const unsigned char *board;
    size_t board_bytes;
    const unsigned char *const *choices;
    const size_t *choice_bytes;
    const float *prior;
    int choice_count;
} Row;

typedef struct {
    const unsigned char *groups, *records, *history;
    int length, history_length, domain, first_token;
} Board;

/* The order of these matrices is shared with schema10_native.py. */
enum {
    ROLE, IDENTITY, FIELDS, QUERY, STATE, PAST, POLICY_IN, POLICY_BIAS,
    POLICY_OUT, POLICY_OFFSET, VALUE, VALUE_BIAS, FINAL_SCALE, FINAL_BIAS,
#ifdef SCHEMA11
    POOL_QUERY,
#endif
    FIRST_LAYER
};
enum { QKV, OUT, UP, DOWN, ATTENTION_SCALE, ATTENTION_BIAS, MLP_SCALE, MLP_BIAS, LAYER_WEIGHTS };

typedef struct {
    int width, heads, layers, fields, roles, ids;
    size_t record_bytes, capacity;
    float *arena;
    unsigned char *embedding_keys;
    float *embedding_values;
    unsigned char cached[EMBEDDING_SLOTS];
    int cache_embeddings;
#ifdef SCHEMA13_TOKEN_MEMO
    TokenMemo memo;
#endif
#ifdef SCHEMA13
    int deck_roles[8];
    struct {
        size_t capacity;
        float *buffer, *decks, *candidates, *kv, *q, *attention, *deltas;
        int deck_start[MAX_BATCH + 1], choice_start[MAX_BATCH + 1], cursor, capture;
    } extra;
#endif
#ifdef SCHEMA11
    int pool_roles[13];
#endif
#ifdef PREPACK_SGEMM
    float *packed, *packed_input;
    size_t input_capacity;
#ifdef SCHEMA13_SHARED_PANELS
    PanelShare panel_share;
#endif
#endif
#ifdef SCHEMA13_TOKEN_PANELS
    float *first;
    unsigned char first_present[FIRST_LAYER_SLOTS];
#endif
} Actor;

#ifdef SCHEMA11
static int schema11_board(Actor *actor, const float *const *weights, const Board *board,
                          float *tokens, float *child, float *sum, float *secondary);
#endif

#ifdef SCHEMA13
static int prepare_decks(Actor *, const Board *, const Row *, int, size_t);
static void context_skip(Actor *, const float *const *, float *, float *, int);
static void deck_scores(Actor *, const float *const *, const Row *, int, const int *, const float *);
#endif

API void schema10_init(void)
{
    openblas_set_num_threads(1);
}

API const char *schema10_blas_config(void)
{
    return openblas_get_config();
}

API Actor *schema10_create(int width, int heads, int layers, int fields, int roles, int ids)
{
    Actor *actor = malloc(sizeof(*actor));
    if (!actor)
        return NULL;
    *actor = (Actor){.width = width, .heads = heads, .layers = layers, .fields = fields,
                     .roles = roles, .ids = ids, .record_bytes = 4 + fields * sizeof(float),
                     .capacity = 131072};
    actor->arena = malloc(actor->capacity * sizeof(float));
    actor->embedding_keys = malloc(EMBEDDING_SLOTS * actor->record_bytes);
    actor->embedding_values = malloc(EMBEDDING_SLOTS * width * sizeof(float));
    if (!actor->arena || !actor->embedding_keys || !actor->embedding_values) {
        free(actor->embedding_values);
        free(actor->embedding_keys);
        free(actor->arena);
        free(actor);
        return NULL;
    }
    return actor;
}

#ifdef SCHEMA13_TOKEN_MEMO
API uint64_t schema13_memo_hits(const Actor *actor) { return actor->memo.hits; }
API uint64_t schema13_memo_probes(const Actor *actor) { return actor->memo.probes; }
#endif

API void schema10_destroy(Actor *actor)
{
#ifdef SCHEMA13_TOKEN_MEMO
    release_memo(&actor->memo);
#endif
#ifdef SCHEMA13
    _aligned_free(actor->extra.buffer);
#endif
#ifdef PREPACK_SGEMM
#ifdef SCHEMA13_TOKEN_PANELS
    _aligned_free(actor->first);
#endif
#ifdef SCHEMA13_SHARED_PANELS
    detach_panels(&actor->panel_share, &actor->packed);
#endif
    _aligned_free(actor->packed);
    _aligned_free(actor->packed_input);
#endif
    free(actor->embedding_values);
    free(actor->embedding_keys);
    free(actor->arena);
    free(actor);
}

API void schema10_reset_embeddings(Actor *actor)
{
    memset(actor->cached, 0, sizeof(actor->cached));
#ifdef SCHEMA13_TOKEN_MEMO
    reset_memo(&actor->memo);
#endif
#ifdef SCHEMA13_TOKEN_PANELS
    memset(actor->first_present, 0, sizeof(actor->first_present));
#endif
}

static int u16(const unsigned char *src)
{
    return src[0] | (src[1] << 8);
}

static int address(const unsigned char *src)
{
    int value = u16(src);
    return value < 32768 ? value : value - 65536;
}

static int parse_board(const Actor *actor, const Row *row, Board *out, int start)
{
    if (row->board_bytes < HEADER_BYTES || row->board[0] > 1 || row->choice_count <= 0)
        return 0;
    int domain = row->board[0], length = u16(row->board + 1), history = u16(row->board + 3);
    size_t header = HEADER_BYTES + 2 * length;
    if (length == 0 || header > row->board_bytes)
        return 0;
    const unsigned char *groups = row->board + HEADER_BYTES;
    size_t count = history;
    for (int i = 0; i < length; ++i) {
        int group = u16(groups + 2 * i);
        if (group == 0)
            return 0;
        count += group;
    }
    if (count * actor->record_bytes != row->board_bytes - header)
        return 0;
    const unsigned char *past = row->board + header;
    *out = (Board){groups, past + history * actor->record_bytes, past,
                   length, history, domain, start};
    return 1;
}

static void matmul(int rows, int cols, int inner, const float *a, const float *b,
                   float beta, float *out)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, inner,
                1.0f, a, inner, b, cols, beta, out, cols);
}

#ifdef PREPACK_SGEMM
static void transformer_matmul(Actor *actor, int layer, int index, int rows, int cols, int inner,
                               const float *a, const float *b, float beta, float *out);
#else
#define transformer_matmul(actor, layer, index, rows, cols, inner, a, b, beta, out) \
    matmul(rows, cols, inner, a, b, beta, out)
#endif

static float horizontal_sum(__m256 values)
{
    __m128 all = _mm_add_ps(_mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    all = _mm_add_ps(all, _mm_movehl_ps(all, all));
    return _mm_cvtss_f32(_mm_add_ss(all, _mm_shuffle_ps(all, all, _MM_SHUFFLE(1, 1, 1, 1))));
}

#ifdef SCHEMA13_TOKEN_PANELS
/* MinGW x64 expf calls the x87 implementation of exp. For the softmax
   tail, obtain the same float via a double-precision reduction. Use the
   CRT outside the exhaustively checked input range or near a rounding
   boundary. This assumes round-to-nearest and IEEE binary32/binary64. */
static inline float tail_exp(float input)
{
    uint32_t arg;
    memcpy(&arg, &input, sizeof(arg));
    if ((arg << 1) == 0)
        return 1.0f;
    /* For finite x <= -104, exp(x) is below half the smallest binary32
       subnormal (2^-150) and rounds to +0. Keep non-finites on the CRT. */
    if (arg >= 0xc2d00000u && arg < 0xff800000u)
        return 0.0f;
    /* Through -87, the result remains a normal float. */
    if (arg - 0xb2800000u > 0xc2ae0000u - 0xb2800000u)
        return expf(input);

    /* Each entry is the binary64 representation of 2^(j/16), with
       j << 48 subtracted. Restoring the whole signed index below also
       restores the exponent of the integer power of two. */
    static const uint64_t table[16] = {
        0x3ff0000000000000ULL, 0x3fefb5586cf9890fULL, 0x3fef72b83c7d517bULL,
        0x3fef387a6e756238ULL, 0x3fef06fe0a31b715ULL, 0x3feedea64c123422ULL,
        0x3feebfdad5362a27ULL, 0x3feeab07dd485429ULL, 0x3feea09e667f3bcdULL,
        0x3feea11473eb0187ULL, 0x3feeace5422aa0dbULL, 0x3feec49182a3f090ULL,
        0x3feee89f995ad3adULL, 0x3fef199bdd85529cULL, 0x3fef5818dcfba487ULL,
        0x3fefa4afa2a490daULL,
    };
    double x = input;
    double rounded = fma(x, 16.0 * 0x1.71547652b82fep+0, 0x1.8p52);
    uint64_t index;
    memcpy(&index, &rounded, sizeof(index));
    uint64_t encoded = table[index & 15] + (index << 48);
    double scale;
    memcpy(&scale, &encoded, sizeof(scale));
    /* |r| <= ln(2)/32 + 1e-14. The sixth-degree Taylor remainder
       is below 6e-14, well inside the 8192 binary64 ulp guard. */
    double r = fma(rounded - 0x1.8p52, -0x1.62e42fefa39efp-5, x);
    double p = fma(r * r, fma(r, 1.0 / 720, 1.0 / 120), fma(r, 1.0 / 24, 1.0 / 6));
    double result = scale * fma(r * r, fma(r, p, 0.5), 1.0 + r);
    uint64_t bits;
    memcpy(&bits, &result, sizeof(bits));
    if (((bits - (1u << 28) + 8192) & ((1u << 29) - 1)) <= 16384)
        return expf(input);
    return (float)result;
}
#else
#define tail_exp expf
#endif

/* exp(x) for x <= 0. Reduce by ln(2), then evaluate a degree-seven Taylor
 * polynomial for |r| <= ln(2)/2. Subnormal exponents are below softmax precision.
 */
static __m256 exp_nonpositive(__m256 input)
{
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 x = _mm256_max_ps(input, _mm256_set1_ps(-87.0f));
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-0.00021219444005469f), r);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 5040), _mm256_set1_ps(1.0f / 720));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 120));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 24));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 6));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, one);
    p = _mm256_fmadd_ps(r, p, one);
    __m256i exponent = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23)));
}

static __m256 tanh8(__m256 x)
{
    const __m256 sign_bit = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f);
    __m256 magnitude = _mm256_andnot_ps(sign_bit, x);
    __m256 z = exp_nonpositive(_mm256_mul_ps(_mm256_set1_ps(-2.0f), magnitude));
    __m256 result = _mm256_div_ps(_mm256_sub_ps(one, z), _mm256_add_ps(one, z));
    return _mm256_or_ps(result, _mm256_and_ps(sign_bit, x));
}

#ifdef SCHEMA13_TOKEN_PANELS
__attribute__((target("avx512f,avx512dq")))
static __m512 exp_nonpositive16(__m512 input);

/* A 256-wide projection of a sparse field row. Skip only exact zeros and
   consume nonzero fields in ascending feature order. Keep the two separate
   rounding steps of the baseline C17 build (no fused multiply-add). */
__attribute__((target("avx512f,avx512dq"), optimize("fp-contract=off")))
static void project_fields_256(const unsigned char *features, const float *weights,
                               const float *role, const float *identity, float *out)
{
    __m512 sums[16];
#pragma GCC unroll 16
    for (int j = 0; j < 16; ++j) sums[j] = _mm512_setzero_ps();
    for (int i = 0; i < 288; i += 16) {
        const unsigned char *start = features + i * sizeof(float);
        __m512 x = _mm512_loadu_ps(start);
        unsigned live = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_NEQ_UQ);
        while (live) {
            unsigned k = __builtin_ctz(live);
            live &= live - 1;
            float scalar;
            memcpy(&scalar, start + k * sizeof(float), sizeof(float));
            __m512 value = _mm512_set1_ps(scalar);
            const float *field = weights + (i + k) * 256;
#pragma GCC unroll 16
            for (int j = 0; j < 16; ++j)
                sums[j] = _mm512_add_ps(_mm512_mul_ps(value, _mm512_loadu_ps(field + j * 16)), sums[j]);
        }
    }
    const __m512 sign = _mm512_set1_ps(-0.0f), one = _mm512_set1_ps(1.0f);
    for (int i = 0; i < 256; i += 16) {
        __m512 emb = _mm512_add_ps(_mm512_loadu_ps(role + i), _mm512_loadu_ps(identity + i));
        __m512 x = _mm512_add_ps(emb, sums[i / 16]);
        __m512 mag = _mm512_andnot_ps(sign, x);
        __m512 z = exp_nonpositive16(_mm512_mul_ps(_mm512_set1_ps(-2.0f), mag));
        __m512 y = _mm512_div_ps(_mm512_sub_ps(one, z), _mm512_add_ps(one, z));
        _mm512_storeu_ps(out + i, _mm512_or_ps(y, _mm512_and_ps(sign, x)));
    }
}
#endif

static int embed_uncached(const Actor *actor, const float *const *weights,
                 const unsigned char *record, float *restrict out)
{
    int role_id = u16(record), model_id = u16(record + 2), width = actor->width;
    if (role_id >= actor->roles || model_id >= actor->ids)
        return 0;
    const float *role = weights[ROLE] + (size_t)role_id * width;
    const float *identity = weights[IDENTITY] + (size_t)model_id * width;
#ifdef SCHEMA13_TOKEN_PANELS
    if (width == 256 && actor->fields == 288) {
        project_fields_256(record + 4, weights[FIELDS], role, identity, out);
        return 1;
    }
#endif
    memset(out, 0, width * sizeof(float));
    for (int i = 0; i < actor->fields; ++i) {
        float value;
        memcpy(&value, record + 4 + i * sizeof(float), sizeof(value));
        if (value != 0.0f) {
            const float *field = weights[FIELDS] + (size_t)i * width;
            for (int j = 0; j < width; ++j)
                out[j] += value * field[j];
        }
    }
    int j = 0;
    for (; j + 8 <= width; j += 8) {
        __m256 emb = _mm256_add_ps(_mm256_loadu_ps(role + j), _mm256_loadu_ps(identity + j));
        _mm256_storeu_ps(out + j, tanh8(_mm256_add_ps(emb, _mm256_loadu_ps(out + j))));
    }
    for (; j < width; ++j)
        out[j] = tanhf((role[j] + identity[j]) + out[j]);
    return 1;
}

static uint64_t word(const unsigned char *record)
{
    uint64_t value;
    memcpy(&value, record, sizeof(value));
    return value;
}

static int embedding_slot(const unsigned char *record, size_t length)
{
    uint64_t a = 0, b = 0, c = 0;
    size_t i = 0;
    for (; i + 24 <= length; i += 24) {
        a = _mm_crc32_u64(a, word(record + i));
        b = _mm_crc32_u64(b, word(record + i + 8));
        c = _mm_crc32_u64(c, word(record + i + 16));
    }
    for (; i + 8 <= length; i += 8)
        a = _mm_crc32_u64(a, word(record + i));
    if (i < length) {
        uint32_t tail;
        memcpy(&tail, record + i, sizeof(tail));
        a = _mm_crc32_u32((uint32_t)a, tail);
    }
    uint64_t hash = _mm_crc32_u64(a, (b << 32) | c);
    return hash & (EMBEDDING_SLOTS - 1);
}

static int embed(Actor *actor, const float *const *weights, const unsigned char *record, float *out)
{
    if (!actor->cache_embeddings)
        return embed_uncached(actor, weights, record, out);
    int slot = embedding_slot(record, actor->record_bytes);
    unsigned char *key = actor->embedding_keys + slot * actor->record_bytes;
    float *value = actor->embedding_values + (size_t)slot * actor->width;
    size_t width_bytes = actor->width * sizeof(float);
    if (actor->cached[slot] && memcmp(key, record, actor->record_bytes) == 0) {
        memcpy(out, value, width_bytes);
        return 1;
    }
    if (!embed_uncached(actor, weights, record, out))
        return 0;
    memcpy(key, record, actor->record_bytes);
    memcpy(value, out, width_bytes);
    actor->cached[slot] = 1;
    return 1;
}

static int pooled(Actor *actor, const float *const *weights, const unsigned char *record,
                  int count, float *out, float *child, float *sum)
{
    if (!embed(actor, weights, record, out))
        return 0;
    if (count == 1)
        return 1;
    int width = actor->width;
    memset(sum, 0, width * sizeof(float));
    for (int i = 1; i < count; ++i) {
        if (!embed(actor, weights, record + i * actor->record_bytes, child))
            return 0;
        for (int j = 0; j < width; ++j)
            sum[j] += child[j];
    }
    float scale = 1.0f / (count - 1);
    for (int j = 0; j < width; ++j)
        out[j] += sum[j] * scale;
    return 1;
}

static void layer_norm(const float *input, int rows, int width, const float *scale,
                       const float *bias, float *out)
{
    for (int i = 0; i < rows; ++i) {
        __m256 accumulator = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= width; j += 8)
            accumulator = _mm256_add_ps(accumulator, _mm256_loadu_ps(input + j));
        float mean = horizontal_sum(accumulator);
        for (; j < width; ++j)
            mean += input[j];
        mean /= width;
        const __m256 center = _mm256_set1_ps(mean);
        accumulator = _mm256_setzero_ps();
        for (j = 0; j + 8 <= width; j += 8) {
            __m256 centered = _mm256_sub_ps(_mm256_loadu_ps(input + j), center);
            _mm256_storeu_ps(out + j, centered);
            accumulator = _mm256_fmadd_ps(centered, centered, accumulator);
        }
        float variance = horizontal_sum(accumulator);
        for (; j < width; ++j) {
            float centered = input[j] - mean;
            out[j] = centered;
            variance += centered * centered;
        }
        float inv = 1.0f / sqrtf(variance / width + 1e-5f);
        for (j = 0; j < width; ++j)
            out[j] = (out[j] * inv) * scale[j] + bias[j];
        input += width;
        out += width;
    }
}

#ifdef SCHEMA13_TOKEN_PANELS
__attribute__((target("avx512f,avx512dq")))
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

/* Each value has one 32-float head. Keep k accumulation in OpenBLAS order. */
__attribute__((target("avx512f"),always_inline))
static inline void attention_values_block(int n, int length, const float *scores, const float *values, float *out)
{
    __m512 left[10], right[10];
    for (int i = 0; i < n; ++i) left[i] = right[i] = _mm512_setzero_ps();
    for (int k = 0; k < length; ++k) {
        const float *item = values + k * 768;
        __m512 a = _mm512_loadu_ps(item), b = _mm512_loadu_ps(item + 16);
#pragma GCC unroll 10
        for (int i = 0; i < n; ++i) {
            __m512 weight = _mm512_set1_ps(scores[i * length + k]);
            left[i] = _mm512_fmadd_ps(weight, a, left[i]);
            right[i] = _mm512_fmadd_ps(weight, b, right[i]);
        }
    }
    for (int i = 0; i < n; ++i) {
        _mm512_storeu_ps(out + i * 256, left[i]);
        _mm512_storeu_ps(out + i * 256 + 16, right[i]);
    }
}

__attribute__((target("avx512f")))
static void attention_values(int length, const float *scores, const float *values, float *out)
{
    int remaining = length;
    while (remaining > 0) {
        int n = remaining >= 20 ? 10 : remaining > 10 ? (remaining + 1) / 2 : remaining;
#define PROJECT(N) case N: attention_values_block(N, length, scores, values, out); break
        switch (n) {
            PROJECT(1); PROJECT(2); PROJECT(3); PROJECT(4); PROJECT(5);
            PROJECT(6); PROJECT(7); PROJECT(8); PROJECT(9); PROJECT(10);
        }
#undef PROJECT
        scores += n * length;
        out += n * 256;
        remaining -= n;
    }
}

/* With 16-23 tokens the generic softmax has two complete AVX2 chunks.
   Use one AVX-512 polynomial evaluation, fold the same pairs of lanes
   before the horizontal reduction, and keep CRT expf on the tail. */
__attribute__((target("avx512f,avx512dq")))
static void softmax16(float *scores, int length)
{
    __mmask16 tail = (1u << (length - 16)) - 1;
    for (int row = 0; row < length; ++row) {
        float *score = scores + row * length;
        __m512 v = _mm512_loadu_ps(score);
        __m512 rest = _mm512_mask_loadu_ps(v, tail, score + 16);
        float maximum = _mm512_reduce_max_ps(_mm512_max_ps(v, rest));
        v = exp_nonpositive16(_mm512_sub_ps(v, _mm512_set1_ps(maximum)));
        __m256 pairs = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
        float total = horizontal_sum(pairs);
        for (int j = 16; j < length; ++j) {
            score[j] = tail_exp(score[j] - maximum);
            total += score[j];
        }
        float inv = 1.0f / total;
        _mm512_storeu_ps(score, _mm512_mul_ps(v, _mm512_set1_ps(inv)));
        for (int j = 16; j < length; ++j)
            score[j] *= inv;
    }
}
#endif

static void attention(const Actor *actor, int length, const float *qkv, float *out,
                      float *scores)
{
    int width = actor->width, size = width / actor->heads, stride = 3 * width;
    float scale = 1.0f / sqrtf((float)size);
    for (int h = 0; h < width; h += size) {
        const float *q = qkv + h, *k = q + width, *v = k + width;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, length, length, size,
                    scale, q, stride, k, stride, 0.0f, scores, length);
#ifdef SCHEMA13_TOKEN_PANELS
        if (length >= 16 && length < 24)
            softmax16(scores, length);
        else
#endif
        for (int row = 0; row < length; ++row) {
            float *score = scores + (size_t)row * length;
            __m256 maxima = _mm256_set1_ps(score[0]);
            int j = 0;
            for (; j + 8 <= length; j += 8)
                maxima = _mm256_max_ps(maxima, _mm256_loadu_ps(score + j));
            __m128 all = _mm_max_ps(_mm256_castps256_ps128(maxima), _mm256_extractf128_ps(maxima, 1));
            all = _mm_max_ps(all, _mm_movehl_ps(all, all));
            float maximum = _mm_cvtss_f32(_mm_max_ss(all, _mm_shuffle_ps(all, all, _MM_SHUFFLE(1, 1, 1, 1))));
            for (; j < length; ++j)
                if (score[j] > maximum)
                    maximum = score[j];
            __m256 accumulator = _mm256_setzero_ps(), center = _mm256_set1_ps(maximum);
            for (j = 0; j + 8 <= length; j += 8) {
                __m256 values = exp_nonpositive(_mm256_sub_ps(_mm256_loadu_ps(score + j), center));
                _mm256_storeu_ps(score + j, values);
                accumulator = _mm256_add_ps(accumulator, values);
            }
            float total = horizontal_sum(accumulator);
            for (; j < length; ++j) {
                score[j] = tail_exp(score[j] - maximum);
                total += score[j];
            }
            float inv = 1.0f / total;
            for (j = 0; j < length; ++j)
                score[j] *= inv;
        }
#ifdef SCHEMA13_TOKEN_PANELS
        if (width == 256 && size == 32 && length <= 64) {
            attention_values(length, scores, v, out + h);
            continue;
        }
#endif
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, length, size, length,
                    1.0f, scores, length, v, stride, 0.0f, out + h, width);
    }
}

static float dot(const float *a, const float *b, int length)
{
    __m256 accumulator = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= length; i += 8)
        accumulator = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), accumulator);
    float sum = horizontal_sum(accumulator);
    for (; i < length; ++i)
        sum += a[i] * b[i];
    return sum;
}

static void board_pool(const float *tokens, int length, int width,
                       const float *query, float *out)
{
    float total = 0.0f;
    memset(out, 0, width * sizeof(float));
    for (int i = 0; i < length; ++i) {
        float gate = expf(tanhf(dot(tokens, query, width)));
        total += gate;
        for (int j = 0; j < width; ++j)
            out[j] += gate * tokens[j];
        tokens += width;
    }
    for (int j = 0; j < width; ++j)
        out[j] /= total;
}

#ifdef SCHEMA13_TOKEN_PANELS
/* The first projection only depends on the token itself. Cache normalized
   inputs by exact bytes and recompute every later projection in context. */
static void first_projection(Actor *actor, int rows, const float *norm, const float *matrix,
                             float *out, float *scratch)
{
    enum { W = 256, LIMIT = 256 };
    if (!actor->first && rows <= LIMIT)
        actor->first = _aligned_malloc(FIRST_LAYER_SLOTS * 4 * W * sizeof(float), 64);
    if (!actor->first || rows > LIMIT) {
        transformer_matmul(actor, 0, QKV, rows, W * 3, W, norm, matrix, 0, out);
        return;
    }
    /* Hash only a prefix for placement. A full bitwise comparison is
       required before any hit. Publish misses after reading every hit. */
    int index[LIMIT], slots[LIMIT], count = 0;
    for (int i = 0; i < rows; ++i) {
        const float *x = norm + i * W;
        int slot = embedding_slot((const unsigned char *)x, 24) & (FIRST_LAYER_SLOTS - 1);
        const float *record = actor->first + slot * (4 * W);
        if (actor->first_present[slot] && memcmp(x, record, W * sizeof(float)) == 0) {
            memcpy(out + i * (3 * W), record + W, 3 * W * sizeof(float));
        } else {
            index[count] = i;
            slots[count] = slot;
            memcpy(scratch + count * W, x, W * sizeof(float));
            ++count;
        }
    }
    if (!count)
        return;
    /* The packed token path does not need the OpenBLAS input buffer.
       Reuse it for compact projection output, then scatter to row order. */
    float *projected = actor->packed_input;
    transformer_matmul(actor, 0, QKV, count, 3 * W, W, scratch, matrix, 0, projected);
    for (int j = 0; j < count; ++j) {
        int slot = slots[j];
        float *record = actor->first + slot * (4 * W);
        memcpy(record, scratch + j * W, W * sizeof(float));
        memcpy(record + W, projected + j * (3 * W), 3 * W * sizeof(float));
        memcpy(out + index[j] * (3 * W), projected + j * (3 * W), 3 * W * sizeof(float));
        actor->first_present[slot] = 1;
    }
}
#endif

API int schema10_forward(Actor *actor, const float *const *weights, const Row *rows, int batch,
                         float *logits, int stride, float *values, float *macro, int cache_embeddings)
{
#ifdef SCHEMA11
    if (batch < 1 || batch > MAX_BATCH)
        return 1;
#endif
    actor->cache_embeddings = cache_embeddings;
    Board boards[MAX_BATCH];
    int total_tokens = 0, max_tokens = 0, max_choices = 0, policy_counts[2] = {0, 0};
    int width = actor->width, policy = width / 2;
    for (int i = 0; i < batch; ++i) {
        if (!parse_board(actor, rows + i, boards + i, total_tokens))
            return 1;
        total_tokens += boards[i].length;
        if (boards[i].length > max_tokens)
            max_tokens = boards[i].length;
        if (rows[i].choice_count > max_choices)
            max_choices = rows[i].choice_count;
#ifdef SCHEMA13
        if (rows[i].choice_count > INT_MAX - policy_counts[0] - policy_counts[1])
            return 1;
#endif
        policy_counts[boards[i].domain] += rows[i].choice_count;
    }

    size_t token_floats = (size_t)total_tokens * width;
#ifdef PREPACK_SGEMM
    size_t input_floats = 2 * token_floats;
#ifdef SCHEMA13_TOKEN_PANELS
    if (width == 256 && cache_embeddings)
        input_floats = 3 * token_floats;
#endif
    if (actor->packed && input_floats > actor->input_capacity) {
        float *input = _aligned_realloc(actor->packed_input, 4 * token_floats * sizeof(float), 64);
        if (!input)
            return 2;
        actor->packed_input = input;
        actor->input_capacity = 4 * token_floats;
    }
#endif
    size_t batch_floats = (size_t)batch * width;
    size_t attention_floats = (size_t)max_tokens * max_tokens;
    size_t choices = (size_t)policy_counts[0] + policy_counts[1];
    size_t needed = 7 * token_floats + attention_floats + 3 * batch_floats +
                    2 * (size_t)width + choices * (4 * (size_t)width + policy);
#ifdef SCHEMA11
    needed += width;
#endif
    if (needed > actor->capacity) {
        float *arena = realloc(actor->arena, 2 * needed * sizeof(float));
        if (!arena)
            return 2;
        actor->arena = arena;
        actor->capacity = 2 * needed;
    }
    float *tokens = actor->arena;
    float *norm = tokens + token_floats;
    float *qkv = norm + token_floats;
    float *hidden = qkv + 3 * token_floats;
    float *scores = hidden + 2 * token_floats;
    float *board_sum = scores + attention_floats;
    float *history_sum = board_sum + batch_floats;
    float *context = history_sum + batch_floats;
    float *child = context + batch_floats;
    float *sum = child + width;
    float *features = sum + width;
#ifdef SCHEMA11
    float *secondary = features;
    features += width;
#endif
#ifdef SCHEMA13
    int error = prepare_decks(actor, boards, rows, batch, choices);
    if (error)
        return error;
#endif
    float *policy_hidden = features + choices * 4 * width;

    for (int i = 0; i < batch; ++i) {
        const Board *board = boards + i;
#ifdef SCHEMA11
#ifdef SCHEMA13
        actor->extra.capture = actor->extra.deck_start[i + 1] > actor->extra.deck_start[i];
        actor->extra.cursor = actor->extra.deck_start[i];
#endif
        if (!schema11_board(actor, weights, board, tokens + (size_t)board->first_token * width,
                            child, sum, secondary))
            return 1;
#else
        const unsigned char *record = board->records;
        for (int j = 0; j < board->length; ++j) {
            int count = u16(board->groups + 2 * j);
            if (!pooled(actor, weights, record, count,
                        tokens + ((size_t)board->first_token + j) * width, child, sum))
                return 1;
            record += count * actor->record_bytes;
        }
#endif
        float *history = history_sum + (size_t)i * width;
        memset(history, 0, width * sizeof(float));
        for (int j = 0; j < board->history_length; ++j) {
            if (!embed(actor, weights, board->history + j * actor->record_bytes, child))
                return 1;
            for (int k = 0; k < width; ++k)
                history[k] += child[k];
        }
        if (board->history_length)
            for (int k = 0; k < width; ++k)
                history[k] /= board->history_length;
    }

    const float *const *layer = weights + FIRST_LAYER;
#ifdef SCHEMA13_TOKEN_MEMO
    TokenEntry *pending = NULL;
    if (batch == 1 && boards->domain && actor->cache_embeddings && actor->packed &&
        width == TOKEN_WIDTH && total_tokens > 0 && total_tokens <= TOKEN_LIMIT &&
        recall_tokens(&actor->memo, tokens, total_tokens, norm, &pending)) {
        layer += actor->layers * LAYER_WEIGHTS;
        goto transformer_ready;
    }
#endif
    for (int i = 0; i < actor->layers; ++i, layer += LAYER_WEIGHTS) {
        layer_norm(tokens, total_tokens, width, layer[ATTENTION_SCALE], layer[ATTENTION_BIAS], norm);
#ifdef SCHEMA13_TOKEN_PANELS
        if (!i && actor->cache_embeddings && actor->packed && width == 256)
            first_projection(actor, total_tokens, norm, layer[QKV], qkv, hidden);
        else
#endif
        transformer_matmul(actor, i, QKV, total_tokens, 3 * width, width, norm, layer[QKV], 0.0f, qkv);
        for (int b = 0; b < batch; ++b) {
            size_t start = (size_t)boards[b].first_token * width;
            attention(actor, boards[b].length, qkv + 3 * start, norm + start, scores);
        }
        transformer_matmul(actor, i, OUT, total_tokens, width, width, norm, layer[OUT], 1.0f, tokens);
        layer_norm(tokens, total_tokens, width, layer[MLP_SCALE], layer[MLP_BIAS], norm);
        transformer_matmul(actor, i, UP, total_tokens, 2 * width, width, norm, layer[UP], 0.0f, hidden);
        for (size_t j = 0; j < 2 * token_floats; ++j)
            if (hidden[j] < 0.0f)
                hidden[j] = 0.0f;
        transformer_matmul(actor, i, DOWN, total_tokens, width, 2 * width, hidden, layer[DOWN], 1.0f, tokens);
    }
    layer_norm(tokens, total_tokens, width, weights[FINAL_SCALE], weights[FINAL_BIAS], norm);
#ifdef SCHEMA13_TOKEN_MEMO
    store_tokens(pending, total_tokens, norm);
transformer_ready:
#endif
    for (int b = 0; b < batch; ++b)
        board_pool(norm + (size_t)boards[b].first_token * width, boards[b].length, width,
                   weights[QUERY], board_sum + (size_t)b * width);
    matmul(batch, width, width, board_sum, weights[STATE], 0.0f, context);
    matmul(batch, width, width, history_sum, weights[PAST], 1.0f, context);
#ifdef SCHEMA13
    context_skip(actor, layer, context, board_sum, batch);
#else
    for (size_t i = 0; i < batch_floats; ++i)
        context[i] = tanhf(context[i]);
#endif

    int first[2] = {0, policy_counts[0]};
    int row_start[MAX_BATCH];
    for (int b = 0; b < batch; ++b) {
        const Row *row = rows + b;
        const Board *board = boards + b;
        const float *ctx = context + (size_t)b * width;
        macro[b] = dot(ctx, weights[VALUE], width) + weights[VALUE_BIAS][0];
        values[b] = board->domain ?
            dot(ctx, weights[VALUE] + width, width) + weights[VALUE_BIAS][1] : macro[b];
        row_start[b] = first[board->domain];
        for (int j = 0; j < row->choice_count; ++j) {
            const unsigned char *doc = row->choices[j];
            size_t bytes = row->choice_bytes[j];
            if (bytes < ADDRESS_BYTES + actor->record_bytes ||
                (bytes - ADDRESS_BYTES) % actor->record_bytes != 0)
                return 1;
            float *dst = features + (size_t)first[board->domain]++ * 4 * width;
            int count = (int)((bytes - ADDRESS_BYTES) / actor->record_bytes);
            if (!pooled(actor, weights, doc + ADDRESS_BYTES, count, dst, child, sum))
                return 1;
            for (int ref = 0; ref < 2; ++ref) {
                int link = address(doc + 2 * ref);
                dst += width;
                if (link >= board->length || link < -1)
                    return 1;
                if (link >= 0)
                    memcpy(dst, norm + ((size_t)board->first_token + link) * width, width * sizeof(float));
                else
                    memset(dst, 0, width * sizeof(float));
            }
            memcpy(dst + width, ctx, width * sizeof(float));
        }
    }

#ifdef SCHEMA13
    deck_scores(actor, layer, rows, batch, row_start, features);
#endif
    for (int domain = 0, offset = 0; domain < 2; offset += policy_counts[domain], ++domain) {
        int count = policy_counts[domain];
        if (count == 0)
            continue;
#ifdef SCHEMA13_TOKEN_PANELS
        /* SKYLAKEX OpenBLAS 0.3.29 changes the FP32 reduction order at
           M*N*K >= 28*512*512. At 1024 x 128 this is 56 choices. Preserve
           exactly the kernel used when each observation is run alone. */
        if (__builtin_expect(width == 256 && count >= 56 && batch > 1, 0)) {
            for (int b = 0; b < batch; ++b) {
                if (boards[b].domain != domain)
                    continue;
                matmul(rows[b].choice_count, policy, 4 * width, features + (size_t)row_start[b] * 4 * width,
                       weights[POLICY_IN] + (size_t)domain * 4 * width * policy, 0.0f,
                       policy_hidden + (size_t)row_start[b] * policy);
            }
            continue;
        }
#endif
        matmul(count, policy, 4 * width, features + (size_t)offset * 4 * width,
               weights[POLICY_IN] + (size_t)domain * 4 * width * policy, 0.0f,
               policy_hidden + (size_t)offset * policy);
    }
    for (int b = 0; b < batch; ++b) {
        const Row *row = rows + b;
        int domain = boards[b].domain;
        const float *bias = weights[POLICY_BIAS] + (size_t)domain * policy;
        const float *out = weights[POLICY_OUT] + (size_t)domain * policy;
        float *dst = logits + (size_t)b * stride;
        for (int j = 0; j < row->choice_count; ++j) {
            const float *in = policy_hidden + ((size_t)row_start[b] + j) * policy;
            float score = 0.0f;
            for (int k = 0; k < policy; ++k) {
                float x = in[k] + bias[k];
                score += (x > 0.0f ? x : 0.0f) * out[k];
            }
#ifdef SCHEMA13
            float base = score + weights[POLICY_OFFSET][domain];
            dst[j] = row->prior[j] > PADDING ? row->prior[j] + (base + actor->extra.deltas[row_start[b] + j])
                                             : row->prior[j];
#else
            dst[j] = row->prior[j] > PADDING ? row->prior[j] + (score + weights[POLICY_OFFSET][domain])
                                             : row->prior[j];
#endif
        }
        for (int j = row->choice_count; j < max_choices; ++j)
            dst[j] = PADDING;
    }
    return 0;
}
