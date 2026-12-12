/* Share the transformer and packed inference ABI with the Schema 10 actor. */
#define SCHEMA11
#define MAX_BATCH 4
#define schema10_init schema11_init
#define schema10_blas_config schema11_blas_config
#define schema10_create schema11_create
#define schema10_destroy schema11_destroy
#define schema10_reset_embeddings schema11_reset_embeddings
#define schema10_forward schema11_forward
#include "schema10_actor.c"

#ifdef PREPACK_SGEMM
#ifdef SCHEMA13_TOKEN_PANELS
#include "schema13_token_panels.h"
#endif

/* These are the static LP64 OpenBLAS 0.3.29 kernel and packers used by row-major SGEMM.
   Row-major (tokens * weights) is evaluated as column-major (weights^T * tokens^T). */
extern int64_t sgemm_q;
extern int sgemm_itcopy(int64_t, int64_t, const float *, int64_t, float *);
extern int sgemm_oncopy(int64_t, int64_t, const float *, int64_t, float *);
extern int sgemm_kernel(int64_t, int64_t, int64_t, float, const float *, const float *, float *, int64_t);

static int depth_block(int left)
{
    if (left <= sgemm_q)
        return left;
    if (left >= 2 * sgemm_q)
        return (int)sgemm_q;
    return (left / 2 + 15) / 16 * 16;
}

API int schema11_pack_weights(Actor *actor, const float *const *weights)
{
    const int width = actor->width;
#ifdef SCHEMA13_SHARED_PANELS
    /* A mapped panel is read-only. Rebinding always packs into private memory. */
    detach_panels(&actor->panel_share, &actor->packed);
#endif
    if (!actor->packed)
        actor->packed = _aligned_malloc((size_t)actor->layers * 8 * width * width * sizeof(float), 64);
    if (!actor->packed)
        return 0;
    float *packed = actor->packed;
    const int columns[] = {3 * width, width, 2 * width, width};
    const int depth[] = {width, width, width, 2 * width};
    const float *const *layer = weights + FIRST_LAYER;
    for (int i = 0; i < actor->layers; ++i, layer += LAYER_WEIGHTS) {
        for (int j = 0; j < 4; ++j) {
            int cols = columns[j];
            for (int k = 0, block; k < depth[j]; k += block) {
                block = depth_block(depth[j] - k);
                const float *src = layer[j] + (size_t)k * cols;
#ifdef SCHEMA13_TOKEN_PANELS
                if (width == 256)
                    pack_token_weights(block, cols, src, packed, j == DOWN ? 128 : 32);
                else
#endif
                    sgemm_itcopy(block, cols, src, cols, packed);
                packed += (size_t)block * cols;
            }
        }
    }
#ifdef SCHEMA13_SHARED_PANELS
    share_panels(&actor->panel_share, &actor->packed,
                 (size_t)actor->layers * 8 * width * width * sizeof(float));
#endif
    return 1;
}

static void transformer_matmul(Actor *actor, int layer, int index, int rows, int cols, int inner,
                               const float *a, const float *b, float beta, float *out)
{
    if (!actor->packed) {
        matmul(rows, cols, inner, a, b, beta, out);
        return;
    }
    const int offsets[] = {0, 3, 4, 6};
    const float *packed = actor->packed + (size_t)(8 * layer + offsets[index]) * actor->width * actor->width;
#ifdef SCHEMA13_TOKEN_PANELS
    if (actor->width == 256) {
        for (int k = 0, block; k < inner; k += block) {
            block = depth_block(inner - k);
            if (index == DOWN)
                down_panel(rows, block, a + k, packed, out, k || beta != 0.0f);
            else
                token_gemm(rows, cols, block, a + k, inner, packed, out, k || beta != 0.0f);
            packed += (size_t)block * cols;
        }
        return;
    }
#endif
    if (beta == 0.0f)
        memset(out, 0, (size_t)rows * cols * sizeof(float));
    for (int k = 0, block; k < inner; k += block) {
        block = depth_block(inner - k);
        sgemm_oncopy(block, rows, a + k, inner, actor->packed_input);
        sgemm_kernel(cols, rows, block, 1.0f, packed, actor->packed_input, out, cols);
        packed += (size_t)block * cols;
    }
}
#endif

enum {
    DECK, DRAW, DISCARD, PLAYER, SUMMARY, ENEMY, EQUIPMENT, MACRO,
    INTENT, RELIC, HALLWAY_ODDS, ELITE_ODDS, EVENT_ODDS
};

API int schema11_max_batch(void)
{
    return MAX_BATCH;
}

API void schema11_pool_roles(Actor *actor, const int *roles)
{
    memcpy(actor->pool_roles, roles, sizeof(actor->pool_roles));
}

static void add_attention(const float *child, const float *query, int width, float scale,
                          float *sum, float *maximum, float *total)
{
    float score = dot(child, query, width) * scale;
    float next_max = fmaxf(score, *maximum);
    float rescale = tail_exp(*maximum - next_max);
    float gate = tail_exp(score - next_max);
    for (int k = 0; k < width; ++k)
        sum[k] = rescale * sum[k] + gate * child[k];
    *total = rescale * *total + gate;
    *maximum = next_max;
}

static int schema11_board(Actor *actor, const float *const *weights, const Board *board,
                          float *tokens, float *child, float *sum, float *secondary)
{
    const unsigned char *record = board->records;
    const int *roles = actor->pool_roles;
    int width = actor->width;
    float scale = 1.0f / sqrtf((float)width);
    size_t bytes = (size_t)width * sizeof(float);
    for (int j = 0; j < board->length; ++j) {
        int count = u16(board->groups + (size_t)2 * j);
        float *root = tokens + (size_t)j * width;
        int role = u16(record);
        if (role == roles[SUMMARY] || !embed(actor, weights, record, root))
            return 0;
        record += actor->record_bytes;
        if (count == 1)
            continue;

        int pool = role == roles[DECK] ? DECK : role == roles[DRAW] ? DRAW :
                   role == roles[DISCARD] ? DISCARD : role == roles[PLAYER] ? PLAYER : -1;
        int split = role == roles[ENEMY] || role == roles[EQUIPMENT] || role == roles[MACRO];
        const float *query = pool >= 0 ? weights[POOL_QUERY] + (size_t)pool * width : NULL;
        float *weighted = pool == PLAYER ? sum : secondary;
        memset(sum, 0, bytes);
        memset(secondary, 0, bytes);
        float maximum = -INFINITY, total = 0.0f;
        int sizes[2] = {0, 0};
        for (int i = 1; i < count; ++i, record += actor->record_bytes) {
            if (!embed(actor, weights, record, child))
                return 0;
#ifdef SCHEMA13
            if (actor->extra.capture && pool == DECK && u16(record) == actor->deck_roles[0])
                memcpy(actor->extra.decks + (size_t)actor->extra.cursor++ * width, child, bytes);
#endif
            if (query)
                add_attention(child, query, width, scale, weighted, &maximum, &total);
            if (pool == PLAYER)
                continue;
            int kind = u16(record);
            int second = split && ((role == roles[ENEMY] && kind != roles[INTENT]) ||
                (role == roles[EQUIPMENT] && kind != roles[RELIC]) ||
                (role == roles[MACRO] && kind != roles[HALLWAY_ODDS] &&
                 kind != roles[ELITE_ODDS] && kind != roles[EVENT_ODDS]));
            float *destination = second ? secondary : sum;
            ++sizes[second];
            for (int k = 0; k < width; ++k)
                destination[k] += child[k];
        }
        if (pool == PLAYER) {
            for (int k = 0; k < width; ++k)
                root[k] += sum[k] / total;
        } else {
            for (int k = 0; k < width; ++k) {
                if (sizes[0])
                    root[k] += sum[k] / sizes[0];
                if (sizes[1])
                    root[k] += secondary[k] / sizes[1];
            }
        }
        if (pool >= DECK && pool <= DISCARD) {
            if (++j >= board->length || u16(board->groups + (size_t)2 * j) != 1 ||
                u16(record) != roles[SUMMARY])
                return 0;
            float *summary = root + width;
            for (int k = 0; k < width; ++k)
                summary[k] = secondary[k] / total;
            record += actor->record_bytes;
        }
    }
    return 1;
}
