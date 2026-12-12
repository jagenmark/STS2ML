/* Schema 13 retains the S12 arena prefix and HL-Gauss decoder. */
#include <limits.h>
#define SCHEMA13
#define schema12_init schema13_init
#define schema12_blas_config schema13_blas_config
#define schema12_create schema13_create
#define schema12_destroy schema13_destroy
#define schema12_reset_embeddings schema13_reset_embeddings
#define schema12_backbone_forward schema13_backbone_forward
#define schema12_max_batch schema13_max_batch
#define schema12_pool_roles schema13_pool_roles
#define schema12_pack_weights schema13_pack_weights
#define schema12_value_bins schema13_value_bins
#define schema12_value_max schema13_value_max
#define schema12_forward schema13_forward
#include "schema12_actor.c"

#ifdef SCHEMA13_SHARED_PANELS
API int schema13_panel_status(const Actor *actor)
{
    return actor->panel_share.status;
}
#endif

enum { RANK = 32, TILE = 32 };
enum { CTX_SKIP, DECK_Q, DECK_KV, DECK_OUT };

API int schema13_abi_version(void)
{
    return 0x000D0001;
}

API int schema13_deck_roles(Actor *actor, const int *ids, int count)
{
    if (!actor || !ids || (count != 6 && count != 8))
        return 0;
    for (int i = 0; i < count; ++i) {
        if (ids[i] <= 0 || ids[i] >= actor->roles)
            return 0;
        for (int j = 0; j < i; ++j)
            if (ids[i] == ids[j])
                return 0;
    }
    memset(actor->deck_roles, 0, sizeof(actor->deck_roles));
    memcpy(actor->deck_roles, ids, (size_t)count * sizeof(*ids));
    return 1;
}

static int prepare_decks(Actor *actor, const Board *boards, const Row *rows, int batch, size_t choices)
{
    int decks = 0, candidates = 0, max_deck = 0;
    if (!actor->deck_roles[0])
        return 1;
    for (int b = 0; b < batch; ++b) {
        const Board *board = boards + b;
        const unsigned char *record = board->records;
        int phase = u16(record), eligible = 0, legal = 0, count = 0;
        for (int i = 1; i < 8; ++i)
            eligible |= (phase == actor->deck_roles[i]);
        if (!board->domain && eligible) {
            for (int j = 0; j < rows[b].choice_count; ++j)
                legal += rows[b].prior[j] > PADDING;
            if (legal >= 2) {
                for (int g = 0; g < board->length; ++g) {
                    int n = u16(board->groups + 2 * g);
                    if (u16(record) == actor->pool_roles[DECK]) {
                        for (int i = 1; i < n; ++i) {
                            if (u16(record + i * actor->record_bytes) == actor->deck_roles[0]) {
                                if (count == INT_MAX - decks)
                                    return 1;
                                ++count;
                            }
                        }
                    }
                    record += n * actor->record_bytes;
                }
            }
        }
        decks += count;
        candidates += count ? legal : 0;
        actor->extra.deck_start[b + 1] = decks;
        actor->extra.choice_start[b + 1] = candidates;
        if (count > max_deck)
            max_deck = count;
    }

    // All counts are bounded by INT_MAX. Check products and sums before allocation.
    size_t sizes[] = {decks, candidates, decks, candidates, max_deck, choices};
    size_t strides[] = {actor->width, actor->width, 2 * RANK, RANK, TILE, 1};
    size_t offsets[6], total = 0;
    for (int i = 0; i < 6; ++i) {
        if (sizes[i] > (SIZE_MAX / sizeof(float) - total) / strides[i])
            return 2;
        offsets[i] = total;
        total += sizes[i] * strides[i];
    }
    if (total > actor->extra.capacity) {
        float *p = _aligned_realloc(actor->extra.buffer, total * sizeof(float), 64);
        if (!p)
            return 2;
        actor->extra.buffer = p;
        actor->extra.capacity = total;
    }
    float *p = actor->extra.buffer;
    actor->extra.decks = p + offsets[0];
    actor->extra.candidates = p + offsets[1];
    actor->extra.kv = p + offsets[2];
    actor->extra.q = p + offsets[3];
    actor->extra.attention = p + offsets[4];
    actor->extra.deltas = p + offsets[5];
    memset(actor->extra.deltas, 0, choices * sizeof(float));
    return 0;
}

static void normalize(const float *src, float *dst, int width)
{
    float sum = 0, var = 0;
    for (int j = 0; j < width; ++j)
        sum += src[j];
    float mean = sum / width;
    for (int j = 0; j < width; ++j) {
        dst[j] = src[j] - mean;
        var += dst[j] * dst[j];
    }
    float inv = 1.0f / sqrtf(var / width + 1e-5f);
    for (int j = 0; j < width; ++j)
        dst[j] *= inv;
}

static void context_skip(Actor *actor, const float *const *extra, float *z, float *scratch, int batch)
{
    int width = actor->width;
    for (int b = 0; b < batch; ++b)
        normalize(z + (size_t)b * width, scratch + (size_t)b * width, width);
    for (size_t i = 0; i < (size_t)batch * width; ++i)
        z[i] = tanhf(z[i]);
    matmul(batch, width, width, scratch, extra[CTX_SKIP], 1.0f, z);
}

static void deck_scores(Actor *actor, const float *const *extra, const Row *rows,
                        int batch, const int *row_start, const float *features)
{
    int decks = actor->extra.deck_start[batch], width = actor->width;
    if (!decks)
        return;
    for (int i = 0; i < decks; ++i) {
        float *row = actor->extra.decks + (size_t)i * width;
        normalize(row, row, width);
    }
    matmul(decks, 2 * RANK, width, actor->extra.decks, extra[DECK_KV], 0, actor->extra.kv);
    for (int b = 0; b < batch; ++b) {
        int i = actor->extra.choice_start[b];
        if (i == actor->extra.choice_start[b + 1])
            continue;
        for (int j = 0; j < rows[b].choice_count; ++j)
            if (rows[b].prior[j] > PADDING)
                normalize(features + (size_t)(row_start[b] + j) * 4 * width,
                          actor->extra.candidates + (size_t)i++ * width, width);
    }
    matmul(actor->extra.choice_start[batch], RANK, width, actor->extra.candidates,
           extra[DECK_Q], 0, actor->extra.q);
    const float scale = 1.0f / sqrtf(RANK);
    for (int b = 0; b < batch; ++b) {
        int d = actor->extra.deck_start[b + 1] - actor->extra.deck_start[b];
        const float *kv = actor->extra.kv + (size_t)actor->extra.deck_start[b] * 2 * RANK;
        int choice = 0;
        for (int i = actor->extra.choice_start[b]; i < actor->extra.choice_start[b + 1];) {
            int n = actor->extra.choice_start[b + 1] - i;
            if (n > TILE)
                n = TILE;
            float *p = actor->extra.attention;
            const float *q = actor->extra.q + (size_t)i * RANK;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, d, RANK,
                        scale, q, RANK, kv, 2 * RANK, 0, p, d);
            for (int t = 0; t < n; ++t) {
                float *row = p + (size_t)t * d, max = row[0], sum = 0;
                for (int j = 1; j < d; ++j)
                    max = fmaxf(max, row[j]);
                for (int j = 0; j < d; ++j)
                    sum += (row[j] = tail_exp(row[j] - max));
                for (int j = 0; j < d; ++j)
                    row[j] /= sum;
            }
            float mix[TILE * RANK];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, RANK, d,
                        1, p, d, kv + RANK, 2 * RANK, 0, mix, RANK);
            for (int t = 0; t < n; ++t) {
                while (!(rows[b].prior[choice] > PADDING))
                    ++choice;
                float delta = 0;
                for (int j = 0; j < RANK; ++j)
                    delta += (q[t * RANK + j] * mix[t * RANK + j]) * extra[DECK_OUT][j];
                actor->extra.deltas[row_start[b] + choice++] = delta * scale;
            }
            i += n;
        }
    }
}
