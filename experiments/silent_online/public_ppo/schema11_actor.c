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
    float rescale = expf(*maximum - next_max);
    float gate = expf(score - next_max);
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
