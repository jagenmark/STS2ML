/* The record stride is supplied by the Schema 12 Python binding. */
#define schema11_init schema12_init
#define schema11_blas_config schema12_blas_config
#define schema11_create schema12_create
#define schema11_destroy schema12_destroy
#define schema11_reset_embeddings schema12_reset_embeddings
#define schema11_forward schema12_backbone_forward
#define schema11_max_batch schema12_max_batch
#define schema11_pool_roles schema12_pool_roles
#define schema11_pack_weights schema12_pack_weights
#include "schema11_actor.c"

#define VALUE_BINS 59
#define VALUE_MIN (-2.0f)
#define VALUE_MAX 14.0f
#define VALUE_STEP ((VALUE_MAX - VALUE_MIN) / VALUE_BINS)

API int schema12_value_bins(void)
{
    return VALUE_BINS;
}

API float schema12_value_max(void)
{
    return VALUE_MAX;
}

static float expected_value(const float *logits)
{
    float maximum = logits[0];
    for (int i = 1; i < VALUE_BINS; ++i)
        maximum = fmaxf(maximum, logits[i]);
    float mass = 0.0f, total = 0.0f;
    for (int i = 0; i < VALUE_BINS; ++i) {
        float probability = tail_exp(logits[i] - maximum);
        float center = VALUE_MIN + (i + 0.5f) * VALUE_STEP;
        mass += probability;
        total += probability * center;
    }
    return total / mass;
}

API int schema12_forward(Actor *actor, const float *const *weights, const Row *rows, int batch,
                         float *logits, int stride, float *values, float *macro, int cache_embeddings)
{
    int error = schema12_backbone_forward(actor, weights, rows, batch, logits, stride,
                                          values, macro, cache_embeddings);
    if (error)
        return error;

    int total_tokens = 0, max_tokens = 0;
    for (int i = 0; i < batch; ++i) {
        // parse_board already validated these headers in the shared forward.
        int length = u16((const unsigned char *)rows[i].board + 1);
        total_tokens += length;
        if (length > max_tokens)
            max_tokens = length;
    }
    // Shared forward lays out tokens/norm/qkv/MLP (7 token matrices),
    // attention scores, board pool, history pool, and then the contexts.
    int width = actor->width;
    const float *context = actor->arena + (size_t)7 * total_tokens * width +
                           (size_t)max_tokens * max_tokens + (size_t)2 * batch * width;
    float critic[MAX_BATCH * 2 * VALUE_BINS];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, batch, 2 * VALUE_BINS, width,
                1.0f, context, width, weights[VALUE], width, 0.0f, critic, 2 * VALUE_BINS);
    for (int i = 0; i < batch; ++i) {
        float *row = critic + i * 2 * VALUE_BINS;
        for (int j = 0; j < 2 * VALUE_BINS; ++j)
            row[j] += weights[VALUE_BIAS][j];
        macro[i] = expected_value(row);
        values[i] = rows[i].board[0] ? expected_value(row + VALUE_BINS) : macro[i];
    }
    return 0;
}
