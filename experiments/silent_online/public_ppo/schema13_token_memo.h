/* Single-board FP32 transformer memo for sampled search only. Recompute the
   history, context and policy for every command in every sampled world.
   Each native workspace owns its storage. The CRC only selects a set. */
#define TOKEN_SET_COUNT 64
#define TOKEN_WAYS 4
#define TOKEN_LIMIT 40
#define TOKEN_WIDTH 256
typedef struct {
    int length;
    float *slot;
} TokenEntry;

typedef struct {
    TokenEntry entries[TOKEN_SET_COUNT][TOKEN_WAYS];
    unsigned char next[TOKEN_SET_COUNT];
    uint64_t probes, hits;
} TokenMemo;

static void reset_memo(TokenMemo *memo)
{
    for (int i = 0; i < TOKEN_SET_COUNT; ++i)
        for (int j = 0; j < TOKEN_WAYS; ++j)
            memo->entries[i][j].length = 0;
    memset(memo->next, 0, sizeof(memo->next));
    memo->probes = memo->hits = 0;
}

static void release_memo(TokenMemo *memo)
{
    for (int i = 0; i < TOKEN_SET_COUNT; ++i)
        for (int j = 0; j < TOKEN_WAYS; ++j)
            free(memo->entries[i][j].slot);
}

static inline int recall_tokens(TokenMemo *memo, const float *tokens, int length, float *norm,
                                TokenEntry **pending)
{
    ++memo->probes;
    uint64_t key = length;
    const size_t bytes = length * TOKEN_WIDTH * sizeof(float);
    for (int k = 0; k < length; ++k) {
        uint64_t chunk;
        memcpy(&chunk, tokens + k * TOKEN_WIDTH, sizeof(chunk));
        key = _mm_crc32_u64(key, chunk);
    }
    const unsigned set = (unsigned)key & (TOKEN_SET_COUNT - 1);
    TokenEntry *entries = memo->entries[set];
    for (int j = 0; j < TOKEN_WAYS; ++j) {
        if (entries[j].length == length && !memcmp(entries[j].slot, tokens, bytes)) {
            ++memo->hits;
            memcpy(norm, entries[j].slot + TOKEN_LIMIT * TOKEN_WIDTH, bytes);
            return 1;
        }
    }
    unsigned j = memo->next[set];
    TokenEntry *entry = &entries[j];
    if (!entry->slot)
        entry->slot = malloc(2 * TOKEN_LIMIT * TOKEN_WIDTH * sizeof(float));
    if (entry->slot) {
        entry->length = 0;
        memcpy(entry->slot, tokens, bytes);
        *pending = entry;
        memo->next[set] = (j + 1) % TOKEN_WAYS;
    }
    return 0;
}

static inline void store_tokens(TokenEntry *entry, int length, const float *norm)
{
    if (entry) {
        memcpy(entry->slot + TOKEN_LIMIT * TOKEN_WIDTH, norm, length * TOKEN_WIDTH * sizeof(float));
        entry->length = length;
    }
}
