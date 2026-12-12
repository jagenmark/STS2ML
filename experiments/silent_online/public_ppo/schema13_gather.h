/* Validated Schema 13 minibatch layout and expansion. See sparse_gather.py. */
typedef struct {
    const char **boards;
    const size_t *sizes;
    const char **actions;
    const size_t *lengths;
    const int64_t *offsets;
    const float *priors;
    size_t rows, choices;
} Batch;

typedef struct {
    int64_t combat, groups, history, fields, choices, action_fields, phase;
} Counts;

static uint16_t u16(const char *p) {
    uint16_t v;
    memcpy(&v,p,2);
    return v;
}

static uint32_t u32(const char *p) {
    uint32_t v;
    memcpy(&v,p,4);
    return v;
}

API int batch_counts(const Batch *batch, Counts *counts) {
    if (batch->offsets[0] || batch->offsets[batch->rows] != (int64_t)batch->choices) return 1;
    for (size_t r = 0; r < batch->rows; ++r) {
        const char *x = batch->boards[r];
        size_t size = batch->sizes[r];
        if (size < 5 || (uint8_t)x[0] > 1) return 2;
        uint16_t groups = u16(x + 1), history = u16(x + 3);
        size_t header = 5 + groups * 2;
        if (!groups || size < header + 8) return 3;
        size_t n = u32(x + header), hbytes = u32(x + header + 4);
        size_t expected = history;
        for (size_t k = 5; k < header; k += 2) {
            uint16_t count = u16(x + k);
            if (!count) return 4;
            expected += count;
        }
        if (n != expected || hbytes < history * (2u * BLOCKS) || (!history && hbytes)
            || header + 8 + n * 4 + hbytes + (n-history) * (2u * BLOCKS) > size)
            return 5;
        int64_t first = batch->offsets[r], stop = batch->offsets[r+1];
        if (stop <= first || stop > (int64_t)batch->choices) return 6;
        int64_t candidates = 0;
        for (int64_t k = first; k < stop; ++k) {
            size_t bytes = batch->lengths[k];
            if (bytes < RECORD_BYTES + 4 || (bytes - 4) % RECORD_BYTES) return 7;
            candidates += (bytes - 4) / RECORD_BYTES;
        }
        counts[r] = (Counts){x[0],groups,history,n-history,stop-first,candidates,
                             u16(x + header + 8 + history * 4)};
    }
    return 0;
}

static void pair_ids(int64_t *dest, const char *src, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        *dest++ = u16(src);
        *dest++ = u16(src + 2);
        src += 4;
    }
}

/* All sizes, destinations and offsets are supplied by the owning batch.
   Fields are expanded separately into their final pinned destinations. */
API int batch_layout(const Batch *batch, const int64_t *indices, const Counts *counts, size_t rows,
                     size_t groups, size_t past, size_t choices, size_t records, size_t commands,
                     size_t tokens, size_t candidates, void **out) {
    int64_t *ids = out[0], *offset = out[2], *board = out[3], *history = out[5], *actions = out[8],
            *action_offset = out[10], *refs = out[11], *candidate = out[12];
    uint8_t *board_mask = out[4], *history_mask = out[7], *valid = out[13], *domain = out[14];
    float *prior = out[15];
    size_t a = 0, c = 0, b = 0, g = 0;
    offset[0] = action_offset[0] = 0;
    for (size_t i = 0; i < rows; ++i) {
        size_t r = (size_t)indices[i];
        if (r >= batch->rows) return 1;
        const Counts *n = counts + r;
        if ((size_t)n->groups > groups || (size_t)n->history > past || (size_t)n->choices > choices
            || b + n->fields > records || a + n->choices > commands
            || g + n->groups > tokens || c + n->action_fields > candidates) return 2;
        const char *x = batch->boards[r];
        const char *id = x + 13 + n->groups * 2;
        pair_ids(&history[i * past * 2], id, n->history);
        memset(&history_mask[i * past], 1, n->history);
        pair_ids(&ids[b * 2], id + n->history * 4, n->fields);
        domain[i] = (uint8_t)n->combat;
        memset(&board_mask[i * groups], 1, n->groups);
        for (int k = 0; k < n->groups; ++k) {
            board[i * groups + k] = g;
            b += u16(x + 5 + k * 2);
            offset[++g] = b;
        }
        for (int64_t k = 0; k < n->choices; ++k) {
            size_t j = batch->offsets[r] + k;
            const char *act = batch->actions[j];
            size_t slot = i * choices + k;
            candidate[slot] = a;
            prior[slot] = batch->priors[j];
            valid[slot] = prior[slot] > -1e6f;
            refs[a * 3] = i;
            refs[a * 3 + 1] = (int16_t)u16(act);
            refs[a * 3 + 2] = (int16_t)u16(act + 2);
            size_t count = (batch->lengths[j] - 4) / RECORD_BYTES;
            for (size_t t = 0; t < count; ++t)
                pair_ids(&actions[(c+t)*2], act + 4 + t * RECORD_BYTES, 1);
            c += count;
            action_offset[++a] = c;
        }
    }
    return a != commands || c != candidates || b != records || g != tokens;
}

API int batch_fields(const Batch *batch, const int64_t *indices, const Counts *counts,
                     size_t rows, size_t plane, size_t past, char *out, size_t capacity) {
    for (size_t i = 0; i < rows; ++i) {
        size_t r = (size_t)indices[i];
        if (r >= batch->rows) return 1;
        const Counts *n = counts + r;
        const char *x = batch->boards[r];
        size_t header = 5 + n->groups * 2;
        size_t hbytes = u32(x + header + 4);
        size_t start = header + 8 + (n->history + n->fields) * 4;
        size_t width;
        if (plane == 1) {
            width = (size_t)n->fields * BLOCKS * 64;
            if (width > capacity || expand(x + start + hbytes, batch->sizes[r] - start - hbytes,
                                           out, n->fields)) return 2;
        } else if (plane == 6) {
            width = past * BLOCKS * 64;
            if (width > capacity || (size_t)n->history > past || expand(x + start, hbytes, out, n->history)) return 3;
            size_t bytes = n->history * BLOCKS * 64;
            memset(out + bytes, 0, width - bytes);
        } else if (plane == 9) {
            width = (size_t)n->action_fields * BLOCKS * 64;
            if (width > capacity) return 4;
            char *dest = out;
            for (int64_t k = batch->offsets[r]; k < batch->offsets[r+1]; ++k) {
                for (size_t pos = 4; pos < batch->lengths[k]; pos += RECORD_BYTES) {
                    memcpy(dest, batch->actions[k] + pos + 4, RECORD_BYTES - 4);
                    dest += RECORD_BYTES - 4;
                }
            }
        } else return 5;
        capacity -= width;
        out += width;
    }
    return capacity ? 6 : 0;
}
