/* Lossless Schema 13 board transport. FP32 words stay opaque, including -0. */
#include <stdint.h>
#include <string.h>
#include <immintrin.h>

#define API __declspec(dllexport)
#define BLOCKS 18
#define RECORD_BYTES (4 + 64 * BLOCKS)

static size_t pack_fields(const char *records, size_t count, char *out) {
    char *masks = out;
    char *values = out + count * BLOCKS * 2;
    for (size_t r = 0; r < count; ++r, records += RECORD_BYTES) {
        for (int i = 0; i < BLOCKS; ++i) {
            __m512i v = _mm512_loadu_si512(records + 4 + 64 * i);
            uint16_t mask = _mm512_test_epi32_mask(v, v);
            memcpy(masks, &mask, 2);
            masks += 2;
            _mm512_mask_compressstoreu_epi32(values, mask, v);
            values += __builtin_popcount(mask) * 4;
        }
    }
    return (size_t)(values - out);
}

/* Header, size of both record banks, all IDs, then history and board fields. */
API size_t pack_board(const char *src, size_t n, char *out, size_t capacity) {
    if (n < 5 || n > UINT32_MAX || (uint8_t)src[0] > 1) return 0;
    uint16_t groups, history;
    memcpy(&groups, src + 1, 2);
    memcpy(&history, src + 3, 2);
    size_t header = 5 + 2 * (size_t)groups;
    if (header > n || (n - header) % RECORD_BYTES) return 0;
    uint32_t count = (uint32_t)((n - header) / RECORD_BYTES);
    if (history >= count || capacity < n + count * (BLOCKS * 2ull) + 8) return 0;
    uint64_t expected = history;
    for (size_t i = 5; i < header; i += 2) {
        uint16_t group;
        memcpy(&group, src + i, 2);
        if (!group) return 0;
        expected += group;
    }
    if (expected != count) return 0;
    memcpy(out, src, header);
    memcpy(out + header, &count, 4);
    char *ids = out + header + 8;
    src += header;
    for (size_t i = 0; i < count; ++i) memcpy(ids + 4*i, src + RECORD_BYTES*i, 4);
    char *fields = ids + 4 * (size_t)count;
    uint32_t hbytes = (uint32_t)pack_fields(src, history, fields);
    memcpy(out + header + 4, &hbytes, 4);
    fields += hbytes;
    fields += pack_fields(src + RECORD_BYTES * (size_t)history, count - history, fields);
    return (size_t)(fields - out);
}

static int expand(const char *src, size_t size, char *out, size_t count) {
    if (count > size / (2 * BLOCKS)) return -1;
    const char *end = src + size;
    const char *values = src + count * BLOCKS * 2;
    const char *limit = values;
    while (src < limit) {
        uint16_t mask;
        memcpy(&mask, src, 2);
        src += 2;
        size_t used = __builtin_popcount(mask) * 4;
        if (used > (size_t)(end - values)) return -1;
        _mm512_storeu_si512(out, _mm512_maskz_expandloadu_epi32(mask, values));
        values += used;
        out += 64;
    }
    return values == end ? 0 : -1;
}

/* The pointers and sizes are produced by the caller, never read from a shard. */
API int expand_fields(const char **src, const size_t *sizes, const size_t *counts,
                      size_t parts, char *out, size_t capacity) {
    for (size_t i = 0; i < parts; ++i) {
        if (counts[i] > capacity / (BLOCKS * 64)) return -1;
        if (expand(src[i], sizes[i], out, counts[i])) return -1;
        size_t written = counts[i] * BLOCKS * 64;
        out += written;
        capacity -= written;
    }
    return capacity ? -1 : 0;
}

#include "schema13_gather.h"
