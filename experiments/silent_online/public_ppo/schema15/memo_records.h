// Queue-local FP32 record and static-prior projection memoization.
// Only read an entry on exact input equality (hash selects a slot only).
// Each Scorer/ScoreQueue is bound to one immutable Actor export and destroyed
// before weights change, so no weight-version lookup or shared mutable state exists.
struct ProjectionMemo {
    static constexpr int MaxTags = 16;
    static constexpr int Slots = 2048, PriorSlots = 512;

    struct alignas(64) Value {
        float data[D];
    };
    struct Key {
        uint16_t layout = 0;
        Byte mask = 0, count = 0;
        int tags = 0; // Valid records always have tags >= 1 (checked by valid()).
        Byte payload[MaxTags * sizeof(int) + 40 * (sizeof(float) + 1)];

        int bytes() const { return tags * int(sizeof(int)) + 5 * int(count); }

        bool same(const Key &other) const {
            return tags == other.tags && layout == other.layout && mask == other.mask &&
                   count == other.count && !std::memcmp(payload, other.payload, size_t(bytes()));
        }

        void assign(const Key &other) {
            layout = other.layout;
            mask = other.mask;
            count = other.count;
            tags = other.tags;
            std::memcpy(payload, other.payload, size_t(other.bytes()));
        }
    };
    struct Entry {
        Key key{};
        Value value;
    };
    struct Prior {
        bool ready = false;
        float key[128];
        Value value;
    };
    struct Miss { int row, slot; };

    // Treat sign bits as data. The hash only selects a slot. Every hit
    // compares the complete ordered input, including sparse present zeros.
    static uint32_t hash(uint32_t h, const Byte *p, int n) {
        for (; n >= 8; n -= 8, p += 8) {
            uint64_t word;
            std::memcpy(&word, p, 8);
            h = uint32_t(_mm_crc32_u64(h, word));
        }
        for (; n > 0; --n, ++p) h = _mm_crc32_u8(h, *p);
        return h;
    }

    static int make_key(const Input &r, int i, Key &k) {
        int begin = i ? r.nodes[i - 1].tag_end : 0;
        int tags = r.nodes[i].tag_end - begin;
        if (tags > MaxTags) return -1;
        k.tags = tags;
        k.layout = r.layout[i];
        k.mask = r.flags[i];
        int start = r.offset[i], length = r.offset[i + 1] - start;
        k.count = Byte(length);
        std::memcpy(k.payload, r.ids + begin, size_t(tags) * sizeof(int));
        if (length) {
            Byte *dest = k.payload + size_t(tags) * sizeof(int);
            std::memcpy(dest, r.ordinal + start, size_t(length));
            std::memcpy(dest + length, r.values + start, size_t(length) * sizeof(float));
        }
        auto seed = uint32_t(k.layout) | (uint32_t(k.mask) << 16) | (uint32_t(k.count) << 24);
        return int(hash(seed, k.payload, k.bytes()) & (Slots - 1));
    }

    static inline void copy_d_from_aligned(const float *src, float *dst) {
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) _mm512_storeu_ps(dst + 16 * m, _mm512_load_ps(src + 16 * m));
    }
    static inline void copy_d_to_aligned(const float *src, float *dst) {
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) _mm512_store_ps(dst + 16 * m, _mm512_loadu_ps(src + 16 * m));
    }

    // One writer, one queue. Scratch grows only to the largest valid request.
    std::vector<Entry> rows = std::vector<Entry>(Slots);
    std::vector<Prior> table = std::vector<Prior>(PriorSlots);
    std::vector<Miss> missing;
    std::vector<float> work;
    uint64_t records_seen = 0, records_hit = 0, priors_seen = 0, priors_hit = 0;

    void project_base(const Actor &a, const Input &r, float *base) {
        const float *bb = a.base_bias.data();
        __m512 bias_v[16];
#pragma GCC unroll 16
        for (int m = 0; m < 16; ++m) bias_v[m] = _mm512_load_ps(bb + 16 * m);

        Key key;
        records_seen += size_t(r.records);
        uint64_t hits = 0;
        for (int i = 0; i < r.records; ++i) {
            float *dst = base + size_t(i) * D;
            int k = make_key(r, i, key);
            if (k >= 0 && rows[k].key.same(key)) {
                copy_d_from_aligned(rows[k].value.data, dst);
                ++hits;
                continue;
            }
            project_record_one(a, r, i, bias_v, dst);
            if (k >= 0) {
                rows[k].key.assign(key);
                copy_d_to_aligned(dst, rows[k].value.data);
            }
        }
        records_hit += hits;
    }

    void project_priors(const Actor &a, const Input &r, float *base, float *tmp) {
        missing.clear();
        if (work.size() < size_t(r.priors) * D) work.resize(size_t(r.priors) * D);
        priors_seen += size_t(r.priors);
        for (int i = 0; i < r.priors; ++i) {
            const float *src = r.frozen + size_t(i) * 128;
            int k = int(hash(0, reinterpret_cast<const Byte *>(src), 128 * sizeof(float)) &
                        (PriorSlots - 1));
            auto &e = table[k];
            if (e.ready && !std::memcmp(e.key, src, 128 * sizeof(float))) {
                copy_d_from_aligned(e.value.data, work.data() + size_t(i) * D);
                continue;
            }
            std::copy_n(src, 128, tmp + missing.size() * 128);
            missing.push_back({i, k});
        }
        int count = int(missing.size());
        priors_hit += size_t(r.priors - count);
        if (count) {
            // These three spans consume 512*count floats. The ABI 1 arena
            // always reserves at least 512*records floats of temporary space.
            float *hidden = tmp + size_t(count) * 128;
            float *projected = hidden + size_t(count) * 128;
            project(a.prior1, count, tmp, hidden);
            gelu(hidden, count * 128);
            project(a.prior2, count, hidden, projected);
            for (int j = 0; j < count; ++j) {
                auto [i, k] = missing[j];
                auto &e = table[k];
                std::copy_n(r.frozen + size_t(i) * 128, 128, e.key);
                copy_d_to_aligned(projected + size_t(j) * D, e.value.data);
                copy_d_from_aligned(e.value.data, work.data() + size_t(i) * D);
                e.ready = true;
            }
        }
        for (int i = 0; i < r.records; ++i)
            if (r.nodes[i].prior >= 0) add(base + size_t(i) * D, work.data() + size_t(r.nodes[i].prior) * D, D);
    }

    void records(const Actor &a, const Input &r, float *base, float *tmp) {
        project_base(a, r, base);
        if (r.priors) project_priors(a, r, base, tmp);
        // All owner-dependent arithmetic still runs in full for every score.
        for (bool enemy : {true, false})
            for (int i = 0; i < r.records; i = r.nodes[i].end)
                if ((r.nodes[i].kind == Enemy) == enemy) fuse(a, r, i, base);
    }
};
