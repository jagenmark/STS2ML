// PERF-16 private build only. A worker switches arms under the GIL between
// complete generations. The data below belongs to one episode, never the switch.
static bool use_deck_cache = true;

Obj deck_cache_enabled(Obj, Obj flag) try {
    check(PyBool_Check(flag), "Expected a boolean");
    use_deck_cache = flag == Py_True;
    Py_RETURN_NONE;
} ENTRY_END

struct DeckCounts {
    unsigned long long csr_hits = 0, csr_stores = 0, parts_hits = 0, parts_stores = 0;
};
// Read once per collector generation, including lanes that have since reset.
static DeckCounts deck_totals;

struct DeckCache : DeckCounts {
    // At most one immutable board root. Retain the schema with it because the
    // unvalidated pack() entry point can also be called directly.
    Obj row = nullptr, specs = nullptr;
    std::vector<uint32_t> ends;
    std::vector<uint16_t> layouts;
    std::vector<uint8_t> masks, ordinals;
    std::vector<float> values;
    std::vector<Entry::Part> parts;
    std::vector<int32_t> tag_ids;

    DeckCache() = default;
    DeckCache(const DeckCache&) = delete;
    DeckCache& operator=(const DeckCache&) = delete;
    ~DeckCache() { Py_XDECREF(row); Py_XDECREF(specs); }

    template<class Batch>
    void pack(Batch& b, Obj root, Obj schema, Entry& ordinary) {
        if (row == root && specs == schema) {
            const size_t base = b.values.size();
            check(base + values.size() <= UINT32_MAX);
            b.layouts.insert(b.layouts.end(), layouts.begin(), layouts.end());
            b.masks.insert(b.masks.end(), masks.begin(), masks.end());
            b.ordinals.insert(b.ordinals.end(), ordinals.begin(), ordinals.end());
            b.values.insert(b.values.end(), values.begin(), values.end());
            const size_t n = ends.size();
            const size_t prev = b.offsets.size();
            b.offsets.resize(prev + n);
            for (size_t j = 0; j < n; ++j) b.offsets[prev + j] = uint32_t(base + ends[j]);
            ++csr_hits;
            ++deck_totals.csr_hits;
            return;
        }

        const size_t start = b.layouts.size();
        b.cached(root, schema, ordinary);
        const size_t count = b.layouts.size() - start;
        if (count <= 64 || count > 512) return;
        Ref role(ATTR(root, role));
        if (!is(role, "deck_pool")) return;

        // Only admit the result of a complete, checked cold pack. Invalidate
        // before any allocation so exceptions cannot leave a partial hit.
        Py_CLEAR(row);
        Py_CLEAR(specs);
        parts.clear();
        tag_ids.clear();
        const auto base = b.offsets[start];
        ends.resize(count);
        for (size_t j = 0; j < count; ++j) ends[j] = b.offsets[start + j + 1] - base;
        layouts.assign(b.layouts.begin() + start, b.layouts.end());
        masks.assign(b.masks.begin() + start, b.masks.end());
        ordinals.assign(b.ordinals.begin() + base, b.ordinals.end());
        values.assign(b.values.begin() + base, b.values.end());
        specs = Py_NewRef(schema);
        row = Py_NewRef(root);
        ++csr_stores;
        ++deck_totals.csr_stores;
    }
};
