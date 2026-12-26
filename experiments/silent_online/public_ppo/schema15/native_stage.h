// ABI 1 staging for already projected decisions. Use the same validation and
// CSR packer as accelerated.py and preserve every occurrence in preorder.
struct Stage {
    Cache* cache;
    struct Node { int32_t end, tag_end, prior, target, kind; float weight; };
    static_assert(sizeof(Node) == 24);
    std::vector<Node> nodes;
    std::vector<int32_t> ids, roots, positions, refs;
    std::vector<float> prior;

    int32_t intern_prior(Obj frozen) {
        if (frozen == Py_None) return -1;
        auto [slot, fresh] = cache->intern_table.intern(frozen);
        if (fresh) {
            Ref values(ATTR(frozen, row));
            const auto& data = cache->frozen(values);
            prior.insert(prior.end(), data.begin(), data.end());
        }
        return slot;
    }

    void emit_cold(Obj tags, Obj frozen, int target, int end, int kind, float weight,
                   std::vector<int32_t>* out_tags) {
        const auto nt = size(tags);
        for (Py_ssize_t j = 0; j < nt; ++j) {
            int32_t tid = int32_t(integer(at(tags, j)));
            ids.push_back(tid);
            if (out_tags) out_tags->push_back(tid);
        }
        int32_t slot = intern_prior(frozen);
        nodes.push_back({end, int32_t(ids.size()), slot, target, kind, weight});
    }

    void visit(Obj row, int kind, float weight,
               std::vector<Entry::Part>* parts = nullptr,
               std::vector<int32_t>* out_tags = nullptr) {
        Ref tags(ATTR(row, tags)), children(ATTR(row, children)), frozen(ATTR(row, prior)), target(ATTR(row, target));
        auto index = nodes.size();
        int dest = target == Py_None ? -1 : int(integer(target));
        int32_t tc = int32_t(size(tags));
        emit_cold(tags, frozen, dest, 0, kind, weight, out_tags);
        auto offset = parts ? parts->size() : 0;
        if (parts) parts->emplace_back(frozen.x, tc, dest, weight);
        const auto nc = size(children);
        for (Py_ssize_t i = 0; i < nc; ++i) {
            Obj child = at(children, i);
            Ref role(ATTR(child, role)), rel(ATTR(child, relation));
            int count = 1;
            if (!is(role, "overflow") && !is(role, "prior")) {
                for (Py_ssize_t j = 0; j < nc; ++j) if (i != j) {
                    Ref other(ATTR(at(children, j), role));
                    if (equal(role, other)) {
                        Ref relation(ATTR(at(children, j), relation));
                        count += equal(rel, relation);
                    }
                }
            }
            visit(child, 0, float(1 / std::sqrt(double(count))), parts, out_tags);
        }
        nodes[index].end = int32_t(nodes.size());
        if (parts) (*parts)[offset].end = int32_t(parts->size());
    }

    void emit_cached(const std::vector<Entry::Part>& parts,
                     const std::vector<int32_t>& tag_ids,
                     int kind, float weight) {
        const int32_t start = int32_t(nodes.size());
        int32_t tag_cursor = int32_t(ids.size());
        ids.insert(ids.end(), tag_ids.begin(), tag_ids.end());
        const size_t n = parts.size();
        nodes.reserve(nodes.size() + n);
        for (size_t i = 0; i < n; ++i) {
            const auto& part = parts[i];
            tag_cursor += part.tag_count;
            int32_t slot = intern_prior(part.prior);
            nodes.push_back({
                start + part.end,
                tag_cursor,
                slot,
                part.target,
                i == 0 ? kind : 0,
                i == 0 ? weight : part.weight,
            });
        }
    }

    void root(Obj row, int kind, float weight, bool allow_deck = true) {
        auto& ordinary = cache->get(row);
        auto& deck = cache->deck;
        const bool pooled = allow_deck && use_deck_cache && deck.row == row;
        auto& parts = pooled ? deck.parts : ordinary.parts;
        auto& tag_ids = pooled ? deck.tag_ids : ordinary.tag_ids;
        if (parts.empty()) {
            std::vector<Entry::Part> plan;
            std::vector<int32_t> plan_tags;
            visit(row, kind, weight, &plan, &plan_tags);
            if (pooled) {
                check(plan.size() == deck.ends.size(), "Inconsistent deck traversal");
                ++deck.parts_stores;
                ++deck_totals.parts_stores;
            }
            if (pooled || plan.size() <= 64) {
                parts.swap(plan);
                tag_ids.swap(plan_tags);
            }
            return;
        }
        if (pooled) {
            ++deck.parts_hits;
            ++deck_totals.parts_hits;
        }
        emit_cached(parts, tag_ids, kind, weight);
    }
};

Obj actor_buffers(Stage& s, Obj csr, int width) {
    Ref nodes(bytes(s.nodes)), ids(bytes(s.ids)), prior(bytes(s.prior)), links(bytes(s.refs));
    // The returned byte buffers are owned by the NumPy views in Staged.
    // Supply their addresses together, avoiding nine temporary ctypes wrappers.
    Ref addresses(PyTuple_New(9));
    Obj buffers[] = {
        nodes.x, at(csr, 0), at(csr, 1), at(csr, 2), at(csr, 3), at(csr, 4),
        ids.x, prior.x, links.x
    };
    for (int i = 0; i < 9; ++i) {
        Obj address = PyLong_FromVoidPtr(PyBytes_AS_STRING(buffers[i]));
        check(address);
        PyTuple_SET_ITEM(addresses.x, i, address);
    }
    return Py_BuildValue("(OOOOOiO)", nodes.x, csr, ids.x, prior.x, links.x, width, addresses.x);
}

Obj prepare_actor(Obj, Obj args) try {
    Obj decision, references, specs, capsule;
    long vocab;
    if (!PyArg_ParseTuple(args, "OOlOO", &decision, &references, &vocab, &specs, &capsule)) return nullptr;
    Ref params(Py_BuildValue("(OOlO)", decision, references, vocab, capsule));
    Ref checked(validate(nullptr, params));
    Ref board(ATTR(decision, board)), menu(ATTR(decision, menu)), refs(ATTR(decision, refs));
    Cache* cache = cache_ptr(capsule);
    cache->intern_table.reset();
    Batch b;
    b.offsets.swap(cache->b_offsets); b.offsets.assign(1, 0);
    b.layouts.swap(cache->b_layouts); b.layouts.clear();
    b.masks.swap(cache->b_masks); b.masks.clear();
    b.ordinals.swap(cache->b_ordinals); b.ordinals.clear();
    b.values.swap(cache->b_values); b.values.clear();
    if (b.layouts.capacity() < 512) {
        b.layouts.reserve(512); b.masks.reserve(512); b.offsets.reserve(513);
        b.values.reserve(2048); b.ordinals.reserve(2048);
    }
    Stage s{cache};
    s.ids.swap(cache->s_ids); s.ids.clear();
    s.roots.swap(cache->s_roots); s.roots.clear();
    s.positions.swap(cache->s_positions); s.positions.clear();
    s.refs.swap(cache->s_refs); s.refs.clear();
    s.prior.swap(cache->s_prior); s.prior.clear();
    s.nodes.reserve(512);
    const auto nb = size(board);
    const auto nm = size(menu);
    std::vector<int>& kinds = cache->s_kinds;
    kinds.clear();
    kinds.reserve(nb);
    struct ReturnScratch {
        Cache* c; Batch& b; Stage& s;
        ~ReturnScratch() {
            c->b_offsets.swap(b.offsets);
            c->b_layouts.swap(b.layouts);
            c->b_masks.swap(b.masks);
            c->b_ordinals.swap(b.ordinals);
            c->b_values.swap(b.values);
            c->s_ids.swap(s.ids);
            c->s_roots.swap(s.roots);
            c->s_positions.swap(s.positions);
            c->s_refs.swap(s.refs);
            c->s_prior.swap(s.prior);
        }
    } guard{cache, b, s};
    int counts[5] = {}, live = 0;
    for (Py_ssize_t i = 0; i < nb; ++i) {
        Ref role(ATTR(at(board, i), role));
        int kind = is(role, "enemy") ? 2 : is(role, "history") ? 3 : is(role, "past_enemy") ? 4 : 1;
        kinds.push_back(kind);
        ++counts[kind];
    }
    for (Py_ssize_t i = 0; i < nb; ++i) {
        Obj row = at(board, i);
        int kind = kinds[i];
        float w = 1;
        if (kind >= 3) {
            Ref live_row(ATTR(row, live)), pairs(ATTR(live_row, pairs));
            Obj first = at(pairs, 0);
            check(integer(at(first, 0)) == 0, "Missing history age");
            double t = std::abs(PyFloat_AsDouble(at(first, 1)));
            check(t > 0 && !PyErr_Occurred());
            w = float(1 / std::sqrt(t * counts[kind]));
        }
        auto& ordinary = cache->get(row);
        if (use_deck_cache) cache->deck.pack(b, row, specs, ordinary);
        else b.cached(row, specs, ordinary);
        s.roots.push_back(int32_t(s.nodes.size()));
        s.positions.push_back(kind >= 3 ? 0 : ++live);
        s.root(row, kind, w, true);
    }
    for (Py_ssize_t i = 0; i < nm; ++i) {
        Obj row = at(menu, i);
        b.cached(row, specs, cache->get(row));
        s.root(row, 5, 1, false);
        Obj pair = at(refs, i);
        for (int j = 0; j < 2; ++j) {
            long x = integer(at(pair, j));
            check(x < 0 || (x < nb && s.positions[x]));
            s.refs.push_back(x < 0 ? 0 : s.positions[x]);
        }
    }
    for (auto& node : s.nodes) if (node.target >= 0) {
        check(node.target < nb);
        node.target = s.roots[node.target];
    }
    Ref offsets(bytes(b.offsets)), layouts(bytes(b.layouts)), masks(bytes(b.masks));
    Ref ordinals(bytes(b.ordinals)), values(bytes(b.values));
    Ref csr(PyTuple_Pack(5, offsets.x, layouts.x, masks.x, ordinals.x, values.x));
    return actor_buffers(s, csr, 1 + live + (counts[3] > 0) + (counts[4] > 0));
} ENTRY_END
