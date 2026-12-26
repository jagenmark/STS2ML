// Incremental public DAG for one lane block. Pins every decision until the
// last borrowed key, ordered edge, prior, and Python object is exported.
// The scoring thread receives independent owned bytes, never this mutable DAG.
struct StreamForest {
    const int limit;
    const long vocab;
    Ref specs, references, decisions, checks;
    Forest f;
    bool closed = false;
    int64_t pooled = 0;
    std::vector<int64_t> live, hist, act, refs, groups, order, routes, lengths, menus, mode_out;
    std::vector<float> scales, bias;
    std::vector<uint8_t> macro_out;
    // Reusable per-push scratch vectors (zero per-decision heap allocation).
    std::vector<int64_t> ids_buf, positions_buf;
    std::vector<int> kinds_buf, local_buf;
    std::vector<double> ages_buf;
    struct SeenAction { int64_t a, ra, rb, idx; };
    std::vector<SeenAction> seen_buf;

    StreamForest(int n, long v, Obj spec, Obj ref)
        : limit(n), vocab(v), specs(Py_NewRef(spec)), references(Py_NewRef(ref)),
          decisions(PyList_New(0)), checks(new_cache(nullptr, nullptr)), f{specs.x} {
        f.ids.reserve(size_t(n) * 20);
        f.rows.reserve(size_t(n) * 20);
        f.payloads.reserve(size_t(n) * 20);
        f.tag_data.reserve(size_t(n) * 80);
        live.reserve(size_t(n) * 40);
        order.reserve(size_t(n) * 44);
        hist.reserve(size_t(n) * 24);
        groups.reserve(size_t(n) * 24);
        scales.reserve(size_t(n) * 24);
        act.reserve(size_t(n) * 8);
        refs.reserve(size_t(n) * 16);
        routes.reserve(size_t(n) * 8);
        bias.reserve(size_t(n) * 8);
        lengths.reserve(size_t(n));
        menus.reserve(size_t(n));
        macro_out.reserve(size_t(n));
        mode_out.reserve(size_t(n));
    }

    struct Occurrences {
        Forest& f;
        Cache* cache;
        Stage actor;
        Batch b;
        size_t cursor = 0;

        Occurrences(Forest& graph, Cache* c) : f(graph), cache(c), actor{c} {
            c->intern_table.reset();
            b.offsets.swap(c->b_offsets); b.offsets.assign(1, 0);
            b.layouts.swap(c->b_layouts); b.layouts.clear();
            b.masks.swap(c->b_masks); b.masks.clear();
            b.ordinals.swap(c->b_ordinals); b.ordinals.clear();
            b.values.swap(c->b_values); b.values.clear();
            if (b.layouts.capacity() < 512) {
                b.layouts.reserve(512); b.masks.reserve(512); b.offsets.reserve(513);
                b.values.reserve(2048); b.ordinals.reserve(2048);
            }
            actor.ids.swap(c->s_ids); actor.ids.clear();
            actor.roots.swap(c->s_roots); actor.roots.clear();
            actor.refs.swap(c->s_refs); actor.refs.clear();
            actor.prior.swap(c->s_prior); actor.prior.clear();
            actor.nodes.reserve(512);
        }

        ~Occurrences() {
            cache->b_offsets.swap(b.offsets);
            cache->b_layouts.swap(b.layouts);
            cache->b_masks.swap(b.masks);
            cache->b_ordinals.swap(b.ordinals);
            cache->b_values.swap(b.values);
            cache->s_ids.swap(actor.ids);
            cache->s_roots.swap(actor.roots);
            cache->s_refs.swap(actor.refs);
            cache->s_prior.swap(actor.prior);
        }

        // Forest keys include the ordered child IDs, exact sparse bytes and
        // prior identity. Expand every incoming edge, including repeated ones.
        void add(int64_t id, int level, int kind, float weight) {
            check(id >= 0 && size_t(id) < f.payloads.size() && level >= 0 && level < 6);
            const auto& row = f.payloads[size_t(id)];
            const auto& src = f.csr;
            const auto off = src.offsets[size_t(id)];
            const auto end = src.offsets[size_t(id) + 1];
            b.layouts.push_back(src.layouts[size_t(id)]);
            b.masks.push_back(src.masks[size_t(id)]);
            if (off != end) {
                b.ordinals.insert(b.ordinals.end(), src.ordinals.begin() + off, src.ordinals.begin() + end);
                b.values.insert(b.values.end(), src.values.begin() + off, src.values.begin() + end);
            }
            check(b.values.size() <= UINT32_MAX);
            b.offsets.push_back(uint32_t(b.values.size()));
            const auto tag = f.tag_data.begin() + row.first_tag;
            actor.ids.insert(actor.ids.end(), tag, tag + row.tags);
            int32_t slot = actor.intern_prior(row.prior);
            int32_t target = -1;
            if (row.linked) {
                check(cursor < f.addresses.size(), "Missing occurrence link");
                target = f.addresses[cursor++];
            }
            const size_t i = actor.nodes.size();
            actor.nodes.push_back({0, int32_t(actor.ids.size()), slot, target, kind, weight});
            if (row.children) {
                check(level != 0 && level != 3);
                const auto& e = f.edges[level - 1];
                check(row.first_edge + row.children <= e.children.size());
                for (size_t k = row.first_edge; k < row.first_edge + row.children; ++k)
                    add(e.children[k], level - 1, 0, e.weights[k]);
            }
            actor.nodes[i].end = int32_t(actor.nodes.size());
        }

        Obj finish(int width) {
            check(cursor == f.addresses.size(), "Unused occurrence link");
            for (auto& node : actor.nodes) if (node.target >= 0) {
                check(size_t(node.target) < actor.roots.size());
                node.target = actor.roots[size_t(node.target)];
            }
            Ref offsets(bytes(b.offsets)), layouts(bytes(b.layouts)), masks(bytes(b.masks));
            Ref ordinals(bytes(b.ordinals)), values(bytes(b.values));
            Ref csr(PyTuple_Pack(5, offsets.x, layouts.x, masks.x, ordinals.x, values.x));
            return actor_buffers(actor, csr, width);
        }
    };

    Obj push(Obj d, Obj capsule) {
        const Py_ssize_t i = PyList_GET_SIZE(decisions.x);
        check(!closed && i < limit, "Closed or full stream");
        // Poison partially constructed blocks on any exception or re-entry.
        closed = true;
        check(PyList_Append(decisions, d) == 0);
        Ref args(Py_BuildValue("(OOlO)", d, references.x, vocab, checks.x));
        Ref valid(validate(nullptr, args));
        Ref board(ATTR(d, board)), menu(ATTR(d, menu)), pairs(ATTR(d, refs)), biases(ATTR(d, event_bias));
        Ref d_macro(ATTR(d, macro)), d_mode(ATTR(d, mode));
        const auto n = size(board), m = size(menu);
        f.addresses.clear();
        const size_t un = static_cast<size_t>(n);
        ids_buf.assign(un, -1);
        positions_buf.assign(un, -1);
        kinds_buf.assign(un, 0);
        local_buf.assign(un, 0);
        ages_buf.assign(un, 0.0);
        auto& ids = ids_buf;
        auto& positions = positions_buf;
        auto& kinds = kinds_buf;
        auto& local = local_buf;
        auto& ages = ages_buf;
        int counts[5] = {}, visible = 0;
        // Enemy roots must exist before resolving any other owner-local preview.
        for (Py_ssize_t j = 0; j < n; ++j) {
            Obj row = at(board, j);
            Ref role(ATTR(row, role));
            int k = is(role, "enemy") ? 2 : is(role, "history") ? 3 : is(role, "past_enemy") ? 4 : 1;
            kinds[size_t(j)] = k;
            ++counts[k];
            if (k == 2) ids[size_t(j)] = f.visit<true>(row, 2, ids);
            if (k >= 3) {
                Ref l(ATTR(row, live)), p(ATTR(l, pairs));
                check(size(p) > 0, "Missing history age");
                Obj first = at(p, 0);
                check(integer(at(first, 0)) == 0, "Missing history age");
                ages[size_t(j)] = std::abs(PyFloat_AsDouble(at(first, 1)));
                check(!PyErr_Occurred() && std::isfinite(ages[size_t(j)]) && ages[size_t(j)] > 0,
                      "Invalid history age");
            }
        }
        const auto before = order.size();
        order.push_back(i);
        for (Py_ssize_t j = 0; j < n; ++j) {
            if (ids[size_t(j)] < 0) ids[size_t(j)] = f.visit<true>(at(board, j), 5, ids);
            if (kinds[size_t(j)] < 3) {
                positions[size_t(j)] = int64_t(order.size());
                local[size_t(j)] = ++visible;
                order.push_back(int64_t(limit) + int64_t(live.size()));
                live.push_back(ids[size_t(j)]);
            }
        }
        for (int k : {3, 4}) if (counts[k]) {
            order.push_back(-1 - pooled);
            const double cnt = double(counts[k]);
            for (Py_ssize_t j = 0; j < n; ++j) if (kinds[size_t(j)] == k) {
                hist.push_back(ids[size_t(j)]);
                groups.push_back(pooled);
                scales.push_back(float(std::pow(ages[size_t(j)] * cnt, -0.5)));
            }
            ++pooled;
        }
        const int width = int(order.size() - before);
        lengths.push_back(width);
        menus.push_back(m);
        macro_out.push_back(d_macro.x == Py_True ? 1 : 0);
        mode_out.push_back(integer(d_mode));

        seen_buf.clear();
        auto& seen = seen_buf;
        const size_t first = act.size();
        for (Py_ssize_t j = 0; j < m; ++j) {
            const auto id = f.visit<true>(at(menu, j), 5, ids);
            Obj pair = at(pairs, j);
            long t0 = integer(at(pair, 0)), t1 = integer(at(pair, 1));
            check(t0 == -1 || (t0 >= 0 && t0 < n && positions[size_t(t0)] >= 0), "Invalid owner reference");
            check(t1 == -1 || (t1 >= 0 && t1 < n && positions[size_t(t1)] >= 0), "Invalid owner reference");
            refs.push_back(t0 < 0 ? -1 : positions[size_t(t0)]);
            refs.push_back(t1 < 0 ? -1 : positions[size_t(t1)]);
            const int64_t ra = t0 >= 0 ? ids[size_t(t0)] : -1;
            const int64_t rb = t1 >= 0 ? ids[size_t(t1)] : -1;
            int64_t ridx = -1;
            for (const auto& s : seen) {
                if (s.a == id && s.ra == ra && s.rb == rb) { ridx = s.idx; break; }
            }
            if (ridx < 0) {
                ridx = int64_t(act.size());
                seen.push_back({id, ra, rb, ridx});
            }
            routes.push_back(ridx);
            act.push_back(id);
            bias.push_back(float(PyFloat_AsDouble(at(biases, j))));
            check(!PyErr_Occurred());
        }
        if (m == 1) {
            closed = false;
            return Py_NewRef(Py_None);
        }
        Occurrences out(f, cache_ptr(capsule));
        out.actor.roots.reserve(size_t(n));
        for (Py_ssize_t j = 0; j < n; ++j) {
            const int k = kinds[size_t(j)];
            const float w = k >= 3 ? float(1.0 / std::sqrt(ages[size_t(j)] * counts[k])) : 1.f;
            out.actor.roots.push_back(int32_t(out.actor.nodes.size()));
            out.add(ids[size_t(j)], k == 2 ? 2 : 5, k, w);
        }
        for (Py_ssize_t j = 0; j < m; ++j) {
            out.add(act[first + size_t(j)], 5, 5, 1.f);
            Obj pair = at(pairs, j);
            for (int k = 0; k < 2; ++k) {
                long t = integer(at(pair, k));
                out.actor.refs.push_back(t < 0 ? 0 : local[size_t(t)]);
            }
        }
        Obj result = out.finish(width);
        check(result);
        closed = false;
        return result;
    }

    Obj finish() {
        check(!closed && PyList_GET_SIZE(decisions.x) == limit, "Incomplete or closed owner block");
        closed = true;
        Ref out_base(forest_base_columns(f, cache_ptr(checks.x), true));
        Ref out_owner(PyTuple_Pack(13,
            Ref(bytes(live)).x, Ref(bytes(hist)).x, Ref(bytes(act)).x, Ref(bytes(refs)).x,
            Ref(bytes(groups)).x, Ref(bytes(order)).x, Ref(bytes(routes)).x,
            Ref(bytes(scales)).x, Ref(bytes(bias)).x, Ref(bytes(lengths)).x,
            Ref(bytes(menus)).x, Ref(bytes(macro_out)).x, Ref(bytes(mode_out)).x));
        return PyTuple_Pack(2, out_base.x, out_owner.x);
    }
};

StreamForest* stream_of(Obj obj) {
    auto ptr = static_cast<StreamForest*>(PyCapsule_GetPointer(obj, "schema15.stream"));
    check(ptr);
    return ptr;
}
Obj new_stream(Obj, Obj args) try {
    int limit;
    long vocab;
    Obj specs, refs;
    if (!PyArg_ParseTuple(args, "ilOO!", &limit, &vocab, &specs, &PyDict_Type, &refs)) return nullptr;
    check(limit > 0 && limit <= 1024 && vocab > 0 && size(specs) > 0, "Invalid stream capacity");
    auto ptr = new StreamForest(limit, vocab, specs, refs);
    Obj result = PyCapsule_New(ptr, "schema15.stream", [](Obj obj) { delete stream_of(obj); });
    if (!result) delete ptr;
    return result;
} ENTRY_END
Obj stream_push(Obj, Obj args) try {
    Obj capsule, d, cache;
    if (!PyArg_ParseTuple(args, "OOO", &capsule, &d, &cache)) return nullptr;
    return stream_of(capsule)->push(d, cache);
} ENTRY_END
Obj stream_finish(Obj, Obj capsule) try {
    return stream_of(capsule)->finish();
} ENTRY_END
