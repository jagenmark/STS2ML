// Public record common subexpressions, scoped to one immutable generation.
// Intern children before their parent, and enemy roots before any previews.
// Keep the full binary key. No equality decision relies on a hash alone.
struct Forest {
    Obj specs;
    Batch csr;
    std::unordered_map<std::string, int64_t> ids;
    std::vector<Obj> rows;
    // Frozen rows live through this call. Only memoize subtrees with no
    // owner-dependent enemy links, and keep fusion levels disjoint.
    std::array<std::unordered_map<Obj, int64_t>, 6> local;
    std::vector<bool> independent;
    std::array<std::vector<int64_t>, 6> levels;
    std::vector<int64_t> targets, links;
    struct Edges {
        std::vector<int64_t> parents, children;
        std::vector<float> weights;
    };
    std::array<Edges, 6> edges;

    // Optional streaming occurrence payloads for emitting actor inputs from the same DAG.
    struct Compiled {
        Obj prior;
        size_t first_tag, tags, first_edge, children;
        bool linked;
    };
    std::vector<Compiled> payloads;
    std::vector<int32_t> tag_data, addresses;
    // Reusable per-depth scratch to avoid heap allocs inside visit().
    struct Group { Obj role, rel; long count; };
    std::array<std::string, 6> key_stack;
    std::array<std::vector<int64_t>, 6> child_stack;
    std::vector<Group> group_buf;
    std::vector<int> group_of_buf;

    explicit Forest(Obj s) : specs(s) {
        ids.reserve(4096);
        rows.reserve(4096);
        independent.reserve(4096);
        csr.offsets.reserve(4097);
        csr.layouts.reserve(4096);
        csr.masks.reserve(4096);
        csr.ordinals.reserve(16384);
        csr.values.reserve(16384);
        for (auto& m : local) m.reserve(1024);
        for (auto& k : key_stack) k.reserve(160);
        for (auto& c : child_stack) c.reserve(64);
        group_buf.reserve(32);
        group_of_buf.reserve(64);
    }

    template<class T> static void put(std::string& key, T value) {
        key.append(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    template<bool emit = false>
    int64_t visit(Obj row, int level, const std::vector<int64_t>& board) {
        check(level >= 0 && level < 6);
        auto& memo = local[level];
        if (auto it = memo.find(row); it != memo.end()) return it->second;
        Ref children(ATTR(row, children)), target(ATTR(row, target));
        Ref tags(ATTR(row, tags)), prior(ATTR(row, prior));
        Ref role(ATTR(row, role)), relation(ATTR(row, relation));
        int64_t link = -1;
        if (target != Py_None) {
            long j = integer(target);
            check(j >= 0 && size_t(j) < board.size() && board[j] >= 0);
            link = board[j];
            if constexpr (emit) addresses.push_back(int32_t(j));
        }
        // Frozen records keep these objects alive for the entire call. Different
        // objects with equal values can only miss sharing, never alias by value.
        const auto nt = size(tags);
        const auto nc = size(children);
        auto& child_ids = child_stack[level];
        child_ids.clear();
        bool reusable = link < 0;
        for (Py_ssize_t j = 0; j < nc; ++j) {
            child_ids.push_back(visit<emit>(at(children, j), level - 1, board));
            reusable &= independent[child_ids.back()];
        }
        auto& key = key_stack[level];
        key.clear();
        put(key, level);
        put(key, role.x);
        put(key, relation.x);
        put(key, prior.x);
        put(key, link);
        put(key, nt);
        for (Py_ssize_t j = 0; j < nt; ++j) put(key, integer(at(tags, j)));
        put(key, nc);
        for (int64_t cid : child_ids) put(key, cid);

        // Validate every distinct frozen payload before interning. Key on
        // staged FP32 bytes, including ordinals and the designated-field mask.
        csr.append(row, specs, 0, false);
        auto start = csr.offsets[rows.size()];
        auto count = csr.values.size() - start;
        put(key, csr.layouts.back());
        put(key, csr.masks.back());
        if (count) {
            key.append(reinterpret_cast<const char*>(csr.ordinals.data() + start), count);
            key.append(reinterpret_cast<const char*>(csr.values.data() + start), 4 * count);
        }
        if (auto it = ids.find(key); it != ids.end()) {
            int64_t id = it->second;
            if (reusable) memo.emplace(row, id);
            csr.offsets.pop_back();
            csr.layouts.pop_back();
            csr.masks.pop_back();
            csr.values.resize(start);
            csr.ordinals.resize(start);
            return id;
        }
        int64_t id = int64_t(rows.size());
        ids.emplace(key, id);
        if (reusable) memo.emplace(row, id);
        if constexpr (emit) {
            const size_t first_tag = tag_data.size();
            for (Py_ssize_t j = 0; j < nt; ++j)
                tag_data.push_back(int32_t(integer(at(tags, j))));
            payloads.push_back({
                prior.x,
                first_tag,
                size_t(nt),
                child_ids.empty() ? 0 : edges.at(level - 1).children.size(),
                child_ids.size(),
                link >= 0,
            });
        }
        rows.push_back(row);
        independent.push_back(reusable);
        levels[level].push_back(id);
        if (link >= 0) {
            targets.push_back(id);
            links.push_back(link);
        }
        if (!child_ids.empty()) {
            check(level != 0 && level != 3);
            auto& e = edges[level - 1];
            // Group weights depend on the complete ordered child list. Keep
            // duplicate edges even for identical subtrees.
            if (child_ids.size() == 1) {
                e.parents.push_back(id);
                e.children.push_back(child_ids.front());
                e.weights.push_back(1.f);
                return id;
            }
            group_buf.clear();
            group_of_buf.assign(child_ids.size(), -1);
            auto& groups = group_buf;
            auto& group_of = group_of_buf;
            for (size_t j = 0; j < child_ids.size(); ++j) {
                Ref r(ATTR(rows[child_ids[j]], role)), rel(ATTR(rows[child_ids[j]], relation));
                if (is(r, "overflow") || is(r, "prior")) continue;
                int found = -1;
                for (size_t g = 0; g < groups.size(); ++g) {
                    if ((groups[g].role == r.x || equal(groups[g].role, r.x)) &&
                        (groups[g].rel == rel.x || equal(groups[g].rel, rel.x))) {
                        found = int(g);
                        break;
                    }
                }
                if (found < 0) {
                    found = int(groups.size());
                    groups.push_back({r.x, rel.x, 1});
                } else {
                    ++groups[found].count;
                }
                group_of[j] = found;
            }
            for (size_t j = 0; j < child_ids.size(); ++j) {
                long n = group_of[j] >= 0 ? groups[group_of[j]].count : 1;
                e.parents.push_back(id);
                e.children.push_back(child_ids[j]);
                e.weights.push_back(float(1.0 / std::sqrt(double(n))));
            }
        }
        return id;
    }
};

Obj forest(Obj, Obj args) try {
    Obj decisions, refs, specs, capsule;
    long vocab;
    if (!PyArg_ParseTuple(args, "OOlOO", &decisions, &refs, &vocab, &specs, &capsule))
        return nullptr;
    Forest f{specs};
    Ref roots(PyTuple_New(size(decisions)));
    for (Py_ssize_t i = 0; i < size(decisions); ++i) {
        Obj d = at(decisions, i);
        Ref params(Py_BuildValue("(OOlO)", d, refs, vocab, capsule));
        Ref valid(validate(nullptr, params));
        Ref board(ATTR(d, board)), menu(ATTR(d, menu));
        std::vector<int64_t> ids(size(board), -1);
        for (Py_ssize_t j = 0; j < size(board); ++j) {
            Ref role(ATTR(at(board, j), role));
            if (is(role, "enemy")) ids[j] = f.visit(at(board, j), 2, ids);
        }
        for (Py_ssize_t j = 0; j < size(board); ++j)
            if (ids[j] < 0) ids[j] = f.visit(at(board, j), 5, ids);
        for (Py_ssize_t j = 0; j < size(menu); ++j)
            ids.push_back(f.visit(at(menu, j), 5, ids));
        Ref data(bytes(ids));
        PyTuple_SET_ITEM(roots.x, i, Py_NewRef(data.x));
    }
    Ref rows(PyTuple_New(f.rows.size())), levels(PyTuple_New(6));
    for (size_t j = 0; j < f.rows.size(); ++j) PyTuple_SET_ITEM(rows.x, j, Py_NewRef(f.rows[j]));
    for (int j = 0; j < 6; ++j) {
        auto& e = f.edges[j];
        Ref records(bytes(f.levels[j])), parents(bytes(e.parents)), children(bytes(e.children));
        Ref weights(bytes(e.weights));
        Ref plan(PyTuple_Pack(4, records.x, parents.x, children.x, weights.x));
        PyTuple_SET_ITEM(levels.x, j, Py_NewRef(plan.x));
    }
    auto& b = f.csr;
    Ref offsets(bytes(b.offsets)), layouts(bytes(b.layouts)), masks(bytes(b.masks));
    Ref ordinals(bytes(b.ordinals)), values(bytes(b.values));
    Ref sparse(PyTuple_Pack(5, offsets.x, layouts.x, masks.x, ordinals.x, values.x));
    Ref targets(bytes(f.targets)), links(bytes(f.links));
    return PyTuple_Pack(6, roots.x, rows.x, levels.x, sparse.x, targets.x, links.x);
} ENTRY_END

Obj forest_base_columns(Forest& f, Cache* cache, bool has_payloads = false) {
    const size_t nrows = f.rows.size();
    std::vector<int64_t> tag_ids(nrows);
    std::unordered_map<std::string, int64_t> tag_map;
    tag_map.reserve(1024);
    std::vector<std::vector<int64_t>> unique_tags;
    unique_tags.reserve(1024);
    size_t max_tag_width = 0;
    std::string tkey;
    for (size_t i = 0; i < nrows; ++i) {
        size_t nt = 0;
        if (has_payloads) {
            const auto& pl = f.payloads[i];
            nt = pl.tags;
            if (nt > max_tag_width) max_tag_width = nt;
            tkey.resize(nt * sizeof(int64_t));
            int64_t* dst = reinterpret_cast<int64_t*>(tkey.data());
            const int32_t* src = f.tag_data.data() + pl.first_tag;
            for (size_t j = 0; j < nt; ++j) dst[j] = src[j];
        } else {
            Ref tags(ATTR(f.rows[i], tags));
            nt = size_t(size(tags));
            if (nt > max_tag_width) max_tag_width = nt;
            tkey.resize(nt * sizeof(int64_t));
            int64_t* dst = reinterpret_cast<int64_t*>(tkey.data());
            for (size_t j = 0; j < nt; ++j) dst[j] = integer(at(tags, Py_ssize_t(j)));
        }
        int64_t* dst = reinterpret_cast<int64_t*>(tkey.data());
        auto [it, fresh] = tag_map.try_emplace(tkey, int64_t(unique_tags.size()));
        if (fresh) unique_tags.emplace_back(dst, dst + nt);
        tag_ids[i] = it->second;
    }
    std::vector<int64_t> tags_flat(unique_tags.size() * max_tag_width, 0);
    for (size_t i = 0; i < unique_tags.size(); ++i) {
        const auto& tv = unique_tags[i];
        std::copy(tv.begin(), tv.end(), tags_flat.data() + i * max_tag_width);
    }

    std::vector<int64_t> prior_ids(nrows, -1);
    std::unordered_map<Obj, int64_t> prior_by_id;
    prior_by_id.reserve(256);
    Ref prior_dict(PyDict_New());
    std::vector<float> priors_flat;
    priors_flat.reserve(128 * 256);
    int64_t n_unique_priors = 0;
    for (size_t i = 0; i < nrows; ++i) {
        Obj p_obj = has_payloads ? f.payloads[i].prior : nullptr;
        Ref p_ref(has_payloads ? Py_NewRef(Py_None) : ATTR(f.rows[i], prior));
        if (!has_payloads) p_obj = p_ref.x;
        if (p_obj == Py_None) continue;
        auto it = prior_by_id.find(p_obj);
        if (it != prior_by_id.end()) {
            prior_ids[i] = it->second;
            continue;
        }
        Obj existing = PyDict_GetItemWithError(prior_dict, p_obj);
        int64_t pid;
        if (existing) {
            pid = integer(existing);
        } else {
            check(!PyErr_Occurred());
            pid = n_unique_priors++;
            Ref val(PyLong_FromLongLong(pid));
            check(PyDict_SetItem(prior_dict, p_obj, val) == 0);
            Ref values(ATTR(p_obj, row));
            const auto& data = cache->frozen(values);
            priors_flat.insert(priors_flat.end(), data.begin(), data.end());
        }
        prior_by_id.emplace(p_obj, pid);
        prior_ids[i] = pid;
    }

    Ref levels(PyTuple_New(6));
    for (int j = 0; j < 6; ++j) {
        auto& e = f.edges[j];
        Ref records(bytes(f.levels[j])), parents(bytes(e.parents)), children(bytes(e.children));
        Ref weights(bytes(e.weights));
        Ref plan(PyTuple_Pack(4, records.x, parents.x, children.x, weights.x));
        PyTuple_SET_ITEM(levels.x, j, Py_NewRef(plan.x));
    }
    auto& b = f.csr;
    Ref sparse(PyTuple_Pack(5,
        Ref(bytes(b.offsets)).x, Ref(bytes(b.layouts)).x, Ref(bytes(b.masks)).x,
        Ref(bytes(b.ordinals)).x, Ref(bytes(b.values)).x));
    return PyTuple_Pack(9,
        levels.x, sparse.x,
        Ref(bytes(f.targets)).x, Ref(bytes(f.links)).x,
        Ref(bytes(tag_ids)).x, Ref(bytes(tags_flat)).x,
        Ref(PyLong_FromSize_t(max_tag_width)).x,
        Ref(bytes(prior_ids)).x, Ref(bytes(priors_flat)).x);
}

// Build an entire ForestBlock in C++ in one pass: deduplicate decisions,
// intern the DAG, extract tags and priors, and assemble owner/history/route arrays.
Obj forest_block(Obj, Obj args) try {
    Obj decisions_in, refs, specs, capsule;
    long vocab;
    if (!PyArg_ParseTuple(args, "OOlOO", &decisions_in, &refs, &vocab, &specs, &capsule))
        return nullptr;
    Ref decisions(PySequence_Tuple(decisions_in));
    const Py_ssize_t n = size(decisions);
    Cache* cache = cache_ptr(capsule);
    Forest f{specs};

    struct PairHash {
        size_t operator()(const std::pair<Obj, Obj>& p) const noexcept {
            size_t a = reinterpret_cast<uintptr_t>(p.first) >> 4;
            size_t b = reinterpret_cast<uintptr_t>(p.second) >> 4;
            return a ^ (b * 0x9e3779b97f4a7c15ULL + 0x9e3779b9 + (a << 6) + (a >> 2));
        }
    };
    struct UniqueOwner {
        Obj decision;
        std::vector<int64_t> roots;
        std::vector<uint8_t> is_hist; // 0=normal, 1=history, 2=past_enemy
        std::array<std::vector<std::pair<Py_ssize_t, double>>, 2> history;
    };
    std::unordered_map<std::pair<Obj, Obj>, size_t, PairHash> unique_map;
    unique_map.reserve(size_t(n) * 2);
    std::vector<UniqueOwner> owners;
    owners.reserve(size_t(n));
    std::vector<size_t> owner_idx(static_cast<size_t>(n));

    for (Py_ssize_t i = 0; i < n; ++i) {
        Obj d = at(decisions, i);
        Ref board(ATTR(d, board)), menu(ATTR(d, menu));
        auto key = std::make_pair(board.x, menu.x);
        auto [it, fresh] = unique_map.try_emplace(key, owners.size());
        if (!fresh) {
            if (owners[it->second].decision != d) {
                Ref params(Py_BuildValue("(OOlO)", d, refs, vocab, capsule));
                Ref valid(validate(nullptr, params));
            }
            owner_idx[i] = it->second;
            continue;
        }
        Ref params(Py_BuildValue("(OOlO)", d, refs, vocab, capsule));
        Ref valid(validate(nullptr, params));
        const Py_ssize_t nb = size(board), nm = size(menu);
        UniqueOwner u;
        u.decision = d;
        u.roots.assign(size_t(nb), -1);
        u.is_hist.assign(size_t(nb), 0);
        for (Py_ssize_t j = 0; j < nb; ++j) {
            Obj row = at(board, j);
            Ref role(ATTR(row, role));
            if (is(role, "enemy")) {
                u.roots[j] = f.visit(row, 2, u.roots);
            } else if (is(role, "history") || is(role, "past_enemy")) {
                int hg = is(role, "history") ? 0 : 1;
                u.is_hist[j] = uint8_t(hg + 1);
                Ref live(ATTR(row, live)), pairs(ATTR(live, pairs));
                check(size(pairs) > 0, "Missing history age");
                Obj first = at(pairs, 0);
                check(integer(at(first, 0)) == 0, "Missing history age");
                double age = std::abs(PyFloat_AsDouble(at(first, 1)));
                check(age > 0 && !PyErr_Occurred(), "Missing history age");
                u.history[hg].emplace_back(j, age);
            }
        }
        for (Py_ssize_t j = 0; j < nb; ++j)
            if (u.roots[j] < 0) u.roots[j] = f.visit(at(board, j), 5, u.roots);
        u.roots.reserve(size_t(nb + nm));
        for (Py_ssize_t j = 0; j < nm; ++j)
            u.roots.push_back(f.visit(at(menu, j), 5, u.roots));
        owner_idx[i] = owners.size();
        owners.push_back(std::move(u));
    }

    // Assemble owner arrays (live, hist, act, refs, groups, order, routes, scale, bias, lengths, menus, macro, mode).
    std::vector<int64_t> live, hist, act, refs_out, groups, order, routes_out, lengths, menus, mode_out;
    std::vector<float> scale_out, bias_out;
    std::vector<uint8_t> macro_out;
    live.reserve(size_t(n) * 40);
    hist.reserve(size_t(n) * 24);
    act.reserve(size_t(n) * 8);
    refs_out.reserve(size_t(n) * 16);
    groups.reserve(size_t(n) * 24);
    order.reserve(size_t(n) * 44);
    routes_out.reserve(size_t(n) * 8);
    scale_out.reserve(size_t(n) * 24);
    bias_out.reserve(size_t(n) * 8);
    lengths.reserve(size_t(n));
    menus.reserve(size_t(n));
    macro_out.reserve(size_t(n));
    mode_out.reserve(size_t(n));

    std::vector<int64_t> positions;
    struct SeenAction { int64_t a, ra, rb, idx; };
    std::vector<SeenAction> seen;
    seen.reserve(32);
    int64_t pooled = 0;

    for (Py_ssize_t i = 0; i < n; ++i) {
        Obj d = at(decisions, i);
        const auto& u = owners[owner_idx[i]];
        const Py_ssize_t nb = Py_ssize_t(u.is_hist.size());
        const Py_ssize_t nm = Py_ssize_t(u.roots.size()) - nb;
        const size_t before = order.size();
        order.push_back(i);
        positions.assign(size_t(nb), -1);
        for (Py_ssize_t j = 0; j < nb; ++j) {
            if (!u.is_hist[j]) {
                positions[j] = int64_t(order.size());
                order.push_back(n + int64_t(live.size()));
                live.push_back(u.roots[j]);
            }
        }
        for (int hg = 0; hg < 2; ++hg) {
            const auto& ids_h = u.history[hg];
            if (!ids_h.empty()) {
                order.push_back(-1 - pooled);
                const double cnt = double(ids_h.size());
                for (const auto& [j, age] : ids_h) {
                    hist.push_back(u.roots[j]);
                    groups.push_back(pooled);
                    scale_out.push_back(float(std::pow(age * cnt, -0.5)));
                }
                ++pooled;
            }
        }
        lengths.push_back(int64_t(order.size() - before));
        menus.push_back(nm);

        Ref d_refs(ATTR(d, refs)), d_bias(ATTR(d, event_bias));
        Ref d_macro(ATTR(d, macro)), d_mode(ATTR(d, mode));
        seen.clear();
        for (Py_ssize_t k = 0; k < nm; ++k) {
            int64_t action = u.roots[nb + k];
            Obj pair = at(d_refs, k);
            long a = integer(at(pair, 0)), b = integer(at(pair, 1));
            int64_t ra = a >= 0 ? u.roots[a] : -1;
            int64_t rb = b >= 0 ? u.roots[b] : -1;
            int64_t ridx = -1;
            for (const auto& s : seen) {
                if (s.a == action && s.ra == ra && s.rb == rb) { ridx = s.idx; break; }
            }
            if (ridx < 0) {
                ridx = int64_t(act.size());
                seen.push_back({action, ra, rb, ridx});
            }
            routes_out.push_back(ridx);
            act.push_back(action);
            refs_out.push_back(a >= 0 ? positions[a] : -1);
            refs_out.push_back(b >= 0 ? positions[b] : -1);
            bias_out.push_back(float(PyFloat_AsDouble(at(d_bias, k))));
        }
        macro_out.push_back(d_macro.x == Py_True ? 1 : 0);
        mode_out.push_back(integer(d_mode));
    }

    Ref out_base(forest_base_columns(f, cache, false));
    Ref out_owner(PyTuple_Pack(13,
        Ref(bytes(live)).x, Ref(bytes(hist)).x, Ref(bytes(act)).x, Ref(bytes(refs_out)).x,
        Ref(bytes(groups)).x, Ref(bytes(order)).x, Ref(bytes(routes_out)).x,
        Ref(bytes(scale_out)).x, Ref(bytes(bias_out)).x, Ref(bytes(lengths)).x,
        Ref(bytes(menus)).x, Ref(bytes(macro_out)).x, Ref(bytes(mode_out)).x));
    return PyTuple_Pack(2, out_base.x, out_owner.x);
} ENTRY_END

struct BufView {
    Py_buffer view{};
    bool active = false;
    explicit BufView(Obj obj) {
        check(PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) == 0);
        active = true;
    }
    BufView(const BufView&) = delete;
    ~BufView() { if (active) PyBuffer_Release(&view); }
    template<class T> const T* ptr() const { return reinterpret_cast<const T*>(view.buf); }
    template<class T> size_t len() const { return size_t(view.len) / sizeof(T); }
};

// Fast O(N) slice plan + CSR gather for PublicForest.plan() on the learner CPU thread.
Obj forest_plan(Obj, Obj args) try {
    Obj levels_obj, targets_obj, links_obj, offsets_obj, layouts_obj, flags_obj,
        ordinals_obj, values_obj, tag_ids_obj, prior_ids_obj, live_obj, hist_obj, act_obj;
    Py_ssize_t n_tags, n_priors;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOnnOOO",
                          &levels_obj, &targets_obj, &links_obj,
                          &offsets_obj, &layouts_obj, &flags_obj, &ordinals_obj, &values_obj,
                          &tag_ids_obj, &prior_ids_obj, &n_tags, &n_priors,
                          &live_obj, &hist_obj, &act_obj))
        return nullptr;

    BufView targets_b(targets_obj), links_b(links_obj);
    BufView offsets_b(offsets_obj), layouts_b(layouts_obj), flags_b(flags_obj),
            ordinals_b(ordinals_obj), values_b(values_obj);
    BufView tag_ids_b(tag_ids_obj), prior_ids_b(prior_ids_obj);
    BufView live_b(live_obj), hist_b(hist_obj), act_b(act_obj);

    const size_t n_all = layouts_b.len<uint16_t>();
    std::vector<uint8_t> active(n_all, 0);
    auto mark = [&](const int64_t* p, size_t cnt) {
        for (size_t i = 0; i < cnt; ++i) active[size_t(p[i])] = 1;
    };
    const int64_t* live_p = live_b.ptr<int64_t>();
    const int64_t* hist_p = hist_b.ptr<int64_t>();
    const int64_t* act_p = act_b.ptr<int64_t>();
    const size_t n_live = live_b.len<int64_t>();
    const size_t n_hist = hist_b.len<int64_t>();
    const size_t n_act = act_b.len<int64_t>();
    mark(live_p, n_live);
    mark(hist_p, n_hist);
    mark(act_p, n_act);

    struct SelLevel {
        std::vector<int64_t> ids, parents, edges;
        std::vector<float> weights;
    };
    std::array<SelLevel, 6> sel;
    std::vector<int64_t> local(n_all, 0);

    for (int lvl = 5; lvl >= 0; --lvl) {
        Obj tup = at(levels_obj, lvl);
        BufView rec_b(at(tup, 0)), par_b(at(tup, 1)), ch_b(at(tup, 2)), w_b(at(tup, 3));
        const int64_t* rec_p = rec_b.ptr<int64_t>();
        const size_t n_rec = rec_b.len<int64_t>();
        const int64_t* par_p = par_b.ptr<int64_t>();
        const int64_t* ch_p = ch_b.ptr<int64_t>();
        const float* w_p = w_b.ptr<float>();
        const size_t n_edge = par_b.len<int64_t>();

        auto& s = sel[lvl];
        for (size_t e = 0; e < n_edge; ++e) {
            if (active[size_t(par_p[e])]) {
                int64_t child = ch_p[e];
                active[size_t(child)] = 1;
                s.parents.push_back(par_p[e]);
                s.edges.push_back(child);
                s.weights.push_back(w_p[e]);
            }
        }
        s.ids.reserve(n_rec);
        for (size_t i = 0; i < n_rec; ++i) {
            int64_t r = rec_p[i];
            if (active[size_t(r)]) {
                local[size_t(r)] = int64_t(s.ids.size());
                s.ids.push_back(r);
            }
        }
    }

    size_t total_rec = 0;
    for (int lvl = 0; lvl < 6; ++lvl) total_rec += sel[lvl].ids.size();
    std::vector<int64_t> records;
    records.reserve(total_rec);
    for (int lvl = 0; lvl < 6; ++lvl)
        records.insert(records.end(), sel[lvl].ids.begin(), sel[lvl].ids.end());

    std::vector<int64_t> target_map(n_all, -1);
    const int64_t* t_p = targets_b.ptr<int64_t>();
    const int64_t* l_p = links_b.ptr<int64_t>();
    const size_t n_t = targets_b.len<int64_t>();
    for (size_t i = 0; i < n_t; ++i) target_map[size_t(t_p[i])] = l_p[i];

    Ref plans_out(PyTuple_New(6));
    int64_t start_off = 0;
    for (int lvl = 0; lvl < 6; ++lvl) {
        auto& s = sel[lvl];
        std::vector<int64_t> lpar(s.parents.size()), ledg(s.edges.size());
        for (size_t i = 0; i < s.parents.size(); ++i) {
            lpar[i] = local[size_t(s.parents[i])];
            ledg[i] = local[size_t(s.edges[i])];
        }
        std::vector<int64_t> conn, conn_link;
        for (size_t i = 0; i < s.ids.size(); ++i) {
            int64_t lk = target_map[size_t(s.ids[i])];
            if (lk >= 0) {
                conn.push_back(int64_t(i));
                conn_link.push_back(local[size_t(lk)]);
            }
        }
        Ref tup(PyTuple_Pack(6,
            Ref(PyLong_FromLongLong(start_off)).x,
            Ref(PyLong_FromSize_t(s.ids.size())).x,
            Ref(bytes(lpar)).x,
            Ref(bytes(s.weights)).x,
            Ref(bytes(conn)).x,
            Ref(bytes(conn_link)).x));
        // Attach local edges as 7th element.
        Ref full(PyTuple_Pack(7,
            PyTuple_GET_ITEM(tup.x, 0), PyTuple_GET_ITEM(tup.x, 1),
            PyTuple_GET_ITEM(tup.x, 2), PyTuple_GET_ITEM(tup.x, 3),
            PyTuple_GET_ITEM(tup.x, 4), PyTuple_GET_ITEM(tup.x, 5),
            Ref(bytes(ledg)).x));
        PyTuple_SET_ITEM(plans_out.x, lvl, Py_NewRef(full.x));
        start_off += int64_t(s.ids.size());
    }

    const int64_t shift5 = int64_t(sel[2].ids.size());
    for (int64_t r : sel[5].ids) local[size_t(r)] += shift5;

    std::vector<int64_t> live_out(n_live), hist_out(n_hist), act_out(n_act);
    for (size_t i = 0; i < n_live; ++i) live_out[i] = local[size_t(live_p[i])];
    for (size_t i = 0; i < n_hist; ++i) hist_out[i] = local[size_t(hist_p[i])];
    for (size_t i = 0; i < n_act; ++i) act_out[i] = local[size_t(act_p[i])];

    // O(N) sorted unique remap for tag_ids and prior_ids (exact same order as np.unique).
    const int64_t* tid_p = tag_ids_b.ptr<int64_t>();
    std::vector<int64_t> tag_remap(size_t(n_tags), -1);
    for (int64_t r : records) tag_remap[size_t(tid_p[size_t(r)])] = 0;
    std::vector<int64_t> uniq_tags;
    uniq_tags.reserve(size_t(n_tags));
    for (size_t t = 0; t < size_t(n_tags); ++t) {
        if (tag_remap[t] == 0) {
            tag_remap[t] = int64_t(uniq_tags.size());
            uniq_tags.push_back(int64_t(t));
        }
    }
    std::vector<int64_t> tag_inv(total_rec);
    for (size_t i = 0; i < total_rec; ++i) tag_inv[i] = tag_remap[size_t(tid_p[size_t(records[i])])];

    const int64_t* pid_p = prior_ids_b.ptr<int64_t>();
    std::vector<int64_t> prior_remap(size_t(n_priors), -1);
    std::vector<int64_t> dst_out;
    dst_out.reserve(total_rec / 2);
    for (size_t i = 0; i < total_rec; ++i) {
        int64_t p = pid_p[size_t(records[i])];
        if (p >= 0) {
            dst_out.push_back(int64_t(i));
            prior_remap[size_t(p)] = 0;
        }
    }
    std::vector<int64_t> uniq_priors;
    uniq_priors.reserve(size_t(n_priors));
    for (size_t p = 0; p < size_t(n_priors); ++p) {
        if (prior_remap[p] == 0) {
            prior_remap[p] = int64_t(uniq_priors.size());
            uniq_priors.push_back(int64_t(p));
        }
    }
    std::vector<int64_t> prior_inv(dst_out.size());
    for (size_t i = 0; i < dst_out.size(); ++i)
        prior_inv[i] = prior_remap[size_t(pid_p[size_t(records[size_t(dst_out[i])])])];

    // Tight C++ CSR slice gather + precomputed scatter_rows (eliminates GPU repeat_interleave!).
    const uint32_t* off_p = offsets_b.ptr<uint32_t>();
    const uint16_t* lay_p = layouts_b.ptr<uint16_t>();
    const uint8_t* flg_p = flags_b.ptr<uint8_t>();
    const uint8_t* ord_p = ordinals_b.ptr<uint8_t>();
    const float* val_p = values_b.ptr<float>();

    std::vector<int32_t> out_off(total_rec + 1);
    std::vector<uint16_t> out_lay(total_rec);
    std::vector<uint8_t> out_flg(total_rec);
    int32_t nnz = 0;
    out_off[0] = 0;
    for (size_t i = 0; i < total_rec; ++i) {
        size_t r = size_t(records[i]);
        out_lay[i] = lay_p[r];
        out_flg[i] = flg_p[r];
        nnz += int32_t(off_p[r + 1] - off_p[r]);
        out_off[i + 1] = nnz;
    }
    const size_t nnz_sz = static_cast<size_t>(nnz);
    std::vector<uint8_t> out_ord(nnz_sz);
    std::vector<float> out_val(nnz_sz);
    std::vector<int32_t> out_rows(nnz_sz);
    int32_t pos = 0;
    for (size_t i = 0; i < total_rec; ++i) {
        size_t r = size_t(records[i]);
        uint32_t s = off_p[r], cnt = off_p[r + 1] - s;
        if (cnt) {
            std::memcpy(out_ord.data() + pos, ord_p + s, cnt);
            std::memcpy(out_val.data() + pos, val_p + s, size_t(cnt) * sizeof(float));
            std::fill_n(out_rows.data() + pos, cnt, int32_t(i));
            pos += int32_t(cnt);
        }
    }

    Ref sparse_out(PyTuple_Pack(6,
        Ref(bytes(out_off)).x, Ref(bytes(out_lay)).x, Ref(bytes(out_flg)).x,
        Ref(bytes(out_ord)).x, Ref(bytes(out_val)).x, Ref(bytes(out_rows)).x));
    return PyTuple_Pack(10,
        sparse_out.x,
        Ref(bytes(uniq_tags)).x,
        Ref(bytes(uniq_priors)).x,
        Ref(bytes(dst_out)).x,
        Ref(bytes(prior_inv)).x,
        plans_out.x,
        Ref(bytes(tag_inv)).x,
        Ref(bytes(live_out)).x,
        Ref(bytes(hist_out)).x,
        Ref(bytes(act_out)).x);
} ENTRY_END
