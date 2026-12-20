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

    template<class T> static void put(std::string& key, T value) {
        key.append(reinterpret_cast<const char*>(&value), sizeof(T));
    }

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
        }
        // Frozen records keep these objects alive for the entire call. Different
        // objects with equal values can only miss sharing, never alias by value.
        std::string key;
        key.reserve(96);
        put(key, level);
        put(key, role.x);
        put(key, relation.x);
        put(key, prior.x);
        put(key, link);
        put(key, size(tags));
        for (Py_ssize_t j=0; j<size(tags); ++j) put(key, integer(at(tags,j)));
        put(key, size(children));
        std::vector<int64_t> child_ids;
        child_ids.reserve(size(children));
        bool reusable = link < 0;
        for (Py_ssize_t j=0; j<size(children); ++j) {
            child_ids.push_back(visit(at(children,j), level-1, board));
            reusable &= independent[child_ids.back()];
            put(key, child_ids.back());
        }

        // Validate every distinct frozen payload before interning. Key on
        // staged FP32 bytes, including ordinals and the designated-field mask.
        csr.append(row, specs, 0, false);
        auto start = csr.offsets[rows.size()];
        auto count = csr.values.size() - start;
        put(key, csr.layouts.back());
        put(key, csr.masks.back());
        if (count) {
            key.append(reinterpret_cast<const char*>(csr.ordinals.data()+start), count);
            key.append(reinterpret_cast<const char*>(csr.values.data()+start), 4*count);
        }
        auto [it, fresh] = ids.try_emplace(std::move(key), rows.size());
        int64_t id = it->second;
        if (reusable) memo.emplace(row, id);
        if (!fresh) {
            csr.offsets.pop_back();
            csr.layouts.pop_back();
            csr.masks.pop_back();
            csr.values.resize(start);
            csr.ordinals.resize(start);
            return id;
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
            auto& e = edges[level-1];
            // Group weights depend on the complete ordered child list. Keep
            // duplicate edges even for identical subtrees.
            if (child_ids.size()==1) {
                e.parents.push_back(id);
                e.children.push_back(child_ids.front());
                e.weights.push_back(1.f);
                return id;
            }
            Ref counts(PyDict_New());
            std::vector<Obj> groups;
            Ref keys(PyList_New(0));
            for (auto child : child_ids) {
                Ref r(ATTR(rows[child], role)), rel(ATTR(rows[child], relation));
                if (is(r, "overflow") || is(r, "prior")) {
                    groups.push_back(nullptr);
                    continue;
                }
                Ref pair(PyTuple_Pack(2, r.x, rel.x));
                check(PyList_Append(keys, pair) == 0);
                groups.push_back(pair.x);
                Obj prev = PyDict_GetItemWithError(counts, pair);
                Ref n(PyLong_FromLong(prev ? integer(prev)+1 : 1));
                check(!PyErr_Occurred() && PyDict_SetItem(counts, pair, n) == 0);
            }
            for (size_t j=0; j<child_ids.size(); ++j) {
                Obj group = groups[j];
                long n = 1;
                if (group) {
                    Obj value = PyDict_GetItemWithError(counts, group);
                    check(value);
                    n = integer(value);
                }
                e.parents.push_back(id);
                e.children.push_back(child_ids[j]);
                e.weights.push_back(float(1.0/std::sqrt(double(n))));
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
    for (Py_ssize_t i=0; i<size(decisions); ++i) {
        Obj d = at(decisions,i);
        Ref params(Py_BuildValue("(OOlO)", d, refs, vocab, capsule));
        Ref valid(validate(nullptr, params));
        Ref board(ATTR(d, board)), menu(ATTR(d, menu));
        std::vector<int64_t> ids(size(board), -1);
        for (Py_ssize_t j=0; j<size(board); ++j) {
            Ref role(ATTR(at(board,j), role));
            if (is(role, "enemy")) ids[j] = f.visit(at(board,j), 2, ids);
        }
        for (Py_ssize_t j=0; j<size(board); ++j)
            if (ids[j] < 0) ids[j] = f.visit(at(board,j), 5, ids);
        for (Py_ssize_t j=0; j<size(menu); ++j)
            ids.push_back(f.visit(at(menu,j), 5, ids));
        Ref data(bytes(ids));
        PyTuple_SET_ITEM(roots.x, i, Py_NewRef(data.x));
    }
    Ref rows(PyTuple_New(f.rows.size())), levels(PyTuple_New(6));
    for (size_t j=0; j<f.rows.size(); ++j) PyTuple_SET_ITEM(rows.x,j,Py_NewRef(f.rows[j]));
    for (int j=0; j<6; ++j) {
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
