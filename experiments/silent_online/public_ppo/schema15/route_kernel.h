// Reverse topological DP for maps with unknown room history.
// Kind ordinals are supplied in routes.KINDS order. Unknown odds propagate
// only along paths with positive mass. Python handles memories with known odds.
struct Summary {
    long long paths = 0;
    int distance = 0;
    int lo[8]{}, hi[8]{}, near[4]{}, cov[2]{}, all[2]{};
    int fires[4]{}, prefix[4]{};
    double odds[4]{};
    bool unknown = false;
};

Obj routes(Obj, Obj args) try {
    Obj graph, roots, kinds, prefix, rooms;
    int fire;
    if (!PyArg_ParseTuple(args, "OOOOOp", &graph, &roots, &kinds, &prefix, &rooms, &fire))
        return nullptr;
    check(size(kinds) == 8 && size(prefix) == 4 && size(rooms) == 4);
    constexpr int inf = 1000000;
    if (size(graph) > 10000) Py_RETURN_NONE;
    std::vector<Summary> dp(size(graph));
    for (int i = int(dp.size()) - 1; i >= 0; --i) {
        Obj row = at(graph, i), edges = at(row, 1);
        int k = integer(at(row, 0));
        bool shop = k == 2, elite = k == 4, rest = k == 5, boss = k == 7;
        Summary& s = dp[i];
        std::fill_n(s.lo, 8, boss ? 0 : inf);
        std::fill_n(s.near, 4, inf);
        std::fill_n(s.fires, 4, -1);
        std::fill_n(s.prefix, 4, inf);
        s.distance = boss ? 0 : inf;
        if (boss) { s.paths = 1; s.fires[0] = 0; }
        if (elite) s.prefix[0] = 0;
        if (rest) { s.near[0] = 1; s.near[2] = s.near[3] = 0; }
        if (shop) s.near[1] = 1;
        s.all[0] = s.all[1] = boss ? 0 : -1;
        for (Py_ssize_t j = 0; !boss && j < size(edges); ++j) {
            int idx = integer(at(edges, j));
            check(idx > i && idx < int(dp.size()), "Invalid public DAG");
            const auto& c = dp[idx];
            if (!c.paths) continue;
            s.paths += c.paths;
            if (s.paths > (1LL << 52)) Py_RETURN_NONE;
            s.distance = std::min(s.distance, c.distance + 1);
            s.unknown |= c.unknown;
            for (int r = 0; r < 8; ++r) {
                s.lo[r] = std::min(s.lo[r], c.lo[r]);
                s.hi[r] = std::max(s.hi[r], c.hi[r]);
            }
            int amount[] = {1, 1, elite, elite || k == 0};
            for (int a = 0; a < 4; ++a) {
                s.near[a] = std::min(s.near[a], c.near[a] + amount[a]);
                int e = std::min(3, a + elite);
                if (c.fires[a] >= 0) s.fires[e] = std::max(s.fires[e], c.fires[a] + rest);
                int f = a | int(shop) | (2 * rest);
                if (!elite) s.prefix[f] = std::min(s.prefix[f], c.prefix[a] + (k == 0));
            }
            for (int f = 0; f < 2; ++f) {
                int next = rest || (f && !elite);
                s.cov[f] = std::max(s.cov[f], c.cov[next] + (elite && f));
                if ((!elite || f) && c.all[next] >= 0)
                    s.all[f] = std::max(s.all[f], c.all[next] + elite);
            }
        }
        if (!s.paths) continue;
        if (k >= 0 && k < 8) { ++s.lo[k]; ++s.hi[k]; }
        s.unknown |= k == 6;
        if (s.unknown) continue;
        if (k >= 0 && k < 4) s.odds[k] = 1.;
        for (Py_ssize_t j = 0; !boss && j < size(edges); ++j) {
            const auto& c = dp[integer(at(edges, j))];
            if (!c.paths) continue;
            double weight = double(c.paths) / s.paths;
            for (int a = 0; a < 4; ++a) s.odds[a] += weight * c.odds[a];
        }
    }
    Ref result(PyTuple_New(size(roots)));
    for (Py_ssize_t j = 0; j < size(roots); ++j) {
        int idx = integer(at(roots, j));
        check(idx >= 0 && idx < int(dp.size()));
        const auto& s = dp[idx];
        Ref out(PyDict_New());
        PyTuple_SET_ITEM(result.x, j, Py_NewRef(out.x));
        if (!s.paths) continue;
        auto put = [&](const char* name, long long x) {
            Ref value(PyLong_FromLongLong(x));
            check(PyDict_SetItemString(out, name, value) == 0);
        };
        auto named = [&](const char* format, Obj label, Obj x) {
            Ref key(PyUnicode_FromFormat(format, label)), value(x);
            check(PyDict_SetItem(out, key, value) == 0);
        };
        put("route.paths", s.paths);
        put("route.boss_distance", s.distance);
        put("route.covered", s.cov[fire]);
        if (s.all[fire] >= 0) put("route.all_covered", s.all[fire]);
        const char* near[] = {"route.nearest_fire", "route.nearest_shop",
                              "route.elites_to_fire", "route.fights_to_fire"};
        const char* fires[] = {"route.fires_0", "route.fires_1", "route.fires_2", "route.fires_3plus"};
        for (int a = 0; a < 4; ++a) {
            if (s.near[a] < inf) put(near[a], s.near[a]);
            if (s.fires[a] >= 0) put(fires[a], s.fires[a]);
            if (s.prefix[a] < inf)
                named("before_elite.%U", at(prefix, a), PyLong_FromLong(s.prefix[a]));
            if (!s.unknown) named("odds.%U", at(rooms, a), PyFloat_FromDouble(s.odds[a]));
        }
        for (int r = 0; r < 8; ++r) {
            named("route.min_%U", at(kinds, r), PyLong_FromLong(s.lo[r]));
            named("route.max_%U", at(kinds, r), PyLong_FromLong(s.hi[r]));
        }
    }
    return Py_NewRef(result.x);
} ENTRY_END
