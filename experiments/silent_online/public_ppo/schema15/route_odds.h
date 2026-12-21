// Conditional public suffixes for one immutable map. No Python objects in the cache.
namespace public_odds {
constexpr char capsule[] = "s15.public_routes";
constexpr int monster=0, shop=2, event=3, unknown=6, boss=7;
constexpr int base[] = {10, 2, 3};
using Counts = std::array<double, 4>;
struct Memory {
    int odds[3];
    bool after_shop, no_monster, event_only;
    unsigned key() const {
        unsigned key = after_shop + 2*no_monster + 4*event_only;
        for (auto v:odds) key = key*101 + v;
        return key;
    }
};
struct Node {
    int kind;
    bool blocked;
    int64_t paths = 0;
    std::vector<int> children;
    std::unordered_map<unsigned, Counts> memo;
};
struct Limit {};
struct Plan {
    std::vector<Node> nodes;
    size_t entries = 0, hits = 0;
    Counts expected(int index, Memory mem) {
        auto& node = nodes[index];
        auto key = mem.key();
        if (auto it = node.memo.find(key); it != node.memo.end()) {
            ++hits;
            return it->second;
        }
        Counts result{};
        auto add = [&](int outcome, double p, Memory next) {
            if (outcome >= 0 && outcome < 4) result[outcome] += p;
            next.after_shop = outcome == shop;
            for (int child:node.children) {
                auto suffix = expected(child, next);
                // Keep exactly the multiply, divide and reduction order of routes.expected.
                double w = p * nodes[child].paths / node.paths;
                for (int i=0; i<4; ++i) result[i] += w * suffix[i];
            }
        };
        if (node.kind != unknown || mem.event_only) {
            add(node.kind == unknown ? event : node.kind, 1., mem);
        } else {
            bool frozen[] = {mem.no_monster, false, node.blocked || mem.after_shop};
            int left = 100;
            for (int k=0; k<=event && left; ++k) {
                int taken = k == event ? left : frozen[k] ? 0 : std::min(left, mem.odds[k]);
                if (!taken) continue;
                left -= taken;
                Memory next = mem;
                // Values above 100 are indistinguishable until reset. Suppressed
                // categories stay frozen, including when a shop blocks a shop.
                for (int i=0; i<3; ++i)
                    if (!frozen[i]) next.odds[i] = i == k ? base[i] : std::min(100,mem.odds[i]+base[i]);
                add(k, taken / 100., next);
            }
        }
        if (entries >= 65536) throw Limit{};
        node.memo.emplace(key, result);
        ++entries;
        return result;
    }
};
void destroy(Obj p) {
    delete static_cast<Plan*>(PyCapsule_GetPointer(p, capsule));
}
} // namespace public_odds

Obj route_plan(Obj, Obj graph_args) try {
    using namespace public_odds;
    Obj graph;
    if (!PyArg_ParseTuple(graph_args, "O", &graph)) return nullptr;
    auto n = size(graph);
    if (n > 256) Py_RETURN_NONE;
    Plan plan;
    plan.nodes.resize(n);
    for (int i=int(n)-1; i>=0; --i) {
        auto& node = plan.nodes[i];
        Obj row = at(graph,i), edges = at(row,1);
        node.kind = integer(at(row,0));
        node.blocked = size(edges) != 0;
        if (node.kind == boss) node.paths = 1;
        for (Py_ssize_t j=0; j<size(edges); ++j) {
            int k = integer(at(edges,j));
            check(k > i && k < n, "Invalid public DAG");
            auto& child = plan.nodes[k];
            node.blocked &= child.kind == shop;
            if (node.kind == boss || !child.paths) continue;
            node.paths += child.paths;
            if (node.paths > (1LL << 52)) Py_RETURN_NONE;
            node.children.push_back(k);
        }
        std::sort(node.children.begin(),node.children.end());
    }
    auto* saved = new Plan(std::move(plan));
    Obj result = PyCapsule_New(saved, capsule, destroy);
    if (!result) delete saved;
    return result;
} ENTRY_END

Obj route_odds(Obj, Obj args) try {
    using namespace public_odds;
    Obj handle, roots, odds;
    int after_shop, no_monster, event_only;
    if (!PyArg_ParseTuple(args, "OOOppp", &handle, &roots, &odds, &after_shop, &no_monster, &event_only))
        return nullptr;
    auto* plan = static_cast<Plan*>(PyCapsule_GetPointer(handle,capsule));
    check(plan && size(odds) == 3);
    Memory mem{{}, bool(after_shop), bool(no_monster), bool(event_only)};
    for (int i=0; i<3; ++i) {
        long v = integer(at(odds,i));
        check(v >= 0 && v <= 100);
        mem.odds[i] = v;
    }
    Ref out(PyTuple_New(size(roots)));
    auto hits = plan->hits, entries = plan->entries;
    for (Py_ssize_t i=0; i<size(roots); ++i) {
        long index = integer(at(roots,i));
        check(index >= 0 && size_t(index) < plan->nodes.size());
        Obj row;
        if (plan->nodes[index].paths) {
            auto a = plan->expected(index, mem);
            row = Py_BuildValue("(dddd)", a[0],a[1],a[2],a[3]);
        } else row = Py_NewRef(Py_None);
        check(row);
        PyTuple_SET_ITEM(out.x,i,row);
    }
    return Py_BuildValue("(Onn)", out.x, Py_ssize_t(plan->hits-hits), Py_ssize_t(plan->entries-entries));
} catch (public_odds::Limit&) { Py_RETURN_NONE; } ENTRY_END
