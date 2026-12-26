// CPython kernels for the decoded public forest. Keep tree order, including
// repeated references to the same immutable subtree, in every output slice.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <unordered_map>
#include "search.cpp"

namespace {
using Obj = PyObject*;
struct Error {};
void check(bool ok, const char* message = "Invalid public record") {
    if (!ok) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, message);
        throw Error{};
    }
}
struct Ref {
    Obj x;
    explicit Ref(Obj value) : x(value) { check(x); }
    Ref(const Ref&) = delete;
    ~Ref() { Py_DECREF(x); }
    operator Obj() const { return x; }
};
#define ATTR(o, name) PyObject_GetAttr(o, [] { \
    static Obj key = PyUnicode_InternFromString(#name); return key; }())
#define ENTRY_END catch (Error&) { return nullptr; } \
    catch (std::bad_alloc&) { return PyErr_NoMemory(); }

Py_ssize_t size(Obj t) {
    check(PyTuple_Check(t), "Expected tuple");
    return PyTuple_GET_SIZE(t);
}
Obj at(Obj t, Py_ssize_t i) {
    check(i >= 0 && i < size(t), "Invalid tuple index");
    return PyTuple_GET_ITEM(t, i);
}
long integer(Obj v) {
    check(PyLong_CheckExact(v), "Expected integer");
    long n = PyLong_AsLong(v);
    check(n != -1 || !PyErr_Occurred());
    return n;
}
bool is(Obj s, const char* name) {
    return PyUnicode_Check(s) && PyUnicode_CompareWithASCIIString(s, name) == 0;
}
bool equal(Obj a, Obj b) {
    int yes = PyObject_RichCompareBool(a, b, Py_EQ);
    check(yes >= 0);
    return yes;
}

// A direct-mapped episode cache owns one strong reference per occupied slot.
// Only frozen, checked records can hit. Rows with preview links always go
// through owner-local validation again, even if their CSR payload is reused.
// Canonical binary key encoder for FastRows episode caches. Preserves exact
// Python types (None, bool, int, float IEEE-754 bits, str UTF-8, dict/list/tuple order).
bool encode_value(Obj o, std::string& out) {
    if (o == Py_None) { out.push_back(0); return true; }
    if (o == Py_True) { out.push_back(1); return true; }
    if (o == Py_False) { out.push_back(2); return true; }
    if (PyLong_CheckExact(o)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (!overflow && (v != -1 || !PyErr_Occurred())) {
            out.push_back(3);
            out.append(reinterpret_cast<const char*>(&v), sizeof(v));
            return true;
        }
        if (PyErr_Occurred()) PyErr_Clear();
        return false;
    }
    if (PyFloat_CheckExact(o)) {
        double v = PyFloat_AS_DOUBLE(o);
        out.push_back(4);
        out.append(reinterpret_cast<const char*>(&v), sizeof(v));
        return true;
    }
    if (PyUnicode_CheckExact(o)) {
        Py_ssize_t len = 0;
        const char* s = PyUnicode_AsUTF8AndSize(o, &len);
        if (!s) return false;
        out.push_back(5);
        uint32_t u = static_cast<uint32_t>(len);
        out.append(reinterpret_cast<const char*>(&u), sizeof(u));
        out.append(s, static_cast<size_t>(len));
        return true;
    }
    if (PyDict_CheckExact(o)) {
        out.push_back(6);
        uint32_t sz = static_cast<uint32_t>(PyDict_GET_SIZE(o));
        out.append(reinterpret_cast<const char*>(&sz), sizeof(sz));
        Py_ssize_t pos = 0;
        Obj k, v;
        while (PyDict_Next(o, &pos, &k, &v)) {
            if (!encode_value(k, out) || !encode_value(v, out)) return false;
        }
        return true;
    }
    if (PyList_CheckExact(o)) {
        out.push_back(7);
        Py_ssize_t sz = PyList_GET_SIZE(o);
        uint32_t u = static_cast<uint32_t>(sz);
        out.append(reinterpret_cast<const char*>(&u), sizeof(u));
        for (Py_ssize_t i = 0; i < sz; ++i)
            if (!encode_value(PyList_GET_ITEM(o, i), out)) return false;
        return true;
    }
    if (PyTuple_CheckExact(o)) {
        out.push_back(8);
        Py_ssize_t sz = PyTuple_GET_SIZE(o);
        uint32_t u = static_cast<uint32_t>(sz);
        out.append(reinterpret_cast<const char*>(&u), sizeof(u));
        for (Py_ssize_t i = 0; i < sz; ++i)
            if (!encode_value(PyTuple_GET_ITEM(o, i), out)) return false;
        return true;
    }
    return false;
}

Obj fast_encode(Obj, Obj obj) try {
    static thread_local std::string buf;
    buf.clear();
    if (buf.capacity() < 4096) buf.reserve(4096);
    if (encode_value(obj, buf))
        return PyBytes_FromStringAndSize(buf.data(), static_cast<Py_ssize_t>(buf.size()));
    check(!PyErr_Occurred());
    // Fallback for uncommon types (e.g., MappingProxyType or big ints).
    Ref json_mod(PyImport_ImportModule("json"));
    Ref dumps(PyObject_GetAttrString(json_mod, "dumps"));
    Ref s(PyObject_CallOneArg(dumps, obj));
    return PyUnicode_AsUTF8String(s);
} ENTRY_END

Obj encode_key(Obj encode, Obj obj) {
    if (PyCFunction_Check(encode) && PyCFunction_GET_FUNCTION(encode) == reinterpret_cast<PyCFunction>(fast_encode))
        return fast_encode(nullptr, obj);
    return PyObject_CallOneArg(encode, obj);
}

struct Entry {
    Obj row = nullptr;
    Obj specs = nullptr;
    bool local = false;
    // Flat CSR arrays avoid byte-unpacking on every cache hit.
    std::vector<uint32_t> ends;
    std::vector<uint16_t> layouts;
    std::vector<uint8_t> masks, ordinals;
    std::vector<float> values;
    // Pre-decoded tags and pinned prior references avoid Python tuple/int
    // extraction on every cache hit. Relative end offsets and preview indices
    // are rebased for each owner.
    struct Part {
        Obj prior;
        int32_t tag_count, end, target;
        float weight;
        Part(Obj p, int32_t tc, int32_t dest, float w)
            : prior(Py_NewRef(p)), tag_count(tc), end(0), target(dest), weight(w) {}
        Part(const Part&) = delete;
        Part(Part&& other) noexcept
            : prior(other.prior), tag_count(other.tag_count), end(other.end),
              target(other.target), weight(other.weight) {
            other.prior = nullptr;
        }
        ~Part() { Py_XDECREF(prior); }
    };
    std::vector<Part> parts;
    std::vector<int32_t> tag_ids;
    ~Entry() { Py_XDECREF(row); Py_XDECREF(specs); }
};
#include "deck_cache.h"

struct PriorTable {
    struct Slot {
        Obj key = nullptr;
        uint32_t gen = 0;
        int32_t value = -1;
    };
    std::vector<Slot> slots;
    uint32_t generation = 0;
    int32_t count = 0;

    PriorTable() : slots(512) {}

    void reset() {
        count = 0;
        if (++generation == 0) {
            for (auto& s : slots) s.gen = 0;
            generation = 1;
        }
    }

    void grow() {
        std::vector<Slot> next(slots.size() * 2);
        const size_t mask = next.size() - 1;
        for (const auto& s : slots) {
            if (s.gen != generation) continue;
            size_t h = (reinterpret_cast<uintptr_t>(s.key) >> 4);
            size_t idx = (h ^ (h >> 8)) & mask;
            while (next[idx].gen == generation) idx = (idx + 1) & mask;
            next[idx] = s;
        }
        slots.swap(next);
    }

    // Returns (slot_index, is_fresh).
    std::pair<int32_t, bool> intern(Obj key) {
        if (size_t(count) * 2 >= slots.size()) grow();
        const size_t mask = slots.size() - 1;
        size_t h = (reinterpret_cast<uintptr_t>(key) >> 4);
        size_t idx = (h ^ (h >> 8)) & mask;
        while (slots[idx].gen == generation) {
            if (slots[idx].key == key) return {slots[idx].value, false};
            idx = (idx + 1) & mask;
        }
        int32_t id = count++;
        slots[idx] = {key, generation, id};
        return {id, true};
    }
};

struct Cache {
    DeckCache deck;
    std::array<Entry,4096> entries;
    struct Prior {
        Obj values = nullptr;
        std::array<float,128> data;
        ~Prior() { Py_XDECREF(values); }
    };
    std::array<Prior,256> priors;
    PriorTable intern_table;
    // Reusable scratch vectors for prepare_actor to avoid per-decision heap churn.
    std::vector<uint32_t> b_offsets;
    std::vector<uint16_t> b_layouts;
    std::vector<uint8_t> b_masks, b_ordinals;
    std::vector<float> b_values;
    std::vector<int32_t> s_ids, s_roots, s_positions, s_refs;
    std::vector<float> s_prior;
    std::vector<int> s_kinds;

    const std::array<float,128>& frozen(Obj values) {
        // The immutable tuple is pinned while resident. Never key by a
        // card ID alone: the same identity can have several prior groups.
        uintptr_t h = reinterpret_cast<uintptr_t>(values) >> 4;
        auto& p = priors[(h ^ (h>>8)) % priors.size()];
        if (p.values != values) {
            check(size(values) == 128);
            Py_CLEAR(p.values);
            for (int j=0; j<128; ++j) {
                double x = PyFloat_AsDouble(at(values,j));
                check(!PyErr_Occurred() && std::isfinite(x));
                p.data[j] = float(x);
            }
            p.values = Py_NewRef(values);
        }
        return p.data;
    }
    Entry& get(Obj row) {
        uintptr_t h = reinterpret_cast<uintptr_t>(row) >> 4;
        auto& e = entries[(h ^ (h>>12)) % entries.size()];
        if (row != e.row) {
            Py_XSETREF(e.row, Py_NewRef(row));
            Py_CLEAR(e.specs);
            e.ends.clear();
            e.layouts.clear();
            e.masks.clear();
            e.ordinals.clear();
            e.values.clear();
            e.parts.clear();
            e.tag_ids.clear();
            e.local = false;
        }
        return e;
    }
};
Cache* cache_ptr(Obj capsule) {
    auto c = static_cast<Cache*>(PyCapsule_GetPointer(capsule, "schema15.rows"));
    check(c);
    return c;
}
Obj new_cache(Obj, Obj) try {
    Cache* c = new Cache();
    Obj result = PyCapsule_New(c, "schema15.rows", [](Obj obj){ delete cache_ptr(obj); });
    if (!result) delete c;
    return result;
} ENTRY_END

bool validate_row(Obj row, Obj board, long vocab, int depth, bool enemy) {
    check(depth <= 2, "Ownership depth exceeds two");
    Ref role(ATTR(row, role)), tags(ATTR(row, tags)), children(ATTR(row, children));
    Ref target(ATTR(row, target));
    if (!depth) {
        check(target == Py_None, "Invalid root");
        enemy = is(role, "enemy");
    }
    if (is(role, "overflow") || is(role, "prior"))
        check(depth && !size(children), "Invalid extra row");
    for (Py_ssize_t i = 0; i < size(tags); ++i) {
        long tag = integer(at(tags, i));
        check(tag > 0 && tag <= vocab, "Out-of-domain public tag");
    }
    if (target != Py_None || is(role, "preview")) {
        check(!enemy && is(role, "preview"), "Invalid preview");
        Ref dest(ATTR(at(board, integer(target)), role));
        check(is(dest, "enemy"), "Invalid target role");
    }
    bool local = target == Py_None;
    for (Py_ssize_t i = 0; i < size(children); ++i)
        local &= validate_row(at(children, i), board, vocab, depth + 1, enemy);
    return local;
}

Obj validate(Obj, Obj args) try {
    Obj d, refs, capsule;
    long vocab;
    if (!PyArg_ParseTuple(args, "OO!lO", &d, &PyDict_Type, &refs, &vocab, &capsule)) return nullptr;
    Cache* cache = cache_ptr(capsule);
    Ref board(ATTR(d, board)), menu(ATTR(d, menu)), pairs(ATTR(d, refs));
    Ref commands(ATTR(d, bindings)), bias(ATTR(d, event_bias)), macro(ATTR(d, macro));
    Ref mode(ATTR(d, mode));
    auto n = size(menu);
    check(size(board) && n && size(pairs) == n && size(commands) == n &&
          size(bias) == n && PyBool_Check(macro) &&
          (equal(mode, Py_False) || equal(mode, Py_True)), "Invalid menu alignment");
    for (Py_ssize_t i = 0; i < size(board); ++i) {
        Obj row = at(board, i);
        auto& entry = cache->get(row);
        if (!entry.local) entry.local = validate_row(row, board, vocab, 0, false);
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        Obj row = at(menu, i), pair = at(pairs, i);
        // A flat pair selector repeats an immutable template. Each binding,
        // bias and address pair must still be checked independently.
        if (!i || row != at(menu, i-1)) {
            auto& entry = cache->get(row);
            if (!entry.local) entry.local = validate_row(row, board, vocab, 0, false);
        }
        Ref role(ATTR(row, role)), kind(ATTR(at(commands, i), kind));
        Obj spec = PyDict_GetItemWithError(refs, role);
        check(spec && equal(role, kind) && size(pair) == 2 &&
              (n <= 1024 || !is(role, "select_cards")), "Invalid menu row");
        check(std::isfinite(PyFloat_AsDouble(at(bias, i))) && !PyErr_Occurred(), "Invalid bias");
        long a = integer(at(pair, 0)), b = integer(at(pair, 1));
        check(a >= -1 && b >= -1 && (a < 0 || a != b), "Invalid local reference");
        Ref first(a < 0 ? Py_NewRef(Py_None) : ATTR(at(board, a), role));
        Ref second(b < 0 ? Py_NewRef(Py_None) : ATTR(at(board, b), role));
        check(equal(first, at(spec, 0)) && PySequence_Contains(at(spec, 1), second) == 1,
              "Wrong reference role");
    }
    return Py_NewRef(d);
} ENTRY_END

template<class T> Obj bytes(const std::vector<T>& v) {
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}
struct Batch {
    std::vector<uint32_t> offsets{0};
    std::vector<uint16_t> layouts;
    std::vector<uint8_t> masks, ordinals;
    std::vector<float> values;

    void cached(Obj row, Obj specs, Entry& entry) {
        if (entry.specs == specs && !entry.ends.empty()) {
            const size_t base = values.size();
            check(base + entry.values.size() <= UINT32_MAX);
            layouts.insert(layouts.end(), entry.layouts.begin(), entry.layouts.end());
            masks.insert(masks.end(), entry.masks.begin(), entry.masks.end());
            ordinals.insert(ordinals.end(), entry.ordinals.begin(), entry.ordinals.end());
            values.insert(values.end(), entry.values.begin(), entry.values.end());
            const size_t n = entry.ends.size();
            const size_t prev = offsets.size();
            offsets.resize(prev + n);
            for (size_t j = 0; j < n; ++j) offsets[prev + j] = uint32_t(base + entry.ends[j]);
            return;
        }
        size_t start = layouts.size();
        append(row, specs, 0);
        size_t count = layouts.size() - start;
        if (count > 64) return;
        Py_CLEAR(entry.specs);
        const auto base = offsets[start];
        entry.ends.resize(count);
        for (size_t j = 0; j < count; ++j) entry.ends[j] = offsets[start + j + 1] - base;
        entry.layouts.assign(layouts.begin() + start, layouts.end());
        entry.masks.assign(masks.begin() + start, masks.end());
        entry.ordinals.assign(ordinals.begin() + base, ordinals.end());
        entry.values.assign(values.begin() + base, values.end());
        entry.specs = Py_NewRef(specs);
    }

    void append(Obj row, Obj specs, int depth, bool descend = true) {
        check(depth <= 2, "Invalid packing depth");
        Ref live(ATTR(row, live)), children(ATTR(row, children));
        Ref lid(ATTR(live, layout_id)), mask(ATTR(live, mask)), pairs(ATTR(live, pairs));
        long id = integer(lid), flags = integer(mask);
        Obj spec = at(specs, id);
        long limit = integer(at(spec, 0)), designated = integer(at(spec, 1));
        check(limit <= 255);
        check(id <= 65535 && flags >= 0 && flags <= 16 &&
              (designated >= 0 || !flags) && (at(spec, 2) == Py_True ||
              flags <= 1 || flags == 16), "Invalid layout or flags");
        layouts.push_back(id);
        masks.push_back(flags);
        long last = -1;
        bool present = false, zero = false;
        for (Py_ssize_t i = 0; i < size(pairs); ++i) {
            Obj pair = at(pairs, i);
            check(size(pair) == 2);
            long j = integer(at(pair, 0));
            check(last < j && j < limit && j <= 255, "Invalid ordinal");
            last = j;
            float x = static_cast<float>(PyFloat_AsDouble(at(pair, 1)));
            check(std::isfinite(x) && !PyErr_Occurred(), "Nonfinite live value");
            if (j == designated) { present = true; zero = x == 0; }
            ordinals.push_back(j);
            values.push_back(x);
        }
        check(designated < 0 || (present == (flags != 16) && zero == bool(flags & 1)),
              "Inconsistent CSR flags");
        check(values.size() <= UINT32_MAX);
        offsets.push_back(values.size());
        if (!descend) return;
        for (Py_ssize_t i = 0; i < size(children); ++i)
            append(at(children, i), specs, depth + 1);
    }
};
Obj pack(Obj, Obj args) try {
    Obj board, menu, specs, capsule;
    if (!PyArg_ParseTuple(args, "OOOO", &board, &menu, &specs, &capsule)) return nullptr;
    Cache* cache = cache_ptr(capsule);
    Batch b;
    b.layouts.reserve(320); b.masks.reserve(320); b.offsets.reserve(321);
    b.values.reserve(1024); b.ordinals.reserve(1024);
    for (Py_ssize_t i = 0; i < size(board); ++i) {
        Obj row = at(board, i);
        auto& ordinary = cache->get(row);
        if (use_deck_cache) cache->deck.pack(b, row, specs, ordinary);
        else b.cached(row, specs, ordinary);
    }
    for (Py_ssize_t i = 0; i < size(menu); ++i) {
        Obj row = at(menu, i);
        b.cached(row, specs, cache->get(row));
    }
    Ref offsets(bytes(b.offsets)), layouts(bytes(b.layouts)), masks(bytes(b.masks));
    Ref ordinals(bytes(b.ordinals)), values(bytes(b.values));
    return PyTuple_Pack(5, offsets.x, layouts.x, masks.x, ordinals.x, values.x);
} ENTRY_END

// Calc occupies dedicated overflow pages. The manifest supplies field order
// and tags. No reconstruction of unchanged main fields is needed.
Obj pages(Obj, Obj args) try {
    Obj values, index, spec, record, sparse;
    if (!PyArg_ParseTuple(args, "O!O!OOO", &PyDict_Type, &values, &PyDict_Type,
                          &index, &spec, &record, &sparse)) return nullptr;
    std::array<Obj, 80> fields{};
    int counts[2]{};
    Py_ssize_t pos = 0;
    Obj k, v;
    while (PyDict_Next(values, &pos, &k, &v)) {
        Obj addr = PyDict_GetItemWithError(index, k);
        check(addr, "Unknown Calc field");
        if (v == Py_None) continue;
        long j = integer(addr);
        check(j >= 0 && j < 80);
        check(PyLong_CheckExact(v) || PyBool_Check(v) ||
              (PyFloat_CheckExact(v) && std::isfinite(PyFloat_AS_DOUBLE(v))), "Invalid scalar");
        fields[j] = v;
        ++counts[j / 40];
    }
    Ref result(PyTuple_New(bool(counts[0]) + bool(counts[1])));
    int page = 0;
    for (int p = 0; p < 2; ++p) {
        if (!counts[p]) continue;
        Obj layout = at(spec, p);
        Ref pairs(PyTuple_New(counts[p]));
        int n = 0;
        for (int j = 0; j < 40; ++j) {
            Obj x = fields[40*p+j];
            if (!x) continue;
            Ref ordinal(PyLong_FromLong(j));
            Ref value(PyBool_Check(x) ? PyLong_FromLong(x == Py_True) : Py_NewRef(x));
            Obj pair = PyTuple_Pack(2, ordinal.x, value.x);
            check(pair);
            PyTuple_SET_ITEM(pairs.x, n++, pair);
        }
        Ref live(PyObject_CallFunctionObjArgs(sparse, at(layout, 0), pairs.x, nullptr));
        Obj child = PyObject_CallFunctionObjArgs(record, at(layout, 1), at(layout, 2), live.x, nullptr);
        check(child);
        PyTuple_SET_ITEM(result.x, page++, child);
    }
    return Py_NewRef(result.x);
} ENTRY_END

// Exact flat two-card menus. Enumerate once in host index order, then
// consume the supplied bindings in their own order, rejecting any drift.
Obj pairs(Obj, Obj args) try {
    Obj choices, actions;
    if (!PyArg_ParseTuple(args, "OO", &choices, &actions)) return nullptr;
    auto n = size(choices);
    check(n >= 2 && n <= 45 && size(actions) == n*(n-1)/2, "Invalid pair menu size");
    Ref expected(PyDict_New()), result(PyTuple_New(size(actions)));
    for (Py_ssize_t i = 0; i < n; ++i) {
        Obj a = at(choices, i);
        for (Py_ssize_t j = i+1; j < n; ++j) {
            Obj b = at(choices, j);
            int swap = PyObject_RichCompareBool(at(b,2), at(a,2), Py_LT);
            check(swap >= 0);
            Ref key(PyUnicode_FromFormat("%S,%S", at(a,0), at(b,0)));
            Ref pair(PyTuple_Pack(2, at(swap ? b : a,1), at(swap ? a : b,1)));
            check(PyDict_SetItem(expected, key, pair) == 0);
        }
    }
    for (Py_ssize_t i = 0; i < size(actions); ++i) {
        Ref kind(ATTR(at(actions,i), kind)), params(ATTR(at(actions,i), args));
        check(PyUnicode_CheckExact(kind.x) && is(kind, "select_cards") &&
              PyDict_Check(params.x) && PyDict_Size(params) == 1, "Invalid command");
        Obj key, val;
        Py_ssize_t pos = 0;
        check(PyDict_Next(params, &pos, &key, &val) && PyUnicode_CheckExact(key) &&
              is(key, "indices") && PyUnicode_CheckExact(val), "Invalid pair arguments");
        Obj pair = PyDict_GetItemWithError(expected, val);
        check(pair, "Missing or duplicate command");
        PyTuple_SET_ITEM(result.x, i, Py_NewRef(pair));
        check(PyDict_DelItem(expected, val) == 0);
    }
    return Py_NewRef(result.x);
} ENTRY_END

// Immutable age-indexed history templates. The encoder sees each raw entry
// on every decision, including new or invalid fields.
Obj timeline(Obj, Obj args) try {
    Obj history, cache, encode, build, record, sparse;
    if (!PyArg_ParseTuple(args, "OO!OOOO", &history, &PyDict_Type, &cache,
                          &encode, &build, &record, &sparse)) return nullptr;
    Ref items(PySequence_Fast(history, "Invalid history"));
    auto n = PySequence_Fast_GET_SIZE(items.x);
    Ref result(PyTuple_New(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        Ref item(PySequence_Fast(PySequence_Fast_GET_ITEM(items.x,i), "Invalid history item"));
        check(PySequence_Fast_GET_SIZE(item.x) == 2);
        Obj kind = PySequence_Fast_GET_ITEM(item.x,0), raw = PySequence_Fast_GET_ITEM(item.x,1);
        Ref encoded(encode_key(encode,raw)), key(PyTuple_Pack(2,kind,encoded.x));
        Ref age(PyLong_FromSsize_t(n-i));
        Obj ages = PyDict_GetItemWithError(cache, key);
        if (!ages) {
            check(!PyErr_Occurred());
            if (PyDict_Size(cache) >= 1024) PyDict_Clear(cache);
            Ref table(PyDict_New()), zero(PyLong_FromLong(0));
            Ref base(PyObject_CallFunctionObjArgs(build,kind,raw,zero.x,nullptr));
            check(PyDict_SetItem(table, Py_None, base) == 0 && PyDict_SetItem(cache,key,table) == 0);
            ages = table;
        }
        check(PyDict_Check(ages));
        Obj row = PyDict_GetItemWithError(ages, age);
        if (!row) {
            Obj base = PyDict_GetItemWithError(ages,Py_None);
            check(base);
            Ref live(ATTR(base, live)), lid(ATTR(live.x, layout_id)), fields(ATTR(live.x, pairs));
            Ref tags(ATTR(base, tags)), children(ATTR(base, children)), role(ATTR(base, role));
            Ref pairs(PyTuple_New(size(fields)));
            Obj first = at(fields,0);
            check(integer(at(first,0)) == 0, "Invalid history layout");
            Obj head = PyTuple_Pack(2,at(first,0),age.x);
            check(head);
            PyTuple_SET_ITEM(pairs.x,0,head);
            for (Py_ssize_t j = 1; j < size(fields); ++j)
                PyTuple_SET_ITEM(pairs.x,j,Py_NewRef(at(fields,j)));
            Ref data(PyObject_CallFunctionObjArgs(sparse,lid.x,pairs.x,nullptr));
            Ref updated(PyObject_CallFunctionObjArgs(record,role.x,tags.x,data.x,Py_None,
                                                     children.x,nullptr));
            if (n-i <= 128) check(PyDict_SetItem(ages, age, updated) == 0);
            PyTuple_SET_ITEM(result.x,i,Py_NewRef(updated.x));
        } else {
            PyTuple_SET_ITEM(result.x,i,Py_NewRef(row));
        }
    }
    return Py_NewRef(result.x);
} ENTRY_END

#include "route_kernel.h"

// Keep the frontier and witness offsets in native memory. Only the chosen
// Play objects are copied into result tuples, preserving the original basis.
Obj solve(Obj, Obj args) try {
    Obj data, variants, keys, reasons, cls;
    if (!PyArg_ParseTuple(args, "O!O!OOO", &PyList_Type, &data, &PyList_Type, &variants,
                          &keys, &reasons, &cls)) return nullptr;
    int input[7 + 8*N + 9*50], out[4 + (H+2)*K]{};
    auto length = PyList_GET_SIZE(data);
    if (length > Py_ssize_t(std::size(input))) Py_RETURN_NONE;
    for (Py_ssize_t i = 0; i < length; ++i) {
        Obj x = PyList_GET_ITEM(data, i);
        if (!PyLong_CheckExact(x)) Py_RETURN_NONE;
        int overflow;
        input[i] = PyLong_AsLongAndOverflow(x, &overflow);
        if (overflow) Py_RETURN_NONE;
    }
    if (!search_v2(input, int(length), out)) Py_RETURN_NONE;
    Ref why(PySet_New(reasons)), fields(PyDict_New()), witnesses(PyDict_New());
    const char* labels[] = {"search_cap", "hidden_draw", "discard_choice"};
    for (int i = 0; i < 3; ++i) {
        if (!out[1+i]) continue;
        Ref label(PyUnicode_FromString(labels[i]));
        check(PySet_Add(why, label) == 0);
    }
    for (int i = 0; i < K; ++i) {
        Obj key = at(keys, i);
        int* entry = out + 4 + (H+2)*i;
        if (PySet_Size(why) && (i < 4 || !entry[0])) continue;
        Ref value(i < 4 ? PyLong_FromLong(entry[0]) : PyBool_FromLong(entry[0]));
        check(PyDict_SetItem(fields, key, value) == 0);
        if (i >= 4 && !entry[0]) continue;
        Ref path(PyTuple_New(entry[1]));
        for (int j = 0; j < entry[1]; ++j) {
            Obj v = PyList_GetItem(variants, entry[j+2]);
            check(v);
            PyTuple_SET_ITEM(path.x, j, Py_NewRef(v));
        }
        check(PyDict_SetItem(witnesses, key, path) == 0);
    }
    Ref labels_list(PySequence_List(why)), nodes(PyLong_FromLong(out[0]));
    check(PyList_Sort(labels_list) == 0);
    Ref sorted(PyList_AsTuple(labels_list));
    return PyObject_CallFunctionObjArgs(cls, fields.x, witnesses.x, nodes.x, sorted.x, nullptr);
} ENTRY_END

#include "route_odds.h"
#include "forest.h"
#include "native_stage.h"
#include "stream_forest.h"
#include "native_projection.h"
#include "combat_projection.h"

Obj deck_cache_stats(Obj, Obj capsule) try {
    const DeckCounts& d = capsule == Py_None ? deck_totals : cache_ptr(capsule)->deck;
    return Py_BuildValue("(KKKK)", d.csr_hits, d.csr_stores, d.parts_hits, d.parts_stores);
} ENTRY_END

PyMethodDef methods[] = {
    {"combat_project", combat_project, METH_VARARGS, nullptr},
    {"new_stream", new_stream, METH_VARARGS, nullptr},
    {"stream_push", stream_push, METH_VARARGS, nullptr},
    {"stream_finish", stream_finish, METH_O, nullptr},
    {"fast_encode", fast_encode, METH_O, nullptr},
    {"route_plan", route_plan, METH_VARARGS, nullptr},
    {"route_odds", route_odds, METH_VARARGS, nullptr},
    {"deck_cache_enabled", deck_cache_enabled, METH_O, nullptr},
    {"deck_cache_stats", deck_cache_stats, METH_O, nullptr},
    {"numeric", numeric, METH_VARARGS, nullptr},
    {"updated", updated, METH_VARARGS, nullptr},
    {"fields", fields, METH_VARARGS, nullptr},
    {"cards", cards, METH_VARARGS, nullptr},
    {"commands", commands, METH_VARARGS, nullptr},
    {"combat_rows", combat_rows, METH_VARARGS, nullptr},
    {"fixed_outcome", fixed_outcome, METH_VARARGS, nullptr},
    {"prepare_actor", prepare_actor, METH_VARARGS, nullptr},
    {"new_cache", new_cache, METH_NOARGS, nullptr},
    {"timeline", timeline, METH_VARARGS, nullptr},
    {"pairs", pairs, METH_VARARGS, nullptr},
    {"solve", solve, METH_VARARGS, nullptr},
    {"routes", routes, METH_VARARGS, nullptr},
    {"validate", validate, METH_VARARGS, nullptr},
    {"forest", forest, METH_VARARGS, nullptr},
    {"forest_block", forest_block, METH_VARARGS, nullptr},
    {"forest_plan", forest_plan, METH_VARARGS, nullptr},
    {"pack", pack, METH_VARARGS, nullptr},
    {"pages", pages, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_s15", nullptr, -1, methods};
}
PyMODINIT_FUNC PyInit__s15() { return PyModule_Create(&module); }
