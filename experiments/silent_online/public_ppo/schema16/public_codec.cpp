// Optional CPython accelerator for the existing S16 public JSON receipt.
// Only exact builtins take the fast path. Other inputs use the Python oracle.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <charconv>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <vector>
#include <cmath>
#include <string>
#include <new>
#include <memory>
#include <array>
#include <cstring>

namespace {
struct Unsupported {};
struct PythonError {};
struct Different {};

struct Ref {
    PyObject *p;
    explicit Ref(PyObject *v): p(v) { if (!p) throw PythonError{}; }
    ~Ref() { Py_DECREF(p); }
    Ref(const Ref &) = delete;
    operator PyObject *() const { return p; }
};
struct Fields {
    PyObject *role, *tags, *live, *layout, *mask, *pairs, *identity, *prior, *level;
    PyObject *relation, *target, *children, *kind, *args;
};
Fields keys{};

template<typename F> PyObject *checked(F f) {
    try { return f(); }
    catch (Unsupported &) { Py_RETURN_NOTIMPLEMENTED; }
    catch (Different &) { Py_RETURN_FALSE; }
    catch (PythonError &) { return nullptr; }
    catch (const std::bad_alloc &) { return PyErr_NoMemory(); }
    catch (...) {
        PyErr_SetString(PyExc_ValueError, "Invalid public serialization");
        return nullptr;
    }
}

PyObject *bytes(const std::string &s) {
    return PyBytes_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
}

struct Json {
    std::string out;
    // Ratios, probabilities and page counts repeat across adjacent frames.
    // Key the original CPython spelling on every bit of a finite binary64.
    // This bounded table stores plain text only, and is used under the GIL.
    struct Decimal {
        uint64_t bits = 0;
        size_t length = 0;
        char text[32];
    };
    void decimal(PyObject *v, double x) {
        static Decimal table[1024];
        uint64_t bits;
        static_assert(sizeof(bits) == sizeof(x));
        std::memcpy(&bits,&x,sizeof(bits));
        auto &slot = table[((bits ^ (bits>>32))*0x9e3779b97f4a7c15ull) >> 54];
        if (slot.length && slot.bits == bits) {
            out.append(slot.text,slot.length);
            return;
        }
        Ref repr(PyObject_Repr(v));
        auto n = size_t(PyUnicode_GET_LENGTH(repr.p));
        auto *p = reinterpret_cast<const char *>(PyUnicode_1BYTE_DATA(repr.p));
        out.append(p,n);
        if (n <= sizeof(slot.text)) {
            std::memcpy(slot.text,p,n);
            slot.bits = bits;
            slot.length = n;
        }
    }
    void quoted(const char *p, Py_ssize_t size) {
        out += '"';
        const char *start = p, *end = p + size;
        for (; p < end; ++p) {
            unsigned char ch = *p;
            if (ch < 32 || ch >= 127) throw Unsupported{};
            if (ch == '"' || ch == '\\') {
                out.append(start, p);
                out += '\\';
                start = p;
            }
        }
        out.append(start, end);
        out += '"';
    }
    void text(PyObject *v) {
        if (!PyUnicode_CheckExact(v) || !PyUnicode_IS_ASCII(v)) throw Unsupported{};
        quoted(reinterpret_cast<const char *>(PyUnicode_1BYTE_DATA(v)), PyUnicode_GET_LENGTH(v));
    }
    void number(PyObject *v) {
        if (PyLong_CheckExact(v)) {
            int overflow = 0;
            long long x = PyLong_AsLongLongAndOverflow(v, &overflow);
            if (!overflow) {
                char buf[32];
                auto r = std::to_chars(buf, buf + sizeof(buf), x);
                out.append(buf, r.ptr);
                return;
            }
        } else if (!PyFloat_CheckExact(v) || !std::isfinite(PyFloat_AS_DOUBLE(v))) {
            throw Unsupported{};
        } else {
            double x = PyFloat_AS_DOUBLE(v);
            // CPython uses decimal .0 for all exactly integral floats in this
            // range. Preserve signed zero and defer all other spellings.
            if (std::abs(x) <= 1000000000. && double(int(x)) == x) {
                if (!x && std::signbit(x)) out += '-';
                char buf[16];
                auto r = std::to_chars(buf,buf+sizeof(buf),int(x));
                out.append(buf,r.ptr);
                out += ".0";
                return;
            }
            return decimal(v,x);
        }
        // Integers outside signed 64-bit range.
        Ref repr(PyObject_Repr(v));
        out.append(reinterpret_cast<const char *>(PyUnicode_1BYTE_DATA(repr.p)),
                   PyUnicode_GET_LENGTH(repr.p));
    }
    void value(PyObject *v, bool immutable = false, int depth = 0) {
        if (depth > 20) throw Unsupported{};
        if (v == Py_None) out += "null";
        else if (v == Py_True) out += "true";
        else if (v == Py_False) out += "false";
        else if (PyUnicode_CheckExact(v)) text(v);
        else if (PyTuple_CheckExact(v) || (!immutable && PyList_CheckExact(v))) {
            out += '[';
            bool tuple = PyTuple_CheckExact(v);
            Py_ssize_t n = tuple ? PyTuple_GET_SIZE(v) : PyList_GET_SIZE(v);
            for (Py_ssize_t i = 0; i < n; ++i) {
                if (i) out += ',';
                value(tuple ? PyTuple_GET_ITEM(v, i) : PyList_GET_ITEM(v, i), immutable, depth+1);
            }
            out += ']';
        } else if (!immutable && PyDict_CheckExact(v)) {
            out += '{';
            Ref names(PyDict_Keys(v));
            Py_ssize_t n = PyList_GET_SIZE(names.p);
            for (Py_ssize_t i = 0; i < n; ++i)
                if (!PyUnicode_CheckExact(PyList_GET_ITEM(names.p, i))) throw Unsupported{};
            if (PyList_Sort(names) < 0) throw PythonError{};
            for (Py_ssize_t i = 0; i < n; ++i) {
                if (i) out += ',';
                PyObject *key = PyList_GET_ITEM(names.p, i);
                text(key);
                out += ':';
                PyObject *item = PyDict_GetItemWithError(v, key);
                if (!item) {
                    if (PyErr_Occurred()) throw PythonError{};
                    throw Unsupported{};
                }
                value(item, false, depth+1);
            }
            out += '}';
        } else number(v);
    }
};

// The lane cache holds immutable JSON and field tuples. Larger recurring
// branches keep weak references only, checked independently on every hit.
constexpr Py_ssize_t width = 9;
constexpr size_t slots = 2048;
constexpr size_t max_prefix = 768;
constexpr const char *cache_name = "schema16.public-fields.v1";
struct Prefix {
    PyObject *values = nullptr;
    PyObject *encoded = nullptr;
    uint64_t serial = 0;
    size_t age_first = 0, age_last = 0;
    ~Prefix() { Py_XDECREF(values); Py_XDECREF(encoded); }
};
struct Hint {
    uintptr_t address = 0;
    uint64_t row = 0, live = 0, prior = 0, serial = 0;
    Prefix *prefix = nullptr;
};
struct Branch {
    struct Note { PyObject *weak; PyTypeObject *type; uint64_t stamp; };
    std::vector<Note> notes;
    std::string json;
    uintptr_t seen = 0;
    void clear() {
        for (auto v : notes) Py_DECREF(v.weak);
        notes.clear();
        json.clear();
    }
    ~Branch() { clear(); }
};
struct Cache {
    Prefix table[slots];
    Hint hints[slots];
    Branch branches[512];
    PyObject *spec = nullptr;
    ~Cache() { Py_XDECREF(spec); }
    size_t branches_hit = 0, reused_owners = 0;
    Branch &branch(PyObject *r) {
        auto key = reinterpret_cast<uintptr_t>(r) >> 4;
        return branches[(key * 0x9e3779b97f4a7c15ull) >> 55];
    }
    Hint &hint(PyObject *r) {
        auto key = reinterpret_cast<uintptr_t>(r) >> 4;
        return hints[(key * 0x9e3779b97f4a7c15ull) >> 53];
    }
    size_t hits = 0, misses = 0, size = 0;
    Prefix *bucket(PyObject *const *items) {
        auto slot = [](PyObject *p) { return reinterpret_cast<uintptr_t>(p) >> 4; };
        PyObject *pairs = items[4];
        // The S15 timeline increments just the age of an observed row.
        // Keep related prefixes in the same bucket even when that head changes.
        PyObject *anchor = PyTuple_CheckExact(pairs) && PyTuple_GET_SIZE(pairs)>1 ?
                           PyTuple_GET_ITEM(pairs,1) : pairs;
        uintptr_t h = slot(anchor) * 31 + slot(items[1]) * 17 + slot(items[5]) + slot(items[0])
                    + slot(items[2]) * 11 + slot(items[8]) * 67;
        return &table[((h * 0x9e3779b97f4a7c15ull) >> 55) * 4];
    }
};
Cache *get_cache(PyObject *cap) {
    auto *cache = static_cast<Cache *>(PyCapsule_GetPointer(cap, cache_name));
    if (!cache) throw PythonError{};
    return cache;
}
void release_cache(PyObject *cap) {
    if (PyCapsule_IsValid(cap, cache_name))
        delete static_cast<Cache *>(PyCapsule_GetPointer(cap, cache_name));
}
PyObject *make_cache(PyObject *, PyObject *) {
    return checked([]() -> PyObject * {
        auto *cache = new Cache();
        auto *cap = PyCapsule_New(cache, cache_name, release_cache);
        if (!cap) delete cache;
        return cap;
    });
}
PyObject *cache_info(PyObject *, PyObject *cap) {
    return checked([&]() {
        auto *cache = get_cache(cap);
        return Py_BuildValue("(nnnn)", Py_ssize_t(cache->hits), Py_ssize_t(cache->misses),
                             Py_ssize_t(cache->size), Py_ssize_t(slots));
    });
}
PyObject *branch_info(PyObject *, PyObject *cap) {
    return checked([&]() {
        auto *cache = get_cache(cap);
        return Py_BuildValue("(nn)", Py_ssize_t(cache->branches_hit), Py_ssize_t(cache->reused_owners));
    });
}
bool equal_fields(PyObject *values, PyObject *const *items) {
    if (!values || !PyTuple_CheckExact(values) || PyTuple_GET_SIZE(values) != width) return false;
    for (Py_ssize_t i = 0; i < width; ++i)
        if (PyTuple_GET_ITEM(values, i) != items[i]) return false;
    return true;
}
// An optional current-frame proof for plain, versioned dataclass dictionaries.
// The proof owns just the current frame. If anything changes, re-encode
// both trees independently and compare their original canonical bytes.
struct TreeProof {
    static constexpr const char *name = "schema16.current-records.v1";
    struct Owner { PyObject *object; PyTypeObject *type; uint64_t stamp; };
    std::vector<Owner> owners;
    PyObject *board = nullptr, *menu = nullptr, *spec = nullptr, *a = nullptr, *b = nullptr;
    bool complete = true;
    TreeProof() = default;
    TreeProof(const TreeProof &) = delete;
    ~TreeProof() {
        for (auto &v : owners) Py_DECREF(v.object);
        Py_XDECREF(spec);
        Py_XDECREF(board);
        Py_XDECREF(menu);
        Py_XDECREF(a);
        Py_XDECREF(b);
    }
    static uint64_t stamp(PyObject *dict) {
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
        if (PyDict_CheckExact(dict)) return reinterpret_cast<PyDictObject *>(dict)->ma_version_tag;
#else
        (void)dict;
#endif
        return 0;
    }
    void capture(PyObject *obj, PyObject *dict) {
        auto id = stamp(dict);
        if (!id || owners.size() >= 4096) complete = false;
        if (complete) {
            owners.push_back({obj,Py_TYPE(obj),id});
            Py_INCREF(obj);
        }
    }
    bool unchanged(PyObject *x, PyObject *y) const {
        if (!complete || x != board || y != menu) return false;
        for (auto &v : owners) {
            if (Py_TYPE(v.object) != v.type) return false;
            Ref current(PyObject_GenericGetDict(v.object,nullptr));
            if (stamp(current) != v.stamp) return false;
        }
        return true;
    }
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
    // The top-level object must still own the same exact children tuple.
    // Every Record, Sparse and prior is verified, including all descendants.
    // No address is dereferenced from a previous frame. Dead owners miss.
    bool reuse(PyObject *root, const Branch &branch) {
        if (branch.notes.empty() || PyWeakref_GET_OBJECT(branch.notes.front().weak) != root
            || owners.size() + branch.notes.size() > 4096) return false;
        const auto start = owners.size();
        for (auto &v : branch.notes) {
            auto *obj = PyWeakref_GET_OBJECT(v.weak);
            if (obj == Py_None || Py_TYPE(obj) != v.type) break;
            Ref current(PyObject_GenericGetDict(obj, nullptr));
            if (stamp(current) != v.stamp) break;
            owners.push_back({obj,v.type,v.stamp});
            Py_INCREF(obj);
        }
        if (owners.size() - start == branch.notes.size()) return true;
        while (owners.size() > start) {
            Py_DECREF(owners.back().object);
            owners.pop_back();
        }
        return false;
    }
    void remember(Branch &branch, size_t start, const std::string &out, size_t pos) {
        auto n = owners.size() - start;
        if (!complete || n < 4 || n > 512 || out.size()-pos > 24576) return;
        if (n < 12) {
            // Avoid populating the small-branch table with one-off action
            // and history rows. A repeated address only permits insertion.
            auto address = reinterpret_cast<uintptr_t>(owners[start].object);
            if (branch.seen != address) { branch.seen = address; return; }
        }
        for (auto i=start; i<owners.size(); ++i)
            if (owners[i].type->tp_weaklistoffset <= 0) return;
        branch.clear();
        branch.notes.reserve(n);
        try {
            for (auto i=start; i<owners.size(); ++i) {
                auto &v = owners[i];
                Ref weak(PyWeakref_NewRef(v.object, nullptr));
                branch.notes.push_back({Py_NewRef(weak.p),v.type,v.stamp});
            }
            branch.json.assign(out,pos,std::string::npos);
        } catch (...) {
            branch.clear();
            throw;
        }
    }
#endif
    static void release(PyObject *cap) {
        if (PyCapsule_IsValid(cap,name))
            delete static_cast<TreeProof *>(PyCapsule_GetPointer(cap,name));
    }
};

// Dataclasses produced by the pinned encoder are plain, ordered dictionaries.
// Check every field by name when a new version appears. Avoid
// allocating a reference and doing a Python descriptor lookup per attribute.
// Unusual layouts or objects use ordinary lookup, including descriptor calls.
struct Layout {
    TreeProof *guard = nullptr;
    PyTypeObject *record = nullptr, *live = nullptr, *prior = nullptr;
    static bool ordinary(PyTypeObject *type, std::initializer_list<PyObject *> names) {
        if (type->tp_base != &PyBaseObject_Type || type->tp_getattro != PyObject_GenericGetAttr
            || !type->tp_dict || !type->tp_dictoffset) return false;
        for (auto *key : names) {
            PyObject *item = PyDict_GetItemWithError(type->tp_dict, key);
            if (PyErr_Occurred()) throw PythonError{};
            if (item && Py_TYPE(item)->tp_descr_set) return false;
        }
        return true;
    }
    explicit Layout(PyObject *spec) {
        if (!PyTuple_CheckExact(spec) || PyTuple_GET_SIZE(spec) != 4) return;
        for (int i=0; i<3; ++i) if (!PyType_CheckExact(PyTuple_GET_ITEM(spec,i))) return;
        auto cls = [&](int i) { return reinterpret_cast<PyTypeObject *>(PyTuple_GET_ITEM(spec,i)); };
        if (!ordinary(cls(0), {keys.role, keys.tags, keys.live, keys.prior, keys.children,
                                keys.relation, keys.target}) ||
            !ordinary(cls(1), {keys.layout, keys.pairs, keys.mask}) ||
            !ordinary(cls(2), {keys.identity, keys.level})) return;
        PyObject *prop = PyDict_GetItemWithError(cls(0)->tp_dict, keys.identity);
        if (PyErr_Occurred()) throw PythonError{};
        if (prop != PyTuple_GET_ITEM(spec,3) || Py_TYPE(prop) != &PyProperty_Type) return;
        if (cls(2)->tp_as_number && cls(2)->tp_as_number->nb_bool) return;
        if (cls(2)->tp_as_mapping && cls(2)->tp_as_mapping->mp_length) return;
        if (cls(2)->tp_as_sequence && cls(2)->tp_as_sequence->sq_length) return;
        record = cls(0); live = cls(1); prior = cls(2);
    }
    bool read(PyObject *obj, std::initializer_list<PyObject *> names, PyObject **values) const {
        Ref dict(PyObject_GenericGetDict(obj, nullptr));
        if (!PyDict_CheckExact(dict.p)) return false;
        Py_ssize_t pos=0;
        PyObject *key;
        for (auto *name : names) {
            if (!PyDict_Next(dict, &pos, &key, values++) || key != name) return false;
        }
        if (guard) guard->capture(obj,dict);
        return true;
    }
    bool fields(PyObject *obj, PyObject **items, PyObject *&children) const {
        if (Py_TYPE(obj) != record) return false;
        PyObject *r[7], *s[3], *p[2] = {Py_None, Py_None};
        if (!read(obj, {keys.role, keys.tags, keys.live, keys.prior, keys.children,
                         keys.relation, keys.target}, r)) return false;
        if (Py_TYPE(r[2]) != live || !read(r[2], {keys.layout, keys.pairs, keys.mask}, s)) return false;
        if (r[3] != Py_None && (Py_TYPE(r[3]) != prior ||
                !read(r[3], {keys.identity, keys.level}, p))) return false;
        items[0] = r[0]; items[1] = r[1]; items[2] = s[0]; items[3] = s[2]; items[4] = s[1];
        items[5] = p[0]; items[6] = p[1]; items[7] = r[5]; items[8] = r[6];
        children = r[4];
        return true;
    }
    // A row dictionary version covers its scalar/tuple fields and the
    // references to its children, sparse values and prior. Those objects
    // have independent lifetimes and must each be checked separately.
    bool reuse(PyObject *obj, const Hint &h, PyObject *&nested) const {
        if (h.address != reinterpret_cast<uintptr_t>(obj) || !h.prefix ||
                h.prefix->serial != h.serial) return false;
        Ref row(PyObject_GenericGetDict(obj, nullptr));
        if (TreeProof::stamp(row) != h.row) return false;
        PyObject *s = PyDict_GetItemWithError(row, keys.live);
        PyObject *p = PyDict_GetItemWithError(row, keys.prior);
        nested = PyDict_GetItemWithError(row, keys.children);
        if (PyErr_Occurred()) throw PythonError{};
        if (!s || Py_TYPE(s) != live || !p || !nested) return false;
        Ref values(PyObject_GenericGetDict(s, nullptr));
        if (TreeProof::stamp(values) != h.live) return false;
        if (h.prior) {
            if (Py_TYPE(p) != prior) return false;
            Ref info(PyObject_GenericGetDict(p, nullptr));
            if (TreeProof::stamp(info) != h.prior) return false;
            guard->capture(obj,row);
            guard->capture(s,values);
            guard->capture(p,info);
            return true;
        } else if (p != Py_None) return false;
        guard->capture(obj,row);
        guard->capture(s,values);
        return true;
    }
};
template<bool record> struct Rows : Json {
    PyObject *proof;
    Cache *cache;
    Layout layout;
    Py_ssize_t pos = 0;
    explicit Rows(PyObject *refs, PyObject *spec, Cache *c=nullptr):
        proof(refs), cache(c), layout(spec) {}
    void token(PyObject *v) {
        if (proof && PyList_Append(proof, v) < 0) throw PythonError{};
    }
    PyObject *next() {
        if (pos >= PyTuple_GET_SIZE(proof)) throw Different{};
        return PyTuple_GET_ITEM(proof, pos++);
    }
    // This shortcut is only available to a current-frame ownership proof.
    // Compare every immutable input by identity except the first sparse pair,
    // which is serialized anew. The changed bytes never update a version hint.
    bool changed_head(const Prefix &slot, PyObject *const *items) {
        if (proof || !slot.age_last || !PyTuple_CheckExact(items[4])) return false;
        auto *values = slot.values;
        auto *prev = PyTuple_GET_ITEM(values,4);
        const auto n = PyTuple_GET_SIZE(prev);
        if (PyTuple_GET_SIZE(items[4]) != n) return false;
        for (int j=0; j<width; ++j)
            if (j != 4 && PyTuple_GET_ITEM(values,j) != items[j]) return false;
        for (Py_ssize_t j=1; j<n; ++j)
            if (PyTuple_GET_ITEM(prev,j) != PyTuple_GET_ITEM(items[4],j)) return false;
        const auto *raw=PyBytes_AS_STRING(slot.encoded);
        out.append(raw,slot.age_first);
        value(PyTuple_GET_ITEM(items[4],0),true,1);
        out.append(raw+slot.age_last,size_t(PyBytes_GET_SIZE(slot.encoded))-slot.age_last);
        return true;
    }
    Prefix *prefix(PyObject *const *items) {
        if constexpr (!record) {
            if (!equal_fields(next(), items)) throw Different{};
            return nullptr;
        }
        Prefix *slot = nullptr;
        if (cache) {
            Prefix *bucket = cache->bucket(items);
            for (int i=0; i<4; ++i) {
                slot = &bucket[i];
                if (!slot->values) break;
                if (equal_fields(slot->values, items)) {
                    ++cache->hits;
                    token(slot->values);
                    out.append(PyBytes_AS_STRING(slot->encoded), PyBytes_GET_SIZE(slot->encoded));
                    return slot;
                }
                if (changed_head(*slot,items)) {
                    ++cache->hits;
                    return nullptr;
                }
            }
            if (slot->values) slot = &bucket[cache->misses & 3];
        }
        if (cache) ++cache->misses;
        auto start = out.size();
        size_t first=0, last=0;
        Ref values(PyTuple_New(width));
        for (Py_ssize_t i = 0; i < width; ++i) {
            if (i) out += ',';
            if (i==4 && !proof && PyTuple_CheckExact(items[i]) && PyTuple_GET_SIZE(items[i])>1) {
                out += '[';
                first=out.size()-start;
                value(PyTuple_GET_ITEM(items[i],0),true,1);
                last=out.size()-start;
                for (Py_ssize_t j=1; j<PyTuple_GET_SIZE(items[i]); ++j) {
                    out += ',';
                    value(PyTuple_GET_ITEM(items[i],j),true,1);
                }
                out += ']';
            } else value(items[i], true);
            PyTuple_SET_ITEM(values.p, i, Py_NewRef(items[i]));
        }
        token(values);
        auto size = out.size() - start;
        if (slot && size <= max_prefix) {
            Ref encoded(PyBytes_FromStringAndSize(out.data()+start, Py_ssize_t(size)));
            if (!slot->values) ++cache->size;
            Py_XSETREF(slot->values, Py_NewRef(values.p));
            Py_XSETREF(slot->encoded, Py_NewRef(encoded.p));
            slot->age_first=first;
            slot->age_last=last;
            slot->serial = cache->misses;
            return slot;
        }
        return nullptr;
    }
    void children(PyObject *seq, int depth) {
        if constexpr (record) {
            if (!proof && depth < 12 && PyTuple_CheckExact(seq) && !PyTuple_GET_SIZE(seq)) {
                out += ",[]";
                return;
            }
            out += ',';
        }
        rows(seq,depth+1);
    }
    void rows(PyObject *seq, int depth=0) {
        if (!PyTuple_CheckExact(seq) || depth > 12) throw Unsupported{};
        if constexpr (record) { token(seq); out += '['; }
        else if (next() != seq) throw Different{};
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(seq); ++j) {
            PyObject *r = PyTuple_GET_ITEM(seq, j);
            if constexpr (record) out += j ? ",[" : "[";
            Branch *branch = nullptr;
            size_t owner_start = 0, out_start = out.size();
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
            if constexpr (record) {
                if (!depth && cache && layout.guard && layout.guard->complete && Py_TYPE(r) == layout.record) {
                    branch = &cache->branch(r);
                    owner_start = layout.guard->owners.size();
                    if (layout.guard->reuse(r,*branch)) {
                        ++cache->branches_hit;
                        cache->reused_owners += branch->notes.size();
                        out += branch->json;
                        continue;
                    }
                }
            }
#endif
            auto close = [&] {
                out += ']';
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
                if (branch) layout.guard->remember(*branch,owner_start,out,out_start);
#else
                (void)branch; (void)owner_start; (void)out_start;
#endif
            };
            PyObject *actual[width], *nested;
            Hint *hint = nullptr;
            if constexpr (record) {
                if (cache && layout.guard && layout.guard->complete && Py_TYPE(r) == layout.record) {
                    hint = &cache->hint(r);
                    if (layout.reuse(r,*hint,nested)) {
                        auto *slot = hint->prefix;
                        token(slot->values);
                        ++cache->hits;
                        out.append(PyBytes_AS_STRING(slot->encoded), PyBytes_GET_SIZE(slot->encoded));
                        children(nested,depth);
                        close();
                        continue;
                    }
                }
            }
            size_t start = hint ? layout.guard->owners.size() : 0;
            if (layout.fields(r, actual, nested)) {
                auto *slot = prefix(actual);
                if (slot && hint && layout.guard->complete) {
                    const auto &v = layout.guard->owners;
                    *hint = {reinterpret_cast<uintptr_t>(r),v[start].stamp,v[start+1].stamp,
                             v.size()==start+3 ? v[start+2].stamp : 0,slot->serial,slot};
                }
                children(nested,depth);
                if constexpr (record) close();
                continue;
            }
            if (layout.guard) layout.guard->complete = false;
            Ref role(PyObject_GetAttr(r, keys.role));
            Ref tags(PyObject_GetAttr(r, keys.tags));
            Ref live(PyObject_GetAttr(r, keys.live));
            Ref layout(PyObject_GetAttr(live, keys.layout));
            Ref mask(PyObject_GetAttr(live, keys.mask));
            Ref pairs(PyObject_GetAttr(live, keys.pairs));
            Ref identity(PyObject_GetAttr(r, keys.identity));
            Ref prior(PyObject_GetAttr(r, keys.prior));
            if (prior.p != Py_None && PyObject_IsTrue(prior) != 1) {
                if (PyErr_Occurred()) throw PythonError{};
                throw Unsupported{};
            }
            Ref level(prior.p == Py_None ? Py_NewRef(Py_None) : PyObject_GetAttr(prior, keys.level));
            Ref relation(PyObject_GetAttr(r, keys.relation));
            Ref target(PyObject_GetAttr(r, keys.target));
            PyObject *items[width] = {role, tags, layout, mask, pairs, identity, level, relation, target};
            prefix(items);
            Ref children(PyObject_GetAttr(r, keys.children));
            if constexpr (record) out += ',';
            rows(children, depth+1);
            if constexpr (record) out += ']';
        }
        if constexpr (record) out += ']';
    }
};

// Batch the inventory reads. These are transient content keys, so there is
// no current-decision proof or ownership beyond the returned immutable bytes.
PyObject *card_keys(PyObject *, PyObject *args) {
    PyObject *cards, *cache, *spec;
    if (!PyArg_ParseTuple(args, "OOO", &cards, &cache, &spec)) return nullptr;
    return checked([&]() -> PyObject * {
        if (!PyTuple_CheckExact(cards)) throw Unsupported{};
        Rows<true> writer(nullptr,spec,get_cache(cache));
        if (!writer.layout.record) throw Unsupported{};
        Ref result(PyTuple_New(PyTuple_GET_SIZE(cards)));
        for (Py_ssize_t j=0; j<PyTuple_GET_SIZE(cards); ++j) {
            PyObject *card = PyTuple_GET_ITEM(cards,j);
            if (Py_TYPE(card) != writer.layout.record) throw Unsupported{};
            Ref one(PyTuple_Pack(1,card));
            writer.out.clear();
            writer.rows(one);
            Ref key(bytes(writer.out));
            PyTuple_SET_ITEM(result.p,j,Py_NewRef(key.p));
        }
        return Py_NewRef(result.p);
    });
}

PyObject *records(PyObject *, PyObject *args) {
    PyObject *board, *menu, *cache = Py_None, *spec = Py_None;
    if (!PyArg_ParseTuple(args, "OO|OO", &board, &menu, &cache, &spec)) return nullptr;
    return checked([&]() {
        Ref refs(PyList_New(0));
        Rows<true> writer(refs, spec, cache == Py_None ? nullptr : get_cache(cache));
        std::unique_ptr<TreeProof> guard;
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
        if (writer.layout.record) {
            guard = std::make_unique<TreeProof>();
            guard->owners.reserve(1024);
            writer.layout.guard = guard.get();
            writer.proof = nullptr;
            if (writer.cache) {
                auto *c = writer.cache;
                if (!c->spec) c->spec = Py_NewRef(spec);
                else if (c->spec != spec) writer.cache = nullptr;
            }
        }
#endif
        writer.out.reserve(16384);
        writer.rows(board);
        Ref a(bytes(writer.out));
        writer.out.clear();
        writer.rows(menu);
        Ref b(bytes(writer.out));
        if (guard) {
            guard->spec = Py_NewRef(spec);
            guard->board = Py_NewRef(board);
            guard->menu = Py_NewRef(menu);
            guard->a = Py_NewRef(a.p);
            guard->b = Py_NewRef(b.p);
            Ref cap(PyCapsule_New(guard.get(),TreeProof::name,TreeProof::release));
            guard.release();
            return PyTuple_Pack(3,a.p,b.p,cap.p);
        }
        Ref proof(PyList_AsTuple(refs));
        return PyTuple_Pack(3, a.p, b.p, proof.p);
    });
}

PyObject *matches(PyObject *, PyObject *args) {
    PyObject *board, *menu, *proof, *spec = Py_None;
    if (!PyArg_ParseTuple(args, "OOO|O", &board, &menu, &proof, &spec)) return nullptr;
    return checked([&]() -> PyObject * {
        if (PyCapsule_IsValid(proof,TreeProof::name)) {
            auto *guard=static_cast<TreeProof *>(PyCapsule_GetPointer(proof,TreeProof::name));
            if (guard->spec == spec && Layout(spec).record && guard->unchanged(board,menu)) Py_RETURN_TRUE;
            Rows<true> writer(nullptr,spec);
            writer.rows(board);
            if (writer.out.size() != size_t(PyBytes_GET_SIZE(guard->a)) ||
                std::memcmp(writer.out.data(),PyBytes_AS_STRING(guard->a),writer.out.size())) Py_RETURN_FALSE;
            writer.out.clear();
            writer.rows(menu);
            return PyBool_FromLong(writer.out.size() == size_t(PyBytes_GET_SIZE(guard->b)) &&
                !std::memcmp(writer.out.data(),PyBytes_AS_STRING(guard->b),writer.out.size()));
        }
        if (!PyTuple_CheckExact(proof)) throw Unsupported{};
        Rows<false> reader(proof, spec);
        reader.rows(board);
        reader.rows(menu);
        return PyBool_FromLong(reader.pos == PyTuple_GET_SIZE(proof));
    });
}

// Return the portions between the record arrays. All mutable dictionaries,
// including nested command arguments, are read and serialized on every call.
PyObject *fields(PyObject *, PyObject *args) {
    PyObject *actions, *bias, *bindings, *context, *contract, *history, *macro, *mode, *refs, *version;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOO", &actions, &bias, &bindings, &context, &contract,
                          &history, &macro, &mode, &refs, &version)) return nullptr;
    return checked([&]() {
        if (!PyTuple_CheckExact(bindings)) throw Unsupported{};
        Json w, cmd;
        w.out = "{\"actions\":";
        w.value(actions);
        w.out += ",\"bias\":";
        w.value(bias);
        w.out += ",\"bindings\":[";
        for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(bindings); ++i) {
            PyObject *b = PyTuple_GET_ITEM(bindings, i);
            Ref kind(PyObject_GetAttr(b, keys.kind));
            Ref payload(PyObject_GetAttr(b, keys.args));
            w.out += i ? ",[" : "[";
            w.value(kind);
            w.out += ',';
            cmd.out.clear();
            cmd.value(payload);
            w.quoted(cmd.out.data(), cmd.out.size());
            w.out += ']';
        }
        w.out += "],\"board\":";
        Ref a(bytes(w.out));
        w.out = ",\"context\":";
        w.value(context);
        w.out += ",\"contract\":";
        w.value(contract);
        w.out += ",\"history\":";
        w.value(history);
        w.out += ",\"macro\":";
        w.value(macro);
        w.out += ",\"menu\":";
        Ref b(bytes(w.out));
        w.out = ",\"mode\":";
        w.value(mode);
        w.out += ",\"refs\":";
        w.value(refs);
        w.out += ",\"version\":";
        w.value(version);
        w.out += '}';
        Ref c(bytes(w.out));
        return PyTuple_Pack(3, a.p, b.p, c.p);
    });
}

bool valid_row(PyObject *row, PyObject *index) {
    if (!PyDict_CheckExact(row) || !PyDict_CheckExact(index)) return false;
    PyObject *key, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(row, &pos, &key, &v)) {
        if (!PyUnicode_CheckExact(key)) return false;
        int known = PyDict_Contains(index, key);
        if (known < 0) throw PythonError{};
        if (!known) return false;
        if (v == Py_True || v == Py_False) continue;
        if (PyLong_CheckExact(v)) {
            // CPython integers outside signed 64-bit require an exact comparison
            // against the binary32 bound in the reference implementation.
            int overflow = 0;
            PyLong_AsLongLongAndOverflow(v, &overflow);
            if (overflow) return false;
        } else if (!PyFloat_CheckExact(v) ||
                   !(std::abs(PyFloat_AS_DOUBLE(v)) <= 3.4028234663852886e38)) {
            return false;
        }
    }
    return true;
}

// Exact scalar values have no mutable descendants. CPython 3.11 supplies
// globally unique dictionary versions even across replacement, clear and
// address reuse. Retain the versions only after checking every scalar and
// every key. Other runtimes always scan all entries.
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
struct Versions {
    static constexpr int limit = 128;
    std::array<uint64_t,limit+3> ids{};
    int rows = -1;
    static uint64_t stamp(PyObject *x) {
        return PyDict_CheckExact(x) ? reinterpret_cast<PyDictObject *>(x)->ma_version_tag : 0;
    }
    bool capture(PyObject *context, PyObject *actions, PyObject *ci, PyObject *ai) {
        if (PyTuple_GET_SIZE(actions) > limit) return false;
        rows = int(PyTuple_GET_SIZE(actions));
        ids[0] = stamp(ci);
        ids[1] = stamp(ai);
        ids[2] = stamp(context);
        if (!ids[0] || !ids[1] || !ids[2]) return false;
        for (int j=0; j<rows; ++j)
            if (!(ids[j+3] = stamp(PyTuple_GET_ITEM(actions,j)))) return false;
        return true;
    }
    bool same(const Versions &other) const {
        return rows == other.rows && std::equal(ids.begin(), ids.begin()+rows+3, other.ids.begin());
    }
};
Versions validated;
bool plain_index(PyObject *dict) {
    PyObject *name, *id;
    Py_ssize_t pos=0;
    while (PyDict_Next(dict, &pos, &name, &id))
        if (!PyUnicode_CheckExact(name) || !PyLong_CheckExact(id)) return false;
    return true;
}
#endif

PyObject *valid_maps(PyObject *, PyObject *args) {
    PyObject *context, *actions, *ci, *ai;
    if (!PyArg_ParseTuple(args, "OOOO", &context, &actions, &ci, &ai)) return nullptr;
    return checked([&]() -> PyObject * {
        if (!PyTuple_CheckExact(actions)) Py_RETURN_FALSE;
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
        auto &previous = validated;
        Versions now;
        bool cacheable = now.capture(context, actions, ci, ai);
        if (cacheable && now.same(previous)) Py_RETURN_TRUE;
        if (cacheable && (now.ids[0] != previous.ids[0] || now.ids[1] != previous.ids[1]))
            cacheable = plain_index(ci) && plain_index(ai);
#endif
        if (!valid_row(context, ci)) Py_RETURN_FALSE;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(actions); ++j)
            if (!valid_row(PyTuple_GET_ITEM(actions, j), ai)) Py_RETURN_FALSE;
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
        if (cacheable) previous = now;
#endif
        Py_RETURN_TRUE;
    });
}

// Return a change detector only for a complete group of exact, scalar-only
// maps that passed valid_maps with these versions. Never used in the hash.
PyObject *map_stamp(PyObject *, PyObject *args) {
    PyObject *context, *actions;
    if (!PyArg_ParseTuple(args, "OO", &context, &actions)) return nullptr;
#if PY_VERSION_HEX >= 0x030b0000 && PY_VERSION_HEX < 0x030c0000
    if (PyTuple_CheckExact(actions) && PyTuple_GET_SIZE(actions) == validated.rows &&
            Versions::stamp(context) == validated.ids[2]) {
        for (int j=0; j<validated.rows; ++j)
            if (Versions::stamp(PyTuple_GET_ITEM(actions,j)) != validated.ids[j+3])
                Py_RETURN_NOTIMPLEMENTED;
        return PyBytes_FromStringAndSize(
            reinterpret_cast<const char *>(validated.ids.data()+2),
            Py_ssize_t(validated.rows+1)*sizeof(uint64_t));
    }
#endif
    Py_RETURN_NOTIMPLEMENTED;
}

// Use the very same key object for the same model field in every panel row.
// The pickle memo can then refer back to the key instead of emitting the text
// repeatedly. No packet format or datatype changes, including numeric zero.
PyObject *shared_keys(PyObject *, PyObject *args) {
    PyObject *row, *aliases;
    if (!PyArg_ParseTuple(args, "OO", &row, &aliases)) return nullptr;
    return checked([&]() -> PyObject * {
        if (!PyDict_CheckExact(row) || !PyDict_CheckExact(aliases)) throw Unsupported{};
        Ref result(PyDict_New());
        PyObject *key, *item;
        Py_ssize_t pos = 0;
        while (PyDict_Next(row, &pos, &key, &item)) {
            if (!PyUnicode_CheckExact(key)) throw Unsupported{};
            PyObject *canonical = PyDict_GetItemWithError(aliases, key);
            if (!canonical) {
                if (PyErr_Occurred()) throw PythonError{};
                throw Unsupported{};
            }
            if (!PyUnicode_CheckExact(canonical) || PyUnicode_Compare(canonical, key))
                throw Unsupported{};
            if (PyDict_SetItem(result, canonical, item) < 0) throw PythonError{};
        }
        return Py_NewRef(result.p);
    });
}

// Return the sorted column ids and their source positions, with *unsorted*
// binary32 input. Keep NumPy's asinh and its original vector/tail order.
// Neither the S15 encoder nor the actor DLL is involved in this conversion.
template<typename T> PyObject *buffer(const std::vector<T> &v) {
    return PyByteArray_FromStringAndSize(
        reinterpret_cast<const char *>(v.data()), Py_ssize_t(v.size()*sizeof(T)));
}
struct Column {
    uint16_t index;
    int32_t source;
};
PyObject *columns(PyObject *, PyObject *args) {
    PyObject *context, *actions, *ci, *ai;
    if (!PyArg_ParseTuple(args, "OOOO", &context, &actions, &ci, &ai)) return nullptr;
    return checked([&]() -> PyObject * {
        if (!PyTuple_CheckExact(actions) || !PyDict_CheckExact(ci) || !PyDict_CheckExact(ai))
            throw Unsupported{};
        std::vector<int32_t> offsets{0}, source;
        std::vector<uint16_t> ids;
        std::vector<float> raw;
        std::vector<Column> row;
        auto append = [&](PyObject *d, PyObject *names) {
            if (!PyDict_CheckExact(d)) throw Unsupported{};
            row.clear();
            row.reserve(PyDict_GET_SIZE(d));
            PyObject *key, *v;
            Py_ssize_t pos = 0;
            while (PyDict_Next(d, &pos, &key, &v)) {
                if (!PyUnicode_CheckExact(key)) throw Unsupported{};
                PyObject *id = PyDict_GetItemWithError(names, key);
                if (!id) {
                    if (PyErr_Occurred()) throw PythonError{};
                    throw Unsupported{};
                }
                if (!PyLong_CheckExact(id) ||
                    (!PyLong_CheckExact(v) && !PyFloat_CheckExact(v) && !PyBool_Check(v)))
                    throw Unsupported{};
                auto k = PyLong_AsLong(id);
                auto x = PyFloat_AsDouble(v);
                if (PyErr_Occurred()) throw PythonError{};
                if (k < 0 || k > 65535 || !(std::abs(x) <= std::numeric_limits<float>::max()) ||
                    raw.size() >= std::numeric_limits<int32_t>::max()) throw Unsupported{};
                row.push_back({uint16_t(k), int32_t(raw.size())});
                raw.push_back(float(x));
            }
            std::sort(row.begin(), row.end(), [](const Column &a, const Column &b) {
                return a.index < b.index;
            });
            for (auto item : row) {
                ids.push_back(item.index);
                source.push_back(item.source);
            }
            offsets.push_back(int32_t(raw.size()));
        };
        append(context, ci);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(actions); ++i)
            append(PyTuple_GET_ITEM(actions, i), ai);
        Ref a(buffer(offsets)), b(buffer(ids)), c(buffer(raw)), d(buffer(source));
        return PyTuple_Pack(4, a.p, b.p, c.p, d.p);
    });
}

// Typed, process-local equality key for the public history only. Its purpose
// is to detect changes cheaply. It never replaces canonical JSON in a receipt.
// The supplied schema declares the fields of each allowed concrete type;
// unknown types, deep nesting and non-finite numbers go to the Python oracle.
struct Snapshot {
    PyObject *schema;
    PyObject *topology;
    std::string out;
    Snapshot(PyObject *spec, PyObject *skip) : schema(spec), topology(skip) { out.reserve(1400); }
    template<typename T> void scalar(T x) {
        out.append(reinterpret_cast<const char *>(&x), sizeof(T));
    }
    void emit(PyObject *v, int depth=0) {
        if (depth > 20) throw Unsupported{};
        if (v == topology) out += 'x';
        else if (v == Py_None) out += 'n';
        else if (v == Py_True) out += 't';
        else if (v == Py_False) out += 'f';
        else if (PyLong_CheckExact(v)) {
            int overflow = 0;
            auto n = PyLong_AsLongLongAndOverflow(v, &overflow);
            if (overflow) throw Unsupported{};
            out += 'i';
            scalar(n);
        } else if (PyFloat_CheckExact(v)) {
            auto n = PyFloat_AS_DOUBLE(v);
            if (!std::isfinite(n)) throw Unsupported{};
            out += 'r';
            scalar(n);
        } else if (PyUnicode_CheckExact(v)) {
            Py_ssize_t size;
            if (!PyUnicode_IS_ASCII(v)) throw Unsupported{};
            auto *p = PyUnicode_AsUTF8AndSize(v, &size);
            if (!p) throw PythonError{};
            out += 's';
            scalar(size);
            out.append(p, size);
        } else if (PyList_CheckExact(v) || PyTuple_CheckExact(v)) {
            out += PyList_CheckExact(v) ? 'l' : 'a';
            auto n = PySequence_Fast_GET_SIZE(v);
            scalar(n);
            for (Py_ssize_t i = 0; i < n; ++i) {
                if (PySequence_Fast_GET_SIZE(v) != n) throw Unsupported{};
                emit(PySequence_Fast_GET_ITEM(v, i), depth+1);
            }
        } else if (PySet_CheckExact(v) || PyFrozenSet_CheckExact(v)) {
            out += 'u';
            Ref items(PySequence_Tuple(v));
            emit(items, depth+1);
        } else if (PyDict_CheckExact(v)) {
            out += 'd';
            scalar(PyDict_GET_SIZE(v));
            PyObject *key, *item;
            Py_ssize_t i = 0;
            while (PyDict_Next(v, &i, &key, &item)) {
                emit(key, depth+1);
                emit(item, depth+1);
            }
        } else {
            auto *type = reinterpret_cast<PyObject *>(Py_TYPE(v));
            if (!PyType_CheckExact(type)) throw Unsupported{};
            auto *names = PyDict_GetItemWithError(schema, type);
            if (!names) {
                if (PyErr_Occurred()) throw PythonError{};
                throw Unsupported{};
            }
            if (!PyTuple_CheckExact(names) || PyTuple_GET_SIZE(names) < 1 ||
                !PyLong_CheckExact(PyTuple_GET_ITEM(names, 0))) throw Unsupported{};
            out += 'o';
            scalar(PyLong_AsLong(PyTuple_GET_ITEM(names, 0)));
            if (PyErr_Occurred()) throw PythonError{};
            scalar(PyTuple_GET_SIZE(names));
            for (Py_ssize_t i = 1; i < PyTuple_GET_SIZE(names); ++i) {
                Ref field(PyObject_GetAttr(v, PyTuple_GET_ITEM(names, i)));
                emit(field, depth+1);
            }
        }
    }
};
PyObject *history_state(PyObject *, PyObject *args) {
    PyObject *root, *schema, *topology;
    if (!PyArg_ParseTuple(args, "OOO", &root, &schema, &topology)) return nullptr;
    return checked([&]() {
        if (!PyDict_CheckExact(schema) || !PyTuple_CheckExact(topology)) throw Unsupported{};
        Snapshot s(schema, topology);
        s.emit(root);
        return bytes(s.out);
    });
}

#include "exact_search.h"
#include "wire_keys.h"
#include "side_columns.h"

static PyMethodDef methods[] = {
    {"gather_rows", side_columns::gather, METH_VARARGS, nullptr},
    {"dense_rows", side_columns::dense, METH_VARARGS, nullptr},
    {"wire_keys", wire_keys::bind, METH_VARARGS, nullptr},
    {"wire_info", wire_keys::stats, METH_O, nullptr},
    {"expand", exact_search::expand, METH_VARARGS, nullptr},
    {"history_state", history_state, METH_VARARGS, nullptr},
    {"columns", columns, METH_VARARGS, nullptr},
    {"make_cache", make_cache, METH_NOARGS, nullptr},
    {"cache_info", cache_info, METH_O, nullptr},
    {"branch_info", branch_info, METH_O, nullptr},
    {"valid_maps", valid_maps, METH_VARARGS, nullptr},
    {"map_stamp", map_stamp, METH_VARARGS, nullptr},
    {"card_keys", card_keys, METH_VARARGS, nullptr},
    {"shared_keys", shared_keys, METH_VARARGS, nullptr},
    {"records", records, METH_VARARGS, nullptr},
    {"matches", matches, METH_VARARGS, nullptr},
    {"fields", fields, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_s16_public", nullptr, -1, methods, nullptr, nullptr, nullptr, nullptr
};
}

PyMODINIT_FUNC PyInit__s16_public() {
    auto key = [](const char *name) { return PyUnicode_InternFromString(name); };
    keys = {key("role"), key("tags"), key("live"), key("layout_id"), key("mask"), key("pairs"),
            key("identity"), key("prior"), key("level"), key("relation"), key("target"),
            key("children"), key("kind"), key("args")};
    if (PyErr_Occurred()) return nullptr;
    return PyModule_Create(&module);
}
