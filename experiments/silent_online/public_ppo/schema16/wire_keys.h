// Intern exact, fully checked projection keys for detached S14 wire rows.
// A slot is a hint, never a cache identity. Only immutable atoms are retained.
// Every dict name in iteration order, container kind/length and nested leaf is
// revisited before a hit. Equal-but-distinct scalars may cost a miss.
namespace wire_keys {
using Obj = PyObject *;
constexpr int slots = 1024;
constexpr size_t max_items = 512;
constexpr Py_ssize_t max_bytes = 16384;
constexpr const char *name = "schema16.wire-keys.v1";
struct Token {
    Obj atom;
    Py_ssize_t size;
};
struct Row {
    std::vector<Token> tokens;
    Obj encoded = nullptr;
    void clear() {
        for (auto &t : tokens) Py_XDECREF(t.atom);
        tokens.clear();
        Py_CLEAR(encoded);
    }
    ~Row() { clear(); }
    template<bool store> bool visit(Obj value, size_t &pos, int depth=0) {
        if (depth > 12 || pos >= max_items) return false;
        bool dict = PyDict_CheckExact(value), list = PyList_CheckExact(value);
        Obj atom = dict || list ? nullptr : value;
        Py_ssize_t size = dict ? -1-PyDict_GET_SIZE(value) : list ? PyList_GET_SIZE(value) : 0;
        if constexpr (store) {
            if (atom && !(atom == Py_None || PyBool_Check(atom) || PyLong_CheckExact(atom) ||
                          PyFloat_CheckExact(atom) || PyUnicode_CheckExact(atom))) return false;
            tokens.push_back({atom,size});
            Py_XINCREF(atom);
        } else {
            if (pos >= tokens.size() || tokens[pos].atom != atom || tokens[pos].size != size)
                return false;
        }
        ++pos;
        if (dict) {
            Py_ssize_t p = 0;
            Obj key, val;
            while (PyDict_Next(value,&p,&key,&val))
                if (!visit<store>(key,pos,depth+1) || !visit<store>(val,pos,depth+1)) return false;
        } else if (list) {
            for (Py_ssize_t j=0; j<size; ++j)
                if (!visit<store>(PyList_GET_ITEM(value,j),pos,depth+1)) return false;
        }
        return true;
    }
};
struct Table {
    Row entries[slots];
    size_t hits=0, misses=0, groups=0;
    Obj key(Obj item, Obj mapping, Obj encode) {
        if (!PyDict_CheckExact(item)) return nullptr;
        Ref address(PyLong_FromVoidPtr(item));
        Obj link = PyDict_GetItemWithError(mapping,address);
        if (!link && PyErr_Occurred()) throw PythonError{};
        if (!link || !PyTuple_CheckExact(link) || PyTuple_GET_SIZE(link) != 3 ||
            PyTuple_GET_ITEM(link,0) != item) return nullptr;
        Obj id = PyTuple_GET_ITEM(link,1);
        if (!PyLong_CheckExact(id)) return nullptr;
        int overflow = 0;
        long index = PyLong_AsLongAndOverflow(id,&overflow);
        if (overflow || index < 0 || index >= slots) return nullptr;
        auto &row = entries[index];
        size_t pos = 0;
        if (row.encoded && row.visit<false>(item,pos) && pos == row.tokens.size()) {
            ++hits;
            return Py_NewRef(row.encoded);
        }
        ++misses;
        Ref bytes(PyObject_CallOneArg(encode,item));
        row.clear();
        if (!PyBytes_CheckExact(bytes.p) || PyBytes_GET_SIZE(bytes.p) > max_bytes) return nullptr;
        pos = 0;
        if (!row.visit<true>(item,pos)) { row.clear(); return nullptr; }
        row.encoded = Py_NewRef(bytes.p);
        return Py_NewRef(bytes.p);
    }
};
Table &table(Obj cap) {
    auto *data = static_cast<Table *>(PyCapsule_GetPointer(cap,name));
    if (!data) throw PythonError{};
    return *data;
}
void release(Obj cap) {
    if (PyCapsule_IsValid(cap,name)) delete static_cast<Table *>(PyCapsule_GetPointer(cap,name));
}
Obj lookup(Obj self, Obj value) {
    return checked([&]() -> Obj {
        Obj encode = PyTuple_GET_ITEM(self,0), mapping = PyTuple_GET_ITEM(self,1);
        if (PyList_CheckExact(value) && PyList_GET_SIZE(value) > 0) {
            auto &t = table(PyTuple_GET_ITEM(self,2));
            Ref keys(PyTuple_New(PyList_GET_SIZE(value)));
            for (Py_ssize_t j=0; j<PyTuple_GET_SIZE(keys.p); ++j) {
                Obj key = t.key(PyList_GET_ITEM(value,j),mapping,encode);
                if (!key) return PyObject_CallOneArg(encode,value);
                PyTuple_SET_ITEM(keys.p,j,key);
            }
            ++t.groups;
            return Py_NewRef(keys.p);
        }
        if (PyDict_CheckExact(value) && PyDict_GET_SIZE(value) >= 2) {
            auto &t = table(PyTuple_GET_ITEM(self,2));
            if (Obj key = t.key(value,mapping,encode)) return key;
        }
        return PyObject_CallOneArg(encode,value);
    });
}
static PyMethodDef method = {"projection_key", lookup, METH_O, nullptr};
Obj bind(Obj, Obj args) {
    Obj encode, mapping;
    if (!PyArg_ParseTuple(args,"OO",&encode,&mapping)) return nullptr;
    return checked([&]() -> Obj {
        if (!PyCFunction_Check(encode) || !PyDict_CheckExact(mapping)) throw Unsupported{};
        auto *data = new Table();
        Obj value = PyCapsule_New(data,name,release);
        if (!value) delete data;
        Ref cap(value);
        Ref self(PyTuple_Pack(3,encode,mapping,cap.p));
        return PyCFunction_New(&method,self.p);
    });
}
Obj stats(Obj, Obj fn) {
    return checked([&]() -> Obj {
        if (!PyCFunction_Check(fn) || PyCFunction_GET_FUNCTION(fn) != lookup) throw Unsupported{};
        auto &t = table(PyTuple_GET_ITEM(PyCFunction_GET_SELF(fn),2));
        return Py_BuildValue("(nnn)", Py_ssize_t(t.hits), Py_ssize_t(t.misses), Py_ssize_t(t.groups));
    });
}
} // namespace wire_keys
