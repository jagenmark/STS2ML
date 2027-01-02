// Public-only sparse row transfers. No conversion, arithmetic or alignment
// change: move the same uint16 indices and exact float32 bytes as NumPy.
namespace side_columns {
using Obj = PyObject *;
void require(bool ok) {
    if (!ok) throw Unsupported{};
}
struct Buffer {
    Py_buffer view{};
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    ~Buffer() { if (view.obj) PyBuffer_Release(&view); }
    template<class T> const T *read(Obj obj, const char *formats) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
            throw PythonError{};
        require(view.ndim == 1 && view.itemsize == Py_ssize_t(sizeof(T)) && view.format &&
                view.format[0] && !view.format[1] && std::strchr(formats, view.format[0]) &&
                view.shape && view.shape[0] >= 0 && view.shape[0] == view.len / view.itemsize &&
                reinterpret_cast<uintptr_t>(view.buf) % alignof(T) == 0);
        return static_cast<const T *>(view.buf);
    }
    Py_ssize_t size() const { return view.shape[0]; }
};
struct Slice {
    const uint16_t *ids = nullptr;
    const float *values = nullptr;
    int32_t count = 0;
    bool seen = false;
};
Obj gather(Obj, Obj args) {
    Obj blocks, order;
    if (!PyArg_ParseTuple(args,"OO",&blocks,&order)) return nullptr;
    return checked([&]() -> Obj {
        require(PyTuple_CheckExact(blocks) && PyTuple_GET_SIZE(blocks) <= 128);
        Buffer perm;
        auto *ids = perm.read<int64_t>(order,"ql");
        auto n = perm.size();
        require(n <= (1 << 20));
        std::vector<Slice> rows(n);
        std::vector<Buffer> sources(3 * PyTuple_GET_SIZE(blocks));
        Py_ssize_t used=0, total=0;
        for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(blocks); ++i) {
            Obj block = PyTuple_GET_ITEM(blocks,i);
            require(PyTuple_CheckExact(block) && PyTuple_GET_SIZE(block)==3);
            auto *b = &sources[3*i];
            auto *lengths = b[0].read<int32_t>(PyTuple_GET_ITEM(block,0),"il");
            auto *index = b[1].read<uint16_t>(PyTuple_GET_ITEM(block,1),"H");
            auto *values = b[2].read<float>(PyTuple_GET_ITEM(block,2),"f");
            require(b[0].size() <= n-used && b[1].size()==b[2].size() &&
                    b[1].size() <= (1<<27)-total);
            Py_ssize_t pos=0;
            for (Py_ssize_t j=0; j<b[0].size(); ++j) {
                int32_t width = lengths[j];
                require(width >= 0 && width <= b[1].size()-pos);
                Slice &r = rows[used++];
                if (width) r = {index+pos,values+pos,width,false};
                pos += width;
            }
            require(pos == b[1].size());
            total += pos;
        }
        require(used==n);
        Ref lengths(PyByteArray_FromStringAndSize(nullptr,4*n));
        Ref index(PyByteArray_FromStringAndSize(nullptr,2*total));
        Ref values(PyByteArray_FromStringAndSize(nullptr,4*total));
        auto *l = PyByteArray_AS_STRING(lengths.p), *k = PyByteArray_AS_STRING(index.p);
        auto *v = PyByteArray_AS_STRING(values.p);
        Py_ssize_t pos=0;
        for (Py_ssize_t i=0; i<n; ++i) {
            require(ids[i]>=0 && ids[i]<n);
            auto &r = rows[ids[i]];
            require(!r.seen);
            r.seen = true;
            std::memcpy(l+4*i, &r.count, 4);
            if (!r.count) continue;
            std::memcpy(k+2*pos, r.ids, size_t(r.count)*2);
            std::memcpy(v+4*pos, r.values, size_t(r.count)*4);
            pos += r.count;
        }
        require(pos == total);
        return PyTuple_Pack(3,lengths.p,index.p,values.p);
    });
}
Obj dense(Obj, Obj args) {
    Obj lengths, index, values;
    Py_ssize_t width;
    if (!PyArg_ParseTuple(args,"OOOn",&lengths,&index,&values,&width)) return nullptr;
    return checked([&]() -> Obj {
        Buffer rows, keys, data;
        auto *counts = rows.read<int32_t>(lengths,"il");
        auto *ids = keys.read<uint16_t>(index,"H");
        auto *nums = data.read<float>(values,"f");
        require(width>0 && width<=65536 && rows.size()<=(1<<24)/width &&
                keys.size()==data.size());
        Py_ssize_t bytes = 8*width*rows.size();
        Ref output(PyByteArray_FromStringAndSize(nullptr,bytes));
        char *out = PyByteArray_AS_STRING(output.p);
        if (bytes) std::memset(out,0,size_t(bytes));
        constexpr float present = 1.f;
        Py_ssize_t pos=0;
        for (Py_ssize_t j=0; j<rows.size(); ++j) {
            auto n = counts[j];
            require(n>=0 && n<=width && n<=keys.size()-pos);
            for (int k=0; k<n; ++k,++pos) {
                auto i = ids[pos];
                require(i < width && (!k || ids[pos-1] < i));
                std::memcpy(out+4*i, nums+pos, 4);
                std::memcpy(out+4*(i+width), &present, 4);
            }
            out += width*8;
        }
        require(pos==keys.size());
        return Py_NewRef(output.p);
    });
}
} // namespace side_columns
