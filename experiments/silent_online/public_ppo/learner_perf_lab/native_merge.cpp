// Isolated C++20 native accelerator for Schema 15/16 learner merge, public slicing,
// inline Bounds verification, and 256-byte-aligned flat transfer packing.
//
// Zero-copy writable outputs: fills PyByteArray buffers directly so Python can
// wrap them with np.frombuffer(..., dtype) and pass straight to torch.from_numpy()
// without an extra read-only -> writable .copy().
//
// Strictly standalone: no GPU/ROCm headers, no NumPy C API dependency, single-threaded.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct PyErr {};

inline void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct Ref {
    PyObject* x;
    explicit Ref(PyObject* p) : x(p) {
        if (!p) throw PyErr{};
    }
    ~Ref() { Py_XDECREF(x); }
    Ref(const Ref&) = delete;
    Ref& operator=(const Ref&) = delete;
    operator PyObject*() const { return x; }
    PyObject* release() {
        PyObject* p = x;
        x = nullptr;
        return p;
    }
};

struct BufView {
    Py_buffer view{};
    bool active = false;
    explicit BufView(PyObject* obj) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_CONTIG_RO) != 0) throw PyErr{};
        active = true;
    }
    BufView(const BufView&) = delete;
    BufView& operator=(const BufView&) = delete;
    BufView(BufView&& o) noexcept : view(o.view), active(o.active) {
        o.active = false;
    }
    BufView& operator=(BufView&& o) noexcept {
        if (this != &o) {
            if (active) PyBuffer_Release(&view);
            view = o.view;
            active = o.active;
            o.active = false;
        }
        return *this;
    }
    ~BufView() {
        if (active) PyBuffer_Release(&view);
    }
    template <class T>
    const T* ptr() const {
        return reinterpret_cast<const T*>(view.buf);
    }
    template <class T>
    size_t len() const {
        check(view.len >= 0 && (size_t(view.len) % sizeof(T)) == 0, "Unaligned buffer length");
        return size_t(view.len) / sizeof(T);
    }
    size_t nbytes() const { return size_t(view.len); }
};

struct WritableBuf {
    PyObject* obj = nullptr;
    void* data = nullptr;
    size_t nbytes = 0;

    WritableBuf() = default;
    explicit WritableBuf(size_t n) : nbytes(n) {
        check(n <= size_t(std::numeric_limits<Py_ssize_t>::max()), "Buffer too large");
        obj = PyByteArray_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(n));
        if (!obj) throw PyErr{};
        data = n ? static_cast<void*>(PyByteArray_AS_STRING(obj)) : nullptr;
    }
    WritableBuf(const WritableBuf&) = delete;
    WritableBuf& operator=(const WritableBuf&) = delete;
    WritableBuf(WritableBuf&& o) noexcept : obj(o.obj), data(o.data), nbytes(o.nbytes) {
        o.obj = nullptr;
        o.data = nullptr;
        o.nbytes = 0;
    }
    ~WritableBuf() { Py_XDECREF(obj); }

    template <class T>
    T* ptr() const {
        return reinterpret_cast<T*>(data);
    }
    PyObject* release() {
        PyObject* p = obj;
        obj = nullptr;
        data = nullptr;
        nbytes = 0;
        return p;
    }
};

template <class T>
inline WritableBuf alloc_vec(size_t count) {
    check(count <= std::numeric_limits<size_t>::max() / sizeof(T), "Allocation overflow");
    return WritableBuf(count * sizeof(T));
}

inline PyObject* seq_item(PyObject* seq, Py_ssize_t i) {
    if (PyTuple_CheckExact(seq)) {
        check(i >= 0 && i < PyTuple_GET_SIZE(seq), "Tuple index out of range");
        return PyTuple_GET_ITEM(seq, i);
    }
    if (PyList_CheckExact(seq)) {
        check(i >= 0 && i < PyList_GET_SIZE(seq), "List index out of range");
        return PyList_GET_ITEM(seq, i);
    }
    throw std::runtime_error("Expected exact tuple or list");
}

inline Py_ssize_t seq_len(PyObject* seq) {
    if (PyTuple_CheckExact(seq)) return PyTuple_GET_SIZE(seq);
    if (PyList_CheckExact(seq)) return PyList_GET_SIZE(seq);
    throw std::runtime_error("Expected exact tuple or list");
}

template <class F>
PyObject* guard(F&& fn) {
    try {
        return fn();
    } catch (const PyErr&) {
        return nullptr;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
        return nullptr;
    }
}

// Helper for 256-byte-aligned append into a flat writable buffer (zeroes alignment gaps).
struct FlatPacker {
    uint8_t* base;
    size_t cap;
    size_t cursor = 0;
    PyObject* meta = nullptr;

    FlatPacker(uint8_t* b, size_t c) : base(b), cap(c) {
        meta = PyList_New(0);
        if (!meta) throw PyErr{};
    }
    ~FlatPacker() { Py_XDECREF(meta); }

    template <class T>
    void emit(const T* src, size_t count, int dtype_code, Py_ssize_t dim0, Py_ssize_t dim1 = -1) {
        const size_t nbytes = count * sizeof(T);
        const size_t aligned = (nbytes + 255u) & ~size_t(255u);
        check(aligned >= nbytes && aligned <= cap && cursor <= cap - aligned,
              "Flat transfer buffer capacity exceeded");
        if (nbytes) {
            std::memcpy(base + cursor, src, nbytes);
        }
        if (aligned > nbytes) {
            std::memset(base + cursor + nbytes, 0, aligned - nbytes);
        }
        Ref entry(dim1 >= 0
                      ? Py_BuildValue("(nninn)", Py_ssize_t(cursor), Py_ssize_t(nbytes),
                                      dtype_code, dim0, dim1)
                      : Py_BuildValue("(nnin)", Py_ssize_t(cursor), Py_ssize_t(nbytes),
                                      dtype_code, dim0));
        if (PyList_Append(meta, entry) != 0) throw PyErr{};
        cursor += aligned;
    }
};

// Dtype codes matching native_merge.py
// 0: int32, 1: uint16, 2: uint8, 3: float32, 4: int64, 5: bool
constexpr int DT_I32 = 0;
constexpr int DT_U16 = 1;
constexpr int DT_U8 = 2;
constexpr int DT_F32 = 3;
constexpr int DT_I64 = 4;
constexpr int DT_BOOL = 5;

struct BlockInput {
    // Base DAG (6 levels, each a 4-tuple of int64/int64/int64/float32)
    struct Level {
        BufView rec, par, ch, w;
        Level(Level&&) noexcept = default;
        Level(PyObject* t)
            : rec(seq_item(t, 0)), par(seq_item(t, 1)), ch(seq_item(t, 2)), w(seq_item(t, 3)) {
            check(par.len<int64_t>() == ch.len<int64_t>(), "Level par/ch mismatch");
            check(par.len<int64_t>() == w.len<float>(), "Level par/w mismatch");
        }
    };
    std::array<Level, 6> levels;
    BufView targets, links;
    BufView offsets, layouts, flags, ordinals, values;
    BufView tag_ids, tags;
    Py_ssize_t tag_width;
    BufView prior_ids, priors;
    // Owner arrays
    BufView live, hist, act, refs, groups, order, routes, scale, bias, lengths, menus, macro, mode;

    size_t n_rec = 0;
    size_t n_owners = 0;
    size_t n_tags = 0;
    size_t n_priors = 0;
    size_t n_values = 0;
    size_t n_board = 0;
    size_t n_act = 0;
    size_t n_menu = 0;
    size_t n_hist = 0;

    BlockInput(BlockInput&&) noexcept = default;
    explicit BlockInput(PyObject* tup)
        : levels{{seq_item(seq_item(tup, 0), 0), seq_item(seq_item(tup, 0), 1),
                  seq_item(seq_item(tup, 0), 2), seq_item(seq_item(tup, 0), 3),
                  seq_item(seq_item(tup, 0), 4), seq_item(seq_item(tup, 0), 5)}},
          targets(seq_item(tup, 1)),
          links(seq_item(tup, 2)),
          offsets(seq_item(tup, 3)),
          layouts(seq_item(tup, 4)),
          flags(seq_item(tup, 5)),
          ordinals(seq_item(tup, 6)),
          values(seq_item(tup, 7)),
          tag_ids(seq_item(tup, 8)),
          tags(seq_item(tup, 9)),
          tag_width(PyLong_AsSsize_t(seq_item(tup, 10))),
          prior_ids(seq_item(tup, 11)),
          priors(seq_item(tup, 12)),
          live(seq_item(tup, 13)),
          hist(seq_item(tup, 14)),
          act(seq_item(tup, 15)),
          refs(seq_item(tup, 16)),
          groups(seq_item(tup, 17)),
          order(seq_item(tup, 18)),
          routes(seq_item(tup, 19)),
          scale(seq_item(tup, 20)),
          bias(seq_item(tup, 21)),
          lengths(seq_item(tup, 22)),
          menus(seq_item(tup, 23)),
          macro(seq_item(tup, 24)),
          mode(seq_item(tup, 25)) {
        if (PyErr_Occurred()) throw PyErr{};
        check(tag_width >= 0, "Negative tag width");
        n_rec = tag_ids.len<int64_t>();
        n_owners = lengths.len<int64_t>();
        n_tags = tag_width > 0 ? tags.len<int64_t>() / size_t(tag_width) : 0;
        if (tag_width > 0) {
            check(tags.len<int64_t>() == n_tags * size_t(tag_width), "Misaligned tags matrix");
        }
        check(priors.len<float>() % 128 == 0, "Misaligned priors matrix");
        n_priors = priors.len<float>() / 128;
        n_values = values.len<float>();
        n_board = order.len<int64_t>();
        n_act = act.len<int64_t>();
        n_menu = menus.len<int64_t>();
        n_hist = hist.len<int64_t>();

        check(targets.len<int64_t>() == links.len<int64_t>(), "targets/links mismatch");
        check(offsets.len<int32_t>() == n_rec + 1, "offsets length mismatch");
        check(layouts.len<uint16_t>() == n_rec, "layouts length mismatch");
        check(flags.len<uint8_t>() == n_rec, "flags length mismatch");
        check(ordinals.len<uint8_t>() == n_values, "ordinals/values mismatch");
        check(prior_ids.len<int64_t>() == n_rec, "prior_ids length mismatch");
        check(n_owners == n_menu && n_owners == macro.len<uint8_t>() &&
                  n_owners == mode.len<int64_t>(),
              "Owner column lengths mismatch");
        check(groups.len<int64_t>() == n_hist && scale.len<float>() == n_hist,
              "History column lengths mismatch");
        check(routes.len<int64_t>() == n_act && bias.len<float>() == n_act &&
                  refs.len<int64_t>() == 2 * n_act,
              "Action column lengths mismatch");
    }
};

// Single-pass C++ replacement for schema15/mix.py:merge().
// Returns a 26-tuple of writable bytearray buffers (+ tag_width int, total_n int)
// with exact bit-for-bit parity against mix.merge().
// Optionally computes S16 macro owner maps (contexts_idx, actions_idx) when want_s16 != 0.
PyObject* merge_blocks(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* blocks_seq;
        PyObject* ids_obj;
        int want_s16 = 0;
        if (!PyArg_ParseTuple(args, "OO|p", &blocks_seq, &ids_obj, &want_s16)) return nullptr;

        const Py_ssize_t nb = seq_len(blocks_seq);
        check(nb > 0, "Empty block list");
        std::vector<BlockInput> blocks;
        blocks.reserve(size_t(nb));
        for (Py_ssize_t i = 0; i < nb; ++i) {
            blocks.emplace_back(seq_item(blocks_seq, i));
        }

        BufView ids_buf(ids_obj);
        const int64_t* ids = ids_buf.ptr<int64_t>();
        const size_t n_ids = ids_buf.len<int64_t>();

        // Compute prefix sums across source blocks.
        std::vector<int64_t> rec_base(nb + 1, 0), val_base(nb + 1, 0), tag_base(nb + 1, 0),
            prior_base(nb + 1, 0), ord_base(nb + 1, 0), act_base(nb + 1, 0),
            own_base(nb + 1, 0), hist_base(nb + 1, 0), live_base(nb + 1, 0);
        std::array<std::vector<size_t>, 6> lvl_rec_base, lvl_edge_base;
        for (int l = 0; l < 6; ++l) {
            lvl_rec_base[l].assign(nb + 1, 0);
            lvl_edge_base[l].assign(nb + 1, 0);
        }
        size_t total_targets = 0;
        Py_ssize_t max_tag_width = 0;
        for (Py_ssize_t b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            rec_base[b + 1] = rec_base[b] + int64_t(blk.n_rec);
            val_base[b + 1] = val_base[b] + int64_t(blk.n_values);
            tag_base[b + 1] = tag_base[b] + int64_t(blk.n_tags);
            prior_base[b + 1] = prior_base[b] + int64_t(blk.n_priors);
            ord_base[b + 1] = ord_base[b] + int64_t(blk.n_board);
            act_base[b + 1] = act_base[b] + int64_t(blk.n_act);
            own_base[b + 1] = own_base[b] + int64_t(blk.n_owners);
            hist_base[b + 1] = hist_base[b] + int64_t(blk.n_hist);
            live_base[b + 1] = live_base[b] + int64_t(blk.live.len<int64_t>());
            total_targets += blk.targets.len<int64_t>();
            if (blk.tag_width > max_tag_width) max_tag_width = blk.tag_width;
            for (int l = 0; l < 6; ++l) {
                lvl_rec_base[l][b + 1] = lvl_rec_base[l][b] + blk.levels[l].rec.len<int64_t>();
                lvl_edge_base[l][b + 1] = lvl_edge_base[l][b] + blk.levels[l].par.len<int64_t>();
            }
        }
        const size_t total_rec = size_t(rec_base[nb]);
        const size_t total_val = size_t(val_base[nb]);
        const size_t total_tags = size_t(tag_base[nb]);
        const size_t total_priors = size_t(prior_base[nb]);
        const size_t total_board = size_t(ord_base[nb]);
        const size_t total_act = size_t(act_base[nb]);
        const size_t total_n = size_t(own_base[nb]);
        const size_t total_hist = size_t(hist_base[nb]);
        const size_t total_live = size_t(live_base[nb]);

        check(total_val < (size_t(1) << 31), "CSR exceeds int32");
        check(n_ids == total_n, "Invalid owner permutation");

        // O(N) permutation check using seen bitmap (replaces O(N log N) np.sort).
        {
            std::vector<uint8_t> seen(total_n, 0);
            for (size_t i = 0; i < total_n; ++i) {
                const int64_t v = ids[i];
                if (v < 0 || size_t(v) >= total_n || seen[size_t(v)]) {
                    throw std::runtime_error("Invalid owner permutation");
                }
                seen[size_t(v)] = 1;
            }
        }

        // ---- Base DAG concatenation & record-index shifting ----
        Ref out_levels(PyTuple_New(6));
        for (int l = 0; l < 6; ++l) {
            auto b_rec = alloc_vec<int64_t>(lvl_rec_base[l][nb]);
            auto b_par = alloc_vec<int64_t>(lvl_edge_base[l][nb]);
            auto b_ch = alloc_vec<int64_t>(lvl_edge_base[l][nb]);
            auto b_w = alloc_vec<float>(lvl_edge_base[l][nb]);
            int64_t* rp = b_rec.ptr<int64_t>();
            int64_t* pp = b_par.ptr<int64_t>();
            int64_t* cp = b_ch.ptr<int64_t>();
            float* wp = b_w.ptr<float>();
            for (Py_ssize_t b = 0; b < nb; ++b) {
                const int64_t shift = rec_base[b];
                const auto& lv = blocks[b].levels[l];
                const size_t nr = lv.rec.len<int64_t>();
                const int64_t* sr = lv.rec.ptr<int64_t>();
                for (size_t i = 0; i < nr; ++i) rp[i] = sr[i] + shift;
                rp += nr;
                const size_t ne = lv.par.len<int64_t>();
                const int64_t* sp = lv.par.ptr<int64_t>();
                const int64_t* sc = lv.ch.ptr<int64_t>();
                const float* sw = lv.w.ptr<float>();
                for (size_t i = 0; i < ne; ++i) {
                    pp[i] = sp[i] + shift;
                    cp[i] = sc[i] + shift;
                }
                if (ne) std::memcpy(wp, sw, ne * sizeof(float));
                pp += ne;
                cp += ne;
                wp += ne;
            }
            Ref lt(PyTuple_Pack(4, Ref(b_rec.release()).x, Ref(b_par.release()).x,
                                Ref(b_ch.release()).x, Ref(b_w.release()).x));
            PyTuple_SET_ITEM(out_levels.x, l, lt.release());
        }

        auto out_targets = alloc_vec<int64_t>(total_targets);
        auto out_links = alloc_vec<int64_t>(total_targets);
        auto out_layouts = alloc_vec<uint16_t>(total_rec);
        auto out_flags = alloc_vec<uint8_t>(total_rec);
        auto out_ordinals = alloc_vec<uint8_t>(total_val);
        auto out_values = alloc_vec<float>(total_val);
        auto out_offsets = alloc_vec<int32_t>(total_rec + 1);
        auto out_tags = alloc_vec<int64_t>(total_tags * size_t(max_tag_width));
        auto out_tag_ids = alloc_vec<int64_t>(total_rec);
        auto out_priors = alloc_vec<float>(total_priors * 128);
        auto out_prior_ids = alloc_vec<int64_t>(total_rec);

        int64_t* tp = out_targets.ptr<int64_t>();
        int64_t* lp = out_links.ptr<int64_t>();
        uint16_t* layp = out_layouts.ptr<uint16_t>();
        uint8_t* flgp = out_flags.ptr<uint8_t>();
        uint8_t* ordp = out_ordinals.ptr<uint8_t>();
        float* valp = out_values.ptr<float>();
        int32_t* offp = out_offsets.ptr<int32_t>();
        int64_t* tagp = out_tags.ptr<int64_t>();
        int64_t* tidp = out_tag_ids.ptr<int64_t>();
        float* prp = out_priors.ptr<float>();
        int64_t* pidp = out_prior_ids.ptr<int64_t>();
        if (out_offsets.nbytes) offp[0] = 0;
        int32_t* off_cur = offp + 1;

        for (Py_ssize_t b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            const int64_t rshift = rec_base[b];
            const int32_t vshift = int32_t(val_base[b]);
            const int64_t tshift = tag_base[b];
            const int64_t pshift = prior_base[b];

            const size_t nt = blk.targets.len<int64_t>();
            const int64_t* st = blk.targets.ptr<int64_t>();
            const int64_t* sl = blk.links.ptr<int64_t>();
            for (size_t i = 0; i < nt; ++i) {
                tp[i] = st[i] + rshift;
                lp[i] = sl[i] + rshift;
            }
            tp += nt;
            lp += nt;

            if (blk.n_rec) {
                std::memcpy(layp, blk.layouts.ptr<uint16_t>(), blk.n_rec * sizeof(uint16_t));
                std::memcpy(flgp, blk.flags.ptr<uint8_t>(), blk.n_rec * sizeof(uint8_t));
                const int32_t* so = blk.offsets.ptr<int32_t>();
                for (size_t i = 0; i < blk.n_rec; ++i) off_cur[i] = so[i + 1] + vshift;
                const int64_t* stid = blk.tag_ids.ptr<int64_t>();
                const int64_t* spid = blk.prior_ids.ptr<int64_t>();
                for (size_t i = 0; i < blk.n_rec; ++i) {
                    tidp[i] = stid[i] + tshift;
                    const int64_t pv = spid[i];
                    pidp[i] = pv < 0 ? -1 : (pv + pshift);
                }
                layp += blk.n_rec;
                flgp += blk.n_rec;
                off_cur += blk.n_rec;
                tidp += blk.n_rec;
                pidp += blk.n_rec;
            }
            if (blk.n_values) {
                std::memcpy(ordp, blk.ordinals.ptr<uint8_t>(), blk.n_values * sizeof(uint8_t));
                std::memcpy(valp, blk.values.ptr<float>(), blk.n_values * sizeof(float));
                ordp += blk.n_values;
                valp += blk.n_values;
            }
            if (blk.n_tags && max_tag_width > 0) {
                const Py_ssize_t w = blk.tag_width;
                const int64_t* stags = blk.tags.ptr<int64_t>();
                if (w == max_tag_width) {
                    std::memcpy(tagp, stags, blk.n_tags * size_t(w) * sizeof(int64_t));
                    tagp += blk.n_tags * size_t(w);
                } else {
                    for (size_t i = 0; i < blk.n_tags; ++i) {
                        if (w > 0) {
                            std::memcpy(tagp, stags + i * size_t(w), size_t(w) * sizeof(int64_t));
                        }
                        std::fill_n(tagp + w, size_t(max_tag_width - w), int64_t(0));
                        tagp += size_t(max_tag_width);
                    }
                }
            }
            if (blk.n_priors) {
                std::memcpy(prp, blk.priors.ptr<float>(), blk.n_priors * 128 * sizeof(float));
                prp += blk.n_priors * 128;
            }
        }

        // ---- Owner metadata & O(N) original board/menu/group indexing ----
        std::vector<int64_t> src_len(total_n), src_menu(total_n), src_len_off(total_n + 1, 0),
            src_menu_off(total_n + 1, 0);
        std::vector<int64_t> src_group_sizes;
        std::vector<uint8_t> src_macro;
        std::vector<int64_t> s16_ctx_pos;
        if (want_s16) {
            src_macro.resize(total_n);
            s16_ctx_pos.resize(total_n, -1);
        }

        size_t o_idx = 0;
        int64_t macro_count = 0;
        for (Py_ssize_t b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            const int64_t* bl = blk.lengths.ptr<int64_t>();
            const int64_t* bm = blk.menus.ptr<int64_t>();
            const uint8_t* bmac = blk.macro.ptr<uint8_t>();
            for (size_t i = 0; i < blk.n_owners; ++i, ++o_idx) {
                src_len[o_idx] = bl[i];
                src_menu[o_idx] = bm[i];
                src_len_off[o_idx + 1] = src_len_off[o_idx] + bl[i];
                src_menu_off[o_idx + 1] = src_menu_off[o_idx] + bm[i];
                if (want_s16) {
                    src_macro[o_idx] = bmac[i];
                    if (bmac[i]) s16_ctx_pos[o_idx] = macro_count++;
                }
            }
            // Equivalent to np.bincount(b.groups)
            const int64_t* bg = blk.groups.ptr<int64_t>();
            int64_t max_g = -1;
            for (size_t i = 0; i < blk.n_hist; ++i) {
                check(bg[i] >= 0, "Negative history group");
                if (bg[i] > max_g) max_g = bg[i];
            }
            const size_t n_grp_b = max_g >= 0 ? size_t(max_g + 1) : 0;
            const size_t start_g = src_group_sizes.size();
            src_group_sizes.resize(start_g + n_grp_b, 0);
            for (size_t i = 0; i < blk.n_hist; ++i) src_group_sizes[start_g + size_t(bg[i])]++;
        }
        check(size_t(src_len_off[total_n]) == total_board, "lengths sum != board size");
        check(size_t(src_menu_off[total_n]) == total_act, "menus sum != actions size");

        const size_t total_groups = src_group_sizes.size();
        std::vector<int64_t> hist_grp_off(total_groups + 1, 0);
        for (size_t g = 0; g < total_groups; ++g) {
            hist_grp_off[g + 1] = hist_grp_off[g] + src_group_sizes[g];
        }
        check(size_t(hist_grp_off[total_groups]) == total_hist, "group counts != hist size");

        // Precompute shifted source arrays for live, hist, scale only where needed (1 flat copy
        // avoids pointer chasing across blocks inside the permutation loop).
        std::vector<int64_t> live_pos_of(total_board, -1);
        std::vector<int64_t> grp_pos_of(total_board, -1);
        std::vector<int64_t> src_live_shifted(total_live);
        std::vector<int64_t> src_hist_shifted(total_hist);
        std::vector<float> src_scale_flat(total_hist);
        std::vector<int64_t> src_order_flat(total_board);
        std::vector<int64_t> src_act_shifted(total_act);
        std::vector<int64_t> src_routes_shifted(total_act);
        std::vector<int64_t> src_refs_shifted(2 * total_act);
        std::vector<float> src_bias_flat(total_act);

        {
            size_t lp_i = 0, hp_i = 0, op_i = 0, ap_i = 0;
            for (Py_ssize_t b = 0; b < nb; ++b) {
                const auto& blk = blocks[b];
                const int64_t rshift = rec_base[b];
                const int64_t ashift = act_base[b];
                const int64_t oshift = ord_base[b];

                const int64_t* bl = blk.live.ptr<int64_t>();
                const size_t nlv = blk.live.len<int64_t>();
                for (size_t i = 0; i < nlv; ++i) src_live_shifted[lp_i + i] = bl[i] + rshift;
                lp_i += nlv;

                const int64_t* bh = blk.hist.ptr<int64_t>();
                const float* bs = blk.scale.ptr<float>();
                for (size_t i = 0; i < blk.n_hist; ++i) src_hist_shifted[hp_i + i] = bh[i] + rshift;
                if (blk.n_hist) std::memcpy(src_scale_flat.data() + hp_i, bs, blk.n_hist * sizeof(float));
                hp_i += blk.n_hist;

                const int64_t* bo = blk.order.ptr<int64_t>();
                if (blk.n_board) std::memcpy(src_order_flat.data() + op_i, bo, blk.n_board * sizeof(int64_t));
                op_i += blk.n_board;

                const int64_t* ba = blk.act.ptr<int64_t>();
                const int64_t* brt = blk.routes.ptr<int64_t>();
                const int64_t* brf = blk.refs.ptr<int64_t>();
                const float* bbs = blk.bias.ptr<float>();
                for (size_t i = 0; i < blk.n_act; ++i) {
                    src_act_shifted[ap_i + i] = ba[i] + rshift;
                    src_routes_shifted[ap_i + i] = brt[i] + ashift;
                    const int64_t r0 = brf[2 * i];
                    const int64_t r1 = brf[2 * i + 1];
                    src_refs_shifted[2 * (ap_i + i)] = r0 < 0 ? -1 : (r0 + oshift);
                    src_refs_shifted[2 * (ap_i + i) + 1] = r1 < 0 ? -1 : (r1 + oshift);
                }
                if (blk.n_act) std::memcpy(src_bias_flat.data() + ap_i, bbs, blk.n_act * sizeof(float));
                ap_i += blk.n_act;
            }
        }

        // Identify CLS positions in original board order, then compute live_pos & group_pos in one scan.
        // Note: mix.py identifies CLS as offsets(block.lengths), which equals the start of each
        // reordered owner, i.e. the start of each original owner (since every owner's first token moves
        // to the start of its new slot!).
        std::vector<uint8_t> orig_is_cls(total_board, 0);
        for (size_t o = 0; o < total_n; ++o) {
            if (src_len[o] > 0) orig_is_cls[size_t(src_len_off[o])] = 1;
        }
        int64_t live_cursor = 0, pool_cursor = 0;
        for (size_t q = 0; q < total_board; ++q) {
            if (src_order_flat[q] < 0) {
                grp_pos_of[q] = pool_cursor++;
            } else if (!orig_is_cls[q]) {
                live_pos_of[q] = live_cursor++;
            }
        }
        check(size_t(live_cursor) == total_live, "live token count mismatch");
        check(size_t(pool_cursor) == total_groups, "pool token count mismatch");

        // Allocate all reordered outputs.
        auto out_mode = alloc_vec<int64_t>(total_n);
        auto out_macro = alloc_vec<uint8_t>(total_n);
        auto out_lengths = alloc_vec<int64_t>(total_n);
        auto out_menus = alloc_vec<int64_t>(total_n);
        auto out_order = alloc_vec<int64_t>(total_board);
        auto out_live = alloc_vec<int64_t>(total_live);
        auto out_groups = alloc_vec<int64_t>(total_hist);
        auto out_hist = alloc_vec<int64_t>(total_hist);
        auto out_scale = alloc_vec<float>(total_hist);
        auto out_act = alloc_vec<int64_t>(total_act);
        auto out_bias = alloc_vec<float>(total_act);
        auto out_routes = alloc_vec<int64_t>(total_act);
        auto out_refs = alloc_vec<int64_t>(2 * total_act);

        int64_t* omode = out_mode.ptr<int64_t>();
        uint8_t* omac = out_macro.ptr<uint8_t>();
        int64_t* olen = out_lengths.ptr<int64_t>();
        int64_t* omen = out_menus.ptr<int64_t>();
        int64_t* oord = out_order.ptr<int64_t>();
        int64_t* olive = out_live.ptr<int64_t>();
        int64_t* ogrp = out_groups.ptr<int64_t>();
        int64_t* ohist = out_hist.ptr<int64_t>();
        float* oscale = out_scale.ptr<float>();
        int64_t* oact = out_act.ptr<int64_t>();
        float* obias = out_bias.ptr<float>();
        int64_t* ort = out_routes.ptr<int64_t>();
        int64_t* oref = out_refs.ptr<int64_t>();

        // Flatten mode & macro for direct O(1) lookup.
        std::vector<int64_t> src_mode_flat(total_n);
        std::vector<uint8_t> src_macro_flat(total_n);
        {
            size_t p = 0;
            for (Py_ssize_t b = 0; b < nb; ++b) {
                const auto& blk = blocks[b];
                if (blk.n_owners) {
                    std::memcpy(src_mode_flat.data() + p, blk.mode.ptr<int64_t>(),
                                blk.n_owners * sizeof(int64_t));
                    std::memcpy(src_macro_flat.data() + p, blk.macro.ptr<uint8_t>(),
                                blk.n_owners * sizeof(uint8_t));
                    p += blk.n_owners;
                }
            }
        }

        // Single fused permutation pass emitting ALL reordered owner, board, live, pool, hist, action arrays!
        int64_t new_board = 0, new_menu = 0, new_live = 0, new_pool = 0, new_hist = 0;
        std::vector<int64_t> s16_contexts;
        std::vector<int64_t> s16_actions;
        std::vector<int64_t> s16_src_mac_menu_off;
        if (want_s16) {
            s16_contexts.reserve(size_t(macro_count));
            s16_src_mac_menu_off.assign(size_t(macro_count) + 1, 0);
            for (size_t o = 0; o < total_n; ++o) {
                if (src_macro[o]) {
                    const size_t ci = size_t(s16_ctx_pos[o]);
                    s16_src_mac_menu_off[ci + 1] = src_menu[o];
                }
            }
            for (size_t i = 0; i < size_t(macro_count); ++i) {
                s16_src_mac_menu_off[i + 1] += s16_src_mac_menu_off[i];
            }
            s16_actions.reserve(size_t(s16_src_mac_menu_off[size_t(macro_count)]));
        }

        for (size_t i = 0; i < total_n; ++i) {
            const size_t orig = size_t(ids[i]);
            const int64_t blen = src_len[orig];
            const int64_t mlen = src_menu[orig];
            omode[i] = src_mode_flat[orig];
            omac[i] = src_macro_flat[orig];
            olen[i] = blen;
            omen[i] = mlen;

            if (want_s16 && src_macro_flat[orig]) {
                const int64_t ci = s16_ctx_pos[orig];
                s16_contexts.push_back(ci);
                const int64_t abase = s16_src_mac_menu_off[size_t(ci)];
                for (int64_t k = 0; k < mlen; ++k) s16_actions.push_back(abase + k);
            }

            const int64_t sb = src_len_off[orig];
            const int64_t board_delta = sb - new_board;
            for (int64_t q = 0; q < blen; ++q) {
                const int64_t orig_pos = sb + q;
                if (q == 0) {
                    oord[new_board + q] = int64_t(i);
                } else if (src_order_flat[size_t(orig_pos)] < 0) {
                    const int64_t go = grp_pos_of[size_t(orig_pos)];
                    const int64_t p_idx = new_pool++;
                    oord[new_board + q] = -1 - p_idx;
                    const int64_t h0 = hist_grp_off[size_t(go)];
                    const int64_t hcnt = src_group_sizes[size_t(go)];
                    if (hcnt) {
                        std::memcpy(ohist + new_hist, src_hist_shifted.data() + h0,
                                    size_t(hcnt) * sizeof(int64_t));
                        std::memcpy(oscale + new_hist, src_scale_flat.data() + h0,
                                    size_t(hcnt) * sizeof(float));
                        std::fill_n(ogrp + new_hist, size_t(hcnt), p_idx);
                        new_hist += hcnt;
                    }
                } else {
                    const int64_t lpos = live_pos_of[size_t(orig_pos)];
                    oord[new_board + q] = int64_t(total_n) + new_live;
                    olive[new_live++] = src_live_shifted[size_t(lpos)];
                }
            }
            new_board += blen;

            const int64_t sm = src_menu_off[orig];
            const int64_t menu_delta = sm - new_menu;
            if (mlen) {
                std::memcpy(oact + new_menu, src_act_shifted.data() + sm,
                            size_t(mlen) * sizeof(int64_t));
                std::memcpy(obias + new_menu, src_bias_flat.data() + sm,
                            size_t(mlen) * sizeof(float));
                for (int64_t k = 0; k < mlen; ++k) {
                    const int64_t sa = sm + k;
                    const int64_t da = new_menu + k;
                    ort[da] = src_routes_shifted[size_t(sa)] - menu_delta;
                    const int64_t r0 = src_refs_shifted[2 * size_t(sa)];
                    const int64_t r1 = src_refs_shifted[2 * size_t(sa) + 1];
                    oref[2 * size_t(da)] = r0 < 0 ? -1 : (r0 - board_delta);
                    oref[2 * size_t(da) + 1] = r1 < 0 ? -1 : (r1 - board_delta);
                }
                new_menu += mlen;
            }
        }
        check(size_t(new_live) == total_live, "Live rewrite mismatch");
        check(size_t(new_hist) == total_hist, "History rewrite mismatch");

        Ref base_tup(PyTuple_New(28));
        PyTuple_SET_ITEM(base_tup.x, 0, out_levels.release());
        PyTuple_SET_ITEM(base_tup.x, 1, out_targets.release());
        PyTuple_SET_ITEM(base_tup.x, 2, out_links.release());
        PyTuple_SET_ITEM(base_tup.x, 3, out_offsets.release());
        PyTuple_SET_ITEM(base_tup.x, 4, out_layouts.release());
        PyTuple_SET_ITEM(base_tup.x, 5, out_flags.release());
        PyTuple_SET_ITEM(base_tup.x, 6, out_ordinals.release());
        PyTuple_SET_ITEM(base_tup.x, 7, out_values.release());
        PyTuple_SET_ITEM(base_tup.x, 8, out_tag_ids.release());
        PyTuple_SET_ITEM(base_tup.x, 9, out_tags.release());
        PyTuple_SET_ITEM(base_tup.x, 10, PyLong_FromSsize_t(max_tag_width));
        PyTuple_SET_ITEM(base_tup.x, 11, out_prior_ids.release());
        PyTuple_SET_ITEM(base_tup.x, 12, out_priors.release());
        PyTuple_SET_ITEM(base_tup.x, 13, out_live.release());
        PyTuple_SET_ITEM(base_tup.x, 14, out_hist.release());
        PyTuple_SET_ITEM(base_tup.x, 15, out_act.release());
        PyTuple_SET_ITEM(base_tup.x, 16, out_refs.release());
        PyTuple_SET_ITEM(base_tup.x, 17, out_groups.release());
        PyTuple_SET_ITEM(base_tup.x, 18, out_order.release());
        PyTuple_SET_ITEM(base_tup.x, 19, out_routes.release());
        PyTuple_SET_ITEM(base_tup.x, 20, out_scale.release());
        PyTuple_SET_ITEM(base_tup.x, 21, out_bias.release());
        PyTuple_SET_ITEM(base_tup.x, 22, out_lengths.release());
        PyTuple_SET_ITEM(base_tup.x, 23, out_menus.release());
        PyTuple_SET_ITEM(base_tup.x, 24, out_macro.release());
        PyTuple_SET_ITEM(base_tup.x, 25, out_mode.release());
        PyTuple_SET_ITEM(base_tup.x, 26, PyLong_FromSize_t(total_n));
        if (!want_s16) {
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(base_tup.x, 27, Py_None);
        } else {
            auto ctx_b = alloc_vec<int64_t>(s16_contexts.size());
            if (!s16_contexts.empty()) {
                std::memcpy(ctx_b.data, s16_contexts.data(), ctx_b.nbytes);
            }
            auto act_b = alloc_vec<int64_t>(s16_actions.size());
            if (!s16_actions.empty()) {
                std::memcpy(act_b.data, s16_actions.data(), act_b.nbytes);
            }
            Ref s16_pair(PyTuple_Pack(2, Ref(ctx_b.release()).x, Ref(act_b.release()).x));
            PyTuple_SET_ITEM(base_tup.x, 27, s16_pair.release());
        }
        return base_tup.release();
    });
}

// Fused owner slice + forest_plan + Spans + routes + non_cls + inline Bounds.check.
// Zero intermediate bytes->frombuffer->.copy() allocations!
PyObject* public_slice(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* block_tup;
        PyObject* len_off_obj;
        PyObject* menu_off_obj;
        Py_ssize_t start, end, n_layouts;
        PyObject* flat_obj = Py_None;
        if (!PyArg_ParseTuple(args, "OOOnnn|O", &block_tup, &len_off_obj, &menu_off_obj,
                              &start, &end, &n_layouts, &flat_obj)) {
            return nullptr;
        }
        BlockInput blk(block_tup);
        BufView len_off_b(len_off_obj), menu_off_b(menu_off_obj);
        const int64_t* len_off = len_off_b.ptr<int64_t>();
        const int64_t* menu_off = menu_off_b.ptr<int64_t>();
        check(len_off_b.len<int64_t>() == blk.n_owners + 1, "len_off mismatch");
        check(menu_off_b.len<int64_t>() == blk.n_owners + 1, "menu_off mismatch");
        check(0 <= start && start < end && size_t(end) <= blk.n_owners, "Invalid slice bounds");
        check(n_layouts > 0, "Invalid layout count");

        const int64_t total_owners = int64_t(blk.n_owners);
        const int64_t n = end - start;
        const int64_t a = len_off[start], b = len_off[end];
        const int64_t x = menu_off[start], y = menu_off[end];
        const size_t n_board = size_t(b - a);
        const size_t n_act = size_t(y - x);

        // Slice order, collect live/pool indices in O(n_board).
        const int64_t* src_ord = blk.order.ptr<int64_t>();
        const int64_t* src_live = blk.live.ptr<int64_t>();
        const int64_t* src_hist = blk.hist.ptr<int64_t>();
        const int64_t* src_grp = blk.groups.ptr<int64_t>();
        const float* src_scale = blk.scale.ptr<float>();
        const int64_t* src_act = blk.act.ptr<int64_t>();
        const int64_t* src_refs = blk.refs.ptr<int64_t>();
        const int64_t* src_rt = blk.routes.ptr<int64_t>();
        const float* src_bias = blk.bias.ptr<float>();
        const uint8_t* src_mac = blk.macro.ptr<uint8_t>();
        const int64_t* src_mode = blk.mode.ptr<int64_t>();
        const int64_t* src_len = blk.lengths.ptr<int64_t>();
        const int64_t* src_men = blk.menus.ptr<int64_t>();

        std::vector<int64_t> slice_live_src;
        slice_live_src.reserve(n_board);
        std::vector<int64_t> pool_ids;
        pool_ids.reserve(size_t(n) * 2);

        // First count live and pools so order indices match ForestBlock.public exactly.
        size_t cnt_live = 0, cnt_pool = 0;
        for (size_t i = 0; i < n_board; ++i) {
            const int64_t v = src_ord[size_t(a) + i];
            if (v < 0) ++cnt_pool;
            else if (v >= total_owners) ++cnt_live;
        }
        std::vector<int64_t> out_order_vec(n_board);
        slice_live_src.reserve(cnt_live);
        pool_ids.reserve(cnt_pool);
        int64_t live_i = 0, pool_i = 0;
        for (size_t i = 0; i < n_board; ++i) {
            const int64_t v = src_ord[size_t(a) + i];
            if (v < 0) {
                pool_ids.push_back(-1 - v);
                out_order_vec[i] = n + int64_t(cnt_live) + pool_i++;
            } else if (v < total_owners) {
                out_order_vec[i] = v - start;
            } else {
                slice_live_src.push_back(src_live[size_t(v - total_owners)]);
                out_order_vec[i] = n + live_i++;
            }
        }

        // Binary search history group range (exact match to np.searchsorted).
        size_t h_left = 0, h_right = 0;
        int64_t p0 = 0;
        if (!pool_ids.empty()) {
            p0 = pool_ids.front();
            const int64_t p_last = pool_ids.back() + 1;
            const int64_t* end_g = src_grp + blk.n_hist;
            h_left = size_t(std::lower_bound(src_grp, end_g, p0) - src_grp);
            h_right = size_t(std::lower_bound(src_grp, end_g, p_last) - src_grp);
        }
        const size_t n_hist = h_right - h_left;

        // ---- Inline forest_plan (O(N) bitmap + CSR gather + scatter rows) ----
        const size_t n_all = blk.n_rec;
        std::vector<uint8_t> active(n_all, 0);
        for (int64_t r : slice_live_src) {
            check(0 <= r && size_t(r) < n_all, "Live record out of range");
            active[size_t(r)] = 1;
        }
        for (size_t i = h_left; i < h_right; ++i) {
            const int64_t r = src_hist[i];
            check(0 <= r && size_t(r) < n_all, "History record out of range");
            active[size_t(r)] = 1;
        }
        for (size_t i = 0; i < n_act; ++i) {
            const int64_t r = src_act[size_t(x) + i];
            check(0 <= r && size_t(r) < n_all, "Action record out of range");
            active[size_t(r)] = 1;
        }

        struct SelLevel {
            std::vector<int64_t> ids, parents, edges;
            std::vector<float> weights;
        };
        std::array<SelLevel, 6> sel;
        std::vector<int64_t> local(n_all, 0);
        for (int lvl = 5; lvl >= 0; --lvl) {
            const auto& lv = blk.levels[lvl];
            const int64_t* rec_p = lv.rec.ptr<int64_t>();
            const size_t n_rec = lv.rec.len<int64_t>();
            const int64_t* par_p = lv.par.ptr<int64_t>();
            const int64_t* ch_p = lv.ch.ptr<int64_t>();
            const float* w_p = lv.w.ptr<float>();
            const size_t n_edge = lv.par.len<int64_t>();
            auto& s = sel[lvl];
            for (size_t e = 0; e < n_edge; ++e) {
                if (active[size_t(par_p[e])]) {
                    const int64_t child = ch_p[e];
                    active[size_t(child)] = 1;
                    s.parents.push_back(par_p[e]);
                    s.edges.push_back(child);
                    s.weights.push_back(w_p[e]);
                }
            }
            s.ids.reserve(n_rec);
            for (size_t i = 0; i < n_rec; ++i) {
                const int64_t r = rec_p[i];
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
        for (int lvl = 0; lvl < 6; ++lvl) {
            records.insert(records.end(), sel[lvl].ids.begin(), sel[lvl].ids.end());
        }

        std::vector<int64_t> target_map(n_all, -1);
        const int64_t* t_p = blk.targets.ptr<int64_t>();
        const int64_t* l_p = blk.links.ptr<int64_t>();
        const size_t n_t = blk.targets.len<int64_t>();
        for (size_t i = 0; i < n_t; ++i) target_map[size_t(t_p[i])] = l_p[i];

        struct LevelOut {
            int64_t start_off;
            size_t count;
            std::vector<int64_t> lpar, ledg, conn, conn_link;
            std::vector<float> weights;
        };
        std::array<LevelOut, 6> plan_out;
        int64_t start_off = 0;
        for (int lvl = 0; lvl < 6; ++lvl) {
            auto& s = sel[lvl];
            auto& o = plan_out[lvl];
            o.start_off = start_off;
            o.count = s.ids.size();
            o.lpar.resize(s.parents.size());
            o.ledg.resize(s.edges.size());
            o.weights = std::move(s.weights);
            for (size_t i = 0; i < s.parents.size(); ++i) {
                o.lpar[i] = local[size_t(s.parents[i])];
                o.ledg[i] = local[size_t(s.edges[i])];
            }
            for (size_t i = 0; i < s.ids.size(); ++i) {
                const int64_t lk = target_map[size_t(s.ids[i])];
                if (lk >= 0) {
                    o.conn.push_back(int64_t(i));
                    o.conn_link.push_back(local[size_t(lk)]);
                }
            }
            start_off += int64_t(s.ids.size());
        }

        const int64_t shift5 = int64_t(sel[2].ids.size());
        for (int64_t r : sel[5].ids) local[size_t(r)] += shift5;

        std::vector<int64_t> live_out(cnt_live), hist_out(n_hist), act_out(n_act);
        for (size_t i = 0; i < cnt_live; ++i) live_out[i] = local[size_t(slice_live_src[i])];
        for (size_t i = 0; i < n_hist; ++i) hist_out[i] = local[size_t(src_hist[h_left + i])];
        for (size_t i = 0; i < n_act; ++i) act_out[i] = local[size_t(src_act[size_t(x) + i])];

        // O(N) sorted unique tags
        const int64_t* tid_p = blk.tag_ids.ptr<int64_t>();
        std::vector<int64_t> tag_remap(blk.n_tags, -1);
        for (int64_t r : records) tag_remap[size_t(tid_p[size_t(r)])] = 0;
        std::vector<int64_t> uniq_tags;
        uniq_tags.reserve(blk.n_tags);
        for (size_t t = 0; t < blk.n_tags; ++t) {
            if (tag_remap[t] == 0) {
                tag_remap[t] = int64_t(uniq_tags.size());
                uniq_tags.push_back(int64_t(t));
            }
        }
        std::vector<int64_t> tag_inv(total_rec);
        for (size_t i = 0; i < total_rec; ++i) {
            tag_inv[i] = tag_remap[size_t(tid_p[size_t(records[i])])];
        }
        const size_t tw = size_t(blk.tag_width);
        const int64_t* src_tags = blk.tags.ptr<int64_t>();
        std::vector<int64_t> out_tags(uniq_tags.size() * tw);
        for (size_t i = 0; i < uniq_tags.size(); ++i) {
            if (tw) {
                std::memcpy(out_tags.data() + i * tw,
                            src_tags + size_t(uniq_tags[i]) * tw, tw * sizeof(int64_t));
            }
        }

        // O(N) sorted unique priors
        const int64_t* pid_p = blk.prior_ids.ptr<int64_t>();
        std::vector<int64_t> prior_remap(blk.n_priors, -1);
        std::vector<int64_t> dst_out;
        dst_out.reserve(total_rec / 2);
        for (size_t i = 0; i < total_rec; ++i) {
            const int64_t p = pid_p[size_t(records[i])];
            if (p >= 0) {
                dst_out.push_back(int64_t(i));
                prior_remap[size_t(p)] = 0;
            }
        }
        std::vector<int64_t> uniq_priors;
        uniq_priors.reserve(blk.n_priors);
        for (size_t p = 0; p < blk.n_priors; ++p) {
            if (prior_remap[p] == 0) {
                prior_remap[p] = int64_t(uniq_priors.size());
                uniq_priors.push_back(int64_t(p));
            }
        }
        std::vector<int64_t> prior_inv(dst_out.size());
        for (size_t i = 0; i < dst_out.size(); ++i) {
            prior_inv[i] = prior_remap[size_t(pid_p[size_t(records[size_t(dst_out[i])])])];
        }
        const float* src_priors = blk.priors.ptr<float>();
        std::vector<float> out_priors(uniq_priors.size() * 128);
        for (size_t i = 0; i < uniq_priors.size(); ++i) {
            std::memcpy(out_priors.data() + i * 128,
                        src_priors + size_t(uniq_priors[i]) * 128, 128 * sizeof(float));
        }

        // CSR gather + scatter_rows + inline Bounds.check!
        const int32_t* off_p = blk.offsets.ptr<int32_t>();
        const uint16_t* lay_p = blk.layouts.ptr<uint16_t>();
        const uint8_t* flg_p = blk.flags.ptr<uint8_t>();
        const uint8_t* ord_p = blk.ordinals.ptr<uint8_t>();
        const float* val_p = blk.values.ptr<float>();

        std::vector<int32_t> out_off(total_rec + 1);
        std::vector<uint16_t> out_lay(total_rec);
        std::vector<uint8_t> out_flg(total_rec);
        int64_t nnz = 0;
        out_off[0] = 0;
        for (size_t i = 0; i < total_rec; ++i) {
            const size_t r = size_t(records[i]);
            const uint16_t lid = lay_p[r];
            check(lid < n_layouts, "invalid public CSR layout_id");
            out_lay[i] = lid;
            out_flg[i] = flg_p[r];
            const int32_t cnt = off_p[r + 1] - off_p[r];
            check(cnt >= 0 && cnt <= 40, "invalid public CSR row width");
            nnz += cnt;
            check(nnz <= std::numeric_limits<int32_t>::max(), "CSR nnz exceeds int32");
            out_off[i + 1] = int32_t(nnz);
        }
        const size_t nnz_sz = size_t(nnz);
        std::vector<uint8_t> out_ord(nnz_sz);
        std::vector<float> out_val(nnz_sz);
        std::vector<int32_t> out_rows(nnz_sz);
        int32_t pos = 0;
        for (size_t i = 0; i < total_rec; ++i) {
            const size_t r = size_t(records[i]);
            const int32_t s = off_p[r];
            const int32_t cnt = off_p[r + 1] - s;
            if (cnt) {
                for (int32_t k = 0; k < cnt; ++k) {
                    const uint8_t j = ord_p[size_t(s + k)];
                    check(j < 40, "invalid public CSR ordinal");
                    out_ord[size_t(pos + k)] = j;
                }
                std::memcpy(out_val.data() + pos, val_p + s, size_t(cnt) * sizeof(float));
                std::fill_n(out_rows.data() + pos, size_t(cnt), int32_t(i));
                pos += cnt;
            }
        }

        // ---- Spans (board, memory, menu) + inline Bounds.check ----
        struct SpanOut {
            std::vector<int32_t> offsets;
            std::vector<int64_t> slots;
            std::vector<uint8_t> valid;
            int64_t max_len = 0;
            int64_t total = 0;
        };
        auto build_span = [&](const std::vector<int64_t>& lens) -> SpanOut {
            SpanOut sp;
            sp.offsets.resize(lens.size() + 1);
            sp.offsets[0] = 0;
            int64_t tot = 0;
            int64_t mx = 0;
            for (size_t i = 0; i < lens.size(); ++i) {
                const int64_t v = lens[i];
                check(v >= 0 && v <= std::numeric_limits<int32_t>::max(), "invalid segment offset");
                tot += v;
                check(tot <= std::numeric_limits<int32_t>::max(), "segment total overflow");
                sp.offsets[i + 1] = int32_t(tot);
                if (v > mx) mx = v;
            }
            sp.max_len = mx;
            sp.total = tot;
            sp.valid.assign(lens.size() * size_t(mx), 0);
            sp.slots.reserve(size_t(tot));
            for (size_t i = 0; i < lens.size(); ++i) {
                const int64_t v = lens[i];
                const size_t row_base = i * size_t(mx);
                if (v > 0) std::memset(sp.valid.data() + row_base, 1, size_t(v));
                for (int64_t j = 0; j < v; ++j) sp.slots.push_back(int64_t(row_base) + j);
            }
            return sp;
        };

        std::vector<int64_t> b_lens(static_cast<size_t>(n)), mem_lens(static_cast<size_t>(n)),
            m_lens(static_cast<size_t>(n));
        for (size_t i = 0; i < size_t(n); ++i) {
            const int64_t bl = src_len[size_t(start) + i];
            const int64_t ml = src_men[size_t(start) + i];
            check(bl >= 1, "invalid board length");
            check(ml >= 0, "invalid menu length");
            b_lens[i] = bl;
            mem_lens[i] = bl - 1;
            m_lens[i] = ml;
        }
        SpanOut board_sp = build_span(b_lens);
        SpanOut menu_sp = build_span(m_lens);
        SpanOut mem_sp = build_span(mem_lens);
        check(mem_sp.total + n == board_sp.total, "invalid board/memory expansion");
        check(size_t(board_sp.total) == n_board, "board total mismatch");
        check(size_t(menu_sp.total) == n_act, "menu total mismatch");

        // non_cls, owner, refs, score_source, routes, action_routes, hist_grp, scale, bias, mode, macro
        std::vector<int64_t> non_cls(size_t(mem_sp.total));
        std::vector<int64_t> owner(n_act);
        {
            size_t nc = 0, ow = 0;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t ml = mem_lens[size_t(i)];
                for (int64_t k = 0; k < ml; ++k) {
                    non_cls[nc] = int64_t(nc) + i + 1;
                    ++nc;
                }
                const int64_t ac = m_lens[size_t(i)];
                std::fill_n(owner.data() + ow, size_t(ac), i);
                ow += size_t(ac);
            }
        }
        std::vector<int64_t> out_grp(n_hist);
        for (size_t i = 0; i < n_hist; ++i) out_grp[i] = src_grp[h_left + i] - p0;
        std::vector<int64_t> out_refs(n_act * 2);
        for (size_t i = 0; i < n_act * 2; ++i) {
            const int64_t v = src_refs[size_t(x) * 2 + i] - a;
            out_refs[i] = v < -1 ? -1 : v;
        }
        std::vector<int64_t> out_score_src(n_act);
        for (size_t i = 0; i < n_act; ++i) out_score_src[i] = src_rt[size_t(x) + i] - x;

        std::vector<int64_t> routes0, routes1, act_routes0, act_routes1;
        routes0.reserve(size_t(n));
        routes1.reserve(size_t(n));
        for (int64_t i = 0; i < n; ++i) {
            if (src_mac[size_t(start) + size_t(i)]) routes1.push_back(i);
            else routes0.push_back(i);
        }
        act_routes0.reserve(n_act);
        act_routes1.reserve(n_act);
        for (size_t i = 0; i < n_act; ++i) {
            if (src_mac[size_t(start) + size_t(owner[i])]) act_routes1.push_back(int64_t(i));
            else act_routes0.push_back(int64_t(i));
        }

        // Optional flat 256-byte-aligned pack into caller-provided buffer (for pinned DMA slot).
        if (flat_obj != Py_None) {
            Py_buffer fb{};
            if (PyObject_GetBuffer(flat_obj, &fb, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
                throw PyErr{};
            }
            struct Rel {
                Py_buffer* b;
                ~Rel() { PyBuffer_Release(b); }
            } rel{&fb};
            FlatPacker pk(reinterpret_cast<uint8_t*>(fb.buf), size_t(fb.len));
            pk.emit(out_off.data(), out_off.size(), DT_I32, Py_ssize_t(out_off.size()));
            pk.emit(out_lay.data(), out_lay.size(), DT_U16, Py_ssize_t(out_lay.size()));
            pk.emit(out_flg.data(), out_flg.size(), DT_U8, Py_ssize_t(out_flg.size()));
            pk.emit(out_ord.data(), out_ord.size(), DT_U8, Py_ssize_t(out_ord.size()));
            pk.emit(out_val.data(), out_val.size(), DT_F32, Py_ssize_t(out_val.size()));
            pk.emit(out_rows.data(), out_rows.size(), DT_I32, Py_ssize_t(out_rows.size()));
            pk.emit(out_tags.data(), out_tags.size(), DT_I64, Py_ssize_t(uniq_tags.size()),
                    Py_ssize_t(tw));
            pk.emit(out_priors.data(), out_priors.size(), DT_F32, Py_ssize_t(uniq_priors.size()), 128);
            pk.emit(dst_out.data(), dst_out.size(), DT_I64, Py_ssize_t(dst_out.size()));
            pk.emit(prior_inv.data(), prior_inv.size(), DT_I64, Py_ssize_t(prior_inv.size()));
            for (int lvl = 0; lvl < 6; ++lvl) {
                const auto& o = plan_out[lvl];
                pk.emit(o.lpar.data(), o.lpar.size(), DT_I64, Py_ssize_t(o.lpar.size()));
                pk.emit(o.weights.data(), o.weights.size(), DT_F32, Py_ssize_t(o.weights.size()));
                pk.emit(o.conn.data(), o.conn.size(), DT_I64, Py_ssize_t(o.conn.size()));
                pk.emit(o.conn_link.data(), o.conn_link.size(), DT_I64, Py_ssize_t(o.conn_link.size()));
                pk.emit(o.ledg.data(), o.ledg.size(), DT_I64, Py_ssize_t(o.ledg.size()));
            }
            for (const SpanOut* sp : {&board_sp, &menu_sp, &mem_sp}) {
                pk.emit(sp->offsets.data(), sp->offsets.size(), DT_I32, Py_ssize_t(sp->offsets.size()));
                pk.emit(sp->slots.data(), sp->slots.size(), DT_I64, Py_ssize_t(sp->slots.size()));
                pk.emit(sp->valid.data(), sp->valid.size(), DT_BOOL, Py_ssize_t(n),
                        Py_ssize_t(sp->max_len));
            }
            pk.emit(live_out.data(), live_out.size(), DT_I64, Py_ssize_t(live_out.size()));
            pk.emit(hist_out.data(), hist_out.size(), DT_I64, Py_ssize_t(hist_out.size()));
            pk.emit(out_grp.data(), out_grp.size(), DT_I64, Py_ssize_t(out_grp.size()));
            pk.emit(src_scale + h_left, n_hist, DT_F32, Py_ssize_t(n_hist));
            pk.emit(out_order_vec.data(), out_order_vec.size(), DT_I64,
                    Py_ssize_t(out_order_vec.size()));
            pk.emit(act_out.data(), act_out.size(), DT_I64, Py_ssize_t(act_out.size()));
            pk.emit(owner.data(), owner.size(), DT_I64, Py_ssize_t(owner.size()));
            pk.emit(out_refs.data(), out_refs.size(), DT_I64, Py_ssize_t(n_act), 2);
            pk.emit(src_bias + size_t(x), n_act, DT_F32, Py_ssize_t(n_act));
            pk.emit(src_mode + size_t(start), size_t(n), DT_I64, Py_ssize_t(n));
            pk.emit(src_mac + size_t(start), size_t(n), DT_BOOL, Py_ssize_t(n));
            pk.emit(act_routes0.data(), act_routes0.size(), DT_I64, Py_ssize_t(act_routes0.size()));
            pk.emit(act_routes1.data(), act_routes1.size(), DT_I64, Py_ssize_t(act_routes1.size()));
            pk.emit(routes0.data(), routes0.size(), DT_I64, Py_ssize_t(routes0.size()));
            pk.emit(routes1.data(), routes1.size(), DT_I64, Py_ssize_t(routes1.size()));
            pk.emit(tag_inv.data(), tag_inv.size(), DT_I64, Py_ssize_t(tag_inv.size()));
            pk.emit(out_score_src.data(), out_score_src.size(), DT_I64,
                    Py_ssize_t(out_score_src.size()));
            pk.emit(non_cls.data(), non_cls.size(), DT_I64, Py_ssize_t(non_cls.size()));

            Ref lvl_meta(PyTuple_New(6));
            for (int lvl = 0; lvl < 6; ++lvl) {
                PyTuple_SET_ITEM(lvl_meta.x, lvl,
                                 Py_BuildValue("(nn)", Py_ssize_t(plan_out[lvl].start_off),
                                               Py_ssize_t(plan_out[lvl].count)));
            }
            Ref span_totals(PyTuple_Pack(3,
                Ref(PyLong_FromLongLong(board_sp.total)).x,
                Ref(PyLong_FromLongLong(menu_sp.total)).x,
                Ref(PyLong_FromLongLong(mem_sp.total)).x));
            PyObject* res = Py_BuildValue("(nOOO)", Py_ssize_t(pk.cursor), pk.meta,
                                          lvl_meta.x, span_totals.x);
            return res;
        }

        // Standard writable bytearray outputs (zero-copy np.frombuffer -> torch.from_numpy).
        auto to_ba = [](const void* src, size_t nbytes) -> PyObject* {
            WritableBuf wb(nbytes);
            if (nbytes) std::memcpy(wb.data, src, nbytes);
            return wb.release();
        };
        auto vec_ba = [&](const auto& v) -> PyObject* {
            return to_ba(v.data(), v.size() * sizeof(v[0]));
        };
        auto span_tup = [&](const SpanOut& sp) -> PyObject* {
            return Py_BuildValue("(OOOnn)",
                                 Ref(vec_ba(sp.offsets)).x,
                                 Ref(vec_ba(sp.slots)).x,
                                 Ref(vec_ba(sp.valid)).x,
                                 Py_ssize_t(sp.max_len),
                                 Py_ssize_t(sp.total));
        };

        Ref plans_tup(PyTuple_New(6));
        for (int lvl = 0; lvl < 6; ++lvl) {
            const auto& o = plan_out[lvl];
            PyTuple_SET_ITEM(
                plans_tup.x, lvl,
                Py_BuildValue("(nnOOOOO)",
                              Py_ssize_t(o.start_off),
                              Py_ssize_t(o.count),
                              Ref(vec_ba(o.lpar)).x,
                              Ref(vec_ba(o.weights)).x,
                              Ref(vec_ba(o.conn)).x,
                              Ref(vec_ba(o.conn_link)).x,
                              Ref(vec_ba(o.ledg)).x));
        }

        Ref sparse_tup(PyTuple_Pack(6,
            Ref(vec_ba(out_off)).x,
            Ref(vec_ba(out_lay)).x,
            Ref(vec_ba(out_flg)).x,
            Ref(vec_ba(out_ord)).x,
            Ref(vec_ba(out_val)).x,
            Ref(vec_ba(out_rows)).x));

        Ref out(PyTuple_New(25));
        PyTuple_SET_ITEM(out.x, 0, sparse_tup.release());
        PyTuple_SET_ITEM(out.x, 1, vec_ba(out_tags));
        PyTuple_SET_ITEM(out.x, 2, PyLong_FromSsize_t(Py_ssize_t(tw)));
        PyTuple_SET_ITEM(out.x, 3, vec_ba(out_priors));
        PyTuple_SET_ITEM(out.x, 4, vec_ba(dst_out));
        PyTuple_SET_ITEM(out.x, 5, vec_ba(prior_inv));
        PyTuple_SET_ITEM(out.x, 6, plans_tup.release());
        PyTuple_SET_ITEM(out.x, 7, span_tup(board_sp));
        PyTuple_SET_ITEM(out.x, 8, span_tup(menu_sp));
        PyTuple_SET_ITEM(out.x, 9, span_tup(mem_sp));
        PyTuple_SET_ITEM(out.x, 10, vec_ba(live_out));
        PyTuple_SET_ITEM(out.x, 11, vec_ba(hist_out));
        PyTuple_SET_ITEM(out.x, 12, vec_ba(out_grp));
        PyTuple_SET_ITEM(out.x, 13, to_ba(src_scale + h_left, n_hist * sizeof(float)));
        PyTuple_SET_ITEM(out.x, 14, vec_ba(out_order_vec));
        PyTuple_SET_ITEM(out.x, 15, vec_ba(act_out));
        PyTuple_SET_ITEM(out.x, 16, vec_ba(owner));
        PyTuple_SET_ITEM(out.x, 17, vec_ba(out_refs));
        PyTuple_SET_ITEM(out.x, 18, to_ba(src_bias + size_t(x), n_act * sizeof(float)));
        PyTuple_SET_ITEM(out.x, 19, to_ba(src_mode + size_t(start), size_t(n) * sizeof(int64_t)));
        PyTuple_SET_ITEM(out.x, 20, to_ba(src_mac + size_t(start), size_t(n)));
        PyTuple_SET_ITEM(out.x, 21, PyTuple_Pack(2, Ref(vec_ba(act_routes0)).x, Ref(vec_ba(act_routes1)).x));
        PyTuple_SET_ITEM(out.x, 22, PyTuple_Pack(2, Ref(vec_ba(routes0)).x, Ref(vec_ba(routes1)).x));
        PyTuple_SET_ITEM(out.x, 23, PyTuple_Pack(3, Ref(vec_ba(tag_inv)).x, Ref(vec_ba(out_score_src)).x, Ref(vec_ba(non_cls)).x));
        PyTuple_SET_ITEM(out.x, 24, PyLong_FromLongLong(n));
        return out.release();
    });
}

// ===========================================================================
// Persistent MergedState handle: eliminates 192x PyObject_GetBuffer reparsing,
// repeated target_map construction, and per-slice malloc/zeroing of n_all arrays.
// Also supports arbitrary non-adjacent (start, end) ranges in one C++ call
// for zero-GPU-cat same-group microbatch pairing (1024 / 2048 / 4096)!
// ===========================================================================

static constexpr const char* MERGED_CAPSULE_NAME = "learner_perf_lab.merged.v1";

struct MergedState {
    struct LevelData {
        std::vector<int64_t> rec, par, ch;
        std::vector<float> w;
    };
    std::array<LevelData, 6> levels;
    std::vector<int64_t> targets, links, target_map;
    std::vector<int32_t> offsets;
    std::vector<uint16_t> layouts;
    std::vector<uint8_t> flags, ordinals;
    std::vector<float> values;
    std::vector<int64_t> tag_ids, tags, prior_ids;
    std::vector<float> priors;
    std::vector<int64_t> live, hist, act, refs, groups, order, routes, lengths, menus, mode;
    std::vector<float> scale, bias;
    std::vector<uint8_t> macro;
    std::vector<int64_t> len_off, menu_off;
    size_t n_rec = 0, n_owners = 0, n_tags = 0, n_priors = 0, n_val = 0;
    size_t n_board = 0, n_act = 0, n_hist = 0, n_live = 0;
    Py_ssize_t tag_width = 0;

    // Reusable per-slice scratch buffers (generation-stamped -> zero n_all memset!).
    uint32_t stamp = 0;
    std::vector<uint32_t> active_stamp, tag_stamp, prior_stamp;
    std::vector<int64_t> local, tag_remap, prior_remap;
    std::vector<int64_t> touched_tags, touched_priors;
    struct SelLevel {
        std::vector<int64_t> ids, parents, edges, lpar, ledg, conn, conn_link;
        std::vector<float> weights;
    };
    std::array<SelLevel, 6> sel;
    std::vector<int64_t> records, live_out, hist_out, act_out, grp_out, order_out, refs_out,
        score_src, owner_out, non_cls, routes0, routes1, act_routes0, act_routes1;
    std::vector<float> scale_out, bias_out;
    std::vector<int64_t> mode_out, b_lens, mem_lens, m_lens;
    std::vector<uint8_t> macro_out;
    std::vector<int64_t> slice_live_src, pool_src_order;
    std::vector<int64_t> out_tags, uniq_tags, tag_inv, dst_out, uniq_priors, prior_inv;
    std::vector<float> out_priors;
    std::vector<int32_t> csr_off, csr_rows;
    std::vector<uint16_t> csr_lay;
    std::vector<uint8_t> csr_flg, csr_ord;
    std::vector<float> csr_val;

    struct SpanBuf {
        std::vector<int32_t> offsets;
        std::vector<int64_t> slots;
        std::vector<uint8_t> valid;
        int64_t max_len = 0, total = 0;
    };
    SpanBuf board_sp, menu_sp, mem_sp;

    void next_stamp() {
        ++stamp;
        if (stamp == 0) {
            std::fill(active_stamp.begin(), active_stamp.end(), 0u);
            std::fill(tag_stamp.begin(), tag_stamp.end(), 0u);
            std::fill(prior_stamp.begin(), prior_stamp.end(), 0u);
            stamp = 1;
        }
    }
};

void release_merged_capsule(PyObject* cap) {
    if (PyCapsule_IsValid(cap, MERGED_CAPSULE_NAME)) {
        delete static_cast<MergedState*>(PyCapsule_GetPointer(cap, MERGED_CAPSULE_NAME));
    }
}

PyObject* create_merged_handle(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* blocks_seq;
        PyObject* ids_obj;
        int want_s16 = 0;
        if (!PyArg_ParseTuple(args, "OO|p", &blocks_seq, &ids_obj, &want_s16)) return nullptr;

        const Py_ssize_t nb = seq_len(blocks_seq);
        check(nb > 0, "Empty block list");
        std::vector<BlockInput> blocks;
        blocks.reserve(size_t(nb));
        for (Py_ssize_t i = 0; i < nb; ++i) blocks.emplace_back(seq_item(blocks_seq, i));

        BufView ids_buf(ids_obj);
        const int64_t* ids = ids_buf.ptr<int64_t>();
        const size_t n_ids = ids_buf.len<int64_t>();

        auto st = std::make_unique<MergedState>();

        std::vector<int64_t> rec_base(nb + 1, 0), val_base(nb + 1, 0), tag_base(nb + 1, 0),
            prior_base(nb + 1, 0), ord_base(nb + 1, 0), act_base(nb + 1, 0),
            own_base(nb + 1, 0), hist_base(nb + 1, 0), live_base(nb + 1, 0);
        std::array<std::vector<size_t>, 6> lvl_rec_base, lvl_edge_base;
        for (int l = 0; l < 6; ++l) {
            lvl_rec_base[l].assign(nb + 1, 0);
            lvl_edge_base[l].assign(nb + 1, 0);
        }
        size_t total_targets = 0;
        Py_ssize_t max_tw = 0;
        for (Py_ssize_t b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            rec_base[b + 1] = rec_base[b] + int64_t(blk.n_rec);
            val_base[b + 1] = val_base[b] + int64_t(blk.n_values);
            tag_base[b + 1] = tag_base[b] + int64_t(blk.n_tags);
            prior_base[b + 1] = prior_base[b] + int64_t(blk.n_priors);
            ord_base[b + 1] = ord_base[b] + int64_t(blk.n_board);
            act_base[b + 1] = act_base[b] + int64_t(blk.n_act);
            own_base[b + 1] = own_base[b] + int64_t(blk.n_owners);
            hist_base[b + 1] = hist_base[b] + int64_t(blk.n_hist);
            live_base[b + 1] = live_base[b] + int64_t(blk.live.len<int64_t>());
            total_targets += blk.targets.len<int64_t>();
            if (blk.tag_width > max_tw) max_tw = blk.tag_width;
            for (int l = 0; l < 6; ++l) {
                lvl_rec_base[l][b + 1] = lvl_rec_base[l][b] + blk.levels[l].rec.len<int64_t>();
                lvl_edge_base[l][b + 1] = lvl_edge_base[l][b] + blk.levels[l].par.len<int64_t>();
            }
        }
        st->n_rec = size_t(rec_base[nb]);
        st->n_val = size_t(val_base[nb]);
        st->n_tags = size_t(tag_base[nb]);
        st->n_priors = size_t(prior_base[nb]);
        st->n_board = size_t(ord_base[nb]);
        st->n_act = size_t(act_base[nb]);
        st->n_owners = size_t(own_base[nb]);
        st->n_hist = size_t(hist_base[nb]);
        st->n_live = size_t(live_base[nb]);
        st->tag_width = max_tw;

        check(st->n_val < (size_t(1) << 31), "CSR exceeds int32");
        check(n_ids == st->n_owners, "Invalid owner permutation");
        {
            std::vector<uint8_t> seen(st->n_owners, 0);
            for (size_t i = 0; i < st->n_owners; ++i) {
                const int64_t v = ids[i];
                if (v < 0 || size_t(v) >= st->n_owners || seen[size_t(v)]) {
                    throw std::runtime_error("Invalid owner permutation");
                }
                seen[size_t(v)] = 1;
            }
        }

        // Base DAG
        for (int l = 0; l < 6; ++l) {
            auto& dl = st->levels[l];
            dl.rec.resize(lvl_rec_base[l][nb]);
            dl.par.resize(lvl_edge_base[l][nb]);
            dl.ch.resize(lvl_edge_base[l][nb]);
            dl.w.resize(lvl_edge_base[l][nb]);
            size_t ro = 0, eo = 0;
            for (Py_ssize_t b = 0; b < nb; ++b) {
                const int64_t shift = rec_base[b];
                const auto& lv = blocks[b].levels[l];
                const size_t nr = lv.rec.len<int64_t>();
                const int64_t* sr = lv.rec.ptr<int64_t>();
                for (size_t i = 0; i < nr; ++i) dl.rec[ro + i] = sr[i] + shift;
                ro += nr;
                const size_t ne = lv.par.len<int64_t>();
                const int64_t* sp = lv.par.ptr<int64_t>();
                const int64_t* sc = lv.ch.ptr<int64_t>();
                const float* sw = lv.w.ptr<float>();
                for (size_t i = 0; i < ne; ++i) {
                    dl.par[eo + i] = sp[i] + shift;
                    dl.ch[eo + i] = sc[i] + shift;
                }
                if (ne) std::memcpy(dl.w.data() + eo, sw, ne * sizeof(float));
                eo += ne;
            }
        }

        st->targets.resize(total_targets);
        st->links.resize(total_targets);
        st->target_map.assign(st->n_rec, -1);
        st->layouts.resize(st->n_rec);
        st->flags.resize(st->n_rec);
        st->ordinals.resize(st->n_val);
        st->values.resize(st->n_val);
        st->offsets.resize(st->n_rec + 1);
        if (!st->offsets.empty()) st->offsets[0] = 0;
        st->tags.resize(st->n_tags * size_t(max_tw));
        st->tag_ids.resize(st->n_rec);
        st->priors.resize(st->n_priors * 128);
        st->prior_ids.resize(st->n_rec);

        size_t t_cur = 0, r_cur = 0, v_cur = 0, tg_cur = 0, pr_cur = 0;
        for (Py_ssize_t b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            const int64_t rshift = rec_base[b];
            const int32_t vshift = int32_t(val_base[b]);
            const int64_t tshift = tag_base[b];
            const int64_t pshift = prior_base[b];
            const size_t nt = blk.targets.len<int64_t>();
            const int64_t* stg = blk.targets.ptr<int64_t>();
            const int64_t* slk = blk.links.ptr<int64_t>();
            for (size_t i = 0; i < nt; ++i) {
                const int64_t tval = stg[i] + rshift;
                const int64_t lval = slk[i] + rshift;
                st->targets[t_cur + i] = tval;
                st->links[t_cur + i] = lval;
                st->target_map[size_t(tval)] = lval;
            }
            t_cur += nt;
            if (blk.n_rec) {
                std::memcpy(st->layouts.data() + r_cur, blk.layouts.ptr<uint16_t>(),
                            blk.n_rec * sizeof(uint16_t));
                std::memcpy(st->flags.data() + r_cur, blk.flags.ptr<uint8_t>(),
                            blk.n_rec * sizeof(uint8_t));
                const int32_t* so = blk.offsets.ptr<int32_t>();
                const int64_t* stid = blk.tag_ids.ptr<int64_t>();
                const int64_t* spid = blk.prior_ids.ptr<int64_t>();
                for (size_t i = 0; i < blk.n_rec; ++i) {
                    st->offsets[r_cur + 1 + i] = so[i + 1] + vshift;
                    st->tag_ids[r_cur + i] = stid[i] + tshift;
                    const int64_t pv = spid[i];
                    st->prior_ids[r_cur + i] = pv < 0 ? -1 : (pv + pshift);
                }
                r_cur += blk.n_rec;
            }
            if (blk.n_values) {
                std::memcpy(st->ordinals.data() + v_cur, blk.ordinals.ptr<uint8_t>(),
                            blk.n_values * sizeof(uint8_t));
                std::memcpy(st->values.data() + v_cur, blk.values.ptr<float>(),
                            blk.n_values * sizeof(float));
                v_cur += blk.n_values;
            }
            if (blk.n_tags && max_tw > 0) {
                const Py_ssize_t w = blk.tag_width;
                const int64_t* stags = blk.tags.ptr<int64_t>();
                int64_t* dst = st->tags.data() + tg_cur * size_t(max_tw);
                if (w == max_tw) {
                    std::memcpy(dst, stags, blk.n_tags * size_t(w) * sizeof(int64_t));
                } else {
                    for (size_t i = 0; i < blk.n_tags; ++i) {
                        if (w > 0) {
                            std::memcpy(dst + i * size_t(max_tw), stags + i * size_t(w),
                                        size_t(w) * sizeof(int64_t));
                        }
                        std::fill_n(dst + i * size_t(max_tw) + w, size_t(max_tw - w), int64_t(0));
                    }
                }
                tg_cur += blk.n_tags;
            }
            if (blk.n_priors) {
                std::memcpy(st->priors.data() + pr_cur * 128, blk.priors.ptr<float>(),
                            blk.n_priors * 128 * sizeof(float));
                pr_cur += blk.n_priors;
            }
        }

        // Owners
        const size_t total_n = st->n_owners;
        std::vector<int64_t> src_len(total_n), src_menu(total_n), src_len_off(total_n + 1, 0),
            src_menu_off(total_n + 1, 0), src_mode_flat(total_n), src_group_sizes, s16_ctx_pos;
        std::vector<uint8_t> src_macro_flat(total_n);
        if (want_s16) s16_ctx_pos.assign(total_n, -1);
        size_t o_idx = 0;
        int64_t macro_count = 0;
        for (Py_ssize_t b = 0; b < nb; ++b) {
            const auto& blk = blocks[b];
            const int64_t* bl = blk.lengths.ptr<int64_t>();
            const int64_t* bm = blk.menus.ptr<int64_t>();
            const int64_t* bmd = blk.mode.ptr<int64_t>();
            const uint8_t* bmac = blk.macro.ptr<uint8_t>();
            for (size_t i = 0; i < blk.n_owners; ++i, ++o_idx) {
                src_len[o_idx] = bl[i];
                src_menu[o_idx] = bm[i];
                src_mode_flat[o_idx] = bmd[i];
                src_macro_flat[o_idx] = bmac[i];
                src_len_off[o_idx + 1] = src_len_off[o_idx] + bl[i];
                src_menu_off[o_idx + 1] = src_menu_off[o_idx] + bm[i];
                if (want_s16 && bmac[i]) s16_ctx_pos[o_idx] = macro_count++;
            }
            const int64_t* bg = blk.groups.ptr<int64_t>();
            int64_t max_g = -1;
            for (size_t i = 0; i < blk.n_hist; ++i) {
                check(bg[i] >= 0, "Negative history group");
                if (bg[i] > max_g) max_g = bg[i];
            }
            const size_t n_grp_b = max_g >= 0 ? size_t(max_g + 1) : 0;
            const size_t start_g = src_group_sizes.size();
            src_group_sizes.resize(start_g + n_grp_b, 0);
            for (size_t i = 0; i < blk.n_hist; ++i) src_group_sizes[start_g + size_t(bg[i])]++;
        }
        std::vector<int64_t> hist_grp_off(src_group_sizes.size() + 1, 0);
        for (size_t g = 0; g < src_group_sizes.size(); ++g) {
            hist_grp_off[g + 1] = hist_grp_off[g] + src_group_sizes[g];
        }

        std::vector<int64_t> src_live_sh(st->n_live), src_hist_sh(st->n_hist),
            src_order_flat(st->n_board), src_act_sh(st->n_act), src_rt_sh(st->n_act),
            src_ref_sh(2 * st->n_act);
        std::vector<float> src_scale_flat(st->n_hist), src_bias_flat(st->n_act);
        {
            size_t lp_i = 0, hp_i = 0, op_i = 0, ap_i = 0;
            for (Py_ssize_t b = 0; b < nb; ++b) {
                const auto& blk = blocks[b];
                const int64_t rsh = rec_base[b], ash = act_base[b], osh = ord_base[b];
                const int64_t* bl = blk.live.ptr<int64_t>();
                const size_t nlv = blk.live.len<int64_t>();
                for (size_t i = 0; i < nlv; ++i) src_live_sh[lp_i + i] = bl[i] + rsh;
                lp_i += nlv;
                const int64_t* bh = blk.hist.ptr<int64_t>();
                for (size_t i = 0; i < blk.n_hist; ++i) src_hist_sh[hp_i + i] = bh[i] + rsh;
                if (blk.n_hist)
                    std::memcpy(src_scale_flat.data() + hp_i, blk.scale.ptr<float>(),
                                blk.n_hist * sizeof(float));
                hp_i += blk.n_hist;
                if (blk.n_board)
                    std::memcpy(src_order_flat.data() + op_i, blk.order.ptr<int64_t>(),
                                blk.n_board * sizeof(int64_t));
                op_i += blk.n_board;
                const int64_t* ba = blk.act.ptr<int64_t>();
                const int64_t* brt = blk.routes.ptr<int64_t>();
                const int64_t* brf = blk.refs.ptr<int64_t>();
                for (size_t i = 0; i < blk.n_act; ++i) {
                    src_act_sh[ap_i + i] = ba[i] + rsh;
                    src_rt_sh[ap_i + i] = brt[i] + ash;
                    const int64_t r0 = brf[2 * i], r1 = brf[2 * i + 1];
                    src_ref_sh[2 * (ap_i + i)] = r0 < 0 ? -1 : (r0 + osh);
                    src_ref_sh[2 * (ap_i + i) + 1] = r1 < 0 ? -1 : (r1 + osh);
                }
                if (blk.n_act)
                    std::memcpy(src_bias_flat.data() + ap_i, blk.bias.ptr<float>(),
                                blk.n_act * sizeof(float));
                ap_i += blk.n_act;
            }
        }

        std::vector<uint8_t> orig_cls(st->n_board, 0);
        for (size_t o = 0; o < total_n; ++o) {
            if (src_len[o] > 0) orig_cls[size_t(src_len_off[o])] = 1;
        }
        std::vector<int64_t> live_pos(st->n_board, -1), grp_pos(st->n_board, -1);
        int64_t lc = 0, pc = 0;
        for (size_t q = 0; q < st->n_board; ++q) {
            if (src_order_flat[q] < 0) grp_pos[q] = pc++;
            else if (!orig_cls[q]) live_pos[q] = lc++;
        }
        check(size_t(lc) == st->n_live && size_t(pc) == src_group_sizes.size(),
              "live/pool count mismatch");

        st->mode.resize(total_n);
        st->macro.resize(total_n);
        st->lengths.resize(total_n);
        st->menus.resize(total_n);
        st->len_off.assign(total_n + 1, 0);
        st->menu_off.assign(total_n + 1, 0);
        st->order.resize(st->n_board);
        st->live.resize(st->n_live);
        st->groups.resize(st->n_hist);
        st->hist.resize(st->n_hist);
        st->scale.resize(st->n_hist);
        st->act.resize(st->n_act);
        st->bias.resize(st->n_act);
        st->routes.resize(st->n_act);
        st->refs.resize(2 * st->n_act);

        std::vector<int64_t> s16_ctx, s16_act, s16_mac_off;
        if (want_s16) {
            s16_ctx.reserve(size_t(macro_count));
            s16_mac_off.assign(size_t(macro_count) + 1, 0);
            for (size_t o = 0; o < total_n; ++o) {
                if (src_macro_flat[o]) s16_mac_off[size_t(s16_ctx_pos[o]) + 1] = src_menu[o];
            }
            for (size_t i = 0; i < size_t(macro_count); ++i) s16_mac_off[i + 1] += s16_mac_off[i];
            s16_act.reserve(size_t(s16_mac_off[size_t(macro_count)]));
        }

        int64_t new_board = 0, new_menu = 0, new_live = 0, new_pool = 0, new_hist = 0;
        for (size_t i = 0; i < total_n; ++i) {
            const size_t orig = size_t(ids[i]);
            const int64_t blen = src_len[orig], mlen = src_menu[orig];
            st->mode[i] = src_mode_flat[orig];
            st->macro[i] = src_macro_flat[orig];
            st->lengths[i] = blen;
            st->menus[i] = mlen;
            st->len_off[i + 1] = new_board + blen;
            st->menu_off[i + 1] = new_menu + mlen;
            if (want_s16 && src_macro_flat[orig]) {
                const int64_t ci = s16_ctx_pos[orig];
                s16_ctx.push_back(ci);
                const int64_t ab = s16_mac_off[size_t(ci)];
                for (int64_t k = 0; k < mlen; ++k) s16_act.push_back(ab + k);
            }
            const int64_t sb = src_len_off[orig];
            const int64_t bdelta = sb - new_board;
            for (int64_t q = 0; q < blen; ++q) {
                const int64_t op = sb + q;
                if (q == 0) {
                    st->order[size_t(new_board + q)] = int64_t(i);
                } else if (src_order_flat[size_t(op)] < 0) {
                    const int64_t go = grp_pos[size_t(op)];
                    const int64_t p_idx = new_pool++;
                    st->order[size_t(new_board + q)] = -1 - p_idx;
                    const int64_t h0 = hist_grp_off[size_t(go)];
                    const int64_t hcnt = src_group_sizes[size_t(go)];
                    if (hcnt) {
                        std::memcpy(st->hist.data() + new_hist, src_hist_sh.data() + h0,
                                    size_t(hcnt) * sizeof(int64_t));
                        std::memcpy(st->scale.data() + new_hist, src_scale_flat.data() + h0,
                                    size_t(hcnt) * sizeof(float));
                        std::fill_n(st->groups.data() + new_hist, size_t(hcnt), p_idx);
                        new_hist += hcnt;
                    }
                } else {
                    st->order[size_t(new_board + q)] = int64_t(total_n) + new_live;
                    st->live[size_t(new_live++)] = src_live_sh[size_t(live_pos[size_t(op)])];
                }
            }
            new_board += blen;
            const int64_t sm = src_menu_off[orig];
            const int64_t mdelta = sm - new_menu;
            if (mlen) {
                std::memcpy(st->act.data() + new_menu, src_act_sh.data() + sm,
                            size_t(mlen) * sizeof(int64_t));
                std::memcpy(st->bias.data() + new_menu, src_bias_flat.data() + sm,
                            size_t(mlen) * sizeof(float));
                for (int64_t k = 0; k < mlen; ++k) {
                    const int64_t sa = sm + k, da = new_menu + k;
                    st->routes[size_t(da)] = src_rt_sh[size_t(sa)] - mdelta;
                    const int64_t r0 = src_ref_sh[2 * size_t(sa)];
                    const int64_t r1 = src_ref_sh[2 * size_t(sa) + 1];
                    st->refs[2 * size_t(da)] = r0 < 0 ? -1 : (r0 - bdelta);
                    st->refs[2 * size_t(da) + 1] = r1 < 0 ? -1 : (r1 - bdelta);
                }
                new_menu += mlen;
            }
        }

        // Pre-allocate generation-stamped scratch arrays once per group!
        st->active_stamp.assign(st->n_rec, 0u);
        st->local.assign(st->n_rec, 0);
        st->tag_stamp.assign(st->n_tags, 0u);
        st->tag_remap.assign(st->n_tags, -1);
        st->prior_stamp.assign(st->n_priors, 0u);
        st->prior_remap.assign(st->n_priors, -1);

        MergedState* raw_ptr = st.release();
        Ref cap(PyCapsule_New(raw_ptr, MERGED_CAPSULE_NAME, release_merged_capsule));
        if (!cap.x) {
            delete raw_ptr;
            throw PyErr{};
        }
        if (!want_s16) {
            Py_INCREF(Py_None);
            return PyTuple_Pack(2, cap.x, Py_None);
        }
        WritableBuf cb(s16_ctx.size() * sizeof(int64_t));
        if (cb.nbytes) std::memcpy(cb.data, s16_ctx.data(), cb.nbytes);
        WritableBuf ab(s16_act.size() * sizeof(int64_t));
        if (ab.nbytes) std::memcpy(ab.data, s16_act.data(), ab.nbytes);
        Ref pair(PyTuple_Pack(2, Ref(cb.release()).x, Ref(ab.release()).x));
        return PyTuple_Pack(2, cap.x, pair.x);
    });
}

// Gather any sequence of (start, end) owner ranges from a persistent MergedState handle
// into ONE validated PublicBatch (or 256B-aligned flat buffer). Zero GPU cat needed!
PyObject* handle_public_ranges(PyObject*, PyObject* args) {
    return guard([&]() -> PyObject* {
        PyObject* cap;
        PyObject* ranges_seq;
        Py_ssize_t n_layouts;
        PyObject* flat_obj = Py_None;
        if (!PyArg_ParseTuple(args, "OOn|O", &cap, &ranges_seq, &n_layouts, &flat_obj)) {
            return nullptr;
        }
        auto* st = static_cast<MergedState*>(PyCapsule_GetPointer(cap, MERGED_CAPSULE_NAME));
        if (!st) throw PyErr{};
        const Py_ssize_t n_ranges = seq_len(ranges_seq);
        check(n_ranges > 0, "Empty range list");
        check(n_layouts > 0, "Invalid layout count");

        struct Range {
            int64_t start, end;
        };
        std::vector<Range> ranges(static_cast<size_t>(n_ranges));
        int64_t total_n = 0;
        size_t total_board = 0, total_act = 0;
        for (Py_ssize_t ri = 0; ri < n_ranges; ++ri) {
            PyObject* rt = seq_item(ranges_seq, ri);
            const int64_t s = PyLong_AsLongLong(seq_item(rt, 0));
            const int64_t e = PyLong_AsLongLong(seq_item(rt, 1));
            if (PyErr_Occurred()) throw PyErr{};
            check(0 <= s && s < e && size_t(e) <= st->n_owners, "Invalid slice bounds");
            ranges[size_t(ri)] = {s, e};
            total_n += (e - s);
            total_board += size_t(st->len_off[size_t(e)] - st->len_off[size_t(s)]);
            total_act += size_t(st->menu_off[size_t(e)] - st->menu_off[size_t(s)]);
        }

        // First count live/pool/hist across ranges so order indices match exact [cls, live, pool].
        size_t cnt_live = 0, cnt_pool = 0, cnt_hist = 0;
        const int64_t all_own = int64_t(st->n_owners);
        for (const auto& rg : ranges) {
            const int64_t a = st->len_off[size_t(rg.start)], b = st->len_off[size_t(rg.end)];
            for (int64_t q = a; q < b; ++q) {
                const int64_t v = st->order[size_t(q)];
                if (v < 0) ++cnt_pool;
                else if (v >= all_own) ++cnt_live;
            }
        }

        st->order_out.resize(total_board);
        st->slice_live_src.clear();
        st->slice_live_src.reserve(cnt_live);
        st->hist_out.clear();
        st->grp_out.clear();
        st->scale_out.clear();
        st->act_out.resize(total_act);
        st->refs_out.resize(total_act * 2);
        st->score_src.resize(total_act);
        st->bias_out.resize(total_act);
        st->owner_out.resize(total_act);
        st->b_lens.resize(size_t(total_n));
        st->mem_lens.resize(size_t(total_n));
        st->m_lens.resize(size_t(total_n));
        st->mode_out.resize(size_t(total_n));
        st->macro_out.resize(size_t(total_n));
        st->routes0.clear();
        st->routes1.clear();
        st->act_routes0.clear();
        st->act_routes1.clear();
        std::vector<int64_t> hist_src;
        hist_src.reserve(cnt_pool * 4);

        const int64_t* grp_base = st->groups.data();
        const int64_t* end_g = grp_base + st->n_hist;
        int64_t n_cursor = 0, b_cursor = 0, a_cursor = 0, live_i = 0, pool_i = 0;
        for (const auto& rg : ranges) {
            const int64_t n_r = rg.end - rg.start;
            const int64_t a = st->len_off[size_t(rg.start)], b = st->len_off[size_t(rg.end)];
            const int64_t x = st->menu_off[size_t(rg.start)], y = st->menu_off[size_t(rg.end)];
            // Order + live + pools (per-range pool group mapping works for non-adjacent ranges!)
            int64_t first_pool = pool_i;
            for (int64_t q = a; q < b; ++q) {
                const int64_t v = st->order[size_t(q)];
                const size_t dst_q = size_t(b_cursor + (q - a));
                if (v < 0) {
                    const int64_t pid = -1 - v;
                    const size_t hl = size_t(std::lower_bound(grp_base, end_g, pid) - grp_base);
                    const size_t hr = size_t(std::lower_bound(grp_base + hl, end_g, pid + 1) - grp_base);
                    for (size_t h = hl; h < hr; ++h) {
                        hist_src.push_back(st->hist[h]);
                        st->grp_out.push_back(pool_i);
                        st->scale_out.push_back(st->scale[h]);
                    }
                    st->order_out[dst_q] = total_n + int64_t(cnt_live) + pool_i;
                    ++pool_i;
                } else if (v < all_own) {
                    st->order_out[dst_q] = (v - rg.start) + n_cursor;
                } else {
                    st->slice_live_src.push_back(st->live[size_t(v - all_own)]);
                    st->order_out[dst_q] = total_n + live_i++;
                }
            }
            (void)first_pool;
            // Owners
            for (int64_t k = 0; k < n_r; ++k) {
                const size_t src_o = size_t(rg.start + k);
                const size_t dst_o = size_t(n_cursor + k);
                const int64_t bl = st->lengths[src_o];
                const int64_t ml = st->menus[src_o];
                check(bl >= 1 && ml >= 0, "Invalid owner length");
                st->b_lens[dst_o] = bl;
                st->mem_lens[dst_o] = bl - 1;
                st->m_lens[dst_o] = ml;
                st->mode_out[dst_o] = st->mode[src_o];
                const uint8_t mac = st->macro[src_o];
                st->macro_out[dst_o] = mac;
                if (mac) st->routes1.push_back(int64_t(dst_o));
                else st->routes0.push_back(int64_t(dst_o));
            }
            // Actions
            const int64_t m_r = y - x;
            for (int64_t k = 0; k < m_r; ++k) {
                const size_t sa = size_t(x + k);
                const size_t da = size_t(a_cursor + k);
                st->act_out[da] = st->act[sa];
                st->bias_out[da] = st->bias[sa];
                st->score_src[da] = (st->routes[sa] - x) + a_cursor;
                const int64_t r0 = st->refs[2 * sa] - a;
                const int64_t r1 = st->refs[2 * sa + 1] - a;
                st->refs_out[2 * da] = r0 < -1 ? -1 : (r0 + b_cursor);
                st->refs_out[2 * da + 1] = r1 < -1 ? -1 : (r1 + b_cursor);
            }
            int64_t ow = a_cursor;
            for (int64_t k = 0; k < n_r; ++k) {
                const size_t dst_o = size_t(n_cursor + k);
                const int64_t ml = st->m_lens[dst_o];
                const bool mac = st->macro_out[dst_o] != 0;
                for (int64_t m = 0; m < ml; ++m, ++ow) {
                    st->owner_out[size_t(ow)] = int64_t(dst_o);
                    if (mac) st->act_routes1.push_back(ow);
                    else st->act_routes0.push_back(ow);
                }
            }
            n_cursor += n_r;
            b_cursor += (b - a);
            a_cursor += m_r;
        }
        cnt_hist = hist_src.size();

        // Generation-stamped O(slice) active marking + forest plan!
        st->next_stamp();
        const uint32_t cur_st = st->stamp;
        for (int64_t r : st->slice_live_src) {
            check(0 <= r && size_t(r) < st->n_rec, "Live record out of range");
            st->active_stamp[size_t(r)] = cur_st;
        }
        for (int64_t r : hist_src) {
            check(0 <= r && size_t(r) < st->n_rec, "History record out of range");
            st->active_stamp[size_t(r)] = cur_st;
        }
        for (int64_t r : st->act_out) {
            check(0 <= r && size_t(r) < st->n_rec, "Action record out of range");
            st->active_stamp[size_t(r)] = cur_st;
        }

        for (int lvl = 5; lvl >= 0; --lvl) {
            const auto& lv = st->levels[lvl];
            auto& s = st->sel[lvl];
            s.ids.clear();
            s.parents.clear();
            s.edges.clear();
            s.weights.clear();
            const size_t ne = lv.par.size();
            for (size_t e = 0; e < ne; ++e) {
                if (st->active_stamp[size_t(lv.par[e])] == cur_st) {
                    const int64_t ch = lv.ch[e];
                    st->active_stamp[size_t(ch)] = cur_st;
                    s.parents.push_back(lv.par[e]);
                    s.edges.push_back(ch);
                    s.weights.push_back(lv.w[e]);
                }
            }
            const size_t nr = lv.rec.size();
            for (size_t i = 0; i < nr; ++i) {
                const int64_t r = lv.rec[i];
                if (st->active_stamp[size_t(r)] == cur_st) {
                    st->local[size_t(r)] = int64_t(s.ids.size());
                    s.ids.push_back(r);
                }
            }
        }

        st->records.clear();
        for (int lvl = 0; lvl < 6; ++lvl) {
            st->records.insert(st->records.end(), st->sel[lvl].ids.begin(), st->sel[lvl].ids.end());
        }
        const size_t total_rec = st->records.size();

        int64_t start_off = 0;
        std::array<int64_t, 6> lvl_start{}, lvl_cnt{};
        for (int lvl = 0; lvl < 6; ++lvl) {
            auto& s = st->sel[lvl];
            lvl_start[lvl] = start_off;
            lvl_cnt[lvl] = int64_t(s.ids.size());
            s.lpar.resize(s.parents.size());
            s.ledg.resize(s.edges.size());
            for (size_t i = 0; i < s.parents.size(); ++i) {
                s.lpar[i] = st->local[size_t(s.parents[i])];
                s.ledg[i] = st->local[size_t(s.edges[i])];
            }
            s.conn.clear();
            s.conn_link.clear();
            for (size_t i = 0; i < s.ids.size(); ++i) {
                const int64_t lk = st->target_map[size_t(s.ids[i])];
                if (lk >= 0) {
                    s.conn.push_back(int64_t(i));
                    s.conn_link.push_back(st->local[size_t(lk)]);
                }
            }
            start_off += int64_t(s.ids.size());
        }
        const int64_t shift5 = int64_t(st->sel[2].ids.size());
        for (int64_t r : st->sel[5].ids) st->local[size_t(r)] += shift5;

        st->live_out.resize(cnt_live);
        for (size_t i = 0; i < cnt_live; ++i) st->live_out[i] = st->local[size_t(st->slice_live_src[i])];
        st->hist_out.resize(cnt_hist);
        for (size_t i = 0; i < cnt_hist; ++i) st->hist_out[i] = st->local[size_t(hist_src[i])];
        for (size_t i = 0; i < total_act; ++i) st->act_out[i] = st->local[size_t(st->act_out[i])];

        // Generation-stamped sorted unique tags (O(slice log slice) instead of O(n_tags)!)
        st->touched_tags.clear();
        for (int64_t r : st->records) {
            const int64_t t = st->tag_ids[size_t(r)];
            check(0 <= t && size_t(t) < st->n_tags, "tag_id out of range");
            if (st->tag_stamp[size_t(t)] != cur_st) {
                st->tag_stamp[size_t(t)] = cur_st;
                st->touched_tags.push_back(t);
            }
        }
        std::sort(st->touched_tags.begin(), st->touched_tags.end());
        for (size_t i = 0; i < st->touched_tags.size(); ++i) {
            st->tag_remap[size_t(st->touched_tags[i])] = int64_t(i);
        }
        st->tag_inv.resize(total_rec);
        for (size_t i = 0; i < total_rec; ++i) {
            st->tag_inv[i] = st->tag_remap[size_t(st->tag_ids[size_t(st->records[i])])];
        }
        const size_t tw = size_t(st->tag_width);
        st->out_tags.resize(st->touched_tags.size() * tw);
        for (size_t i = 0; i < st->touched_tags.size(); ++i) {
            if (tw) {
                std::memcpy(st->out_tags.data() + i * tw,
                            st->tags.data() + size_t(st->touched_tags[i]) * tw,
                            tw * sizeof(int64_t));
            }
        }

        // Generation-stamped sorted unique priors
        st->dst_out.clear();
        st->touched_priors.clear();
        for (size_t i = 0; i < total_rec; ++i) {
            const int64_t p = st->prior_ids[size_t(st->records[i])];
            if (p >= 0) {
                check(size_t(p) < st->n_priors, "prior_id out of range");
                st->dst_out.push_back(int64_t(i));
                if (st->prior_stamp[size_t(p)] != cur_st) {
                    st->prior_stamp[size_t(p)] = cur_st;
                    st->touched_priors.push_back(p);
                }
            }
        }
        std::sort(st->touched_priors.begin(), st->touched_priors.end());
        for (size_t i = 0; i < st->touched_priors.size(); ++i) {
            st->prior_remap[size_t(st->touched_priors[i])] = int64_t(i);
        }
        st->prior_inv.resize(st->dst_out.size());
        for (size_t i = 0; i < st->dst_out.size(); ++i) {
            st->prior_inv[i] = st->prior_remap[size_t(st->prior_ids[size_t(st->records[size_t(st->dst_out[i])])])];
        }
        st->out_priors.resize(st->touched_priors.size() * 128);
        for (size_t i = 0; i < st->touched_priors.size(); ++i) {
            std::memcpy(st->out_priors.data() + i * 128,
                        st->priors.data() + size_t(st->touched_priors[i]) * 128,
                        128 * sizeof(float));
        }

        // CSR + inline Bounds.check
        st->csr_off.resize(total_rec + 1);
        st->csr_lay.resize(total_rec);
        st->csr_flg.resize(total_rec);
        st->csr_off[0] = 0;
        int64_t nnz = 0;
        for (size_t i = 0; i < total_rec; ++i) {
            const size_t r = size_t(st->records[i]);
            const uint16_t lid = st->layouts[r];
            check(lid < n_layouts, "invalid public CSR layout_id");
            st->csr_lay[i] = lid;
            st->csr_flg[i] = st->flags[r];
            const int32_t cnt = st->offsets[r + 1] - st->offsets[r];
            check(cnt >= 0 && cnt <= 40, "invalid public CSR row width");
            nnz += cnt;
            check(nnz <= std::numeric_limits<int32_t>::max(), "CSR nnz exceeds int32");
            st->csr_off[i + 1] = int32_t(nnz);
        }
        st->csr_ord.resize(size_t(nnz));
        st->csr_val.resize(size_t(nnz));
        st->csr_rows.resize(size_t(nnz));
        int32_t pos = 0;
        for (size_t i = 0; i < total_rec; ++i) {
            const size_t r = size_t(st->records[i]);
            const int32_t s = st->offsets[r], cnt = st->offsets[r + 1] - s;
            if (cnt) {
                for (int32_t k = 0; k < cnt; ++k) {
                    const uint8_t j = st->ordinals[size_t(s + k)];
                    check(j < 40, "invalid public CSR ordinal");
                    st->csr_ord[size_t(pos + k)] = j;
                }
                std::memcpy(st->csr_val.data() + pos, st->values.data() + s,
                            size_t(cnt) * sizeof(float));
                std::fill_n(st->csr_rows.data() + pos, size_t(cnt), int32_t(i));
                pos += cnt;
            }
        }

        // Spans
        auto build_span = [&](const std::vector<int64_t>& lens, MergedState::SpanBuf& sp) {
            sp.offsets.resize(lens.size() + 1);
            sp.offsets[0] = 0;
            int64_t tot = 0, mx = 0;
            for (size_t i = 0; i < lens.size(); ++i) {
                tot += lens[i];
                sp.offsets[i + 1] = int32_t(tot);
                if (lens[i] > mx) mx = lens[i];
            }
            sp.max_len = mx;
            sp.total = tot;
            sp.valid.assign(lens.size() * size_t(mx), 0);
            sp.slots.resize(size_t(tot));
            size_t sc = 0;
            for (size_t i = 0; i < lens.size(); ++i) {
                const int64_t v = lens[i];
                const size_t rb = i * size_t(mx);
                if (v > 0) std::memset(sp.valid.data() + rb, 1, size_t(v));
                for (int64_t j = 0; j < v; ++j) sp.slots[sc++] = int64_t(rb) + j;
            }
        };
        build_span(st->b_lens, st->board_sp);
        build_span(st->m_lens, st->menu_sp);
        build_span(st->mem_lens, st->mem_sp);
        check(st->mem_sp.total + total_n == st->board_sp.total, "invalid board/memory expansion");
        check(size_t(st->menu_sp.total) == total_act, "menu total mismatch");

        // non_cls
        st->non_cls.resize(size_t(st->mem_sp.total));
        size_t nc = 0;
        for (int64_t i = 0; i < total_n; ++i) {
            const int64_t ml = st->mem_lens[size_t(i)];
            for (int64_t k = 0; k < ml; ++k, ++nc) st->non_cls[nc] = int64_t(nc) + i + 1;
        }

        if (flat_obj != Py_None) {
            Py_buffer fb{};
            if (PyObject_GetBuffer(flat_obj, &fb, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
                throw PyErr{};
            }
            struct Rel {
                Py_buffer* b;
                ~Rel() { PyBuffer_Release(b); }
            } rel{&fb};
            FlatPacker pk(reinterpret_cast<uint8_t*>(fb.buf), size_t(fb.len));
            pk.emit(st->csr_off.data(), st->csr_off.size(), DT_I32, Py_ssize_t(st->csr_off.size()));
            pk.emit(st->csr_lay.data(), st->csr_lay.size(), DT_U16, Py_ssize_t(st->csr_lay.size()));
            pk.emit(st->csr_flg.data(), st->csr_flg.size(), DT_U8, Py_ssize_t(st->csr_flg.size()));
            pk.emit(st->csr_ord.data(), st->csr_ord.size(), DT_U8, Py_ssize_t(st->csr_ord.size()));
            pk.emit(st->csr_val.data(), st->csr_val.size(), DT_F32, Py_ssize_t(st->csr_val.size()));
            pk.emit(st->csr_rows.data(), st->csr_rows.size(), DT_I32, Py_ssize_t(st->csr_rows.size()));
            pk.emit(st->out_tags.data(), st->out_tags.size(), DT_I64,
                    Py_ssize_t(st->touched_tags.size()), Py_ssize_t(tw));
            pk.emit(st->out_priors.data(), st->out_priors.size(), DT_F32,
                    Py_ssize_t(st->touched_priors.size()), 128);
            pk.emit(st->dst_out.data(), st->dst_out.size(), DT_I64, Py_ssize_t(st->dst_out.size()));
            pk.emit(st->prior_inv.data(), st->prior_inv.size(), DT_I64, Py_ssize_t(st->prior_inv.size()));
            for (int lvl = 0; lvl < 6; ++lvl) {
                const auto& s = st->sel[lvl];
                pk.emit(s.lpar.data(), s.lpar.size(), DT_I64, Py_ssize_t(s.lpar.size()));
                pk.emit(s.weights.data(), s.weights.size(), DT_F32, Py_ssize_t(s.weights.size()));
                pk.emit(s.conn.data(), s.conn.size(), DT_I64, Py_ssize_t(s.conn.size()));
                pk.emit(s.conn_link.data(), s.conn_link.size(), DT_I64, Py_ssize_t(s.conn_link.size()));
                pk.emit(s.ledg.data(), s.ledg.size(), DT_I64, Py_ssize_t(s.ledg.size()));
            }
            for (const auto* sp : {&st->board_sp, &st->menu_sp, &st->mem_sp}) {
                pk.emit(sp->offsets.data(), sp->offsets.size(), DT_I32, Py_ssize_t(sp->offsets.size()));
                pk.emit(sp->slots.data(), sp->slots.size(), DT_I64, Py_ssize_t(sp->slots.size()));
                pk.emit(sp->valid.data(), sp->valid.size(), DT_BOOL, Py_ssize_t(total_n),
                        Py_ssize_t(sp->max_len));
            }
            pk.emit(st->live_out.data(), st->live_out.size(), DT_I64, Py_ssize_t(st->live_out.size()));
            pk.emit(st->hist_out.data(), st->hist_out.size(), DT_I64, Py_ssize_t(st->hist_out.size()));
            pk.emit(st->grp_out.data(), st->grp_out.size(), DT_I64, Py_ssize_t(st->grp_out.size()));
            pk.emit(st->scale_out.data(), st->scale_out.size(), DT_F32, Py_ssize_t(st->scale_out.size()));
            pk.emit(st->order_out.data(), st->order_out.size(), DT_I64, Py_ssize_t(st->order_out.size()));
            pk.emit(st->act_out.data(), st->act_out.size(), DT_I64, Py_ssize_t(st->act_out.size()));
            pk.emit(st->owner_out.data(), st->owner_out.size(), DT_I64, Py_ssize_t(st->owner_out.size()));
            pk.emit(st->refs_out.data(), st->refs_out.size(), DT_I64, Py_ssize_t(total_act), 2);
            pk.emit(st->bias_out.data(), st->bias_out.size(), DT_F32, Py_ssize_t(st->bias_out.size()));
            pk.emit(st->mode_out.data(), st->mode_out.size(), DT_I64, Py_ssize_t(st->mode_out.size()));
            pk.emit(st->macro_out.data(), st->macro_out.size(), DT_BOOL, Py_ssize_t(st->macro_out.size()));
            pk.emit(st->act_routes0.data(), st->act_routes0.size(), DT_I64, Py_ssize_t(st->act_routes0.size()));
            pk.emit(st->act_routes1.data(), st->act_routes1.size(), DT_I64, Py_ssize_t(st->act_routes1.size()));
            pk.emit(st->routes0.data(), st->routes0.size(), DT_I64, Py_ssize_t(st->routes0.size()));
            pk.emit(st->routes1.data(), st->routes1.size(), DT_I64, Py_ssize_t(st->routes1.size()));
            pk.emit(st->tag_inv.data(), st->tag_inv.size(), DT_I64, Py_ssize_t(st->tag_inv.size()));
            pk.emit(st->score_src.data(), st->score_src.size(), DT_I64, Py_ssize_t(st->score_src.size()));
            pk.emit(st->non_cls.data(), st->non_cls.size(), DT_I64, Py_ssize_t(st->non_cls.size()));

            Ref lvl_meta(PyTuple_New(6));
            for (int lvl = 0; lvl < 6; ++lvl) {
                PyTuple_SET_ITEM(lvl_meta.x, lvl,
                                 Py_BuildValue("(nn)", Py_ssize_t(lvl_start[lvl]),
                                               Py_ssize_t(lvl_cnt[lvl])));
            }
            Ref span_totals(PyTuple_Pack(3,
                Ref(PyLong_FromLongLong(st->board_sp.total)).x,
                Ref(PyLong_FromLongLong(st->menu_sp.total)).x,
                Ref(PyLong_FromLongLong(st->mem_sp.total)).x));
            return Py_BuildValue("(nOOO)", Py_ssize_t(pk.cursor), pk.meta,
                                 lvl_meta.x, span_totals.x);
        }

        auto vec_ba = [](const auto& v) -> PyObject* {
            const size_t nbytes = v.size() * sizeof(v[0]);
            WritableBuf wb(nbytes);
            if (nbytes) std::memcpy(wb.data, v.data(), nbytes);
            return wb.release();
        };
        auto span_tup = [&](const MergedState::SpanBuf& sp) -> PyObject* {
            return Py_BuildValue("(OOOnn)",
                                 Ref(vec_ba(sp.offsets)).x,
                                 Ref(vec_ba(sp.slots)).x,
                                 Ref(vec_ba(sp.valid)).x,
                                 Py_ssize_t(sp.max_len),
                                 Py_ssize_t(sp.total));
        };
        Ref plans_tup(PyTuple_New(6));
        for (int lvl = 0; lvl < 6; ++lvl) {
            const auto& s = st->sel[lvl];
            PyTuple_SET_ITEM(plans_tup.x, lvl,
                             Py_BuildValue("(nnOOOOO)",
                                           Py_ssize_t(lvl_start[lvl]),
                                           Py_ssize_t(lvl_cnt[lvl]),
                                           Ref(vec_ba(s.lpar)).x,
                                           Ref(vec_ba(s.weights)).x,
                                           Ref(vec_ba(s.conn)).x,
                                           Ref(vec_ba(s.conn_link)).x,
                                           Ref(vec_ba(s.ledg)).x));
        }
        Ref sparse_tup(PyTuple_Pack(6,
            Ref(vec_ba(st->csr_off)).x, Ref(vec_ba(st->csr_lay)).x, Ref(vec_ba(st->csr_flg)).x,
            Ref(vec_ba(st->csr_ord)).x, Ref(vec_ba(st->csr_val)).x, Ref(vec_ba(st->csr_rows)).x));
        Ref out(PyTuple_New(25));
        PyTuple_SET_ITEM(out.x, 0, sparse_tup.release());
        PyTuple_SET_ITEM(out.x, 1, vec_ba(st->out_tags));
        PyTuple_SET_ITEM(out.x, 2, PyLong_FromSsize_t(Py_ssize_t(tw)));
        PyTuple_SET_ITEM(out.x, 3, vec_ba(st->out_priors));
        PyTuple_SET_ITEM(out.x, 4, vec_ba(st->dst_out));
        PyTuple_SET_ITEM(out.x, 5, vec_ba(st->prior_inv));
        PyTuple_SET_ITEM(out.x, 6, plans_tup.release());
        PyTuple_SET_ITEM(out.x, 7, span_tup(st->board_sp));
        PyTuple_SET_ITEM(out.x, 8, span_tup(st->menu_sp));
        PyTuple_SET_ITEM(out.x, 9, span_tup(st->mem_sp));
        PyTuple_SET_ITEM(out.x, 10, vec_ba(st->live_out));
        PyTuple_SET_ITEM(out.x, 11, vec_ba(st->hist_out));
        PyTuple_SET_ITEM(out.x, 12, vec_ba(st->grp_out));
        PyTuple_SET_ITEM(out.x, 13, vec_ba(st->scale_out));
        PyTuple_SET_ITEM(out.x, 14, vec_ba(st->order_out));
        PyTuple_SET_ITEM(out.x, 15, vec_ba(st->act_out));
        PyTuple_SET_ITEM(out.x, 16, vec_ba(st->owner_out));
        PyTuple_SET_ITEM(out.x, 17, vec_ba(st->refs_out));
        PyTuple_SET_ITEM(out.x, 18, vec_ba(st->bias_out));
        PyTuple_SET_ITEM(out.x, 19, vec_ba(st->mode_out));
        PyTuple_SET_ITEM(out.x, 20, vec_ba(st->macro_out));
        PyTuple_SET_ITEM(out.x, 21, PyTuple_Pack(2, Ref(vec_ba(st->act_routes0)).x, Ref(vec_ba(st->act_routes1)).x));
        PyTuple_SET_ITEM(out.x, 22, PyTuple_Pack(2, Ref(vec_ba(st->routes0)).x, Ref(vec_ba(st->routes1)).x));
        PyTuple_SET_ITEM(out.x, 23, PyTuple_Pack(3, Ref(vec_ba(st->tag_inv)).x, Ref(vec_ba(st->score_src)).x, Ref(vec_ba(st->non_cls)).x));
        PyTuple_SET_ITEM(out.x, 24, PyLong_FromLongLong(total_n));
        return out.release();
    });
}

static PyMethodDef methods[] = {
    {"merge_blocks", merge_blocks, METH_VARARGS,
     "Single-pass C++20 merge of ForestBlocks with O(N) permutation check and optional S16 maps."},
    {"public_slice", public_slice, METH_VARARGS,
     "Fused owner slice, forest_plan, Spans, routes, inline Bounds check, and optional flat pack."},
    {"create_merged_handle", create_merged_handle, METH_VARARGS,
     "Create a persistent C++ MergedState capsule with reusable generation-stamped scratch buffers."},
    {"handle_public_ranges", handle_public_ranges, METH_VARARGS,
     "Gather arbitrary (start, end) ranges from a MergedState capsule into one validated PublicBatch or flat buffer."},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_learner_perf_merge",
    "Isolated learner merge and fused public slice native accelerator.",
    -1,
    methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__learner_perf_merge() {
    return PyModule_Create(&module_def);
}
