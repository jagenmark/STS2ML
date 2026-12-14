# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Fast nogil Cython index packer for Schema 14 GPU microbatch slicing."""
import numpy as np
from libc.stdint cimport int32_t, int64_t, uint8_t


def slice_indices(
    const int64_t[::1] idx,
    const int64_t[::1] rec_starts,
    const int32_t[::1] rec_counts,
    const int32_t[::1] base_cnt,
    const int32_t[::1] cmd_cnt,
    const int32_t[::1] enm_cnt,
    const int32_t[::1] short_size,
    const int64_t[::1] act_starts,
    const int32_t[::1] act_counts,
    const uint8_t[::1] macro,
    const int32_t[::1] term_counts,
    const int32_t[::1] act_term_counts,
):
    cdef Py_ssize_t b = idx.shape[0]
    cdef Py_ssize_t i, j, row
    cdef int64_t m_raw = 0, m_terms = 0, n_act = 0, m_act_terms = 0, m_live = 0
    cdef int64_t total_short_no_cls = 0, num_groups = 0, n_row_c = 0, n_row_m = 0
    cdef int64_t n_cand_c = 0, n_cand_m = 0
    cdef int32_t max_short = 0, max_ac = 0
    cdef int32_t rc, bc, cc, ec, ss, ac

    cdef Py_ssize_t rows = rec_counts.shape[0]
    if (b < 1 or rec_starts.shape[0] != rows or base_cnt.shape[0] != rows
            or cmd_cnt.shape[0] != rows or enm_cnt.shape[0] != rows
            or short_size.shape[0] != rows or act_starts.shape[0] != rows
            or act_counts.shape[0] != rows or macro.shape[0] != rows
            or term_counts.shape[0] != rows or act_term_counts.shape[0] != rows):
        raise ValueError("Inconsistent generation metadata")
    with nogil:
        for i in range(b):
            row = idx[i]
            if row < 0 or row >= rows:
                raise ValueError("Invalid generation index")
            rc = rec_counts[row]
            bc = base_cnt[row]
            cc = cmd_cnt[row]
            ec = enm_cnt[row]
            ss = short_size[row]
            ac = act_counts[row]
            if (bc < 1 or cc < 0 or ec < 0 or rc > 65535 or ac < 1
                    or rc != <int64_t>bc + cc + ec or ss != bc + (cc > 0) + (ec > 0)
                    or term_counts[row] < rc or act_term_counts[row] < ac
                    or rec_starts[row] < 0 or act_starts[row] < 0):
                raise ValueError("Invalid generation counts")
            m_raw += rc
            m_terms += term_counts[row]
            n_act += ac
            m_act_terms += act_term_counts[row]
            m_live += bc
            total_short_no_cls += ss
            if ss > max_short:
                max_short = ss
            if ac > max_ac:
                max_ac = ac
            if cc > 0:
                num_groups += 1
            if ec > 0:
                num_groups += 1
            if macro[row]:
                n_row_m += 1
                n_cand_m += ac
            else:
                n_row_c += 1
                n_cand_c += ac

    cdef int64_t m_hist = m_raw - m_live
    cdef int64_t total_short = total_short_no_cls + b
    cdef bint use_qslot = (max_ac * b <= 8 * n_act)
    cdef int64_t qslot_len = n_act if use_qslot else 0
    cdef int64_t pos_len = b * max_ac

    # Layout in one contiguous int64 array:
    # 0: idx (b)
    # 1: row_combat (n_row_c)
    # 2: row_macro (n_row_m)
    # 3: cand_combat (n_cand_c)
    # 4: cand_macro (n_cand_m)
    # 5: board_offsets (b + 1)
    # 6: rec_idx (m_raw)
    # 7: live_src (m_live)
    # 8: live_dst (m_live)
    # 9: history_src (m_hist)
    # 10: history_group (m_hist)
    # 11: history_dst (num_groups)
    # 12: non_cls_slots (total_short_no_cls)
    # 13: kv_slot (total_short_no_cls)
    # 14: owner (n_act)
    # 15: act_idx (n_act)
    # 16: positions (pos_len)
    # 17: query_slot (qslot_len)
    lens = [
        b, n_row_c, n_row_m, n_cand_c, n_cand_m,
        b + 1, m_raw, m_live, m_live,
        m_hist, m_hist, num_groups,
        total_short_no_cls, total_short_no_cls,
        n_act, n_act, pos_len, qslot_len,
    ]
    cdef int64_t total_buf = 0
    for ln in lens:
        total_buf += ln

    out_arr = np.empty(total_buf, dtype=np.int64)
    cdef int64_t[::1] out = out_arr

    cdef int64_t o_idx = 0
    cdef int64_t o_rc = o_idx + b
    cdef int64_t o_rm = o_rc + n_row_c
    cdef int64_t o_cc = o_rm + n_row_m
    cdef int64_t o_cm = o_cc + n_cand_c
    cdef int64_t o_bo = o_cm + n_cand_m
    cdef int64_t o_ri = o_bo + (b + 1)
    cdef int64_t o_ls = o_ri + m_raw
    cdef int64_t o_ld = o_ls + m_live
    cdef int64_t o_hs = o_ld + m_live
    cdef int64_t o_hg = o_hs + m_hist
    cdef int64_t o_hd = o_hg + m_hist
    cdef int64_t o_nc = o_hd + num_groups
    cdef int64_t o_kv = o_nc + total_short_no_cls
    cdef int64_t o_ow = o_kv + total_short_no_cls
    cdef int64_t o_ai = o_ow + n_act
    cdef int64_t o_po = o_ai + n_act
    cdef int64_t o_qs = o_po + pos_len

    cdef int64_t p_rc = 0, p_rm = 0, p_cc = 0, p_cm = 0
    cdef int64_t p_ri = 0, p_lv = 0, p_hi = 0, p_gr = 0
    cdef int64_t p_nc = 0, p_ac = 0
    cdef int64_t cls_pos = 0, rs, ast, raw_base
    cdef uint8_t is_mac

    with nogil:
        out[o_bo] = 0
        for i in range(b):
            row = idx[i]
            out[o_idx + i] = row
            rc = rec_counts[row]
            bc = base_cnt[row]
            cc = cmd_cnt[row]
            ec = enm_cnt[row]
            ss = short_size[row]
            ac = act_counts[row]
            rs = rec_starts[row]
            ast = act_starts[row]
            is_mac = macro[row]

            if is_mac:
                out[o_rm + p_rm] = i
                p_rm += 1
            else:
                out[o_rc + p_rc] = i
                p_rc += 1

            raw_base = p_ri
            for j in range(rc):
                out[o_ri + p_ri] = rs + j
                p_ri += 1

            for j in range(bc):
                out[o_ls + p_lv] = raw_base + j
                out[o_ld + p_lv] = cls_pos + 1 + j
                p_lv += 1

            if cc > 0:
                out[o_hd + p_gr] = cls_pos + 1 + bc
                for j in range(cc):
                    out[o_hs + p_hi] = raw_base + bc + j
                    out[o_hg + p_hi] = p_gr
                    p_hi += 1
                p_gr += 1

            if ec > 0:
                out[o_hd + p_gr] = cls_pos + 1 + bc + (1 if cc > 0 else 0)
                for j in range(ec):
                    out[o_hs + p_hi] = raw_base + bc + cc + j
                    out[o_hg + p_hi] = p_gr
                    p_hi += 1
                p_gr += 1

            for j in range(ss):
                out[o_nc + p_nc] = cls_pos + 1 + j
                out[o_kv + p_nc] = i * max_short + j
                p_nc += 1

            for j in range(ac):
                out[o_ow + p_ac] = i
                out[o_ai + p_ac] = ast + j
                if is_mac:
                    out[o_cm + p_cm] = p_ac
                    p_cm += 1
                else:
                    out[o_cc + p_cc] = p_ac
                    p_cc += 1
                if use_qslot:
                    out[o_qs + p_ac] = i * max_ac + j
                out[o_po + i * max_ac + j] = p_ac
                p_ac += 1
            for j in range(ac, max_ac):
                out[o_po + i * max_ac + j] = n_act

            cls_pos += ss + 1
            out[o_bo + i + 1] = cls_pos

    return (
        out_arr, lens,
        int(m_raw), int(m_terms), int(n_act), int(m_act_terms),
        int(m_hist), int(max_short), int(max_ac), int(total_short),
    )
