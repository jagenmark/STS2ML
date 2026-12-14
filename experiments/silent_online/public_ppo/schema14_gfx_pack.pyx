# cython: language_level=3
"""Batch only public inputs, without creating any Torch objects in a worker."""
import numpy as np
from libc.math cimport isfinite, sqrt
from libc.stdint cimport int32_t, int64_t, uintptr_t, uint64_t


class OutsideTile(ValueError):
    """A legal menu needs the full native path on this worker."""


cdef union Word:
    int32_t bits
    float value


cdef Py_ssize_t put_terms(int32_t[::1] wire, Py_ssize_t pos, int vocab,
                          const int64_t[:, ::1] index, const float[:, ::1] weight):
    cdef Py_ssize_t i, j, count, start
    cdef int64_t k
    cdef Word x
    if weight.shape[0] != index.shape[0] or weight.shape[1] != index.shape[1]:
        raise ValueError("Unaligned public weights")
    for i in range(index.shape[0]):
        if pos >= wire.shape[0]:
            raise OutsideTile("Outside worker packet capacity")
        start = pos
        pos += 1
        count = 0
        for j in range(index.shape[1]):
            k, x.value = index[i, j], weight[i, j]
            if k < 0 or k >= vocab or not isfinite(x.value) or (k == 0 and x.value != 0.0):
                raise ValueError("Invalid public feature")
            if k:
                if pos + 2 > wire.shape[0]:
                    raise OutsideTile("Outside worker packet capacity")
                wire[pos], wire[pos+1] = <int32_t>k, x.bits
                pos += 2
                count += 1
        if not count:
            raise ValueError("Empty public row")
        wire[start] = count
    return pos


def pack(list batches, int vocab, int32_t[::1] wire):
    """Emit bounded sparse rows, age groups, menu boundaries and ordered refs."""
    cdef const int64_t[::1] age
    cdef const int64_t[:, ::1] ref
    cdef const int64_t[:, ::1] public, action
    cdef Py_ssize_t t, n, b, cmd, en, i, j, s, pos = 6, terms, before
    cdef int64_t x
    if not 1 <= len(batches) <= 24 or wire.shape[0] < pos:
        raise ValueError("Expected 1 to 24 nonempty menus")
    wire[0] = len(batches)
    for i in range(1, 6):
        wire[i] = 0
    for batch in batches:
        age, ref = batch["history_age"][0], batch["refs"]
        public, action = batch["public_ids"][0], batch["action_ids"]
        t, n = public.shape[0], action.shape[0]
        if (not 0 < t <= 65535 or not 0 < n or age.shape[0] != t
                or ref.shape[0] != n or ref.shape[1] != 2 or batch["macro"].shape != (1,)
                or batch["public_ids"].shape[0] != 1):
            raise ValueError("Bad public menu")
        b = cmd = en = 0
        for i in range(t):
            x = age[i]
            if x == 0 and i == b:
                b += 1
            elif 0 < x <= 65535 and en == 0:
                cmd += 1
            elif -65535 <= x < 0:
                en += 1
            else:
                raise ValueError("Bad public history order")
        if not b:
            raise ValueError("Missing current turn records")
        s = 1 + b + (cmd > 0) + (en > 0)
        if s > 512 or n > 4096 or pos + 5 + cmd + en + 2*n > wire.shape[0]:
            raise OutsideTile("Outside public inference tile")
        wire[pos], wire[pos+1], wire[pos+2] = b, cmd, en
        wire[pos+3], wire[pos+4] = n, int(batch["macro"][0])
        pos += 5
        for i in range(b, t):
            wire[pos] = <int32_t>age[i]
            pos += 1
        for i in range(n):
            for j in range(2):
                x = ref[i, j]
                if x < -1 or x >= b:
                    raise ValueError("Bad menu reference")
                wire[pos] = <int32_t>x
                pos += 1
        before = pos
        pos = put_terms(wire, pos, vocab, public, batch["public_weights"][0])
        pos = put_terms(wire, pos, vocab, action, batch["action_weights"])
        terms = (pos - before - t - n) // 2
        wire[1] += b
        wire[2] += cmd + en
        wire[3] += n
        wire[4] += s
        wire[5] += terms
    return pos


def assemble(list packets, int vocab, int32_t[::1] dest):
    """Validate all spans on CPU before one asynchronous device copy."""
    cdef const int32_t[::1] wire
    cdef Py_ssize_t m=0, b=0, h=0, a=0, s=0, terms=0
    cdef Py_ssize_t bi=0, hi=0, ai=0, si=0, fi=0, mi=0
    cdef Py_ssize_t i, j, k, row, r, pos, group, span, z, p, num
    cdef int64_t nb, nc, ne, na, ns, nh, n, q, ref, age
    cdef Word x
    if not 1 <= len(packets) <= 24:
        raise ValueError("Bad packet count")
    for wire in packets:
        if wire.shape[0] < 6 or not 1 <= wire[0] <= 24:
            raise ValueError("Invalid public packet")
        for i in range(1, 6):
            if wire[i] < 0 or wire[i] > wire.shape[0]:
                raise ValueError("Invalid packet size")
        m += wire[0]
        b += wire[1]
        h += wire[2]
        a += wire[3]
        s += wire[4]
        terms += wire[5]
    cdef Py_ssize_t live=0, self_att=2*s, cross=4*s, refs=cross+2*a
    cdef Py_ssize_t scale=refs+3*a, spans=scale+h, ids=spans+2*(b+h+a)
    cdef Py_ssize_t weights=ids+terms, used=weights+terms
    if m > 24 or used > dest.shape[0]:
        raise OutsideTile("Outside batch capacity")
    menus, groups = [], []
    for wire in packets:
        pos = 6
        p = ai
        num = wire[0]
        for _ in range(num):
            nb, nc, ne, na, q = wire[pos], wire[pos+1], wire[pos+2], wire[pos+3], wire[pos+4]
            pos += 5
            nh = nc + ne
            ns = nb + 1 + (nc > 0) + (ne > 0)
            if (min(nb, na) <= 0 or min(nc, ne) < 0 or q < 0 or q > 1 or ns > 512
                    or bi+nb > b or hi+nh > h or ai+na > a or si+ns > s):
                raise ValueError("Bad menu counts")
            menus.append((si, ai, na, bool(q)))
            for i in range(ns):
                j = 2*(si+i)
                dest[self_att+j], dest[self_att+j+1] = si, ns
                if i == 0:
                    dest[live+j], dest[live+j+1] = -1, 0
                elif i <= nb:
                    dest[live+j], dest[live+j+1] = bi+i-1, 0
                elif i == nb+1 and nc:
                    dest[live+j], dest[live+j+1] = hi, nc
                else:
                    dest[live+j], dest[live+j+1] = hi+nc, ne
            for i in range(nh):
                age = wire[pos]
                pos += 1
                if not ((i < nc and 1 <= age <= 65535) or (i >= nc and -65535 <= age <= -1)):
                    raise ValueError("Invalid history group")
                n = nc if i < nc else ne
                x.value = <float>(1.0 / sqrt(<double>abs(age)*n))
                dest[scale+hi+i] = x.bits
            for i in range(ai, ai+na):
                dest[cross+2*i], dest[cross+2*i+1] = si+1, ns-1
                for j in range(2):
                    ref = wire[pos]
                    pos += 1
                    if ref < -1 or ref >= nb:
                        raise ValueError("Invalid action reference")
                    dest[refs+3*i+j] = -1 if ref < 0 else si+ref+1
                dest[refs+3*i+2] = si
            for i in range(nb+nh+na):
                if i < nb:
                    row = bi+i
                elif i < nb+nh:
                    row = b+hi+i-nb
                else:
                    row = b+h+ai+i-nb-nh
                n = wire[pos]
                pos += 1
                if n < 1 or fi+n > terms:
                    raise ValueError("Invalid term count")
                dest[spans+2*row], dest[spans+2*row+1] = fi, fi+n
                for j in range(n):
                    k, x.bits = wire[pos], wire[pos+1]
                    pos += 2
                    if not 0 < k < vocab or not isfinite(x.value):
                        raise ValueError("Invalid public term")
                    dest[ids+fi], dest[weights+fi] = k, x.bits
                    fi += 1
            bi += nb
            hi += nh
            ai += na
            si += ns
            mi += 1
        if pos != wire.shape[0] or ai-p != wire[3]:
            raise ValueError("Damaged worker request")
        groups.append(ai-p)
    if (mi,bi,hi,ai,si,fi) != (m,b,h,a,s,terms):
        raise ValueError("Bad aggregate feature counts")
    return ((b,h,a,s), (live,self_att,cross,refs,scale,spans,ids,weights), used, menus, groups)


# The batch is owned by the single collecting thread. Submit every command in
# order, with only one GIL release, even when the learner is dispatching too.
ctypedef int (*Launch)(void*, unsigned int, unsigned int, unsigned int, unsigned int,
                      unsigned int, unsigned int, unsigned int, void*, void**, void**) noexcept nogil


cdef struct Command:
    void *function
    unsigned int gx
    unsigned int gy
    unsigned int threads
    uint64_t values[8]
    void *params[8]


cdef class Commands:
    cdef Command calls[64]
    cdef int count
    cdef Launch launch
    cdef void *stream

    def __init__(self, function, uintptr_t stream):
        import ctypes
        self.launch = <Launch><uintptr_t>ctypes.cast(function, ctypes.c_void_p).value
        self.stream = <void*>stream
        if self.launch == NULL or self.stream == NULL:
            raise ValueError("A private stream and HIP module launcher are required")

    def clear(self):
        self.count = 0

    def append(self, uintptr_t function, unsigned int gx, unsigned int gy,
               unsigned int threads, tuple args):
        cdef int i
        if (not function or not gx or not gy or not 1 <= threads <= 1024
                or not 1 <= len(args) <= 8 or self.count >= 64):
            raise ValueError("Invalid HIP command")
        cdef Command *op = &self.calls[self.count]
        op.function = <void*>function
        op.gx, op.gy, op.threads = gx, gy, threads
        for i in range(len(args)):
            op.values[i] = args[i]
            op.params[i] = <void*>&op.values[i]
        self.count += 1

    def submit(self):
        cdef int i, status = 0
        cdef Command *op
        if not self.count:
            raise ValueError("Empty HIP sequence")
        with nogil:
            for i in range(self.count):
                op = &self.calls[i]
                status = self.launch(op.function, op.gx, op.gy, 1, op.threads, 1, 1, 0,
                                     self.stream, op.params, NULL)
                if status:
                    break
        self.count = 0
        return status
