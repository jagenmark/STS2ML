# cython: language_level=3
"""One background call to the existing checked actor, with no Python on the scoring thread."""
import ctypes
import threading

import numpy as np
from cpython.pythread cimport (PyThread_type_lock, PyThread_allocate_lock, PyThread_free_lock,
                              PyThread_acquire_lock, PyThread_release_lock, WAIT_LOCK)
from libc.stdint cimport int64_t, uintptr_t


ctypedef int (*Single)(const int*, const void*, const void*, const int64_t*, const float*,
                       const unsigned char*, const int64_t*, const int64_t*, const float*,
                       const int64_t*, float*, float*, size_t) noexcept nogil


cdef struct Job:
    Single call
    const void* trunk
    const void* policy
    int dims[11]
    const int64_t* public
    const float* public_weights
    const unsigned char* valid
    const int64_t* age
    const int64_t* action
    const float* action_weights
    const int64_t* refs
    float* logits
    float* work
    size_t capacity
    int result
    PyThread_type_lock ready
    PyThread_type_lock done


cdef void score(Job* j) noexcept nogil:
    while True:
        PyThread_acquire_lock(j.ready, WAIT_LOCK)
        if j.call == NULL:
            return
        j.result = j.call(j.dims, j.trunk, j.policy, j.public, j.public_weights, j.valid,
                          j.age, j.action, j.action_weights, j.refs, j.logits, j.work, j.capacity)
        PyThread_release_lock(j.done)


cdef class Scorer:
    """Single producer. Keep the panel, batch, output and workspace alive until completion."""
    cdef Job job
    cdef object actor, thread, data, output, scratch
    cdef bint active, closed

    def __init__(self, actor):
        from schema14_native import NativeActor, PANEL_ABIS
        if (type(actor) is not NativeActor or actor.config != (256, 4, 4, 512)
                or actor._dll.schema14_abi_version() not in PANEL_ABIS
                or actor._trunk is None or actor._policy is None):
            raise ValueError("Expected a complete FP32 public actor")
        self.actor = actor
        self.job.call = <Single><uintptr_t>ctypes.cast(actor._dll.schema14_single, ctypes.c_void_p).value
        self.job.trunk = <const void*><uintptr_t>ctypes.addressof(actor._trunk.ptr)
        self.job.policy = <const void*><uintptr_t>ctypes.addressof(actor._policy.ptr)
        for i in range(4):
            self.job.dims[i] = actor.config[i]
        self.job.dims[8] = actor.vocab
        self.job.ready = PyThread_allocate_lock()
        self.job.done = PyThread_allocate_lock()
        if not self.job.ready or not self.job.done:
            raise MemoryError("Cannot create score events")
        PyThread_acquire_lock(self.job.ready, WAIT_LOCK)
        PyThread_acquire_lock(self.job.done, WAIT_LOCK)
        self.thread = threading.Thread(target=self._run, name="s14-fp32")
        self.thread.start()

    def _run(self):
        with nogil:
            score(&self.job)

    cdef void wait(self) except *:
        if self.active:
            with nogil:
                PyThread_acquire_lock(self.job.done, WAIT_LOCK)
            self.active = False
            self.data = self.output = None
            if not self.job.result:
                raise ValueError("Invalid or nonfinite encoded menu")

    def start(self, actor, menu):
        if self.closed or actor is not self.actor or actor._trunk is None or actor._policy is None:
            raise RuntimeError("Incompatible or expired publication")
        if menu.forced is not None:
            return None
        data = menu.batch
        cdef const int64_t[:, :, ::1] pub = data["public_ids"]
        cdef const float[:, :, ::1] weights = data["public_weights"]
        cdef const int64_t[:, ::1] ages = data["history_age"]
        cdef const int64_t[:, ::1] acts = data["action_ids"]
        cdef const float[:, ::1] coeff = data["action_weights"]
        cdef const int64_t[:, ::1] refs = data["refs"]
        if data["valid"].dtype != np.bool_ or data["macro"].dtype != np.bool_:
            raise ValueError("Invalid public flags")
        cdef const unsigned char[:, ::1] valid = data["valid"].view(np.uint8)
        cdef Py_ssize_t t = pub.shape[1], f = pub.shape[2], n = acts.shape[0], a = acts.shape[1]
        if (pub.shape[0] != 1 or not 1 <= t <= 65535 or min(f, n, a) < 1 or max(f, n, a) >= 2147483648
                or weights.shape[0] != 1 or weights.shape[1] != t or weights.shape[2] != f
                or valid.shape[0] != 1 or valid.shape[1] != t or ages.shape[0] != 1 or ages.shape[1] != t
                or coeff.shape[0] != n or coeff.shape[1] != a or refs.shape[0] != n or refs.shape[1] != 2
                or data["macro"].shape != (1,)):
            raise ValueError("Invalid public menu layout")
        cdef Py_ssize_t size = 256 + n*1024 + (t+1)*1088 + max(n, t+1)*512
        self.wait()
        if self.scratch is None or self.scratch.size < size:
            raw = np.empty((1 << (int(size)-1).bit_length())+15, dtype=np.float32)
            self.scratch = raw[(-raw.ctypes.data % 64)//4:]
        self.data = data
        self.output = np.empty(n, dtype=np.float32)
        cdef float[::1] out = self.output
        cdef float[::1] scratch = self.scratch
        cdef Job *j = &self.job
        j.dims[4], j.dims[5], j.dims[6], j.dims[7] = <int>t, <int>f, <int>n, <int>a
        j.dims[9] = int(data["macro"][0])
        j.dims[10] = int(data["mode"][0])
        j.public, j.public_weights = &pub[0,0,0], &weights[0,0,0]
        j.valid, j.age = &valid[0,0], &ages[0,0]
        j.action, j.action_weights = &acts[0,0], &coeff[0,0]
        j.refs, j.logits = &refs[0,0], &out[0]
        j.work, j.capacity = &scratch[0], scratch.shape[0]
        self.active = True
        PyThread_release_lock(j.ready)
        return self.output

    def finish(self, menus):
        if self.closed:
            raise RuntimeError("Expired score queue")
        results = []
        for _, menu, output in menus:
            if output is not None and output is self.output:
                self.wait()
            results.append(menu.forced if output is None else output)
        return results

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.wait()
            finally:
                self.job.call = NULL
                PyThread_release_lock(self.job.ready)
                self.thread.join()
                self.actor = self.scratch = self.thread = None

    def __dealloc__(self):
        if self.job.ready:
            PyThread_free_lock(self.job.ready)
        if self.job.done:
            PyThread_free_lock(self.job.done)
