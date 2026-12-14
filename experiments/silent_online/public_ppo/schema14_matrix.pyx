# Appended to the unchanged public projection when building a private CPU actor.
# Keep Python's reference encoder and its exact cached (id, FP32 source) tuples.
import numpy as np


def matrix(list records, record):
    cdef list rows = []
    cdef list terms
    cdef Py_ssize_t i, j, width = 0
    for row in records:
        terms = record(tuple(row.items()))
        rows.append(terms)
        if len(terms) > width:
            width = len(terms)
    ids = np.zeros((len(rows), width), dtype=np.int64)
    weights = np.zeros((len(rows), width), dtype=np.float32)
    cdef long long[:, ::1] index = ids
    cdef float[:, ::1] coefficient = weights
    cdef tuple term
    for i in range(len(rows)):
        terms = rows[i]
        for j in range(len(terms)):
            term = terms[j]
            index[i, j] = term[0]
            coefficient[i, j] = term[1]
    return ids, weights
