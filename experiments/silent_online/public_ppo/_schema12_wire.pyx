# cython: language_level=3
"""Accelerated common path for schema12_features._record, preserving sketch order."""
from libc.string cimport memset
from cpython.bytes cimport PyBytes_FromStringAndSize
import math
import schema10_features as base
import schema11_features as previous
import schema12_features as wire

cdef int fields = wire.WIRE_FIELDS, offset = previous.SKETCH_OFFSET, bins = base.SKETCH
cdef dict axes = dict(previous.FIELD_INDEX), extra = {k: i+previous.FIELDS for k,i in wire._EXTRA_INDEX.items()}
cdef dict roles = dict(wire.ROLE_IDS)
cdef object omit = previous.SKETCH_OMIT, code = base.code, transform = base.transform, models = previous.MODEL_IDS
cdef object model_id = base.model_id
DEF CAPACITY = 512
if (bins <= 0 or offset < 1 or min(min(axes.values()), min(extra.values())) < 1
        or fields > CAPACITY or max(max(axes.values()), max(extra.values()), offset+bins-1) >= fields):
    raise ValueError("Unexpected Schema 12 wire layout")

cdef void sketch(double* values, str path, object value) except *:
    cdef unsigned long sig
    cdef double x
    cdef dict data
    if isinstance(value, dict):
        data = value
        for key, child in data.items():
            if key not in omit:
                sketch(values, path + "/" + key, child)
    elif isinstance(value, (tuple,list)):
        for child in value:
            sketch(values, path + "/*", child)
    elif value is not None:
        if isinstance(value, (int,float)):
            sig = code(path + "=#")
            x = transform(value)
        else:
            sig = code(path + "=" + str(value))
            x = 1.0
        values[offset + sig % bins] += x if sig & 256 else -x

def pack(str role not None, dict payload not None, event_odds=None):
    cdef double values[CAPACITY]
    cdef float packed[CAPACITY+1]
    cdef int i
    cdef str key
    # Keep corrections and aliases on the authoritative Python path.
    if (event_odds is not None or "_schema12_overrides" in payload or "second_boss_id" in payload
        or (role == "enemy" and "target_index" in payload) or role not in roles):
        return wire._record_python(role, payload, event_odds)
    # Accumulate in double and round to float only once, like struct.pack.
    memset(values, 0, fields*sizeof(double))
    values[0] = math.log1p(payload.get("count",0))
    for key, value in payload.items():
        i = extra.get(key,-1)
        if i >= 0:
            if isinstance(value,(int,float)):
                values[i] = transform(value)
            if key != "skills":
                continue
        elif key == "schema12_final_boss_cleared" or key.startswith("_schema12_"):
            continue
        i = axes.get(key,-1)
        if i >= 0 and isinstance(value,(int,float)):
            values[i] = transform(value)
        elif key not in omit and key != "count" and (key != "id" or value not in models):
            sketch(values,key,value)
    (<unsigned short*>packed)[0] = roles[role]
    (<unsigned short*>packed)[1] = model_id(payload)
    for i in range(fields):
        packed[i+1] = <float>values[i]
    return PyBytes_FromStringAndSize(<char*>packed, (fields+1)*4)
