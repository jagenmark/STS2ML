"""Scope accelerated dataclass and sparse operations to one projection."""

from contextvars import ContextVar
from dataclasses import replace as reference_replace
from functools import wraps

current = ContextVar("schema15_fast_rows", default=None)


def scoped(fn):
    @wraps(fn)
    def project(*args, **kwargs):
        cache = kwargs.get("cache")
        fast = cache if getattr(cache, "native", None) else None
        token = current.set(fast)
        try:
            return fn(*args, **kwargs)
        finally:
            current.reset(token)

    return project


def replace(row, **changes):
    fast = current.get()
    if fast is not None and (names := fast.constructors.get(type(row))) is not None:
        return fast.native.updated(row, names, changes)
    return reference_replace(row, **changes)
