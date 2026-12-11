"""Small per-thread caches for pure functions of public observation fields."""

import marshal
import types
from functools import wraps
from threading import local


def reuse_public(function):
    """Cache immutable results only. Keep the full ordered, typed key, never unmarshal."""
    thread = local()

    @wraps(function)
    def cached(value, **options):
        if not hasattr(thread, "items"):
            thread.items = {}
        items = thread.items
        key = marshal.dumps((value, options), 2)
        if key not in items:
            result = function(value, **options)
            if len(items) >= 512:
                items.clear()
            items[key] = result
            return result
        return items[key]

    return cached


def with_session_globals(fn, **overrides):
    """Adapt pinned Python functions without changing their module globals."""
    clone = types.FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__, fn.__defaults__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone
