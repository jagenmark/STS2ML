"""Batch independent reverse recurrences for Schema 15 packed targets."""

import numpy as np
from schema14_credit import split_advantages as _reference


def split_advantages(rewards, values, next_values, terminal, cuts, combat, next_combat,
                     macro_values, next_macro_values, **parameters):
    """Keep the shared implementation for overrides and non-packed inputs."""
    args = (rewards, values, next_values, terminal, cuts, combat, next_combat,
            macro_values, next_macro_values)
    floats = (rewards, values, next_values, macro_values, next_macro_values)
    flags = (terminal, cuts, combat, next_combat)
    if (
        parameters
        or any(type(a) is not np.ndarray or a.ndim != 1 or a.shape != rewards.shape for a in args)
        or len(rewards) < 4096
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in floats)
        or any(a.dtype != np.bool_ for a in flags)
        or not cuts[-1]
        or (terminal & ~cuts).any()
        or ((next_combat[:-1] != combat[1:]) & ~cuts[:-1]).any()
    ):
        return _reference(*args, **parameters)

    # A trajectory can start in combat. Every macro decision starts a new
    # interval, including consecutive macros with no intervening combat.
    macro = np.flatnonzero(~combat)
    boundaries = ~combat
    boundaries[0] = True
    boundaries[1:] |= cuts[:-1]
    start = np.flatnonzero(boundaries)
    stop = np.r_[start[1:], len(rewards)]
    has_macro = ~combat[start]
    lengths = stop - start - has_macro
    ends = np.searchsorted(macro, np.flatnonzero(cuts), side="right")
    counts = np.diff(ends, prepend=0)
    # Avoid scanning many inactive intervals for one unusually long trace.
    if max(lengths.max(), counts.max()) > min(len(rewards) // 32, 2048):
        return _reference(*args)

    last = stop - 1
    bootstrap = np.where(terminal[last], 0, next_macro_values[last])
    before_macro = ~cuts[last]
    bootstrap[before_macro] = macro_values[stop[before_macro]]

    # Gamma is one. Preserve the reference's float32 operation order, even
    # for the first addition to a zero trace and for the reward accumulator.
    decay = np.float32(0.95)
    advantage = np.zeros_like(rewards)
    remaining = np.zeros_like(rewards)
    trace = np.zeros(len(start), np.float32)
    accumulated = np.zeros_like(trace)
    successor = np.where(terminal, 0, np.where(next_combat, next_values, next_macro_values))
    # Avoid evaluating unused combat arithmetic on macro rows.
    delta = np.add(rewards, successor, out=successor, where=combat)
    np.subtract(delta, values, out=delta, where=combat)
    for distance in range(lengths.max()):
        k = np.flatnonzero(lengths > distance)
        t = stop[k] - 1 - distance
        trace[k] = delta[t] + decay * trace[k]
        advantage[t] = trace[k]
        accumulated[k] += rewards[t]
        remaining[t] = accumulated[k] + bootstrap[k]

    # Macro traces cross combat intervals but reset at every trajectory cut.
    delta = rewards[macro] + accumulated[has_macro] + bootstrap[has_macro] - values[macro]
    trace = np.zeros(len(ends), np.float32)
    for distance in range(counts.max()):
        k = np.flatnonzero(counts > distance)
        i = ends[k] - 1 - distance
        trace[k] = delta[i] + decay * trace[k]
        advantage[macro[i]] = trace[k]
    return advantage, remaining
