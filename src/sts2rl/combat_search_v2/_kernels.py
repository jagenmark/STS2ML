"""Use the optional native kernels when built for this Python ABI."""

import os
from importlib import import_module


def _load(name):
    compiled = f"{__package__}.{name}_cy"
    if os.environ.get("STS2RL_PYTHON_KERNELS") != "1":
        try:
            return import_module(compiled)
        except ModuleNotFoundError as exc:
            if exc.name != compiled:
                raise
    return import_module(f"{__package__}.{name}")


_state = _load("_state_kernels")
_features = _load("_feature_kernels")
with_queue = _state.with_queue
with_state = _state.with_state
draw_role_counts = _features.draw_role_counts
pile_role_counts = _features.pile_role_counts
retained_role_counts = _features.retained_role_counts
