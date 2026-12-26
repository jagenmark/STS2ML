"""Schema 15 CPU reference. Only model.py requires PyTorch."""

from . import manifest
from .manifest import manifest_hash

manifest.EXECUTION_FILES += (
    "route_odds.h",
    "route_odds.py",
    "combat_projection.h",
    "combat_projection.py",
    "deck_cache.h",
    "packed_forest.py",
    "memo_records.h",
    "stream_forest.h",
    "stream_forest.py",
    "block_transfer.py",
    "mix.py",
)

__all__ = ["manifest_hash"]
