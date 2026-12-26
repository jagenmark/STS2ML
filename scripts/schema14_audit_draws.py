"""Verified bootstrap indices for the fixed 192-seed Schema 14 audits."""
from hashlib import sha256
import random


# SHA-256 of 10,000 consecutive Random(28832).choices(range(192), k=192)
# rows, packed as little-endian int16 in row order.
DRAW_SHA256 = "d09bd4eec6cca5c4ef933dd8bc459388e4d89117a6617cc9a6a0b9a62d43b5e8"


def fixed_draws(np):
    """Return fresh, writable indices or None to use the original Python sampler."""
    try:
        # Both generators draw 53-bit uniforms from MT19937. Their integer
        # seeding differs, so transfer the initialized state and position.
        state = random.Random(28832).getstate()[1]
        rng = np.random.RandomState(0)
        rng.set_state(("MT19937", np.array(state[:-1], dtype=np.uint32), state[-1], 0, 0.0))
        indices = np.empty((10000, 192), dtype=np.int16)
        for start in range(0, len(indices), 512):
            block = indices[start:start + 512]
            samples = rng.random_sample(block.shape)
            samples *= 192
            block[:] = samples
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError, RuntimeError):
        return None
    return indices if sha256(indices).hexdigest() == DRAW_SHA256 else None
