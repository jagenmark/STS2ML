"""Check reproducibility of paired milestone statistics."""

import hashlib
import random

import numpy as np
import pytest

import schema15_eval_milestone as ev


def test_block1_draws_exact_stream_and_cache():
    rng = random.Random(17664)
    expected = bytes(rng.randrange(192) for _ in range(20000 * 192))
    fast = ev._block1_mt_draws(random.Random(17664))
    assert fast is not None and fast.tobytes() == expected
    draws = ev._block1_draws()
    assert draws.shape == (20000, 192) and draws.dtype == np.uint8
    assert draws.tobytes() == expected
    assert not draws.flags.writeable
    assert ev._block1_draws() is draws


@pytest.mark.parametrize("version, position", [(4, 624), (3, 623)])
def test_block1_falls_back_on_unknown_state_or_changed_stream(monkeypatch, version, position):
    _, state, _ = random.Random(17664).getstate()
    # Alter only the exported state. The original randrange stream stays intact.
    monkeypatch.setattr(random.Random, "getstate", lambda self: (version, (*state[:-1], position), None))
    assert ev._block1_mt_draws(random.Random(17664)) is None
    draws = ev._block1_draws.__wrapped__()
    assert hashlib.sha256(draws).hexdigest() == ev._BLOCK1_SHA256
    assert not draws.flags.writeable


def test_block1_bootstrap_matches_reference():
    rng = random.Random(17664)
    diffs = [(i % 5 < 3) - (i % 7 < 2) for i in range(192)]
    reference = sorted(
        100.0 * sum(diffs[rng.randrange(192)] for _ in range(192)) / 192
        for _ in range(20000)
    )
    a = [d > 0 for d in diffs]
    b = [d < 0 for d in diffs]
    result = ev.paired_stats(a, b)
    assert result["ci95"] == [reference[500], reference[19500]]
    assert ev.paired_stats(a, a)["ci95"] == [0, 0]
    assert ev.paired_stats(a, b) == result
    assert ev.paired_stats([False] * 192, [True] * 192)["ci95"] == [-100, -100]
    assert ev.paired_stats([True], [False])["ci95"] == [100, 100]
