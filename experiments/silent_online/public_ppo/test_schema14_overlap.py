"""Use the published actor and the same independent NumPy outputs on both paths."""
from contextlib import closing
import os
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def actor_and_menus():
    if "S14_TEST_DLL" not in os.environ:
        pytest.skip("Optional native actor")
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    from schema14_packed import Encoder
    from schema14_tensor import build_vocab
    from test_schema14_native import examples
    vocab = build_vocab(examples())
    actor = NativeActor(os.environ["S14_TEST_DLL"],
                        PublicTrunk(len(vocab), width=256, heads=4, layers=4, ffn=512),
                        PublicPolicy(256))
    enc = Encoder(vocab)
    return actor, [SimpleNamespace(batch=enc(*pair), forced=None) for pair in examples()]


def scorer(actor):
    from schema14_workers import overlap_extension
    try:
        ext = overlap_extension()
    except FileNotFoundError:
        pytest.skip("Optional compiled overlap")
    return ext.Scorer(actor)


def test_score_order_and_lifetime(actor_and_menus):
    actor, menus = actor_and_menus
    expected = [actor.forward(m.batch)["logits"] for m in menus]
    with closing(scorer(actor)) as q:
        previous = None
        for i in range(129):
            menu = menus[i % 2]
            token = q.start(actor, menu)
            if previous is not None:
                got, = q.finish([previous])
                assert got.tobytes() == expected[(i-1) % 2].tobytes()
            previous = (i, menu, token)
        # Close with an active job and a live token.
    assert token.tobytes() == expected[0].tobytes()
    q.close()
    with pytest.raises(RuntimeError):
        q.start(actor, menu)


def test_score_rejects_bad_extents_and_indices(actor_and_menus):
    actor, menus = actor_and_menus
    batch = menus[0].batch
    with closing(scorer(actor)) as q:
        for key in ("public_weights", "action_weights", "valid", "refs", "history_age"):
            bad = dict(batch)
            bad[key] = bad[key][:0]
            with pytest.raises(ValueError):
                q.start(actor, SimpleNamespace(batch=bad, forced=None))
        bad = dict(batch, refs=batch["refs"].copy())
        bad["refs"][0,0] = 1000000
        menu = SimpleNamespace(batch=bad, forced=None)
        token = q.start(actor, menu)
        with pytest.raises(ValueError):
            q.finish([(0, menu, token)])


def test_detached_host_rows_with_compiled_cache(monkeypatch):
    import schema14_env
    from schema14_workers import overlap_extension
    import test_schema14_env as fixtures
    try:
        cache = overlap_extension()._RowCache
    except FileNotFoundError:
        pytest.skip("Optional compiled row cache")
    monkeypatch.setattr(schema14_env, "_RowCache", cache)
    fixtures.test_pile_template_stays_detached_and_keeps_canonical_key()
    fixtures.test_pile_cache_bound_to_current_host_rows()
    fixtures.test_row_cache_relic_deck_history_parity_and_mutation_safety()
