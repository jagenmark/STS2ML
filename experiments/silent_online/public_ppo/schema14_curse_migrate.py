"""Offline ARCH-15 + AUX-02 checkpoint conversion. No publication or host startup."""
from dataclasses import asdict
from functools import partial

from schema14_curses import vocabulary
from schema14_main import SEQUENCE_MANIFEST, checkpoint_plan
from schema14_mode_migrate import identity, verify
from schema14_pipeline import Plan, Shape, _factory
from schema14_sequence_migrate import _extend, _streams
from schema14_sequencing import vocabulary as baseline
from schema14_training import ScratchTraining, _vocab_digest
from schema14_value import value_spec


CURSE_MANIFEST = "884064b488a1b8eb4bb60f3a9ffaef3147a8821135e15b121d6ac93459a65e0c"


def change(state):
    """Convert a CPU checkpoint in memory. Unchanged tensors are borrowed read-only."""
    c, t = state["contract"], state["training"]
    old, info = baseline()
    if (identity(c) != SEQUENCE_MANIFEST or t["manifest"] != SEQUENCE_MANIFEST
            or t["seed"] != c["seed"] or t["stage"] != 2 or t["value_head"] != value_spec()
            or t["plan"] != asdict(checkpoint_plan(Plan(**c["plan"]), SEQUENCE_MANIFEST, t["version"]))
            or c["runtime"]["public"] != info or c["vocab"] != old or t["vocab"] != old
            or t["vocab_digest"] != _vocab_digest(SEQUENCE_MANIFEST, old)
            or "aux234" not in t):
        raise ValueError("Expected complete ARCH-15 + AUX-02 source")
    new, meta = vocabulary()
    target = dict(c, vocab=new, runtime=dict(c["runtime"], public=meta))
    if identity(target) != CURSE_MANIFEST or not old.items() <= new.items() or len(new) != 25827:
        raise ValueError("Unexpected curse contract")
    result = _extend(t, c, len(new), aux234=True)
    result.update(manifest=CURSE_MANIFEST, vocab=new, vocab_digest=_vocab_digest(CURSE_MANIFEST, new),
                  streams=_streams(t, c, CURSE_MANIFEST, new, source_menu="arch15"))
    # Validate the full controller, counters, optimizer and shadows on CPU.
    factory = partial(_factory, new, len(c["private_vocab"]), Shape(), mode_emb=True, hl_gauss=True)
    run = ScratchTraining.resume(factory, result, manifest=CURSE_MANIFEST, aux234=True)
    verify(result, run.checkpoint())
    return dict(contract=target, training=result)
