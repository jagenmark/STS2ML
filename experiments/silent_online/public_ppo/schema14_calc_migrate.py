"""Offline EVENT-06 + AUX-02 to ARCH-16 checkpoint conversion. No publication or host startup."""
from dataclasses import asdict
from functools import partial

from schema14_calc import vocabulary
from schema14_event_bundle import SIGNATURE
from schema14_events import vocabulary as baseline
from schema14_main import CALC_MANIFEST, EVENT_MANIFEST, checkpoint_plan
from schema14_mode_migrate import identity, verify
from schema14_pipeline import Plan, Shape, _factory
from schema14_sequence_migrate import _extend, _streams
from schema14_training import ScratchTraining, _vocab_digest
from schema14_value import value_spec


def change(state):
    """Convert a CPU checkpoint in memory. Unchanged tensors are borrowed read-only."""
    c, t = state["contract"], state["training"]
    old, info = baseline()
    if (identity(c) != EVENT_MANIFEST or t["manifest"] != EVENT_MANIFEST
            or t["seed"] != c["seed"] or t["stage"] != 2 or t["value_head"] != value_spec()
            or t["plan"] != asdict(checkpoint_plan(Plan(**c["plan"]), EVENT_MANIFEST, t["version"]))
            or c["runtime"]["public"] != info or c["vocab"] != old or t["vocab"] != old
            or t["vocab_digest"] != _vocab_digest(EVENT_MANIFEST, old)
            or "aux234" not in t):
        raise ValueError("Expected complete event + AUX-02 source")
    new, meta = vocabulary()
    target = dict(c, vocab=new, runtime=dict(c["runtime"], public=meta, sequence_bundle=SIGNATURE))
    if identity(target) != CALC_MANIFEST or not old.items() <= new.items() or len(new) <= len(old):
        raise ValueError("Unexpected calc contract")
    result = _extend(t, c, len(new), aux234=True)
    result.update(manifest=CALC_MANIFEST, vocab=new, vocab_digest=_vocab_digest(CALC_MANIFEST, new),
                  streams=_streams(t, c, CALC_MANIFEST, new, source_menu="event"))
    # Validate the full controller, counters, optimizer and shadows on CPU.
    factory = partial(_factory, new, len(c["private_vocab"]), Shape(), mode_emb=True, hl_gauss=True)
    run = ScratchTraining.resume(factory, result, manifest=CALC_MANIFEST, aux234=True)
    verify(result, run.checkpoint())
    return dict(contract=target, training=result)
