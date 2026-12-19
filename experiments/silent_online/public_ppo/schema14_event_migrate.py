"""Offline curse + AUX-02 checkpoint conversion. No publication or host startup."""
from dataclasses import asdict
from functools import partial

from schema14_events import vocabulary
from schema14_event_bundle import SIGNATURE
from schema14_main import EVENT_MANIFEST, CURSE_MANIFEST, checkpoint_plan
from schema14_mode_migrate import identity, verify
from schema14_pipeline import Plan, Shape, _factory
from schema14_sequence_migrate import _extend, _streams
from schema14_curses import vocabulary as baseline
from schema14_training import ScratchTraining, _vocab_digest
from schema14_value import value_spec


def change(state):
    """Convert a CPU checkpoint in memory. Unchanged tensors are borrowed read-only."""
    c, t = state["contract"], state["training"]
    old, info = baseline()
    if (identity(c) != CURSE_MANIFEST or t["manifest"] != CURSE_MANIFEST
            or t["seed"] != c["seed"] or t["stage"] != 2 or t["value_head"] != value_spec()
            or t["plan"] != asdict(checkpoint_plan(Plan(**c["plan"]), CURSE_MANIFEST, t["version"]))
            or c["runtime"]["public"] != info or c["vocab"] != old or t["vocab"] != old
            or t["vocab_digest"] != _vocab_digest(CURSE_MANIFEST, old)
            or "aux234" not in t):
        raise ValueError("Expected complete curse + AUX-02 source")
    new, meta = vocabulary()
    target = dict(c, vocab=new, runtime=dict(c["runtime"], public=meta, sequence_bundle=SIGNATURE))
    if identity(target) != EVENT_MANIFEST or not old.items() <= new.items() or len(new) <= len(old):
        raise ValueError("Unexpected event contract")
    result = _extend(t, c, len(new), aux234=True)
    result.update(manifest=EVENT_MANIFEST, vocab=new, vocab_digest=_vocab_digest(EVENT_MANIFEST, new),
                  streams=_streams(t, c, EVENT_MANIFEST, new, source_menu="curse"))
    from schema14_collect import _digest
    for stream in result["streams"].values():
        stream.pop("sha256")
        stream.update(event_start=t["version"], event_visit=None)
        stream["sha256"] = _digest(stream)
    # Validate the full controller, counters, optimizer and shadows on CPU.
    factory = partial(_factory, new, len(c["private_vocab"]), Shape(), mode_emb=True, hl_gauss=True)
    run = ScratchTraining.resume(factory, result, manifest=EVENT_MANIFEST, aux234=True)
    verify(result, run.checkpoint())
    return dict(contract=target, training=result)
