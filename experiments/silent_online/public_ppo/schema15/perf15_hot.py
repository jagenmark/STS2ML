"""PERF-15, private CPU replay of warm key paths and repeated native validation."""

from collections import Counter
import json
from unittest.mock import patch

from . import route_replay as panel
from .accelerated import FastRows, REFERENCES, SPECS, VOCAB
from .perf15_cache import Probe


def measure(passes=12):
    """Keep replay and timed side caches independent. Never skip a validation."""
    cases = []
    items = []
    staged = panel.Staged.accelerated
    projectors = FastRows.projectors

    def capture(decision, cache):
        value = staged(decision, cache)
        if isinstance(cache, panel.Checked) and len(decision.menu) > 1:
            cases.append((cache.location[0], decision, tuple(a.tobytes() for a in value.arrays)))
        return value

    def record(cache, refs):
        get, pile = projectors(cache, refs)

        def one(raw, role, *args, **kwargs):
            result = get(raw, role, *args, **kwargs)
            if role in ("potion", "relic"):
                items.append((role, raw, refs, result))
            return result

        def many(cards, role, refs):
            result = pile(cards, role, refs)
            items.append((role, cards, refs, result))
            return result

        return one, many

    with (
        patch.object(panel.Checked, "projectors", record),
        patch.object(panel.Staged, "accelerated", capture),
    ):
        replay = panel.replay(False)
    if len(cases) != 366 or not items:
        raise ValueError("Incomplete actor or card replay")

    # Use actual FastRows closures for full hit cost. Separately time exact key
    # reconstruction and require the key to retrieve the original object.
    meter = Probe()
    counts = Counter()

    def key(encode, raw, role, addresses):
        if role not in ("potion", "relic"):
            return "pile", role, addresses, encode(raw)
        if "index" in raw:
            raw = raw.copy()
            del raw["index"]
        targets = (
            addresses
            if raw.get("damage_by_target") or (raw.get("sequence") or {}).get("target_plays")
            else ()
        )
        return "card", role, None, targets, encode(raw)

    for epoch in range(passes + 1):
        call = meter.timed if epoch else lambda label, function, *args: function(*args)
        cache = FastRows(panel._codec().json.encode)
        for role, raw, refs, result in items:
            get, pile = cache.projectors(refs)
            target = get if role in ("potion", "relic") else pile
            cache.records.clear()
            address = key(cache.encode, raw, role, cache.addresses)
            cache.records[address] = result
            # One populated record isolates a hot hit, with no miss branch.
            if call("hit." + role, target, raw, role, refs) is not result:
                raise ValueError("Failed to reproduce a hot hit")
            if call("key." + role, key, cache.encode, raw, role, cache.addresses) != address:
                raise ValueError("Key changed")
            call("encode." + role, cache.encode, raw)
            if not epoch:
                counts[role] += 1
        previous = None
        for lane, d, expected in cases:
            if lane != previous:
                cache = FastRows(panel._codec().json.encode)
                previous = lane
            cache.validate(d)
            # Alternate whether this is preceded by one or two validations.
            args = d, REFERENCES, len(VOCAB)
            native = cache.native
            if epoch % 2:
                call("repeat", native.validate, *args, cache.payloads)
            actual = call("stage", native.prepare_actor, *args, SPECS, cache.payloads)
            nodes, csr, ids, frozen, links, _, _ = actual
            if (nodes, *csr, ids, frozen, links) != expected[:-1]:
                raise ValueError("Differential CSR or stage mismatch")
    stats = meter.report()
    for entry in stats["times"].values():
        entry["cpu_us"] = entry["cpu_ns"] / entry["calls"] / 1000
    return dict(
        passes=passes,
        scored=len(cases),
        items=counts,
        **stats,
        transcript_sha256=replay["transcript_sha256"],
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, allow_nan=False))
