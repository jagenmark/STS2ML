"""Catalog-only pagination audit. No host, rollout, learner, or replay claims."""

from collections import Counter
import json
from time import perf_counter

from .manifest import CATALOG, IDENTITIES, REGISTRY, VOCAB, field_catalog, manifest_hash, schema
from .projection import numeric
from .staging import scatter, stage
from .static_prior import static_table


def samples():
    for key, m in sorted(CATALOG.items()):
        family = key.split(".")[0]
        if family == "CARD":
            for level, v in enumerate(m["variants"]):
                fields = dict(
                    payable_cost=v["cost"],
                    nominal_cost=v["cost"],
                    upgrades=level,
                    costs_x=v["x"],
                    max_upgrades=m["max"],
                )
                fields.update({"stats." + k: x for k, x in v["stats"].items()})
                if level + 1 < len(m["variants"]):
                    nxt = m["variants"][level + 1]
                    fields["upgrade.cost"] = nxt["cost"]
                    fields.update({"upgrade.stats." + k: x for k, x in nxt["stats"].items()})
                yield "deck", fields
        elif family in ("POWER", "POTION", "RELIC", "ENCHANTMENT", "AFFLICTION"):
            role = {"POWER": "player_power", "POTION": "potion", "RELIC": "relic"}.get(
                family, "deck_modifier"
            )
            yield role, {"vars." + k: x for k, x in m.get("stats", {}).items()}


def audit(width):
    start = perf_counter()
    rows = []
    spills = Counter()
    peak = 0
    count = 0
    for role, fields in samples():
        peak = max(peak, len(fields))
        count += 1
        primary, extras = numeric(role, fields, width=width)
        rows.append(primary)
        for extra in extras:
            layout = schema(width)[0][extra.live.layout_id]
            if layout.page:
                spills[layout.group] += 1
            rows.append(extra.live)
    batch = stage(rows, width=width)
    staged = perf_counter()
    for i in range(0, len(rows), 128):
        scatter(stage(rows[i : i + 128], width=width))
    return dict(
        width=width,
        layouts=len(schema(width)[0]),
        fields=sum(1 for _ in field_catalog(width)),
        samples=count,
        peak_present_scalars=peak,
        rows=len(rows),
        secondary_pages=spills,
        max_record_occupancy=max(len(r.pairs) for r in rows),
        payload_bytes=batch.payload_bytes,
        offset_bytes=4 * len(batch.offsets),
        dense_bytes_per_record=width * 4,
        projection_stage_ms=1000 * (staged - start),
        restage_scatter_ms=1000 * (perf_counter() - staged),
    )


def summary():
    def counts(keys):
        return Counter(k.partition(".")[0] for k in keys)

    return dict(
        manifest=manifest_hash(),
        symbols=len(VOCAB),
        identities=counts(IDENTITIES),
        registry=counts(REGISTRY),
        definitions=counts(CATALOG),
        missing=counts(REGISTRY - set(CATALOG)),
        static_rows=sum(1 for _ in static_table()),
        pagination=[audit(128), audit(160)],
    )


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, sort_keys=True))
