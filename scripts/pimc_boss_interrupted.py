"""Descriptive audit only. An interrupted PIMC-03 run cannot pass the full-panel screen."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_report as full

panel = full.panel
require = panel.require
FAILED = 6750664
REASON = "pimc_eval.PairDiverged: TIME1129_EVAL_6750664: baseline and PIMC diverged before an intervention at step 482"


def prefix(ids, planned):
    """The first absent receipt ends the prefix. Keep both panels and both arm orders balanced."""
    require(len(ids) == len(set(ids)) and set(ids) < set(planned), "Wrong or complete cohort")
    known = set(ids)
    limit = next(k for k, i in enumerate(planned) if i not in known)
    return planned[: limit - limit % 4]


def bounds(complete, planned, gained, lost):
    require(
        0 < complete <= planned and 0 <= gained and 0 <= lost and gained + lost <= complete,
        "Invalid pairs",
    )
    missing = planned - complete
    return [100 * (gained - lost + s * missing) / planned for s in (-1, 1)]


def initial_check(folder, rows):
    """Count reproduced records. The rejected attempt contributes no additional outcome."""
    n = 0
    for p in (folder / "pimc-boss-v22016").glob("game-*.z"):
        row = panel.q.read(p)
        expected = rows[row["index"]]
        require(
            {k: v for k, v in row.items() if k != "pin"}
            == {k: v for k, v in expected.items() if k != "pin"},
            "Different game in second run",
        )
        n += 1
    sample = panel.q.read(folder / "pimc-boss-v22016-audit" / "case-6750016.z")
    require(
        n == 33 and sample == {k: v for k, v in rows[6750016].items() if k != "pin"},
        "Unexpected initial validation receipts",
    )
    return n


def summary():
    lab = panel.LAB
    cfg = json.loads((lab / "protocol.json").read_bytes())
    require(
        panel.base.checksum(cfg) == full.PROTOCOL_SHA
        and (lab / "STOP").exists()
        and not (lab / "active.lock").exists()
        and not any(lab.glob("*.partial")),
        "Different or active collection",
    )
    for p in (Path(panel.__file__), Path(panel.q.__file__), panel.q.ARCHIVE):
        require(cfg["sources"][p.name] == panel.base.t.digest(p), "Changed sources")
    ids = panel.indices()
    outputs = {p.name for p in lab.glob("game-*.z")}
    require(
        outputs < {panel.out(i).name for i in ids}
        and panel.out(FAILED).name not in outputs
        and len(outputs) == 1374,
        "Not the recorded interruption",
    )
    rows = {}
    receipt_pin = hashlib.sha256()
    for i in ids:
        path = panel.out(i)
        if path.name not in outputs:
            continue
        row = panel.q.read(path, full.PROTOCOL_SHA)
        require(row["index"] == i, "Wrong seed")
        full.validate(row)
        rows[i] = row
        receipt_pin.update(bytes.fromhex(panel.base.t.digest(path)))
    initial = initial_check(lab.parent, rows)
    selected = prefix(rows, ids)
    require(selected, "No balanced prefix")

    def blocks(sequence):
        return [
            [rows[i] for i in sequence if start <= i < start + panel.N] for start in panel.STARTS
        ]

    panels = blocks(selected)
    require(
        all(
            Counter(r["order"][1] for r in p)
            == Counter(standard=len(selected) // 4, boss=len(selected) // 4)
            for p in panels
        ),
        "Order imbalance",
    )
    summary = full.describe(panels)
    completed = full.describe(blocks(rows))
    effect = completed["contrasts"]["boss_vs_standard"]["win"]
    return dict(
        id="PIMC-03",
        screen="hold_prefix_mismatch",
        reason=REASON,
        method="Descriptive only. Fixed 4-game blocks before the first missing receipt. "
        "8192 bootstrap draws within source panel. The failure and incomplete seed set "
        "preclude adoption. All other completed triples are sensitivity data only.",
        pins=dict(
            protocol=full.PROTOCOL_SHA,
            ordered_results=receipt_pin.hexdigest(),
            model=cfg["model"],
            runtime=cfg["runtime"],
            reporting=panel.base.t.digest(Path(full.__file__)),
            partial_audit=panel.base.t.digest(Path(__file__)),
        ),
        planned=len(ids),
        completed=len(rows),
        initial_duplicates_excluded=initial,
        first_absent=ids[next(j for j, k in enumerate(ids) if k not in rows)],
        prefix_last=[block[-1]["index"] for block in panels],
        step_limits=[
            dict(index=i, arm=arm, receipt=a["receipt"], interventions=full.roots(a))
            for i, row in rows.items()
            for arm, a in row["arms"].items()
            if a["receipt"]["status"] == "step_limit"
        ],
        balanced_prefix=summary,
        all_completed=completed,
        selection_bounds_pp=bounds(len(rows), len(ids), effect["gained"], effect["lost"]),
    )


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
