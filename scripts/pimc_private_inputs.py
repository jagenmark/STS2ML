"""Verify the frozen v22016 player for the private PIMC-03/04 follow-up.

PIMC-01 included training-only files in its source inventory. The private
PPO startup and critic changes happened after capture. Reject any attempt
to import those modules, and record the full inventories' digests and each
excluded difference. All player and search inputs must match exactly.
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_panel as panel

q, base, require = panel.q, panel.base, panel.require
BOSS = "b1f8814b33809a94b465e3f563b7f1d28fbe5c60054cf2d42cb6874331fce791"
HOLD = "3d722e7ddd164c1a81533b1853aac33ee21edd573744bdfb8bee5bd3f27fb24d"
TRAINING_ONLY = frozenset(
    {
        "clip_reference_trial",
        "perf04",
        "perf04_probe",
        "perf04_protocol",
        "critic_local",
        "ppo_learner",
        "ppo_timed",
    }
)


class _PrivateImports:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname.rpartition(".")[2] in TRAINING_ONLY:
            raise ImportError(f"The training module {fullname} is outside this PIMC experiment")
        return None


def isolate():
    require(
        not any(k.rpartition(".")[2] in TRAINING_ONLY for k in sys.modules),
        "A training-only module was already loaded",
    )
    if _PrivateImports not in sys.meta_path:
        sys.meta_path.insert(0, _PrivateImports)


def compare(original, pin, observed):
    """Check the entire observed protocol against a known historical one."""
    require(base.checksum(original) == pin, "Changed reference protocol")
    a, b = original["source"], observed["source"]
    require(a.keys() <= b.keys() <= a.keys() | {"critic_local.py"}, "Unexpected file inventory")
    changes = {k: [a.get(k), b[k]] for k in b if a.get(k) != b[k]}
    require(changes.keys() <= {n + ".py" for n in TRAINING_ONLY}, "Changed player or search inputs")
    require(
        base.checksum(dict(original, source=b)) == base.checksum(observed),
        "Changed runtime or settings",
    )
    return dict(reference=pin, observed=base.checksum(observed), blocked_changes=changes)


def inactive_panel():
    """Only the independently audited interrupted run may precede this work."""
    hold = q.ARCHIVE.with_name("pimc-boss-interrupted-v22016.json")
    base.t.verify(hold, HOLD)
    stopped = json.loads(hold.read_bytes())
    require(
        stopped["screen"] == "hold_prefix_mismatch"
        and stopped["pins"]["protocol"] == BOSS
        and (panel.LAB / "STOP").is_file()
        and not (panel.LAB / "active.lock").exists()
        and not panel.out(6750664).exists()
        and not (q.LAB / "active.lock").exists()
        and not (q.LAB / "STOP").exists(),
        "Previous collection changed or still active",
    )


def references():
    isolate()
    inactive_panel()
    cfg = json.loads((panel.LAB / "protocol.json").read_bytes())
    require(base.checksum(cfg) == BOSS, "Wrong PIMC-03 experiment")
    for p in (Path(panel.__file__), Path(q.__file__), q.ARCHIVE):
        base.t.verify(p, cfg["sources"][p.name])
    return cfg


def sources_only():
    """Audit the original inventory without importing a player or loading a model."""
    cfg = references()
    files = [
        p
        for p in base.t.CODE.iterdir()
        if p.suffix in (".py", ".pyx", ".pyd", ".dll", ".json", ".gz")
        and not p.name.startswith("test_")
    ]
    files.extend(
        base.HERE / f"pimc_{k}.py"
        for k in (
            "teacher_fast18b",
            "ticket_host",
            "budget_panel",
            "budget_seed",
            "budget_report",
            "budget_variants",
        )
    )
    current = {p.name: base.t.digest(p) for p in files}
    require(len(current) == len(files), "Duplicate source name")
    summary = {}
    for name, pin in zip(("first", "second"), cfg["reference"], strict=True):
        old = json.loads((base.OUT / (name + "ticket") / "protocol.json").read_bytes())
        require(old["python"] == sys.version, "Python interpreter changed")
        changes = compare(old, pin, dict(old, source=current))["blocked_changes"]
        summary[name] = dict(matched=len(files) - len(changes), blocked_changes=sorted(changes))
    return dict(inventory=base.checksum(current), panels=summary)


def binding():
    """Verify all previous pins. The sequence pilot uses PIMC-02 roots only."""
    cfg = references()
    variants = panel.plan()
    require(
        cfg["model"] == base.MODEL_SHA
        and cfg["runtime"] == base.t.PINS
        and cfg["starts"] == list(panel.STARTS)
        and cfg["per_panel"] == panel.N
        and cfg["arms"] == json.loads(base.encode({k: asdict(v) for k, v in variants.items()})),
        "Changed search or host settings",
    )
    checks = []
    design = json.loads(q.ARCHIVE.read_bytes())["design"]
    for name, spec, pin in zip(("first", "second"), design, cfg["reference"], strict=True):
        require(spec["protocol_sha"] == pin, "Inconsistent PIMC-01 pin")
        old = json.loads((base.OUT / (name + "ticket") / "protocol.json").read_bytes())
        checks.append(compare(old, pin, base.protocol(name, 8)))
    isolate()
    return dict(boss=BOSS, interrupted=HOLD, inputs=checks, verifier=base.t.digest(Path(__file__)))


if __name__ == "__main__":
    print(json.dumps(sources_only(), indent=2))
