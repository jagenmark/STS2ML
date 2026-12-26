"""Private build. Run with public_ppo on PYTHONPATH. Never register with Schema 14."""

import hashlib
import json
from pathlib import Path

import schema14_sequence_bundle as seq
import schema14_void_bundle as baseline

ROOT = seq._COMBAT_RUNTIME.parent
NAME = "s15-selection-v2"
SIGNATURE = "8ca0ac9ab70fb4ccf4054bba120cf440bad60079b76785c738a22e7fe23fcced"
HERE = Path(__file__).parent
CHANGES = (
    ("Schema11Selection.Install();", "SelectionSidecar.Install();"),
    ("PendingOptions = optList;", "SelectionSidecar.Publish(optList, minSelect, maxSelect);"),
    (
        "sim._pendingBundles = bundles;",
        "SelectionSidecar.Publish(bundles.SelectMany(b => b), 1, 1, true);",
    ),
)


def source():
    rules = json.loads((HERE / "rules.json").read_bytes())["selectors"]
    names = sorted({n for group in rules.values() for n in group})
    from .selection import normalize
    from .manifest import IDENTITIES

    by_key = {}
    for ident in IDENTITIES:
        by_key.setdefault(normalize(ident), []).append(ident)

    mapping = {}
    for name in names:
        matches = by_key.get(normalize(name), ())
        if len(matches) > 1:
            raise ValueError(f"Ambiguous source {name}")
        mapping[name] = matches[0] if matches else f"HOOK.{name}"
    cases = "\n".join(f'            "{name}" => "{ident}",' for name, ident in mapping.items())
    players = [name for name, ident in mapping.items() if ident.startswith("CARD.")]
    return (
        (HERE / "SelectionSidecar.cs")
        .read_text(encoding="utf8")
        .replace("/*PLAYERS*/", ", ".join(map(json.dumps, players)))
        .replace("/*CALLERS*/", cases)
    )


def patch(project, simulator):
    baseline.patch(project, simulator)
    code = simulator.read_text(encoding="utf8")
    for anchor, extra in CHANGES:
        if code.count(anchor) != 1:
            raise ValueError(f"Ambiguous selector hook {anchor}")
        code = code.replace(anchor, anchor + "\n            " + extra)
    simulator.write_text(code, encoding="utf8")
    (project / "SelectionSidecar.cs").write_text(source(), encoding="utf8")


def inputs():
    digest = hashlib.sha256(json.dumps([source(), CHANGES]).encode()).hexdigest()
    return dict(baseline.inputs(), sidecar=digest)


def verify(folder):
    if (
        folder.name != NAME
        or seq.fingerprint(folder) != SIGNATURE
        or json.loads((folder / "sequence.json").read_bytes()) != inputs()
    ):
        raise ValueError("Unverified selection bundle")
    return folder / "host" / seq.bundle.BINARY


if __name__ == "__main__":
    print(seq.stage(ROOT / NAME, name_override=NAME, extension=patch, inputs=inputs))
