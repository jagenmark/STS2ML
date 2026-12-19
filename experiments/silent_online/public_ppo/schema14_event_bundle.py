"""Isolated extension of the sequencing host. No writes to existing bundles."""
import hashlib
import json
from pathlib import Path
import shutil

import schema14_sequence_bundle as seq

NAME = "perf06-events-v3"
SIGNATURE = "f745c09b406ababc62494907eab45f915b0bc917888662a8f1c4cd5140e00f2a"
SOURCE = seq.PREVIEW.with_name("EventOffers.cs")


def patch(project, simulator):
    shutil.copyfile(SOURCE, project / SOURCE.name)
    source = simulator.read_text(encoding="utf8")
    for anchor, extra in (
        ('["text_key"] = opt.TextKey,', '["offer"] = PublicOffer(_runState!.Players[0], opt, i, localEvent),'),
        ('["event_name"] = eventName,', '["targets"] = PublicTargets(_runState!.Players[0], eventEntry),'),
    ):
        if source.count(anchor) != 1:
            raise ValueError("Ambiguous event extension")
        source = source.replace(anchor, anchor + "\n                " + extra)
    simulator.write_text(source, encoding="utf8")


def inputs():
    return dict(seq._inputs(), events=hashlib.sha256(SOURCE.read_text(encoding="utf8").encode()).hexdigest())


def verify(folder):
    if (folder.name != NAME or seq.fingerprint(folder) != SIGNATURE
            or json.loads((folder / "sequence.json").read_bytes()) != inputs()):
        raise ValueError("Unverified event host")
    return folder / "host" / seq.bundle.BINARY


if __name__ == "__main__":
    print(seq.stage(seq._COMBAT_RUNTIME.parent / NAME, name_override=NAME, extension=patch, inputs=inputs))
