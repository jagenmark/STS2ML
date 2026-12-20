"""Rehearse the inherited 24 streams serially with the selected combat-v2 adapter."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import torch

from schema14_collect import Collector, _digest, _menu_digest
from schema14_cpu import configure
from schema14_curriculum import VERSION, Report, bank_practice
from schema14_sequence_lane import SequenceLane
from schema14_gap import V4_VERSION
from schema14_human_pool import CHAIN_VERSION
from schema14_main import OUT, CURSE_MANIFEST, EVENTS, CALC_MANIFEST, SEQUENCED, configure_practice
from schema14_mode_migrate import identity
from schema14_packed import Encoder
from schema14_save import SaveCache


def replay(path, *, deployed=False, check_menu=None):
    if OUT.resolve() in path.resolve().parents:
        raise ValueError("Require private converted copy")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    t, c = state["training"], state["contract"]
    events = t["manifest"] in EVENTS
    calc = t["manifest"] == CALC_MANIFEST
    if calc:
        if not deployed:
            raise ValueError("Calc replay requires the event host")
        from schema14_calc import vocabulary
    elif events:
        if not deployed:
            raise ValueError("Event replay requires the event host")
        from schema14_events import vocabulary
    elif t["manifest"] == CURSE_MANIFEST:
        from schema14_curses import vocabulary
    else:
        from schema14_sequencing import vocabulary
    vocab, info = vocabulary()
    if (t["manifest"] != identity(c) or c["runtime"]["public"] != info
            or c["vocab"] != vocab or t["vocab"] != vocab or set(t["streams"]) != set(range(24))):
        raise ValueError("Mismatched conversion")
    if deployed and t["manifest"] not in SEQUENCED:
        raise ValueError("Expected the production sequencing contract")
    configure_practice(sequencing=deployed, events=events)
    os.environ.update(STS2_S14_BANK=VERSION, STS2_S14_HUMAN=CHAIN_VERSION, STS2_S14_GAP=V4_VERSION)
    encoder = Encoder(vocab)
    configure(encoder, vocab, os.environ["STS2_S14_CPU"])
    active = practice = steps = changed = previews = 0

    def restored(host, lane, data):
        collector = Collector(SequenceLane(host), lane=lane, seed=c["seed"] + lane, vocab=vocab,
                              manifest=t["manifest"], capture_private=True, private_vocab=c["private_vocab"],
                              aux234="aux234" in t)
        collector.practice = bank_practice()(collector, [], Report(), cache=SaveCache(), openings=True)
        collector.restore(data)
        return collector

    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        # Keep at most one simulator resident. No draws, updates or bank writes.
        factory = SequenceLane.deployed if deployed else SequenceLane.fast18b
        if events:
            from functools import partial
            factory = partial(factory, events=True)
        with closing(factory(folder, combat_v2=True, save_bundle=os.environ["STS2_S14_SAVE"])) as owner:
            start = perf_counter()
            for i in range(24):
                stream = t["streams"][i]
                collector = restored(owner._host, i, stream)
                after = collector.checkpoint()
                expected = dict(stream)
                expected.pop("source_menu", None)
                if stream["active"]:
                    active += 1
                    practice += int(bool(stream["practice"]["active"]))
                    steps += len(stream["active"]["env"]["choices"])
                    obs, batch, _ = collector._observe(encoder)
                    if check_menu is not None:
                        check_menu(collector, batch)
                    previews += sum("play_count" in r for r in obs.actions["records"])
                    digest = _menu_digest(obs)
                    changed += int(digest != stream["active"]["menu"])
                    expected["active"] = dict(stream["active"], menu=digest)
                expected.pop("sha256")
                if after != dict(expected, sha256=_digest(expected)):
                    raise ValueError(f"Unexpected stream change on lane {i}")
                # Exercise a second resume after consuming the source menu marker.
                if restored(owner._host, i, after).checkpoint() != after:
                    raise ValueError(f"Second restore differs on lane {i}")
                print("restored", i, flush=True)
            seconds = perf_counter() - start
    return dict(lanes=24, active=active, practice=practice, choices=steps, changed_menus=changed,
                previews=previews, two_pass_seconds=round(seconds, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--deployed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(args.checkpoint, deployed=args.deployed)))
