"""Store verified private practice streams from a *completed* checkpoint, without its tensors."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zlib

from perf06_bench import ART, setup, cpu


def extract(folder, version, check):
    torch = cpu()
    from schema14_cpu import private_dir
    from schema14_collect import _digest
    from schema14_env import _COMBAT_SHA
    from schema14_practice import LANES, RULE
    from schema14_selection import SELECTOR

    check()
    target = private_dir(folder)/f"cases-{version}.z"
    source = ART/"public-ppo-schema14-v114-main/train"
    if version >= json.loads((source/"latest.json").read_bytes())["version"]:
        raise ValueError("Choose an older, completed checkpoint")
    cp = torch.load(source / f"v{version}.pt", map_location="cpu", mmap=True, weights_only=True)
    state = cp["training"]
    if version != state["version"]:
        raise ValueError("Wrong boundary")
    streams, kinds = {}, Counter()
    for i in LANES:
        for j in (i, i+8, i+16):
            stream = state["streams"][j]
            practice = stream["practice"]
            fields = {k:v for k,v in stream.items() if k != "sha256"}
            if (stream["lane"] != j or _digest(fields) != stream["sha256"]
                    or stream["manifest"] != state["manifest"] or practice["rule"] != RULE
                    or practice["selector"] != SELECTOR):
                raise ValueError("Unverified practice checkpoint")
            streams[j] = stream
            for ticket in (practice["active"], *practice["queue"]):
                if ticket:
                    kinds[f"{ticket['group'][0]}:{ticket['group'][1]}"] += 1
    del cp, state
    check()
    fixture = dict(version=version, host=_COMBAT_SHA, streams=streams)
    raw = json.dumps(fixture, separators=(",", ":"), allow_nan=False).encode()
    payload = zlib.compress(raw, 1)
    check()
    with target.open("xb") as file:
        file.write(payload)
    print(dict(count=sum(kinds.values()), groups=dict(kinds), bytes=len(payload),
               sha256=hashlib.sha256(payload).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("version", type=int)
    args = parser.parse_args()
    guard, _ = setup()
    extract(args.folder, args.version, guard)
