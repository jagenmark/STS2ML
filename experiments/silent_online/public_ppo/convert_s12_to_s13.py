"""Convert a SHA-pinned raw/EMA pair to a fresh, atomically published Schema 13 archive."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from schema13_model import warm_start_s13_from_s12


def publish_pair(destination, pair):
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, **pair)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        # Atomic publication without replacing a previously approved boundary.
        os.link(temp, destination)
    finally:
        temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--generation", required=True, type=int)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1129)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    pair = warm_start_s13_from_s12(args.source, expected_sha256=args.sha256, generation=args.generation,
                                   runtime_identity={k: protocol[k] for k in ("host", "runtime_sha256")},
                                   seed=args.seed)
    publish_pair(args.destination, pair)
    print(pair["schema13_provenance"].item())


if __name__ == "__main__":
    main()
