"""Zero-initialize the appended Schema 12 projection rows in an S11 NPZ."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import schema11_model as previous
from schema10_features import BASE_VOCAB, VOCAB_FILE
from schema12_features import FIELDS


def convert_s11_to_s12(checkpoint):
    if int(checkpoint["schema"]) != 11:
        raise ValueError("Expected a Schema 11 checkpoint")
    width, _ = previous.configuration(checkpoint["width"], checkpoint["heads"])
    layers = previous.layer_count(checkpoint["layers"])
    expected = previous.shapes(width, layers)
    # Conversion is offline and can validate the v0.114 vocabulary without
    # selecting a headless runtime in this process.
    version = int(checkpoint["id_version"])
    models, roles = len(BASE_VOCAB["models"]), expected["role"][0]
    patch = json.loads(VOCAB_FILE.with_name("schema10_ids_v0114.json").read_bytes())
    if previous.ID_VERSION == patch["version"]:
        roles -= len(patch["append_roles"])
    if version == patch["version"]:
        models += len(patch["append_models"])
        roles += len(patch["append_roles"])
    elif version != BASE_VOCAB["version"]:
        raise ValueError(f"Unknown Schema 11 ID version {version}")
    expected.update(role=(roles, width), identity=(models + 1, width))
    result = dict(checkpoint, schema=np.array(12))
    prefixes = ("", "ema__") if any(key.startswith("ema__") for key in checkpoint) else ("",)
    for prefix in prefixes:
        for name, shape in expected.items():
            key = prefix + name
            if key not in checkpoint:
                raise ValueError(f"Missing Schema 11 tensor {key}")
            array = result[key]
            if name == "fields":
                array = previous.compatible_fields(array)
            if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid Schema 11 tensor {key}")
            if name == "fields":
                array = np.pad(array, ((0, FIELDS - previous.FIELDS), (0, 0)))
            result[key] = array
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.resolve() == args.source.resolve():
        parser.error("Choose a destination other than the source checkpoint")
    with np.load(args.source, allow_pickle=False) as checkpoint:
        converted = convert_s11_to_s12(checkpoint)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.destination.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez(temporary, **converted)
        temporary.replace(args.destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
