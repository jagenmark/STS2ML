"""Private PERF-06 CPU packer. No builds, system searches or activation on import."""
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sysconfig


HERE = Path(__file__).resolve().parent
ART = HERE.parents[2] / "artifacts"


def private_dir(directory):
    folder = Path(directory).resolve(strict=True)
    if folder.parent != ART or not folder.name.startswith("perf06-") or not folder.is_dir():
        raise ValueError("Expected an isolated artifacts/perf06-* directory")
    return folder


def source():
    code = (HERE / "schema14_actions.py").read_bytes() + b"\n" + (HERE / "schema14_cpu.pyx").read_bytes()
    h = hashlib.sha256(code)
    for name in ("schema14_tensor.py", "schema14_matrix.pyx", "schema14_public.py"):
        h.update(b"\0" + (HERE/name).read_bytes())
    return "_schema14_cpu_" + h.hexdigest()[:20], code


def check_bundle(directory):
    path = private_dir(directory)
    name, _ = source()
    binary = path / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    expected = json.loads((path/"cpu.json").read_bytes())
    if (binary.resolve(strict=True).parent != path or
            expected != dict(binary=binary.name, sha256=hashlib.sha256(binary.read_bytes()).hexdigest())):
        raise ValueError("Stale or corrupt PERF-06 packer")
    return name, binary


def configure(encoder, vocab, directory, *, single=False):
    """Call once at worker startup before passing any observations."""
    if encoder.compiled is None:
        raise RuntimeError("The reference compiled public projector is required")
    name, path = check_bundle(directory)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = module.RowEncoder(vocab, encoder.compiled.PackedRow)
    encoder.packed_record = rows
    encoder.layout = module.layout
    encoder.layout_arrays = getattr(module, "layout_arrays", None)
    encoder.encode_actions = module.encode_actions
    if single:
        encoder.training_single = score_one


def score_one(actor, encoder, public, menu):
    """Use only the deterministic training decision. Never return an estimated logit for evaluation."""
    import numpy as np
    from schema14_native import _batch, NativeActor, PANEL_ABIS
    from schema14_packed import Encoder

    if (len(menu["bindings"]) != 1 or type(actor) is not NativeActor or type(encoder) is not Encoder
            or actor._trunk is None or actor._policy is None or actor.config != (256, 4, 4, 512)):
        return actor.encode_and_score(encoder, public, menu)

    # This cache dies with the read-only, CRC-checked publication. No array
    # or activation is stored in the encoder across weight publications.
    # Published ABI 6 pairs expose unsigned BF16 bits. Strip the sign
    # before comparing magnitudes with the BF16 representation of 16.
    if not hasattr(actor, "_single_bounded"):
        actor._single_bounded = (actor._dll.schema14_abi_version() in PANEL_ABIS
                                 and all(((x & 0x7fff).max() <= 0x4180 if x.dtype == np.uint16
                                          else x.min() >= -16 and x.max() <= 16)
                                         for x in actor._trunk.arrays + actor._policy.arrays))
    if not actor._single_bounded:
        return actor.encode_and_score(encoder, public, menu)

    data = _batch(Encoder.__call__(encoder, public, menu), actor.vocab)
    # A finite softmax of one action always has log probability +0. Bound
    # feature and activation ranges. Let the original scorer handle outliers.
    if (data["public_ids"].shape[2] > 4096 or data["action_ids"].shape[1] > 4096
            or any(abs(x).max() > 1024 for x in (data["public_weights"], data["action_weights"]))):
        return actor.encode_and_score(encoder, public, menu)
    return data, np.zeros(1, dtype=np.float32)
