"""Initialization contract for the selected Phase 3 student."""

from . import bundle
from .manifest import manifest_hash

STUDENT = bundle.ROOT / "s15-phase3/student-4x256x768-v2/pass-6.pt"
SHA256 = "9c3163f534b4fbfbb48cd6744bb41fb5d04512e0c85dd3ab480bf3a5a2cb383a"
LIVE = bundle.ROOT / "public-ppo-schema15-v114-main"


def initialize(model, path):
    import torch
    from .overlap_runner import digest

    if digest(path) != SHA256:
        raise ValueError("Unexpected student SHA-256")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    contract = checkpoint["contract"]
    if (
        checkpoint["shape"] != "4x256x768"
        or checkpoint["epoch"] != 6
        or contract["manifest"] != manifest_hash()
        or contract["signature"] != bundle.SIGNATURE
    ):
        raise ValueError("Incompatible student")
    state = {k: v for k, v in checkpoint["model"].items() if not k.startswith("aux_heads.")}
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or set(missing) != {"aux_heads." + k for k in model.aux_heads.state_dict()}:
        raise ValueError("Unexpected student keys")


def environment():
    import os

    os.environ.update(
        STS2_S14_GAP="gap-v10",
        STS2_S14_HUMAN="human-mix-v3",
        STS2_S14_BANK="silent-mix-v2",
        STS2_S14_GROUP_CACHE="1",
        STS2_S14_NATIVE_BF16="1",
    )
