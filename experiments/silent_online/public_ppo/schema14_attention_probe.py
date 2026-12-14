"""Private ROCm FP32 attention parity gate, separate from timed training."""

import argparse
import os

from schema14_pilot import ROOT, check
from schema14_speed import stopped


def verify(sha):
    check(sha, retired=True)
    stopped()
    import torch
    from schema14_model import _Block
    from torch.optim.optimizer import _default_to_fused_or_foreach
    from torch.utils._foreach_utils import _has_foreach_support

    if not torch.version.hip:
        raise RuntimeError("Requires the ROCm learner environment")
    print(torch.version.hip, torch.cuda.get_device_name())
    torch.manual_seed(121)
    block = _Block(256, 4, 512).cuda()
    parameters = tuple(block.parameters())
    _, foreach = _default_to_fused_or_foreach(parameters, False, False)
    print("Adam foreach", foreach)
    for width in (24, 56):
        check(sha, retired=True)
        lengths = torch.arange(256) % 6 + width - 5
        valid = torch.arange(width)[None, :] < lengths[:, None]
        slots = valid.flatten().nonzero().flatten().cuda()
        offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).int().cuda()
        valid = valid.cuda()
        x = torch.randn(len(slots), 256, device="cuda", requires_grad=True)
        grad = torch.randn_like(x)
        with torch.no_grad():
            qkv = block.qkv(block.norm1(x))
            tiled = qkv.new_zeros((256 * width, 768)).index_copy_(0, slots, qkv)
            q, k, v = tiled.view(256, width, 3, 4, 64).permute(2, 0, 3, 1, 4).unbind(0)
            choice = torch._fused_sdp_choice(q, k, v, attn_mask=valid[:, None, None, :])
            print(width, "masked backend", torch.nn.attention.SDPBackend(choice))

        def evaluate(plan):
            y = block.packed(x, valid, slots, plan)
            return (y.detach(), *torch.autograd.grad(y, (x, *parameters), grad))

        padded, packed = evaluate(None), evaluate(offsets)
        print("clip foreach", _has_foreach_support(list(packed[2:]), x.device))
        for i, (a, b) in enumerate(zip(padded, packed, strict=True)):
            # Weight gradients accumulate up to 14,336 unsmoothed contributions.
            torch.testing.assert_close(a, b, atol=2e-5 if i < 2 else 2e-4, rtol=2e-5)
        print(width, "max output/input/weight gradient differences",
              *((a - b).abs().max().item() for a, b in zip(padded[:2], packed[:2])),
              max((a - b).abs().max().item() for a, b in zip(padded[2:], packed[2:])))
    print("passed", check(sha, retired=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    lock = os.open(ROOT / "artifacts/s14-cpu.lock",
                   os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        verify(args.sha)
    finally:
        os.close(lock)
