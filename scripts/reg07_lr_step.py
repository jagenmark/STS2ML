"""One private CPU Adam step on one, two or four frozen PPO minibatches."""

import numpy as np


def train_group(net, opt, rows, fields, indices, width=16, check=False, *, tag="behavior", packed=True):
    """Average original minibatch objectives and clip the resulting gradient once."""
    import torch
    import critic_update as study
    from schema12_aux import AUX_WEIGHTS

    factor = len(indices)
    if factor not in (1, 2, 4) or width <= 0:
        raise ValueError("Expected one, two or four complete minibatches and positive width")
    order = np.asarray(indices)
    if (order.shape != (factor, study.step.BATCH) or order.dtype.kind not in "iu"
            or order.min() < 0 or order.max() >= len(rows)):
        raise ValueError("Invalid minibatch indices")

    hp, damage, floor, boss, win = AUX_WEIGHTS.values()
    aux = torch.tensor([hp, damage/2, damage/2, floor, boss, win], dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    total = 0.
    for ix in order:
        batch = [study.unpack(rows[i]) if packed else rows[i] for i in ix]
        data = {k: torch.from_numpy(a[ix]) for k, a in fields.items()}
        for key in ("old", "advantage"):
            data[key] = data[key].float()
        # Label availability can differ across original minibatches.
        weights = aux / data["aux_mask"].sum(0).clamp_min(1)
        for loc, inputs in study.step.batches(batch, width=width):
            term = study.batch_loss(net, inputs, data, loc, tag, weights,
                                    expected=data["score"] if check else None)
            (term / factor).backward()
            total += float(term.detach()) / factor
    if not np.isfinite(total):
        raise ValueError("Nonfinite group loss")
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
    opt.step()
    return dict(loss=total, norm=float(norm))
