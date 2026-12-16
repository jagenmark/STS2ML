"""CPU checks for the frozen learning-rate screen."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from reg07_lr_step import train_group

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
import critic_update as study


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_group_preserves_minibatch_weights_and_clips_once(monkeypatch, factor):
    size = study.step.BATCH
    n = factor * size
    order = np.arange(n).reshape(factor, size)[:, ::-1]
    fields = dict(old=np.arange(n, dtype=float), advantage=np.ones(n), score=np.arange(n),
                  aux_mask=np.zeros((n, 6), bool))
    for i in range(factor):
        fields["aux_mask"][i*size:i*size+i+1] = True
    slopes = [10., -4., -4., -6.]

    def batches(rows, width):
        for start in range(0, size, width):
            loc = slice(start, start+width)
            yield loc, rows[loc]

    def loss(net, inputs, data, loc, tag, weights, expected):
        i = inputs[0] // size
        assert tag == "behavior" and expected is data["score"]
        assert data["old"].dtype == data["advantage"].dtype == torch.float32
        assert inputs == data["old"][loc].tolist() == expected[loc].tolist()
        assert float(weights[0]) == pytest.approx(.06 / (i+1))
        return net.weight.sum() * slopes[i] * len(inputs) / size

    monkeypatch.setattr(study, "unpack", lambda row: row)
    monkeypatch.setattr(study.step, "batches", batches)
    monkeypatch.setattr(study, "batch_loss", loss)
    net = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(net.weight)
    net.weight.grad = torch.full_like(net.weight, 33.)
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    result = train_group(net, opt, range(n), fields, list(order), width=96, check=True)
    slope = np.mean(slopes[:factor])
    assert result == pytest.approx(dict(loss=slope, norm=abs(slope)))
    assert opt.state[net.weight]["step"].item() == 1
    assert net.weight.grad.item() == pytest.approx(np.sign(slope)*.5, abs=1e-6)


@pytest.mark.parametrize("indices", [[], [np.arange(1024)]*3, [np.arange(1023)], [np.arange(1024)-1]])
def test_reject_incomplete_or_invalid_order(indices):
    with pytest.raises(ValueError):
        train_group(None, None, range(4096), {}, indices)
