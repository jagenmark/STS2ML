"""Lightweight checks. No simulator, live model or GPU required."""
import numpy as np
import pytest
import torch

from common import fidelity
import products


def test_masked_fidelity():
    x = np.array([[1., 0., -np.inf], [1., 2., 0.]])
    macro = np.array([False, True])
    y = x.copy()
    y[0, :2] = [0., 1.]
    y[1] += 19.
    stats = fidelity(x, y, macro)
    assert stats["combat"]["mean_kl"] == pytest.approx(np.tanh(.5))
    assert stats["combat"]["mean_tv"] == pytest.approx(np.tanh(.5))
    assert stats["all"]["greedy_changes"] == 1
    assert stats["macro"]["mean_kl"] == pytest.approx(0.)
    y[0, 2] = 0.
    with pytest.raises(ValueError):
        fidelity(x, y, macro)


@pytest.mark.parametrize("fmt", [products.E4, products.E5])
def test_gradient_layout(monkeypatch, fmt):
    """Check all three products, including orientation and scale of both gradients."""
    def decode(a):
        return a[0].float()*a[1]

    def product(a, b, mode):
        assert a[0].is_contiguous() and b[0].is_contiguous()
        return decode(a) @ decode(b).t()

    monkeypatch.setattr(products, "product", product)
    torch.manual_seed(1806)
    x = torch.randn(64, 32, requires_grad=True)
    w = torch.randn(96, 32, requires_grad=True)
    g = torch.randn(64, 96) * .001
    b = products.encode(w.detach())
    f = products.FP8.apply(x, w, (b, products.transposed(b)), None, fmt)
    f.backward(g)
    qx, qw, qg = decode(products.encode(x.detach())), decode(b), decode(products.encode(g, fmt))
    torch.testing.assert_close(f, qx @ qw.t())
    torch.testing.assert_close(x.grad, qg @ qw)
    torch.testing.assert_close(w.grad, qg.t() @ qx)
    assert decode(products.encode(torch.zeros_like(x), fmt)).count_nonzero() == 0
