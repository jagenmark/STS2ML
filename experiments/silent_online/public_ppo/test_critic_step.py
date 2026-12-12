"""The offline label experiment must isolate one loss on identical inputs."""
import numpy as np
import pytest

import critic_step as step


def test_byte_round_trip_preserves_empty_and_variable_length_documents():
    rows = [(b"a", [b"b", b"cd"], np.array([-.4, .3], dtype=np.float32)),
            (b"other", [b""], np.array([.95], dtype=np.float32))]
    raw = step.encode(rows, order=np.array([9, 2]))
    out, payload = step.decode(raw)
    for (x, a, p), (expected, options, prior) in zip(out, rows, strict=True):
        assert bytes(x) == expected
        assert list(map(bytes, a)) == options
        np.testing.assert_array_equal(p, prior)
    np.testing.assert_array_equal(payload["order"], [9, 2])
    with pytest.raises(ValueError):
        step.encode(rows, bad=np.array([None], dtype=object))


def test_fixed_sample_and_exact_approximation():
    mask = step.subset_indices((2, 12288))
    assert mask.sum() == 1024 and np.array_equal(mask, step.subset_indices(mask.shape))
    zero = np.zeros(2)
    a = step.distance(dict(behavior=zero, current=zero+1., local=zero+1.))
    assert a["residual"] == 0. and a["cosine"] == pytest.approx(1.)
    assert step.distance(dict.fromkeys(step.VARIANTS, zero))["residual"] is None
    with pytest.raises(ValueError):
        step.distance(dict(behavior=zero, current=zero, local=np.array([0., np.inf])))


def test_value_gradient_control_excludes_the_output_heads():
    torch = pytest.importorskip("torch")
    grads = {k: {"value": torch.tensor([v]), "value_bias": torch.tensor([-v]),
                 "state": torch.tensor([s])}
             for k, v, s in (("behavior", 1., 1.), ("current", 2., 3.), ("local", 4., 3.))}
    stats = step.grad_stats(grads)
    assert stats["shared"]["residual"] == 0. and stats["all"]["residual"] > 0.


def test_order_and_splitting_do_not_change_labels_or_common_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    from schema12_torch import Net12
    from schema12_model import VALUE_EDGES

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(.14))
            self.value_edges = torch.from_numpy(VALUE_EDGES[1:-1].copy())
            self.gauss_labels = Net12.gauss_labels.__get__(self)

        def forward(self, *inputs, **kw):
            x = inputs[0] * self.scale
            y = torch.stack((x, -x), dim=1)
            scores = torch.linspace(-1., 1., len(self.value_edges)+1)
            return y, x, -x, y[:, :, None]*scores, x[:, None].expand(-1, 6)

    rng = np.random.default_rng(42)
    n = 7
    model = Tiny()
    x = torch.linspace(.1, .9, n)
    combat = torch.arange(n) % 2 == 0
    scores, v, m, *_ = model(x)
    data = dict(combat=combat.numpy(), action=np.zeros(n, dtype=int), old=np.full(n, -.65, dtype=np.float32),
                score=torch.column_stack((v, m, scores.log_softmax(-1)[:, 0])).detach().numpy(),
                advantage=np.arange(n, dtype=np.float32)-3.,
                aux_target=rng.random((n, 6), dtype=np.float32), aux_mask=rng.random((n, 6)) > .2)
    data["aux_mask"][:, 2] = False
    for i, key in enumerate(step.VARIANTS):
        data[key+"_target"] = np.full(n, 2.+i, dtype=np.float32)
        data[key+"_continuation"] = np.full(n, 2.5+i, dtype=np.float32)

    def evaluate(width):
        def parts(rows):
            for start in range(0, len(rows), width):
                sl = slice(start, start+width)
                yield sl, (x[sl], *([None]*13), combat[sl])
        monkeypatch.setattr(step, "batches", parts)
        return step.gradients(model, list(range(n)), data)

    small, info = evaluate(3)
    whole, original = evaluate(n)
    assert info["policy_inputs"] == original["policy_inputs"]
    for key in ("common", *step.VARIANTS):
        torch.testing.assert_close(small[key]["scale"], whole[key]["scale"])
        assert info["losses"][key] == pytest.approx(original["losses"][key], abs=1e-6)
    assert not torch.equal(small["current"]["scale"], small["behavior"]["scale"])
    data["local_target"][:] = 0.
    alt, _ = evaluate(3)
    assert torch.equal(small["common"]["scale"], alt["common"]["scale"])
    assert torch.equal(small["current"]["scale"], alt["current"]["scale"])
