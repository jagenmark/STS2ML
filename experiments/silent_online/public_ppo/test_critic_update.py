"""No engine, main run or GPU is touched by these update controls."""
from copy import deepcopy
import json

import numpy as np
import pytest

import critic_step as step
import critic_update as study


def test_order_requires_a_complete_receipt_and_does_not_consume_the_live_rng():
    rng = np.random.default_rng(21618)
    raw = deepcopy(rng.bit_generator.state)
    o = np.stack([rng.permutation(16), rng.permutation(16)]).astype("<i4")
    metrics = dict(minibatch_order_sha256=step.tensor_hash(o), minibatch=4, optimizer_steps=8, epochs=2)
    for _ in range(2):
        np.testing.assert_equal(study.verify_order(raw, metrics, 16, 4), o.reshape(8, 4))
    for k in metrics:
        with pytest.raises(ValueError):
            study.verify_order(raw, {**metrics, k: 3}, 16, 4)
    with pytest.raises(ValueError):
        study.verify_order(rng.bit_generator.state, metrics, 16, 4)


def test_log_guard_requires_expected_behavior_even_after_a_resume(tmp_path):
    a = dict(version=51, behavior_version=50, behavior_sha="right")
    (tmp_path/"metrics-49-older.jsonl").write_text(json.dumps(dict(a, behavior_sha="wrong")))
    p = tmp_path/"metrics-51-resume.jsonl"
    p.write_text(json.dumps(a))
    assert study.receipt(51, {"50": "right"}, tmp_path) == a
    with pytest.raises(ValueError):
        study.receipt(51, {"50": "other"}, tmp_path)
    p.write_text(json.dumps(a)+"\n"+json.dumps(a))
    with pytest.raises(ValueError):
        study.receipt(51, {"50": "right"}, tmp_path)


def test_compact_rows_do_not_hold_the_minibatch_buffer_or_change_the_menu():
    board = bytearray(b"0123456789")
    p = np.array([-.27, .03], dtype=np.float32)
    saved = study.pack((memoryview(board)[:5], [memoryview(board)[5:8], memoryview(board)[8:]], p))
    board[1] = 45
    board[7] = 66
    p[:] = -1.
    x, actions, prior = study.unpack(saved)
    assert x == b"01234" and actions == [b"567", b"89"]
    np.testing.assert_allclose(prior, [-.27, .03])


def test_policy_diagnostics_condition_on_nonforced_menus_and_weight_by_actor():
    a, b = [np.array([.8, .2]), np.ones(1)], [np.array([.9, .1]), np.ones(1)]
    before = deepcopy(a)
    out = study.policy_metrics(a, b)
    assert out["n"] == 1 and out["top"] == 0
    assert out["tv"] == pytest.approx(.1) and out["outside"] == pytest.approx(.2)
    assert out["kl"] == pytest.approx(.8*np.log(.8/.9) + .2*np.log(2.))
    assert study.policy_metrics(b, a)["outside"] == pytest.approx(.1)
    np.testing.assert_array_equal(a[0], before[0])
    with pytest.raises(ValueError):
        study.policy_metrics(a, [np.ones(1), np.ones(1)])
    with pytest.raises(ValueError):
        study.policy_metrics(a, [np.array([.5, .2]), np.ones(1)])


def test_return_to_actor_and_persistence_have_opposite_interpretations():
    pre = np.array([[.4, .6]]*256)
    actor = np.array([[.7, .3]]*256)
    begin, old = (np.zeros(256), pre), (np.ones(256)*.3, actor)
    out = study.on_probes(old, begin, {"behavior": old, "local": begin, "current": begin})
    for domain in out.values():
        assert domain["behavior"]["projection"] == pytest.approx(1.)
        assert domain["current"]["projection"] == 0.
        assert domain["behavior"]["vs_start"]["top"] == 128
        assert domain["current_vs_local"]["tv"] == 0.
        assert domain["initial_policy"]["tv"] == pytest.approx(.3)


def test_actor_counts_keep_domains_separate_and_exclude_missing_wins():
    m = np.zeros((4, 6), bool)
    m[0, 3:] = True
    m[1, 4] = m[2, 5] = True
    t = np.ones_like(m, np.float32)
    t[2, 5] = 0
    data = dict(aux_mask=m, aux_target=t, combat=np.array([True, True, False, False]),
                step_limit=np.array([False]*4))
    for a in data.values():
        a.setflags(write=False)
    assert study.label_counts(data)["backfill"]["rows"] == 0
    c = study.label_counts(dict(data, backfill_mask=m[:1], backfill_target=t[:1]))
    assert c == dict(combat=dict(rows=2, known=[1, 2, 1], win_positive=1),
                     macro=dict(rows=2, known=[0, 0, 1], win_positive=0),
                     backfill=dict(rows=1, known=[1, 1, 1], win_positive=1), caps=0)


def test_training_diagnostics_keep_ratio_and_objective_clipping_separate():
    # Three out-of-range likelihoods. One has the sign that keeps its derivative.
    held = dict(value=np.ones(6), multi=np.array([True, True, False, True, True, False]),
                actual=np.full(6, .75))
    labels = dict(score=np.zeros((6, 3)), old=np.full(6, -2.), advantage=np.array([2., -1., 0., -3., 1., 0.]),
                  combat=np.array([True, True, True, False, False, False]))
    lp = labels["old"] + np.log([1.5, 1.5, 1., .4, 1., 1.])
    d = study.outcome_metrics(np.full(6, .5), lp, held, labels)
    assert d["combat"]["decisions"] == 2 and d["combat"]["outside"] == 1.
    assert d["combat"]["muted"] == d["macro"]["muted"] == .5
    assert d["combat"]["muted_magnitude"] == pytest.approx(2/3)
    assert d["macro"]["outside"] == d["combat"]["actor_projection"] == .5
    assert d["macro"]["realized_mse"] == .0625


def test_single_step_agrees_with_independent_gradient_decomposition(monkeypatch):
    torch = pytest.importorskip("torch")
    from schema12_torch import Net12
    from schema12_model import VALUE_EDGES
    from ppo_learner import adam_optimizer

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([.11, -.07]))
            self.value_edges = torch.from_numpy(VALUE_EDGES[1:-1].copy())
            self.gauss_labels = Net12.gauss_labels.__get__(self)

        def forward(self, *inputs, **options):
            y = inputs[0] * self.weight
            v = y.sum(1)
            scores = torch.linspace(-1., 1., len(self.value_edges)+1)
            return y, v, -v, y[:, :, None]*scores, v[:, None].expand(-1, 6)

    rng = np.random.default_rng(42)
    n = 7
    model = Tiny()
    x = torch.linspace(.1, .9, 2*n).reshape(n, 2)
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

    def parts(rows, width=16):
        for start in range(0, len(rows), width):
            sl = slice(start, start+width)
            yield sl, (x[sl], *([None]*13), combat[sl])

    monkeypatch.setattr(step, "batches", parts)
    grads, meta = step.gradients(model, list(range(n)), data)
    arms = {}
    for key in step.VARIANTS:
        item = Tiny()
        arms[key] = item, adam_optimizer(item.parameters())
    traces = {k: np.full((n, 2), np.nan, dtype=np.float32) for k in arms}
    twins = deepcopy(arms)
    stats = study.train_minibatch(arms, list(range(n)), data, check=True, width=3, readout=traces)
    assert stats == study.train_minibatch(twins, list(range(n)), data, check=True, width=3)
    for key in step.VARIANTS:
        np.testing.assert_allclose(traces[key][:, 0], data["score"][:, 2], atol=1e-6)
        np.testing.assert_allclose(traces[key][:, 1], np.exp(data["score"][:, 2]-data["old"]), atol=1e-6)
        torch.testing.assert_close(twins[key][0].weight, arms[key][0].weight, atol=0, rtol=0)
        net = Tiny()
        opt = adam_optimizer(net.parameters())
        net.weight.grad = grads["common"]["weight"]+grads[key]["weight"]
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
        opt.step()
        assert stats[key]["norm"] == pytest.approx(float(norm), abs=1e-6)
        assert stats[key]["loss"] == pytest.approx(meta["losses"]["common"]+meta["losses"][key], abs=1e-6)
        torch.testing.assert_close(net.weight, arms[key][0].weight, atol=1e-7, rtol=0)
    data["score"][0, 0] += .2
    with pytest.raises(ValueError, match="predictions"):
        study.train_minibatch(arms, list(range(n)), data, check=True, width=3)
