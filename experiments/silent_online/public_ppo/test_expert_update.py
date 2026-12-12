"""Private full-size CPU learner checks. Never start a host or touch the GPU."""

import os
import pickle

import numpy as np
import pytest

from expert_update import ART, favorites, schedule


def test_objective_restarts_once_for_every_distinct_nonempty_poll():
    from expert_objective import combinations
    polls = [[], ["a"], ["b", "a"], ["a"]]
    clock = dict(trace=[dict(generation=i, rows=keys, pairs=len(keys)) for i, keys in enumerate(polls)])
    assert combinations(clock, {"a", "b"}) == {("a",): [1, 3], ("b", "a"): [2]}
    with pytest.raises(ValueError, match="Invalid advice"):
        combinations(clock, {"a"})
    with pytest.raises(ValueError, match="Duplicate poll"):
        combinations(dict(trace=[clock["trace"][1]] * 2), {"a"})


def test_objective_reports_active_and_incidental_changes_separately():
    from expert_objective import checked_replay, compare_moves, aggregate
    values = {k: dict(gap=.3, top=1, probability=.6) for k in ("a", "b", "c")}
    current = dict(results=values, derivatives=[.5, 1.], preclip=1.)
    trial = {k: dict(v) for k, v in values.items()}
    trial["a"]["gap"] += .25
    trial["b"]["gap"] -= .15
    trial["c"]["top"] = 2
    alternate = dict(results=trial, derivatives=[.9, 1.], preclip=1.1)
    stats = aggregate([compare_moves(values, current, alternate, ("a", "b"))])
    assert stats["changed_exposures"] == 1 and stats["positive"] == 1
    assert stats["median_gap"] == pytest.approx(.25)
    assert not stats["favorite_changes"] and stats["other_changes"] == 1
    assert checked_replay(values, values) == dict(gap=0., probability=0.)
    with pytest.raises(ValueError, match="actions"):
        checked_replay(trial, values)
    trial["c"]["top"] = 1
    with pytest.raises(ValueError, match="first update"):
        checked_replay(trial, values)


def test_favorites_include_competing_uncompared_actions():
    pairs = {k: (None, None, (2, 0), .02) for k in ("a", "b", "c")}
    scores = dict(a={"top": 2}, b={"top": 0}, c={"top": 1})
    assert favorites(pairs, scores) == dict(original=1, proposed=1, other=1)
    del scores["c"]
    with pytest.raises(ValueError):
        favorites(pairs, scores)


def test_paired_report_keeps_ppo_order_and_teacher_rows_separate(tmp_path, monkeypatch):
    import expert_update as check
    from policy_pilot import write, digest

    write(tmp_path / "manifest.json", {})
    write(tmp_path / "cadence.json", {})
    samples = {"row": (None, None, (2, 0), .01)}
    monkeypatch.setattr(check, "fixtures", lambda *_: (42, ["row"], samples))
    metrics = dict(unique=24576, epochs=2, optimizer_steps=48, minibatch_order_sha256="ordered",
                   behavior_sha="initial", reward=40., step_limits=0, combat_decisions=18643,
                   prefight_rows=400, aux_backfill_rows=0)
    state = {"row": dict(top=1, probability=.15, gap=-1.)}
    record = dict(manifest=digest(tmp_path / "manifest.json"), shards=["x"],
                  cadence=digest(tmp_path / "cadence.json"), poll=42, active=["row"], chunk=64,
                  initial=state, steps=[state] * 48, metrics=metrics)
    write(tmp_path / "control.json", record)
    metrics["expert_rows"] = 1
    write(tmp_path / "treatment.json", record)
    out = check.compare(tmp_path, tmp_path)
    assert out["matched"]["minibatch_order_sha256"] == "ordered"
    assert out["favorites"]["initial"]["other"] == 1
    assert out["pairs"] == [[2, 0]]
    metrics["minibatch_order_sha256"] = "changed"
    write(tmp_path / "treatment.json", record)
    with pytest.raises(ValueError, match="not matched"):
        check.compare(tmp_path, tmp_path)


def test_replay_dose_uses_the_median_nonempty_poll():
    samples = [["x"], [], ["y", "x", "z"], ["x", "z"], ["x", "y"]]
    report = dict(trace=[dict(generation=i, pairs=len(r), rows=r) for i, r in enumerate(samples)],
                  fixtures=dict.fromkeys("xyz"))
    assert schedule(report) == (3, ["x", "z"])
    report["trace"][3]["rows"] = ["x", "x"]
    with pytest.raises(ValueError, match="repeated"):
        schedule(report)
    with pytest.raises(ValueError, match="No visible"):
        schedule(dict(trace=[]))


@pytest.mark.skipif(os.getenv("PUBLIC_MODEL_SCHEMA") != "13", reason="Schema 13 only")
def test_cpu_chunks_preserve_predictions_and_gradients():
    torch = pytest.importorskip("torch")
    from expert_update import cpu_classes
    from ppo_learner import GenerationBatch10

    archive = ART / "public-ppo-schema12-v114-main/unblock-v9345/observations.pkl"
    if not archive.exists():
        pytest.skip("Needs the same frozen public panel as the Schema 13 gates")
    with archive.open("rb") as f:
        rows = [r for g in pickle.load(f) for r in g]
    rows = sorted(rows, key=lambda x: len(x[1]))[::34]
    assert len({len(r[1]) for r in rows}) > 1
    torch.manual_seed(121221)
    torch.set_num_threads(1)
    model, group = cpu_classes(5)
    net = model(width=256, heads=8, layers=4)
    indices = np.arange(len(rows))

    def measure(batch):
        values = net(*batch.select(indices), training_heads="prefight", all_values=True)
        logits, value, macro, distributions, aux, ctx = values
        objective = (logits.log_softmax(-1)[:, 0].mean() + value.mean() + macro.mean()
                     + distributions.square().mean() + aux.mean() + ctx.mean())
        params = tuple(net.parameters())
        torch.autograd.grad(value.mean(), params, allow_unused=True, retain_graph=True)
        grads = torch.autograd.grad(objective, params, allow_unused=True)
        return tuple(v.detach() for v in values), grads

    ref, grad = measure(GenerationBatch10(rows, "cpu"))
    test, actual = measure(group(rows, "cpu"))
    for left, right in zip(ref, test, strict=True):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-5)
    for left, right in zip(grad, actual, strict=True):
        if left is None:
            assert right is None
        else:
            torch.testing.assert_close(left, right, rtol=5e-5, atol=2e-5)
