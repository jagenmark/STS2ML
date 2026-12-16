"""Small CPU-only REG-09 checks. Stop the learner before any backward or step."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import reg09
import reg09_report
import reg09_vtrace as vt

sys.path.insert(0, str(reg09.CODE))
from schema10_credit import split_advantages


def panel():
    # Successive cuts cover a fresh loss, a survived encounter, a horizon
    # inside a fight, a macro horizon and a terminal step penalty.
    combat = np.array(list(map(int, "011001110110")), bool)
    n = len(combat)
    cut = np.isin(np.arange(n), [3, 5, 7, 8, 11])
    done = np.isin(np.arange(n), [3, 11])
    following = np.roll(combat, -1)
    following[cut] = [False, False, True, False, False]
    return dict(combat=combat, next_combat=following, cut=cut, done=done,
                step_limit=np.arange(n) == 11, lane=np.arange(n)//6,
                origin=np.repeat(["fresh", "encounter", "seed", "practice", "fresh"], [4, 2, 2, 1, 3]),
                seed=np.cumsum(np.roll(cut, 1)), episode_step=np.arange(n)+1,
                next_v=np.where(done, 0., 4.), next_macro_v=np.where(done, 0., 2.),
                reward=np.linspace(1., -1., n), logp=np.log(np.full(n, .25)))


def forward_sum(a, lp, v, m, gamma, lam, rho_cap=1., c_cap=1.):
    """Explicit O(n²) sums from each start. No shared reverse state or log clipping."""
    primary = np.zeros(len(v))
    continuation = np.zeros_like(primary)
    for i, combat in enumerate(a["combat"]):
        for out in ([primary, continuation] if combat else [primary]):
            fight = combat and out is primary
            base = v if fight else m
            out[i] = base[i]
            product = 1.
            for j in range(i, len(v)):
                next_fight = a["next_combat"][j]
                discount = gamma if fight or not next_fight else 1.
                after = 0.
                if not a["done"][j]:
                    use_v = fight and next_fight
                    if a["cut"][j]:
                        after = a["next_v" if use_v else "next_macro_v"][j]
                    else:
                        after = (v if use_v else m)[j+1]
                ratio = np.exp(lp[j]) / np.exp(a["logp"][j])
                out[i] += product * min(rho_cap, ratio) * (a["reward"][j] + discount*after - base[j])
                if a["cut"][j] or (combat and not next_fight):
                    break
                product *= min(c_cap, ratio) * discount
                if fight or not next_fight:
                    product *= lam
    return primary, continuation


@pytest.mark.parametrize("gamma,lam", [(1., .95), (.81, .4), (.7, 0.), (0., 1.), (1., 1.)])
def test_two_clocks(gamma, lam):
    a = panel()
    rng = np.random.default_rng(23)
    m, v = rng.normal(size=(2, len(a["done"])))
    v[~a["combat"]] = m[~a["combat"]]
    lp = np.log(rng.uniform(.01, 1., len(v)))
    kwargs = dict(gamma=gamma, lam=lam, rho_cap=1.4, c_cap=.65)
    primary, continuation, stats = vt.targets(a, lp, v, m, **kwargs)
    expected = forward_sum(a, lp, v, m, **kwargs)
    np.testing.assert_allclose((primary, continuation), expected, atol=2e-6)
    assert stats["origins"]["encounter"]["bootstraps"] == 1
    assert stats["terminal"] == 2 and stats["limits"] == 1
    # Equal policies must recover the actual split GAE labels, including
    # the continuation targets that exclude the next macro's trace.
    for key, x in (("next_v", v), ("next_macro_v", m)):
        a[key][~a["cut"]] = np.roll(x, -1)[~a["cut"]]
    ad, suffix = split_advantages(a["reward"], v, a["next_v"], a["done"], a["cut"],
                                  a["combat"], a["next_combat"], m, a["next_macro_v"], gamma=gamma, lam=lam)
    y, z, _ = vt.targets(a, a["logp"], v, m, gamma=gamma, lam=lam)
    np.testing.assert_allclose((y, z), (ad+v, suffix), atol=2e-6)


def test_truncation_terminal_and_replay_isolation():
    a = panel()
    a["next_v"][a["done"]] = a["next_macro_v"][a["done"]] = 99.
    a["reward"][:] = 0.
    a["reward"][-1] = -1.
    zero = np.zeros(len(a["done"]))

    def labels():
        return vt.targets(a, a["logp"], zero, zero, gamma=.5, lam=1.)[:2]

    y, z = labels()
    assert y[3] == 0. and y[-1] == -1.
    assert y[5] == z[5] == 1.  # Encounter cut into macro, not a death.
    assert y[7] == z[7] == 2.  # Combat tail uses 0.5 * 4 or 1 * 2.
    assert y[8] == 1.
    a["reward"][6:] = 100.
    np.testing.assert_array_equal(np.array(labels())[:, :6], np.array([y, z])[:, :6])
    a["logp"][1] = 0.
    a["reward"][2] = 4.
    lp = a["logp"].copy()
    lp[1] = np.log(.25)
    y, z, _ = vt.targets(a, lp, zero, zero, gamma=1., lam=.95)
    assert y[0] == z[1] == 1. and y[1] == pytest.approx(.95)


@pytest.mark.parametrize("limited,reward", [(False, 4.), (True, -1.)])
def test_combat_terminal_has_no_bootstrap(limited, reward):
    a = panel()
    a["done"][5] = True
    a["step_limit"][5] = limited
    a["reward"][:] = 0.
    a["reward"][5] = reward
    zero = np.zeros(len(a["done"]))
    lp = a["logp"].copy()
    lp[5] += np.log(.5)
    primary, continuation, _ = vt.targets(a, lp, zero, zero, gamma=.8, lam=.3)
    assert primary[4] == primary[5] == continuation[5] == reward / 2
    assert primary[3] == continuation[4] == 0.


def test_log_space():
    with np.errstate(all="raise"):
        rho, c = vt.weights([-1e308, 0., -3.], [0., -1e308, -3.], rho_cap=2., c_cap=.5)
    np.testing.assert_array_equal(rho, [2., 0., 1.])
    np.testing.assert_array_equal(c, [.5, 0., .5])
    for bad in (np.nan, np.inf, -np.inf, .01):
        with pytest.raises(ValueError):
            vt.weights([bad], [0.])
        with pytest.raises(ValueError):
            vt.weights([0.], [bad])
    for rho, c in ((1., 0.), (.5, .6), (np.inf, 1.), (1., np.nan), (2., 2.)):
        with pytest.raises(ValueError):
            vt.weights([0.], [0.], rho_cap=rho, c_cap=c)


@pytest.mark.parametrize("key,index,bad", [
    ("lane", 1, 1), ("origin", 2, "seed"), ("seed", 2, 3), ("episode_step", 2, 7),
    ("cut", -1, False), ("cut", 3, False), ("done", -1, False), ("next_combat", 0, False),
    ("next_macro_v", 5, np.inf), ("reward", 0, np.nan),
])
def test_reject_bad_inputs(key, index, bad):
    a = panel()
    a[key][index] = bad
    with pytest.raises(ValueError):
        vt.targets(a, a["logp"], a["reward"], a["reward"], gamma=1., lam=.95)


def test_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(reg09, "BASE", tmp_path / "reg09-runs")
    default = reg09.build()
    spec = reg09.build("vtrace", "test")
    root = reg09.BASE / "test"
    assert default["arm"] == "gae" and default["files"]["ppo_learner.py"] == reg09.PINS["ppo_learner.py"]
    assert spec == json.loads((root / "manifest.json").read_bytes())
    assert spec["files"]["ppo_learner.py"] != default["files"]["ppo_learner.py"]
    with pytest.raises(FileExistsError):
        reg09.build("vtrace", "test")
    with pytest.raises(ValueError):
        reg09.instrument("ppo_learner.py", "changed", "vtrace")
    monkeypatch.setattr(vt, "__file__", str(root / "code/reg09_vtrace.py"))
    vt.private_output(root / "run")
    vt.private_output(root / "run/train", train=True)
    with pytest.raises(ValueError):
        vt.private_output(root / "other")


def test_shadow_comparison():
    a = panel()
    a["cut"][:] = True
    a.update(value=np.zeros(12), macro_v=np.zeros(12), actual=np.ones(12))
    data = {k: v.reshape(2, 6) for k, v in a.items()}
    data["current"] = np.ones((2, 7, 3))
    data["current"][:, :, 2] = np.log(.125)
    result = reg09_report.compare(data, 1)
    for domain in ("macro", "combat", "continuation"):
        assert result[domain]["vtrace"]["shift_rms_vs_refresh"] > 0
    json.dumps(result, allow_nan=False)


def test_real_schema13_labels_before_training():
    import torch
    from schema13_model import initialize
    from schema13_torch import Net13
    from test_schema13 import synthetic, load_net

    torch.set_num_threads(1)
    net = load_net(Net13, initialize(98, width=128, heads=4, layers=4))
    data = {k: np.tile(x, 2) for k, x in panel().items()}
    n = len(data["combat"])
    data["lane"][12:] += 2
    rows = [synthetic(choices=3, combat=bool(x)) for x in data["combat"]]
    data.update(schema=13, version=42, value=np.zeros(n), macro_v=np.zeros(n),
                logp=np.log(np.where(np.arange(n) % 2, .75, .1)),
                action=np.arange(n) % 3, offsets=np.arange(n+1)*3,
                compact_x=[x for x, _, _ in rows], documents_a=[a for _, actions, _ in rows for a in actions],
                p=np.concatenate([p for _, _, p in rows]), parts=np.zeros((n, 4)),
                aux_target=np.zeros((n, 6), np.float32), aux_mask=np.zeros((n, 6), bool))
    data["parts"][:, 0] = 1.
    data["reward"] = .02 - data["step_limit"]
    for k in ("next_v", "next_macro_v"):
        data[k][~data["cut"]] = 0.

    source = (reg09.CODE / "ppo_learner.py").read_text(encoding="utf-8")
    outputs = {}
    for arm in reg09.ARMS:
        private = reg09.instrument("ppo_learner.py", source, arm)
        # Inspect actual tensors after prepare(), probe and Gaussian encoding.
        # Return before the first permutation, gradient or optimizer operation.
        marker = "    order_hash = hashlib.sha256()"
        assert private.count(marker) == 1
        private = private.replace(marker, "    return locals()")
        ns = {"__name__": arm}
        exec(compile(private, arm, "exec"), ns)
        assert ns["SCHEMA"] == 13
        ns.update(LANES=4, HORIZON=6, actor_lanes=lambda _: 4, GAMMA=1.)
        outputs[arm] = ns["update"](
            {0: SimpleNamespace(result=lambda: data)}, 42, net, None,
            SimpleNamespace(last={}, record=lambda *args: None), None, ema=object(), diagnostics=False,
            rollout=SimpleNamespace(behavior_version=41, validate=lambda *args: None))
    ctrl = outputs["gae"]
    with torch.no_grad():
        inputs = ctrl["batch"].select(np.arange(n))
        logits, v, m = net(*inputs, all_values=True)
        lp = logits.log_softmax(-1)[np.arange(n), data["action"]]
    for arm, logp in (("refresh", data["logp"]), ("vtrace", lp.numpy())):
        trace = outputs[arm]
        for key in ("actions", "old", "advantage", "entropy_weight", "aux_target", "aux_mask"):
            assert torch.equal(ctrl[key], trace[key]), key
        np.testing.assert_array_equal(ctrl["adv"], trace["adv"])
        stats = trace["extra"]["reg09_vtrace"]
        assert stats["bootstraps"] == 6 and stats["arm"] == arm
        expected = forward_sum(data, logp, v.numpy(), m.numpy(), 1., .95)
        for key, encoded, y in zip(("returns", "macro_target"), ("return_labels", "continuation_labels"),
                                   expected, strict=True):
            assert not torch.equal(ctrl[key], trace[key])
            assert not torch.equal(outputs["refresh"][key], outputs["vtrace"][key])
            torch.testing.assert_close(trace[key], torch.tensor(y, dtype=torch.float32), atol=1e-5, rtol=1e-5)
            assert torch.equal(net.gauss_labels(trace[key]), trace[encoded])
            assert not trace[encoded].requires_grad and torch.isfinite(trace[encoded]).all()
    assert all(p.grad is None for p in net.parameters())
