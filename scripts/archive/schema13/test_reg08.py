"""One-thread REG-08 CPU tests. No games, published weights or private jobs."""

import copy
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import reg08
import reg08_refresh as refresh
from pipeline_state import EpisodeSteps, Rollout
from test_schema13 import synthetic, load_net


def module(name, mode):
    path = reg08.reg07.CODE / name
    source = path.read_text(encoding="utf-8")
    if mode:
        source = reg08.instrument(name, source, mode)
    ns = dict(__name__="private_reg08", __file__=str(path))
    exec(compile(source, str(path), "exec"), ns)
    return ns


def trajectory():
    # Two lanes. An encounter truncation bootstraps across a switch to macro.
    # A decision cap is terminal. A live horizon ends inside combat.
    domain = np.array([0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1], bool)
    cut = np.isin(np.arange(12), [3, 5, 11])
    done = np.arange(12) == 5
    after = np.r_[domain[1:], True]
    return dict(combat=domain, next_combat=after, cut=cut, done=done, step_limit=done.copy(),
                origin=np.repeat(["encounter", "fresh", "seed"], [4, 2, 6]),
                lane=np.repeat([0, 1], 6), seed=np.repeat(["a", "b", "c"], [4, 2, 6]),
                reward=np.where(done, -1., 0.), value=np.ones(12), macro_v=np.ones(12),
                next_v=np.where(done, 0., 1.), next_macro_v=np.where(done, 0., 1.))


@pytest.mark.parametrize("mode", ["local", "full"])
def test_hand_calculated_clocks(mode):
    d = trajectory()
    ix = refresh.anchors(d, mode)
    # Constant within each domain. Distinct combat and continuation estimates.
    scores = np.column_stack((np.where(d["combat"][ix], 4., 3.), np.full(len(ix), 3.)))
    outside = np.array([[7., 7.], [8., 9.]]) if mode == "full" else np.empty((0, 2))
    t, c = refresh.labels(d, mode, scores, outside, .5, .5)
    exit_v, cut_v, cut_macro = (7., 8., 9.) if mode == "full" else (1., 1., 1.)
    assert t[3] == .5 * exit_v
    assert t[2] == 2 + .25 * (t[3] - 4)
    assert t[0] == .5 * exit_v
    assert t[4] == t[5] == -1
    assert t[11] == .5 * cut_v
    assert t[7] == cut_macro
    assert t[6] == 1.5 + .25 * (cut_macro - 3)
    np.testing.assert_array_equal(c, [0, *([.5 * exit_v] * 3), 0, -1, 0, 0, *([cut_macro] * 4)])
    assert np.all(d["value"] == 1) and np.all(d["macro_v"] == 1)


def test_local_matches_historical_algorithm():
    from critic_refresh import carry, refresh_mask
    from critic_signal import refresh_rows

    rng = np.random.default_rng(42)
    n = 160
    d = {k: np.zeros(n, bool) for k in ("done", "combat", "cut", "step_limit")}
    d["combat"][4:75] = True
    d["combat"][78:] = True
    d["cut"][[47, 79, 159]] = True
    d["next_combat"] = np.r_[d["combat"][1:], True]
    d.update(lane=np.repeat([0, 1], 80), origin=np.repeat(["encounter", "seed"], 80),
             seed=np.repeat(["a", "b"], 80), reward=rng.normal(size=n))
    old, current = rng.normal(size=(2, n, 2))
    for values in (old, current):
        values[~d["combat"], 1] = values[~d["combat"], 0]
    d.update(value=old[:, 0], macro_v=old[:, 1], next_v=np.roll(old[:, 0], -1),
             next_macro_v=np.roll(old[:, 1], -1))
    shaped = {k: v.reshape(2, 80) for k, v in d.items()}
    mask = refresh_mask(shaped["combat"], shaped["cut"])
    ix = refresh.anchors(d, "local")
    np.testing.assert_array_equal(ix, np.flatnonzero(mask))
    estimate = carry(old.reshape(2, 80, 2), mask, current[ix])
    ref = refresh_rows(shaped, np.ones_like(mask), estimate.reshape(n, 2), 80)
    actual = refresh.labels(d, "local", current[ix], np.empty((0, 2)), 1., .95)
    for result, name in zip(actual, ("target", "continuation"), strict=True):
        np.testing.assert_array_equal(result, ref[name].ravel())


def test_bad_boundaries_and_scores():
    d = trajectory()
    scores = np.ones((12, 2))
    for k in ("origin", "lane", "seed", "done", "step_limit"):
        bad = copy.deepcopy(d)
        bad[k][1] = "bad" if bad[k].dtype.kind == "U" else 1
        with pytest.raises(ValueError):
            refresh.labels(bad, "full", scores, scores[:2], 1., .95)
    for cuts in (scores[:1], scores[:3], scores[:2]*np.nan):
        with pytest.raises(ValueError):
            refresh.labels(d, "full", scores, cuts, 1., .95)


def test_cut_transport():
    records = [dict(done=False, cut=True, r8_next=synthetic(combat=True)),
               dict(done=True, cut=True)]
    data = dict(done=np.array([False, True]), cut=np.ones(2, bool), next_combat=np.array([True, False]),
                **refresh.pack_cuts(records))
    row, = refresh.unpack_cuts(data)
    assert row[:2] == records[0]["r8_next"][:2]
    np.testing.assert_array_equal(row[2], records[0]["r8_next"][2])
    for key in ("r8_index", "r8_offsets", "r8_ao", "r8_xo", "next_combat"):
        damaged = copy.deepcopy(data)
        damaged[key][0] = 0 if key == "next_combat" else 1
        with pytest.raises(ValueError):
            refresh.unpack_cuts(damaged)
    del records[0]["r8_next"]
    with pytest.raises(ValueError):
        refresh.pack_cuts(records)
    assert not refresh.unpack_cuts(dict(done=np.ones(1, bool), cut=np.ones(1, bool),
                                        **refresh.pack_cuts(records[1:])))


@pytest.mark.parametrize("truncate", [False, True])
def test_actor_publishes_actual_successor(tmp_path, truncate):
    ns = module("ppo_actor.py", "full")
    rows = [synthetic(choices=2, combat=True), synthetic(choices=3, combat=False)]
    calls = iter(enumerate(rows))
    game = SimpleNamespace(phase="choice", _state={"decision": "choice"},
                           features=lambda **kw: next(calls), step=lambda *a: (b"act", "ok"))
    ep = SimpleNamespace(seed="train_0", rng=np.random.default_rng(42), steps=0, floors=[0],
                         replayed=truncate, replay_kind="encounter", won=False, isolated_encounter=truncate,
                         replay_room="Elite", observe_replay_fight=lambda g: None,
                         replay_survived=lambda g: truncate, observe=lambda *a, **k: [0]*4)
    ns.update(HORIZON=1, infer_np=lambda w, batch, **kw: (
        np.zeros((1, 3)), [len(batch[0][1])], [len(batch[0][1])]))
    with ThreadPoolExecutor(max_workers=1) as pool:
        actor = SimpleNamespace(lanes=1, i=0, pool=pool, folder=tmp_path, episodes=[ep], games=[game],
                                replay_pool=None, act1_elite_bonus=0., compress_combat=False,
                                shard_publisher=None, recovery_receipts=[], bind_prior=lambda w: None,
                                observe_seed_fight=lambda *a, **kw: None, finish=lambda *a: {},
                                aux_backfill=[SimpleNamespace(collect=lambda *a: [])])
        ns["Actor"].collect(actor, 42, {}, rollout=Rollout(42, 41, "example"))
    data = module("ppo_timed.py", "full")["read_rollout_shard"](tmp_path / "g042-actor00.npz")
    successor, = refresh.unpack_cuts(data)
    assert successor[:2] == rows[1][:2] and data["next_v"].item() == 3
    assert data["origin"].item() == ("encounter" if truncate else "fresh")


def fixture(path, ns, actor):
    from online_prefight import pack_labels
    from rollout_shard import save_shard
    from schema12_aux import pack_backfill

    d = trajectory()
    n = 24
    # Include an in-shard combat exit so even local refresh affects continuation labels.
    d["combat"][2] = d["next_combat"][1] = False
    rows = [synthetic(choices=3+i%2, combat=bool(d["combat"][i%12])) for i in range(n)]
    action = np.arange(n) % 3
    rollout = Rollout(42, 41, "example")
    with torch.no_grad():
        batch = ns["GenerationBatch10"](rows, "cpu")
        logp, v, macro = ns["inspect_partition"](actor, batch.select(np.arange(n)), torch.from_numpy(action))
    # Two actor shards with two lanes each. Repeat the small trajectory panel.
    for j in range(2):
        chunk = rows[j*12:j*12+12]
        sl = slice(j*12, j*12+12)
        a = copy.deepcopy(d)
        a["lane"] += 2*j
        a["seed"] = np.repeat([f"train_{2*j}", f"train_{24+2*j}", f"train_{2*j+1}"], [4, 2, 6])
        a["episode_step"] = np.r_[1:5, 1:3, 1:7]
        a.update(logp=logp[sl].numpy(), action=action[sl], value=v[sl].numpy(), macro_v=macro[sl].numpy())
        cuts = [synthetic(choices=4, combat=domain) for domain in (False, True)]
        outside = refresh.score(actor, ns["GenerationBatch10"](cuts, "cpu"), np.arange(2), 2)
        for k, nxt, col in (("value", "next_v", 0), ("macro_v", "next_macro_v", 1)):
            a[nxt] = np.roll(a[k], -1)
            a[nxt][a["done"]] = 0
            a[nxt][[3, 11]] = outside[:, col]
        records = [dict(cut=cut, done=done) for cut, done in zip(a["cut"], a["done"], strict=True)]
        records[3]["r8_next"], records[11]["r8_next"] = cuts
        aux = np.zeros((12, 6), np.float32)
        backfill = pack_backfill([((chunk[0][0], chunk[0][1][0]), aux[0], [0, 0, 0, 1, 1, 1])])
        fight = pack_labels([(chunk[0][0], chunk[0][1][0], 1, 0., .5)])
        save_shard(path / f"{j}.npz", chunk, schema=13, version=42, **rollout.header(j),
                   offsets=np.cumsum([0, *(len(row[1]) for row in chunk)]), p=np.concatenate([r[2] for r in chunk]),
                   parts=np.zeros((12, 4)), aux_target=aux, aux_mask=np.ones_like(aux, bool),
                   **a, **backfill, **fight, **refresh.pack_cuts(records))
    return rollout


def test_private_two_epochs(tmp_path, monkeypatch):
    from online_prefight import setup_head
    from schema10_torch import EMA
    from schema13_model import initialize
    from schema13_torch import Net13

    monkeypatch.setenv("PUBLIC_ACTOR_LANES", "2")
    torch.set_num_threads(1)
    model = load_net(Net13, initialize(98, width=128, heads=4, layers=4))
    actor = copy.deepcopy(model)
    with torch.no_grad():
        actor.value_bias.view(2, -1)[:, 15:] += 1.
        actor.policy_in.mul_(2)
    rollout = fixture(tmp_path, module("ppo_learner.py", None), actor)

    def run(mode):
        torch.manual_seed(5)
        ns = module("ppo_learner.py", mode)
        reader = module("ppo_timed.py", mode)["read_rollout_shard"]
        ns.update(MINIBATCH=6, LANES=4, HORIZON=6, GAMMA=1.)
        shards = {}
        for j in range(2):
            shards[j] = Future()
            shards[j].set_result(reader(tmp_path / f"{j}.npz"))
        net = copy.deepcopy(model)
        opt = ns["adam_optimizer"](net.parameters())
        setup_head(net, opt, None)
        ema = EMA(net)
        inputs = {}
        labels = []
        gauss = net.gauss_labels

        def capture_label(value):
            assert not value.requires_grad and not opt.state
            labels.append(value.clone())
            return gauss(value)

        net.gauss_labels = capture_label
        original_prepare = ns["prepare"]

        def capture(*args, **kwargs):
            rows, data, adv, ablated = original_prepare(*args, **kwargs)
            inputs.update(adv=adv.copy(), ablated=ablated.copy())
            inputs.update({k: data[k].copy() for k in ("logp", "action", "reward", "value", "macro_v")})
            return rows, data, adv, ablated

        ns["prepare"] = capture
        result = ns["update"](shards, 42, net, opt, EpisodeSteps(), np.random.default_rng(42),
                              ema=ema, diagnostics=True, behavior_net=actor, rollout=rollout)
        assert result["aux_backfill_rows"] == result["prefight_rows"] == 2
        assert result["combat_choice_count"] + result["macro_choice_count"] == 24
        for domain in ("combat", "macro"):
            assert result[domain + "_choice_count"] == result[domain + "_decisions"]
            assert result[domain + "_forced_fraction"] == 0
            assert 0 < result[domain + "_normalized_entropy"] <= 1
            assert .25 <= result[domain + "_top_probability"] <= 1
        assert result["step_limits"] == 2 and result["nonterminal_cuts"] == 4
        assert result["optimizer_steps"] == result["ema_steps"] == 8
        values = [*net.parameters(), *opt.prefight.parameters(), *ema.shadow.values()]
        for optimizer in (opt, opt.prefight_adam):
            values.extend(t for state in optimizer.state.values() for t in state.values())
        assert all(torch.isfinite(v).all() for v in values)
        assert len(labels) == 2
        return result, values, inputs, labels

    control, reference, fixed, original_labels = run(None)
    for mode in ("behavior", "local", "full"):
        result, values, inputs, labels = run(mode)
        reg08.audit_refresh(result, mode)
        assert result["reg08_movement"]["combat"]["value_gap_rms"] > 0
        assert result["reg08_movement"]["combat"]["continuation_gap_rms"] > 0
        for key in fixed:
            np.testing.assert_array_equal(inputs[key], fixed[key])
        assert result["minibatch_order_sha256"] == control["minibatch_order_sha256"]
        assert result["reward_ablation_policy_grad_norm"] == control["reward_ablation_policy_grad_norm"]
        stats = result["reg08_refresh"]
        if mode == "local":
            with monkeypatch.context() as env:
                env.setenv("PUBLIC_CRITIC_REFRESH", "local")
                live, tensors, policy, refreshed = run(None)
            assert live["critic_refresh"]["anchors"] == stats["anchors"]
            for key in fixed:
                np.testing.assert_array_equal(policy[key], fixed[key])
            for x, y in zip(tensors + refreshed, values + labels, strict=True):
                assert torch.equal(x, y)
        for old, new in zip(original_labels, labels, strict=True):
            assert torch.equal(old, new) == (mode == "behavior")
        if mode == "behavior":
            for k, v in control.items():
                assert result[k] == v, k
            for x, y in zip(values, reference, strict=True):
                assert torch.equal(x, y)
        else:
            assert stats["anchors"] == (24 if mode == "full" else 16)
            assert stats["value_rms"] > 0 and stats["continuation_rms"] > 0
            assert result["hl_gauss_loss"] != control["hl_gauss_loss"]


@pytest.mark.parametrize("mode", ["full", "local"])
def test_plan(mode, monkeypatch, tmp_path):
    import ppo_long

    pair = reg08.pair
    monkeypatch.setattr(pair.practice, "BASE", tmp_path / "combat_practice_runs")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("No processes allowed"))
    parsed = []
    monkeypatch.setattr(ppo_long, "supervise", parsed.append)
    spec = pair.plan("fixture", mode, preserved=True)
    assert spec["experiment"] == "REG-08"
    assert [j["refresh"] for j in spec["jobs"]] == ["behavior", mode]
    for job in spec["jobs"]:
        monkeypatch.setattr(sys, "argv", job["argv"][3:])
        ppo_long.main()
        args = parsed[-1]
        assert args.generations == pair.END and args.resume_generation == pair.START
        assert args.resume_from == pair.PRESERVED and args.output == Path(spec["root"]) / job["arm"]
        assert "factor" not in job and "COMBAT_PRACTICE_ALLOCATION" not in job["env"]
        files = pair.private_files(job)
        code = Path(job["argv"][3])
        refresh.private_output(code, args.output, job["refresh"])
        refresh.private_output(code, args.output / "train", job["refresh"], train=True)
        with pytest.raises(ValueError):
            refresh.private_output(code, tmp_path / "unrelated", job["refresh"])
        assert (b"pack_cuts" in files["ppo_actor.py"]) == (job["refresh"] == "full")
        assert b"reg08_mode" in files["ppo_timed.py"] and b"reg07_factor" not in files["ppo_learner.py"]
    assert not Path(spec["root"]).exists()
    with pytest.raises(ValueError):
        reg08.instrument("ppo_actor.py", "changed", mode)


def test_rebuild_private_report(tmp_path, monkeypatch):
    pair = reg08.pair
    monkeypatch.setattr(pair.practice, "BASE", tmp_path)
    monkeypatch.setattr(pair.perf, "boundary", lambda *a: {})
    monkeypatch.setattr(pair.practice, "validate_boundary", lambda *a: None)
    spec = pair.plan("offline", "full")
    root = Path(spec["root"])
    spec.update(sources={}, inputs={"pins": {f"v{v}.npz": str(v) for v in (pair.START-1, pair.START)}})
    for job in spec["jobs"]:
        arm = root / job["arm"]
        train = arm / "train"
        train.mkdir(parents=True)
        code = Path(job["argv"][3]).parent
        code.mkdir()
        spec["sources"][code.name] = {}
        journal = [dict(event="supervisor", generation=pair.START, target=pair.END, commit_smith=True,
                        inference_library=str(pair.perf.DLL), runtime=str(pair.perf.HOST)),
                   dict(event="start"), dict(event="end", end_generation=pair.END, reason=None,
                                             emergency=False, returncode=0)]
        (arm / "segments.jsonl").write_text("\n".join(map(json.dumps, journal)))
        (train / "episodes-x.jsonl").write_text('{"status":"terminal"}')
        (train / f"boundary-{pair.END}.json").write_text("{}")
        hashes = {v: str(v) for v in range(pair.START-1, pair.END+1)}
        for v in (pair.END-1, pair.END):
            file = train / f"v{v}.npz"
            file.write_bytes(str(v).encode())
            hashes[v] = pair.perf.digest(file)
        full = job["refresh"] == "full"
        metrics = [dict(version=v, rollout_id=v, behavior_version=v-1, behavior_sha=hashes[v-1],
                        sha=hashes[v+1], seconds=i*5, unique=24576, epochs=2, horizon=1024, minibatch=1024,
                        optimizer_steps=48, learning_rate=.00005, gamma=1, gae_lambda=.95,
                        learner_fast_packed=True, ema_steps=(v+1)*48, segment_restore_resets=0,
                        replay_save_capture_failures=0, replay_save_restore_failures=0,
                        actor_panel_status=["private"]*8, learner_gather_plans=0, nonterminal_cuts=24,
                        loss_mean=.1, gradient_norm_max=1., minibatch_order_sha256=str(v),
                        reg08_movement={"combat": {"rows": 2}},
                        reg08_refresh=dict(mode=job["refresh"], anchors=24576 if full else 0,
                                           successors=24 if full else 0))
                   for i, v in enumerate(range(pair.START, pair.END))]
        log = train / "metrics-x.jsonl"
        log.write_text("\n".join(map(json.dumps, metrics)))
    pair.perf.save(root / "manifest.json", spec)
    report = dict(pair.result(spec), plan_sha256=pair.stamp(spec))
    pair.perf.save(root / "report.json", report)
    assert pair.replay("offline")[1] == report
    assert report["candidate"]["refresh"][0]["successors"] == 24
    metrics[1]["reg08_refresh"]["successors"] = 23
    log.write_text("\n".join(map(json.dumps, metrics)))
    with pytest.raises(ValueError, match="protocol mismatch"):
        pair.replay("offline")


def test_refresh_checkpoint_mode(monkeypatch):
    from critic_local import training_mode

    monkeypatch.delenv("PUBLIC_CRITIC_REFRESH", raising=False)
    assert training_mode({}) == "behavior"
    with pytest.raises(ValueError):
        training_mode({"critic_refresh": "local"})
    monkeypatch.setenv("PUBLIC_CRITIC_REFRESH", "local")
    assert training_mode({"generation": 21618}) == "local"
    assert training_mode({"critic_refresh": "local"}) == "local"
    with pytest.raises(ValueError):
        training_mode({"reg08_mode": "local"})
    monkeypatch.setenv("PUBLIC_CRITIC_REFRESH", "full")
    with pytest.raises(ValueError):
        training_mode({})
