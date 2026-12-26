"""Paired warm-window accounting. No actor, optimizer or device required."""
import copy

import pytest

import clip_reference_cost as cost


@pytest.fixture
def blocks(monkeypatch):
    monkeypatch.setattr(cost, "SAMPLES", 200)
    result = {}
    for key in cost.ORDER:
        intervals = []
        for i in range(16):
            actor = 5. if key.endswith("1") else 7.
            learner = 4. if key.startswith("A") else 6.
            intervals.append(dict(duration=max(actor, learner), actor=actor, learner=learner,
                                  learner_last=learner > actor, combat=20480, cap=0,
                                  update=learner - .5, prepass=learner - 4, epochs=3.))
        result[key] = dict(intervals=intervals, cpu=dict(coverage=.98, background_cores=1.))
    return result


def test_pooled_seconds_and_cost_hidden_by_overlap(blocks):
    r = cost.compare(blocks)
    assert r["arms"]["A"]["decisions_per_second"] == 24576 / 6.
    assert r["arms"]["B"]["decisions_per_second"] == 24576 / 6.5
    assert r["arms"]["B"]["learner_last"] == 16
    assert r["changes"]["learner_s"]["delta"] == 2.
    assert r["changes"]["duration_s"]["delta"] == .5
    assert r["changes"]["decisions_pct"]["delta"] == pytest.approx((6./6.5 - 1.) * 100)
    assert cost.compare(blocks, ("2",))["changes"]["duration_s"]["delta"] == 0.
    assert cost.compare(blocks, ()) is None


def test_compare_version_positions_jointly(blocks):
    for arm in blocks.values():
        for i, r in enumerate(arm["intervals"]):
            r["duration"] += i
    result = cost.compare(blocks)
    assert result["changes"]["duration_s"]["bootstrap95"] == pytest.approx([.5, .5])
    assert result["changes"]["decisions_pct"]["bootstrap95"][0] < result["changes"]["decisions_pct"]["delta"]
    blocks["A1"]["intervals"][10]["cap"] = 1
    blocks["B2"]["intervals"][2]["cap"] = 3
    filtered = cost.compare(blocks, omit_caps=True)
    assert filtered["positions"] == [i for i in range(16) if i not in (2, 10)]
    assert filtered["arms"]["B"]["intervals"] == 28
    assert filtered["changes"]["duration_s"]["delta"] == .5
    assert cost.compare(blocks)["positions"] == list(range(16))


@pytest.mark.parametrize("samples,dtype,repetitions,omit_caps", [
    (1, "float64", ("1",), False),
    (512, "float32", ("2",), True),
    (513, "float64", ("1", "2"), True),
])
def test_bootstrap_matches_single_draw_matrix(blocks, monkeypatch, samples, dtype, repetitions, omit_caps):
    import numpy as np

    monkeypatch.setattr(cost, "SAMPLES", samples)
    keys = ("duration", "actor", "learner", "combat", "prepass", "update", "epochs")
    data = np.random.default_rng(42).uniform(.1, 10., (2, 2, 16, len(keys))).astype(dtype)
    for arm, kind in enumerate("AB"):
        for rep, n in enumerate("12"):
            for row, values in zip(blocks[kind + n]["intervals"], data[arm, rep], strict=True):
                row.update(zip(keys, values, strict=True))
    blocks["B2"]["intervals"][3]["cap"] = 1
    result = cost.compare(blocks, repetitions, omit_caps=omit_caps)

    positions = [i for i in range(16) if not omit_caps or i != 3]
    assert result["positions"] == positions
    paired = data[:, [int(n) - 1 for n in repetitions]][:, :, positions].mean(axis=1)
    draws = np.random.default_rng(cost.SEED).integers(len(positions), size=(samples, len(positions)))
    a, b = paired[:, draws].mean(axis=2)
    expected = dict(
        decisions_pct=100 * (a[:, 0] / b[:, 0] - 1),
        combat_pct=100 * (b[:, 3] * a[:, 0] / (a[:, 3] * b[:, 0]) - 1),
        actor_pct=100 * (b[:, 1] / a[:, 1] - 1),
        learner_pct=100 * (b[:, 2] / a[:, 2] - 1),
    )
    for i in (0, 2, 4, 5, 6):
        expected[keys[i] + "_s"] = b[:, i] - a[:, i]
    assert {k: v["bootstrap95"] for k, v in result["changes"].items()} == {
        k: np.quantile(v, [.025, .975]).tolist() for k, v in expected.items()
    }


def test_background_screen_and_clock(blocks):
    assert cost.low_background(blocks, "1")
    for field, value in (("coverage", .9), ("background_cores", 1.8)):
        bad = copy.deepcopy(blocks)
        bad["B1"]["cpu"][field] = value
        assert not cost.low_background(bad, "1")
    blocks["A1"]["intervals"][1]["duration"] = float("nan")
    with pytest.raises(ValueError):
        cost.compare(blocks)


def test_overlap_uses_shared_mass_and_excludes_overshoot():
    import numpy as np

    # First action goes past the actor. A second menu moves away from it.
    p = np.array([[[.5, .5], [.1, .9]], [[.2, .8], [.2, .8]], [[.6, .4], [.4, .6]]])
    values = np.array([[1., 3.], [2., 2.], [1., 3.]])
    out = cost.summarize_path(values, p)
    r = out["all"]
    assert r["retraced"] == pytest.approx(.75)
    assert r["remaining"] == pytest.approx(.15)
    assert r["movement"] == pytest.approx(.30)
    assert r["two_step"] == pytest.approx(.20)
    assert r["value_projection"] == 1.
    assert r["value_two_step_rms"] == 0.
    assert out["tv_from_start"] == pytest.approx([.30])


def test_constant_path_and_finite_checks():
    import numpy as np

    scores = np.ones((5, 2))
    p = np.full((5, 2, 2), .5)
    result = cost.summarize_path(scores, p)["all"]
    assert result["retraced"] is None and result["value_projection"] is None
    assert result["remaining"] == result["movement"] == 0
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        cost.summarize_path(scores, p)


def controlled_block(base, tag, source):
    """Build a minimal timing archive with deterministic overlap and version order."""
    from hashlib import sha256
    import json

    directory = base / tag
    train = directory / "train"
    train.mkdir(parents=True)
    (train / "protocol.json").write_text(json.dumps({"schema": 13}))

    def put(name, data):
        (base / (tag + name)).write_text(json.dumps(data))

    def write(path, records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    def model(v):
        return str(v).encode()

    def digest(v):
        return sha256(model(v)).hexdigest()

    for v in (21617, 21618, 21635, 21636):
        (train / f"v{v}.npz").write_bytes(model(v))
    events = [dict(version=21620, replayed=False, status="terminal", floor=48, steps=1_000)]
    data = []
    for i in range(18):
        t = i*6.
        v = cost.START+i
        item = dict(
            version=v, behavior_version=v-1, unique=cost.DECISIONS, behavior_sha=digest(v-1),
            sha=digest(v+1), minibatch_order_sha256=digest(i), combat_decisions=20_000, macro_decisions=4_576,
            optimizer_steps=48, epochs=2, minibatch=1024, horizon=1024, gamma=1., gae_lambda=.95,
            learning_rate=5e-5, shared_shards=8, learner_fast_packed=True, learner_gather_plans=0,
            actor_panel_status=["publisher"] + ["reader"]*7, reply_readers=["TextIOWrapper"]*24,
            segment_restore_resets=0, replay_save_capture_failures=0, replay_save_restore_failures=0,
            gradient_norm_max=1., policy_grad_norm=.3, value_grad_norm=.2, entropy=.45, loss_mean=.01,
            hl_gauss_loss=3., update_seconds=4.8, learner_start=t+6., learner_end=t+11., barrier=t+5.9,
            dispatch=t, prefight_rows=10, aux_backfill_rows=24, step_limits=0, vram_peak_allocated=1_000_000_000,
            learner_timing_seconds={"epochs": 4.},
        )
        if tag[0] == "B":
            item["clip_reference"] = dict(learner=v, actor=v-1, rows=24576, seconds=.55, minimum=.1,
                                          maximum=5., mean=.99, relative_ess=.97, outside=.03)
        data.append(item)

    put("-samples.json", [dict(game=0, ram=8, disk=14., commit_free=6.)])
    put("-receipt.json", dict(
        tag=tag, start=cost.START, updates=18, lanes=3, sha=source, processes=list(range(8)),
        min_disk=14, min_commit_gib=6., min_ram_gib=8., peak_gib=9.,
        cpu=dict(coverage=.98, background_cores=.5),
        preflight=dict(before=dict(game=0, dotnet=0, learner=[], evaluations=[]), graphics=[{}, {}],
                       cpu_load=[1, 2], available_gib=15., commit_free_gib=23., disk_gib=15., retain=True),
        windows=cost.summarize([data], episodes=events)["windows"][0],
    ))
    write(directory / "segments.jsonl", [dict(event="end", returncode=0, emergency=False,
                                               start_generation=21618, end_generation=21636, seconds=119.)])
    write(train / "metrics-1.jsonl", data)
    write(train / "episodes-1.jsonl", events)
    return data


@pytest.fixture
def lab(tmp_path):
    import hashlib
    import json

    base = tmp_path / "trial"
    source = {f"v{v}.npz": hashlib.sha256(str(v).encode()).hexdigest() for v in (21617, 21618)}
    code = {tag: {"ppo_learner.py": tag, "clip_reference_trial.py": "helper"} for tag in "AB"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(code=code, source=source)))
    for tag in cost.ORDER:
        controlled_block(base, tag, source)
    (base / "source.json").write_text(json.dumps(dict(
        source=source, arms=list(cost.ORDER), updates=18, private=True,
        manifest_sha=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )))
    return base


def test_audit_full_controlled_quartet(lab, monkeypatch):
    monkeypatch.setattr(cost, "SAMPLES", 200)
    result = cost.report(lab)
    assert result["pooled"]["changes"]["decisions_pct"]["delta"] == 0.
    assert result["low_background"] == result["pooled"]
    assert result["pooled"]["arms"]["B"]["intervals"] == 32
    assert result["pooled"]["changes"]["prepass_s"]["delta"] == pytest.approx(.55)
    assert result["blocks"]["A1"]["window"]["actors_last"] == 16


@pytest.mark.parametrize("kind", ["lag", "wrong_holder", "prepass", "permutation", "game", "disk", "learner"])
def test_audit_rejects_bad_arm(lab, kind):
    import json

    entry = lab / "B1" / "train" / "metrics-1.jsonl"
    data = cost.rows(entry)
    r = data[4]
    if kind == "lag":
        r["behavior_version"] += 1
    elif kind == "wrong_holder":
        r["behavior_sha"] = r["sha"]
    elif kind == "prepass":
        r["clip_reference"]["rows"] += r["aux_backfill_rows"]
    elif kind == "permutation":
        r["minibatch_order_sha256"] = "different"
    elif kind == "game":
        path = lab / "A1-samples.json"
        sample = cost.read(path)
        sample[0]["game"] = 1
        path.write_text(json.dumps(sample))
    elif kind == "disk":
        path = lab / "A2-receipt.json"
        receipt = cost.read(path)
        receipt["preflight"]["disk_gib"] = 11.8
        path.write_text(json.dumps(receipt))
    elif kind == "learner":
        path = lab / "B2-receipt.json"
        receipt = cost.read(path)
        receipt["preflight"]["before"]["learner"] = [123]
        path.write_text(json.dumps(receipt))
    entry.write_text("".join(json.dumps(r) + "\n" for r in data))
    with pytest.raises(ValueError):
        cost.report(lab)
