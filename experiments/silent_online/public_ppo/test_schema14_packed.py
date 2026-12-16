"""Checks for the numeric path without starting a host or accelerator."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from schema14_packed import Encoder, compact, gather
from schema14_learner import Observation
from schema14_model import PublicTrunk
from schema14_tensor import build_vocab, collate_public


def examples():
    for i in (0, 1, 2):
        public = dict(macro=i == 0, refs={"x": 0},
                      records=[{"hp": 42 - i, "card": "A", "delta": 0}] +
                              [{"hp": -5}] * i)
        actions = dict(records=[{"verb": "play"}] * (i+1), refs=[(i, -1)] * (i+1),
                       bindings=[SimpleNamespace(kind="play")] * (i+1))
        yield public, actions


def test_packed_public_and_sparse_backward():
    pairs = list(examples())
    vocab = build_vocab(pairs)
    encode = Encoder(vocab)
    observations = [compact(Observation(0, 0, i, p, a, (1,), (2,)), encode(p, a))
                    for i, (p, a) in enumerate(pairs)]
    dense = collate_public(pairs, vocab)
    actual = gather(observations)
    assert all(torch.equal(actual[key], val) for key, val in dense.items())
    sparse = gather(observations, sparse=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = PublicTrunk(len(vocab), 32, 2, 4, 64)
    other = deepcopy(model)
    first, second = model(dense), other(sparse)
    torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
    for result in (first, second):
        sum(v.square().mean() for v in result.values()).backward()
    for x, y in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5)


def test_packed_rejects_bad_ref_and_unknown():
    pairs = list(examples())
    encode = Encoder(build_vocab(pairs))
    p, a = pairs[0]
    a["refs"] = [(1, -1)]
    with pytest.raises(ValueError, match="reference"):
        encode(p, a)
    a["refs"] = [(0, -1)]
    p["records"][0]["card"] = "unknown"
    with pytest.raises(ValueError, match="Unknown"):
        encode(p, a)


@pytest.mark.parametrize("order", [[1, 0], [1], [0]])
def test_shard_targets_routes_and_live_gradients(order):
    from dataclasses import replace
    from functools import partial
    from schema14_learner import Decision, Learner
    from schema14_heads import PublicPolicy
    from schema14_value import ValueBranch
    from schema14_packed import prefetch
    from schema14_shard import encode, decode

    pairs = list(examples())[::-1]
    pairs[0][0]["records"].extend([
        dict(role="past_enemy", age=2, hp=2), dict(role="past_enemy", age=1, hp=3),
        dict(role="history", age=2, id="A"), dict(role="history", age=1, id="B")])
    pairs[1][0]["records"].append(dict(role="history", age=1, id="B"))
    vocab = build_vocab(pairs)
    encoder = Encoder(vocab)
    obs = [compact(Observation(0, 0, i, p, a, (1, 2), (0, 1)), encoder(p, a))
           for i, (p, a) in enumerate(pairs)]
    # Include the final macro decision and use the medium-length combat row as cut.
    obs[1], obs[2] = replace(obs[2], step=1), replace(obs[1], step=2)
    rows = [Decision(obs[0], 1, 0, -1.2, .5), Decision(obs[1], 0, 0, 0., 1., cut_successor=obs[2])]
    stream = dict(lane=0, last_version=0, manifest="test")
    payload = encode(rows, stream)
    with pytest.raises(ValueError, match="private episode"):
        encode([rows[0], replace(rows[1], cut_successor=replace(obs[2], future_ids=(2, 1)))],
               stream)
    decoded, restored = decode(payload, 0, 0, "test")
    assert restored == stream
    for o in [r.observation for r in decoded] + [decoded[-1].cut_successor]:
        item = o.public['packed']
        age = item['history_age']
        assert item['short_size'] == int((age == 0).sum()) + int((age > 0).any()) + int((age < 0).any())
    with pytest.raises(ValueError):
        decode(payload, 1, 0, "test")
    with pytest.raises(ValueError):
        decode(payload[:-1], 0, 0, "test")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = Learner(partial(collate_public, vocab=vocab), PublicTrunk(len(vocab), 16, 2, 4, 32),
                        PublicPolicy(16), ValueBranch(3, 2, 16))
        torch.nn.init.normal_(model.critic.fut_out.weight, std=.1)
    other = deepcopy(model)
    options = dict(behavior_version=0, batch_size=2, gamma=1, combat_lambda=.95, macro_lambda=.95)
    expected = model.targets(rows, **options)
    actual = other.targets(decoded, packed=True, **options)
    assert not any(t.requires_grad for t in vars(actual).values())
    torch.testing.assert_close(vars(expected), vars(actual), atol=2e-6, rtol=2e-5)
    indices = torch.tensor(order)
    loss, stats = model.loss(rows, expected, indices)
    batches = list(prefetch([r.observation for r in decoded], torch.tensor([1, 0]),
                            [indices], torch.device("cpu")))
    inputs, aux = batches[0]
    assert aux["private"].size(1) == 1
    assert aux["private_owner"].tolist() == [0] * len(order)
    assert inputs["action_offsets"][-1] == len(inputs["action_ids"])
    assert inputs["board_offsets"].dtype == torch.int32
    valid = inputs.get("short_valid", inputs["valid"])
    assert torch.equal(inputs["board_offsets"].diff(), valid.sum(1) + 1)
    checks = []
    got, metrics = other.loss(decoded, actual, indices, prepared=batches[0], checks=checks)
    assert torch.stack(checks).all()
    torch.testing.assert_close(loss, got, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(stats, metrics, atol=2e-6, rtol=2e-5)
    loss.sum().backward()
    got.sum().backward()
    assert other.actor.trunk.cls.grad.abs().sum() > 0
    if 0 in order:
        assert other.actor.trunk.history.weight.grad.norm() > 0
    for x, y in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=3e-6, rtol=2e-5)


def test_cached_feature_bytes_are_not_shared_across_exports_or_vocabularies():
    pairs = list(examples())
    vocab = build_vocab(pairs)
    encoder = Encoder(vocab)
    first = encoder(*pairs[0])
    first["public_ids"].fill(-1)
    first["public_weights"].fill(99)
    second = encoder(*pairs[0])
    assert (second["public_ids"] >= 0).all() and (second["public_weights"] < 99).all()
    if encoder.compiled:
        assert encoder.packed_record.cache_info().hits > 0
    remap = {k: len(vocab) - i if i else 0 for k, i in vocab.items()}
    third = Encoder(remap)(*pairs[0])
    assert (second["public_ids"] != third["public_ids"]).any()


def test_single_worker_bundle_acknowledgement_and_corruption():
    from schema14_workers import _bundle, _receive
    from schema14_shard import encode
    from schema14_learner import Decision
    replies = []
    conn = SimpleNamespace(send=replies.append)
    behavior = SimpleNamespace(version=3, manifest="test")
    pairs = list(examples())
    encoder = Encoder(build_vocab(pairs))
    payloads = []
    for i, (p, a) in enumerate(pairs):
        obs = compact(Observation(i, 0, 0, p, a, (), ()), encoder(p, a))
        payloads.append(encode([Decision(obs, 0, 3, 0., 0., terminal=True)],
                               dict(lane=i, manifest="test", last_version=3, episodes=[i])))
    with _bundle(payloads) as (name, sizes, crc):
        for bad in ((1, name, sizes, crc ^ 1), (1, name, sizes[:-1], crc)):
            with pytest.raises(ValueError):
                _receive(conn, bad, 1, (0, 1, 2), behavior, 1)
        assert not replies
        result = _receive(conn, (1, name, sizes, crc), 1, (0, 1, 2), behavior, 1)
        assert replies == [1]
        assert [stream["episodes"] for _, _, stream, _ in result] == [[0], [1], [2]]

    # The outer checksum is valid. A bad inner layout should expose the actual
    # failure, even though its traceback outlives the shared-memory context.
    payloads[0][0] ^= 1
    with _bundle(payloads) as descriptor:
        with pytest.raises(ValueError, match="lane shard"):
            _receive(conn, (2, *descriptor), 2, (0, 1, 2), behavior, 1, flat=True)


def test_lane_metadata_does_not_pin_bulk_features():
    import numpy as np
    from schema14_shard import encode, decode_flat, FlatBatch
    from schema14_rows import Decision
    pairs = list(examples())
    encoder = Encoder(build_vocab(pairs))
    p, a = pairs[0]
    obs = compact(Observation(0, 0, 0, p, a, (), ()), encoder(p, a))
    data = encode([Decision(obs, 0, 3, 0., 0., terminal=True)],
                  dict(lane=0, manifest="test", last_version=3))
    shard, _ = decode_flat(data, 0, 3, "test")
    # The source mapping can disappear immediately after decode.
    data.clear()
    def backing(array):
        while isinstance(array, np.ndarray) and array.base is not None:
            array = array.base
        return array.obj if isinstance(array, memoryview) else array
    assert backing(shard.ids) is backing(shard.weights)
    for array in (shard.traj, shard.macro, shard.action, shard.terminal, shard.step,
                  shard.logp, shard.reward, shard.act_widths, shard.act_counts, shard.sizes):
        assert backing(array) is not backing(shard.ids)
    ids = shard.ids.copy()
    batch = FlatBatch([shard])
    assert len(shard) == 1 and shard.ids is shard.weights is None
    assert batch.ids.tobytes() == ids.tobytes()
    batch.validate(3)


def test_flat_batch_gpu_generation_and_chain_rule_private_parity():
    from copy import deepcopy
    from dataclasses import replace
    from functools import partial
    from schema14_learner import Decision, Learner
    from schema14_heads import PublicPolicy
    from schema14_value import ValueBranch
    from schema14_shard import encode, decode, decode_flat, FlatBatch
    from schema14_training import Plan, ScratchTraining

    def make_pair(i):
        recs = [{"hp": 40 - i, "card": "A" if i % 2 == 0 else "B", "delta": i % 3}]
        recs += [{"hp": -5 + (i % 4), "card": "B"}] * (1 + (i % 3))
        if i % 5 != 0:
            recs.append(dict(role="history", age=1, id="A"))
            if i % 2 == 0:
                recs.append(dict(role="history", age=2, id="B"))
            if i % 3 != 0:
                recs.append(dict(role="past_enemy", age=1, hp=10 + i))
        n_act = 1 + (i % 4)
        refs = [(0, 1 if n_act > 1 else -1) if j % 2 == 0 else (-1, -1) for j in range(n_act)]
        return (dict(macro=(i % 4 == 0), refs={"x": 0}, records=recs),
                dict(records=[{"verb": "play" if j % 2 == 0 else "end"} for j in range(n_act)],
                     refs=refs, bindings=list(range(n_act))))

    pairs = [make_pair(i) for i in range(18)]
    vocab = build_vocab(pairs)
    enc = Encoder(vocab)
    payloads = []
    for lane in range(2):
        rows = []
        for j in range(8):
            p_i, a_i = pairs[(lane * 9 + j) % len(pairs)]
            p_i = dict(p_i, mode=1 - lane)
            traj, step = j // 4, j % 4
            f_ids = (1, 2) if traj == 0 else (2, 1, 2)
            f_slots = (0, 1) if traj == 0 else (1, 0, 2)
            b = enc(p_i, a_i)
            obs = compact(Observation(lane, traj, step, p_i, a_i, f_ids, f_slots), b,
                          flat=enc._last_flat)
            term = (step == 3) and not (lane == 0 and j == 7)
            cut = None
            if lane == 0 and j == 7:
                p_c, a_c = pairs[17]
                cb = enc(p_c, a_c)
                cut = compact(Observation(lane, traj, step + 1, p_c, a_c, f_ids, f_slots), cb,
                              flat=enc._last_flat)
            rows.append(Decision(obs, 0, 0, -0.4, 0.1 * (j % 3), terminal=term, cut_successor=cut))
        payloads.append(encode(rows, dict(lane=lane, last_version=0, manifest="m")))

    legacy_rows, flat_shards = [], []
    for lane, payload in enumerate(payloads):
        dec_rows, _ = decode(payload, lane, 0, "m")
        legacy_rows.extend(dec_rows)
        sh, _ = decode_flat(payload, lane, 0, "m")
        flat_shards.append(sh)
    flat_batch = FlatBatch(flat_shards)

    def factory():
        m = Learner(partial(collate_public, vocab=vocab),
                    PublicTrunk(len(vocab), width=32, layers=2, heads=4, ffn=64),
                    PublicPolicy(32), ValueBranch(4, 4, 32))
        torch.nn.init.normal_(m.critic.fut_out.weight, std=0.1)
        return m

    plan = Plan(initial_rows=16, effective_rows=8, micro_rows=4, half_life=1000)
    run_ref = ScratchTraining(factory, seed=99, manifest="m", plan=plan, device="cpu")
    run_new = deepcopy(run_ref)
    m_ref = run_ref.update(legacy_rows)
    m_new = run_new.update(flat_batch)
    for domain in ("practice_combat", "full_combat"):
        assert m_new[domain + "_choices"] == 6
        for field in ("start_kl", "behavior_kl", "clip"):
            key = domain + "_" + field
            assert m_new[key] == pytest.approx(m_ref[key], abs=5e-6)
    assert abs(m_ref["loss"] - m_new["loss"]) < 5e-6
    assert abs(m_ref["peak_grad_norm"] - m_new["peak_grad_norm"]) < 5e-6
    for k, v_ref in run_ref.learner.state_dict().items():
        torch.testing.assert_close(v_ref, run_new.learner.state_dict()[k], atol=5e-6, rtol=5e-5)
    for k, v_ref in run_ref.ema.items():
        torch.testing.assert_close(v_ref, run_new.ema[k], atol=5e-6, rtol=5e-5)
