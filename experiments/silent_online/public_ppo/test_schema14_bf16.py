"""CPU-only ABI 6 gates. Set S14_BF16_REFERENCE to a fresh ABI 5 build for the archive test."""
from contextlib import closing
import math
import os
from pathlib import Path
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import schema14_native as native
from schema14_collect import Collector, FrozenBehavior, Prepared, _digest, _sample
from schema14_heads import PublicPolicy
from schema14_main import MODE_DLL, MODE_MANIFEST, actor_dll
from schema14_model import PublicTrunk
from schema14_tensor import build_vocab, collate_public
from schema14_workers import _load, _panel, overlap_extension


def test_pair_order_and_rounding():
    x = np.random.default_rng(42).standard_normal((64, 256), dtype=np.float32)
    x[0, :4] = [1 + 1/256, 1 + 3/256, -1 - 1/256, -1 - 3/256]
    expected = torch.from_numpy(x).bfloat16().view(torch.int16).numpy().view(np.uint16)
    packed = native._bf16_panel(x)
    assert packed.flags.c_contiguous and packed.nbytes == x.nbytes // 2
    np.testing.assert_array_equal(packed.transpose(0, 2, 1, 3).reshape(x.shape), expected)
    x[0, 0] = np.finfo(np.float32).max
    with pytest.raises(ValueError, match="Overflow"):
        native._bf16_panel(x)


@pytest.fixture(scope="module")
def candidate():
    if not native.BF16_DLL.exists() or not native.checked_bf16():
        pytest.skip("Requires the pinned ABI 6 candidate and AVX-512 BF16")
    if torch.get_num_threads() != 1:
        pytest.skip("Set OMP_NUM_THREADS=MKL_NUM_THREADS=1 for single-thread CPU gates")
    return native.BF16_DLL


def test_fallback_and_integrity(candidate, monkeypatch):
    monkeypatch.setenv("STS2_S14_NATIVE_BF16", "1")
    assert actor_dll(MODE_MANIFEST) == MODE_DLL
    monkeypatch.setattr(native, "bf16_available", lambda dll: False)
    assert native.checked_bf16() is None
    with pytest.raises(OSError, match="unavailable"):
        native._library(candidate)
    monkeypatch.setattr(native, "BF16_SHA", "bad")
    with pytest.raises(ValueError, match="mismatch"):
        native.checked_bf16()


def log_softmax(logits):
    shifted = logits.astype(float) - float(logits.max())
    return shifted - math.log(np.exp(shifted).cumsum()[-1])


def test_publication_and_behavior(candidate):
    from test_schema14_collect import Fixture, _example, _frame
    pairs = [_example(_frame(i)) for i in (0, 1)]
    vocab = build_vocab(pairs)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        trunk = PublicTrunk(len(vocab), mode_emb=True)
        policy = PublicPolicy(256)
    actor = native.NativeActor(candidate, trunk, policy)
    behavior = FrozenBehavior(actor, 7, "test", _digest(vocab))
    with _panel(behavior) as panel, _load(panel, candidate, len(vocab), actor.config,
                                       "test", behavior.vocab_hash) as worker:
        with pytest.raises(ValueError, match="publication ABI"), _load(
                panel, MODE_DLL, len(vocab), actor.config, "test", behavior.vocab_hash):
            pytest.fail("Mixed precision publication accepted")
        collector = Collector(Fixture(), lane=0, seed=111, vocab=vocab, manifest="test")
        rows = collector.collect(2, worker)
        for row in rows:
            data = collate_public([(row.observation.public, row.observation.actions)], vocab)
            logits = actor.forward(data)["logits"]
            assert row.behavior_logp == log_softmax(logits)[row.action]
        if os.getenv("S14_BF16_REFERENCE"):
            with closing(overlap_extension().Scorer(worker.actor)) as queue:
                for mode in (0, 1):
                    for public, actions in pairs:
                        batch = collate_public([(dict(public, mode=mode), actions)], vocab)
                        data = {k: v.numpy() for k, v in batch.items()}
                        menu = Prepared(data, None)
                        token = queue.start(worker.actor, menu)
                        actual, = queue.finish([(0, menu, token)])
                        assert actual.tobytes() == actor._score_encoded(data).tobytes()


@pytest.mark.skipif(not os.getenv("S14_BF16_REFERENCE"), reason="Opt-in single-core archive benchmark")
@torch.no_grad()
def test_archived_menus(candidate):
    from test_schema14_vocab import _mixed, encode_actions, encode_public
    root = MODE_DLL.parents[1]
    state = torch.load(root / "s14-rollback-hlgauss-v16816/v16816.pt",
                       map_location="cpu", mmap=True, weights_only=True)["training"]
    vocab = state["vocab"]
    trunk, policy = PublicTrunk(len(vocab), mode_emb=True), PublicPolicy(256)
    fp, rebuilt, bf = [native.NativeActor(path, trunk, policy, behavior=state["behavior"])
                       for path in (MODE_DLL, Path(os.environ["S14_BF16_REFERENCE"]), candidate)]
    assert fp._dll.schema14_abi_version() == rebuilt._dll.schema14_abi_version() == native.MODE_ABI
    menus = []
    for frame, actions in _mixed(root / "pimc-tuning-v16916/inputs.pkl"):
        public = encode_public(frame)
        batch = collate_public([(public, encode_actions(frame, actions, public))], vocab)
        menus.append({k: v.numpy() for k, v in batch.items()})
    assert len(menus) == 500
    rng = np.random.default_rng(14)
    for mode in (1, 0):
        samples = []
        for data in menus:
            data["mode"][0] = mode
            a, b = fp._score_encoded(data), bf._score_encoded(data)
            assert a.tobytes() == rebuilt._score_encoded(data).tobytes()
            assert np.isfinite(a).all() and np.isfinite(b).all()
            x, y = log_softmax(a), log_softmax(b)
            action, logp = _sample(b, rng)
            assert logp == y[action]
            samples.append((bool(data["macro"][0]), abs(a.astype(float)-b),
                            np.exp(x) @ (x-y), a.argmax() == b.argmax()))
        for domain in (False, True, None):
            group = [s for s in samples if domain is None or s[0] == domain]
            diff = np.concatenate([s[1] for s in group])
            kl = np.mean([s[2] for s in group])
            same = sum(int(s[3]) for s in group)
            print("mode macro menus logits max mean KL same", mode, domain, len(group),
                  len(diff), diff.max(), diff.mean(), kl, same)
            assert diff.max() < .15 and diff.mean() < .015 and kl < 3e-5
            assert same / len(group) >= .97
        # Interleave backend order after warm-up. Exclude encoding and publication.
        elapsed = {fp: [], bf: []}
        for actor in (fp, bf, bf, fp, bf, fp, fp, bf):
            for data in menus:
                start = time.perf_counter_ns()
                actor._score_encoded(data)
                elapsed[actor].append((time.perf_counter_ns() - start) / 1000)
        for actor, times in elapsed.items():
            print("mode ABI mean median p90 us", mode, actor._dll.schema14_abi_version() & 255,
                  np.mean(times), *np.percentile(times, [50, 90]))
        print("speedup", np.mean(elapsed[fp]) / np.mean(elapsed[bf]))


@pytest.mark.skipif(not os.getenv("S14_BF16_REFERENCE"), reason="Opt-in CPU worker integration")
def test_worker_checkpoint_roundtrip(candidate, tmp_path, monkeypatch):
    from schema14_pipeline import Pipeline, Plan
    from schema14_workers import Workers
    from test_schema14_pipeline import Lane
    from test_schema14_collect import _example
    monkeypatch.setenv("STS2_S14_OVERLAP_NATIVE", "1")
    vocab = build_vocab([_example(Lane().reset("example"))])
    args = dict(remote=True, dll=MODE_DLL, vocab=vocab, runtime_id="fixture", seed=14,
                mode_emb=True, plan=Plan(initial_rows=4, effective_rows=4, micro_rows=2))
    fp = Pipeline(1, **args)
    with Workers(fp, Lane, 1) as fp.workers:
        fp.step()
        fp.save(tmp_path / "v1.pt")
    bf = Pipeline(1, **args, bf16=True, resume=tmp_path / "v1.pt")
    assert bf.collection_dll == candidate and bf.manifest == fp.manifest
    with Workers(bf, Lane, 1) as bf.workers:
        assert [row["policy_lag"] for row in bf.run_block(2)] == [1, 1]
        bf.save(tmp_path / "v3.pt")
    resumed = Pipeline(1, **args, resume=tmp_path / "v3.pt")
    assert resumed.collection_dll == MODE_DLL and resumed.run.version == 3
