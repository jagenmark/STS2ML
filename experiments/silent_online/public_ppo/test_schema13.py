"""CPU release gates for the paired Schema 13 migration and its active residuals."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys

import settings
import numpy as np
import pytest
import torch

import schema12_features as f12
import schema12_model as m12
import schema12_native as n12
import schema13_features as f13
import schema13_model as m13
import schema13_native as n13
from convert_s12_to_s13 import publish_pair
from schema10_features import ADDRESS, HEADER
from schema12_torch import Net12
from schema13_torch import Net13


ARCHIVE = settings.REPO / "artifacts/public-ppo-schema12-v114-main/unblock-v9345"
SOURCE = ARCHIVE / "v9345.migrated.npz"
RUNTIME = Path(os.getenv("PUBLIC_PATCH_RUNTIME") or settings.REPO / "artifacts/public-ppo-schema11-v114-parity4-staging")


@pytest.fixture(scope="module")
def rows():
    with (ARCHIVE / "observations.pkl").open("rb") as stream:
        return [row for group in pickle.load(stream) for row in group]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    protocol = json.loads((ARCHIVE / "protocol.json").read_text())
    result = m13.warm_start_s13_from_s12(SOURCE, expected_sha256=m13.STAGED_SHA256, generation=9345,
                                         runtime_identity={k: protocol[k] for k in ("host", "runtime_sha256")})
    path = tmp_path_factory.mktemp("pair") / "v000.npz"
    publish_pair(path, result)
    return path


def load_net(cls, weights):
    torch.set_num_threads(1)
    net = cls(int(weights["width"]), int(weights["heads"]), layers=int(weights["layers"]))
    net.load_state_dict({k: torch.from_numpy(weights[k]) for k in net.state_dict()})
    return net


def inputs(codec, batch, packed=False):
    arrays = codec.collate(batch)
    if packed:
        offsets = np.pad(arrays[4].sum(1).cumsum(), (1, 0)).astype(np.int32)
        arrays = (*arrays, offsets)
    return tuple(map(torch.from_numpy, arrays))


def numpy_outputs(net, args):
    with torch.no_grad():
        return tuple(v.numpy() for v in net(*args, training_heads=True))


def activated(weights):
    rng = np.random.default_rng(411)
    return dict(weights, ctx_skip=rng.normal(0, 0.0005, weights["ctx_skip"].shape).astype(np.float32),
                deck_out=rng.normal(0, 0.1, m13.RANK).astype(np.float32))


@pytest.fixture(scope="module")
def initial(pair, tmp_path_factory):
    # Exercise the actual CPU learner handshake and mmap publication before comparing policies.
    from behavior_weights import read_view
    folder = tmp_path_factory.mktemp("published")
    cmd = [sys.executable, str(settings.CODE / "ppo_timed.py"), "learner", str(folder),
           "0", "-", "1", "0", "cpu", str(pair)]
    run = subprocess.run(cmd, input='{"mode":"done"}\n', capture_output=True, text=True, timeout=90,
                         env=dict(os.environ, PUBLIC_MODEL_SCHEMA="13", PUBLIC_PATCH_RUNTIME=str(RUNTIME),
                                  PUBLIC_MODEL_WIDTH="256", PUBLIC_MODEL_HEADS="8", PUBLIC_MODEL_LAYERS="4"))
    assert run.returncode == 0, run.stderr
    handshake = json.loads(run.stdout.splitlines()[0])
    assert handshake["adam_states"] == handshake["ema_steps"] == 0
    path = folder / "v000.npz"
    mapped = read_view(path, handshake["sha"], handshake["behavior_view"])
    with np.load(pair) as converted, np.load(path) as published:
        for name in m13.shapes(256):
            np.testing.assert_array_equal(mapped[name], converted[name])
            np.testing.assert_array_equal(published["ema__" + name], converted["ema__" + name])
    return path


@pytest.mark.parametrize("ema", [False, True])
def test_frozen_migration(initial, rows, ema):
    with np.load(SOURCE) as src, np.load(initial) as dst:
        a, b = m12.load_weights(src, ema=ema), m13.load_weights(dst, ema=ema)
    net12, net13 = load_net(Net12, a), load_net(Net13, b)
    maxima = {}
    assert len(rows) == 512
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        for backend, old, new in (
                ("NumPy", m12.infer_numpy(a, batch, all_values=True), m13.infer_numpy(b, batch, all_values=True)),
                ("Torch", numpy_outputs(net12, inputs(f12, batch)), numpy_outputs(net13, inputs(f13, batch))),
                ("DLL", n12.infer_native(n12.library(), a, batch, all_values=True),
                 n13.infer_native(n13.library(), b, batch, all_values=True))):
            np.testing.assert_array_equal(old[0] > -1e6, new[0] > -1e6)
            np.testing.assert_array_equal(old[0].argmax(1), new[0].argmax(1))
            delta = [np.max(np.abs(x-y)) for x, y in zip(old, new, strict=True)]
            maxima[backend] = np.maximum(maxima.get(backend, 0), delta)
        # Expose the other critic on macro rows without changing any record bytes.
        both = [(bytes([1]) + r[0][1:], *r[1:]) for r in batch]
        for backend, old, new in (
                ("NumPy", m12.infer_numpy(a, both, with_value=True)[1], m13.infer_numpy(b, both, with_value=True)[1]),
                ("DLL", n12.infer_native(n12.library(), a, both, with_value=True)[1],
                 n13.infer_native(n13.library(), b, both, with_value=True)[1])):
            maxima[backend][1] = max(maxima[backend][1], np.max(np.abs(old - new)))
    print("raw/EMA", ema, "migration maxima", maxima)
    assert all(np.max(errors) < 1e-5 for errors in maxima.values())


def synthetic(phase="card_reward", cards=(1, 1, 3), choices=4, combat=False, masked=()):
    # Build wire records directly so empty/singleton decks and huge menus stay deterministic.
    record = f12.record
    roots = [record("phase/" + phase, {}), record("deck", {}) + b"".join(
        record("deck_card", {"id": "CARD.BACKFLIP" if c == 1 else "CARD.DEADLY_POISON", "upgrades": c // 2})
        for c in cards)]
    if cards:
        roots.append(record("pile_attention", {}))
    raw = HEADER.pack(combat, len(roots), 0) + struct.pack(f"<{len(roots)}H", *(
        len(group) // f12.RECORD.size for group in roots)) + b"".join(roots)
    docs = [ADDRESS.pack(-1, -1) + record("action/choose_option", {"index": i, "price": i % 3})
            for i in range(choices)]
    prior = -0.015 * np.arange(choices, dtype=np.float32)
    prior[list(masked)] = -1e6
    return raw, docs, prior


@pytest.mark.parametrize("sparse", [False, True])
def test_compact_learner_matches_raw_rows_and_auxiliary_examples(rows, sparse, monkeypatch):
    from ppo_learner import GenerationBatch10, pack_transfer
    from rollout_shard import TrainingBoard, expand_row
    from ppo_timed import defer_rollout
    from schema13_packed import pool_plan
    from sparse_wire import SparseBoard, library

    if sparse and library() is None:
        pytest.skip("Build the optional AVX-512 codec")

    assert defer_rollout(6 * 2**30, 2 * 2**30)
    assert not defer_rollout(8 * 2**30, 2 * 2**30)
    codec = SparseBoard if sparse else TrainingBoard
    compact = [(codec.pack(row[0]), *row[1:]) for row in rows]
    assert all(expand_row(c)[0] == r[0] for c, r in zip(compact, rows, strict=True))
    for packed in (False, True):
        baseline = GenerationBatch10([*rows, rows[0]], "cpu", packed_attention=packed)
        actual = GenerationBatch10([*compact, rows[0]], "cpu", packed_attention=packed)
        assert actual.compact == (not sparse)
        assert actual.needs_expansion and not baseline.needs_expansion
        np.testing.assert_array_equal(baseline.map_select_mask(), actual.map_select_mask())
        np.testing.assert_array_equal(baseline.token_counts(len(rows)), actual.token_counts(len(rows)))
        indices = [len(rows), 7, 0, len(rows), len(rows) - 1, 2, 7]
        expected_arrays = baseline.collate(indices)
        for expected, result in zip(expected_arrays, actual.collate(indices), strict=True):
            np.testing.assert_array_equal(expected, result)
        # Only the fast packed transfer replaces the seven raw pooling arrays.
        # Check every layout against the same dense reference, irrespective of
        # the caller's live learner flags, including repeated and auxiliary rows.
        modes = [(False, False), (True, False), (True, True)] if packed else [(False, False)]
        for fast, gather in modes:
            monkeypatch.setenv("PUBLIC_SCHEMA13_GPU_FAST", str(int(fast)))
            monkeypatch.setenv("PUBLIC_SCHEMA13_GATHER_GRADIENT", str(int(gather)))
            transferred = expected_arrays
            if fast:
                plan = pool_plan(expected_arrays[16:23], gather_gradient=gather)
                transferred = (*expected_arrays[:16], *plan, *expected_arrays[23:])
            for batch in (actual, baseline):
                packed_cpu, views = pack_transfer(batch.collate(indices, transfer=True), pin_memory=False)
                for expected, (start, size, dtype, shape) in zip(transferred, views, strict=True):
                    assert start % 256 == 0
                    staged = packed_cpu[start:start + size].view(dtype).view(shape).numpy()
                    assert staged.dtype == expected.dtype and staged.shape == expected.shape
                    assert staged.tobytes() == expected.tobytes()


def test_paired_diagnostic_uses_current_value_and_behavior_predictions(initial):
    from copy import deepcopy
    from ppo_learner import inspect_partition

    with np.load(initial) as archive:
        behavior = load_net(Net13, m13.load_weights(archive))
    current = deepcopy(behavior)
    batch = inputs(f13, [synthetic("shop"), synthetic("card_reward", choices=3)])
    selected = torch.tensor([2, 1])
    with torch.no_grad():
        current.value_bias[..., 0] += 5
        logits, value, macro = behavior(*batch, all_values=True)
        expected = logits.log_softmax(-1)[torch.arange(2), selected], value, macro
        baseline = current(*batch, all_values=True)[1]
        assert not torch.equal(value, baseline)
        for other, results in ((None, expected), (current, (*expected, baseline))):
            actual = inspect_partition(behavior, batch, selected, current=other)
            for a, b in zip(actual, results, strict=True):
                assert torch.equal(a, b)


def test_choice_diagnostics_reuse_existing_pass_and_exclude_blocked_actions():
    from ppo_learner import inspect_partition, choice_diagnostics

    batch = inputs(f13, [synthetic(choices=3, masked=(2,)), synthetic(choices=2, masked=(1,)),
                         synthetic(choices=4), synthetic(combat=True, choices=2)])
    probs = torch.tensor([[.5, .5, 0, 0], [1., 0, 0, 0], [.25] * 4, [.9, .1, 0, 0]])
    assert torch.equal(batch[13], probs > 0)
    calls = []

    def model(*args, **kwargs):
        calls.append(kwargs)
        return probs.log(), torch.arange(4), torch.arange(4)

    actions = torch.tensor([1, 0, 2, 0])
    ordinary = inspect_partition(model, batch, actions)
    observed = inspect_partition(model, batch, actions, choices=True)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert all(torch.equal(x, y) for x, y in zip(ordinary, observed[:3], strict=True))
    stats = observed[3].numpy()
    result = choice_diagnostics(stats, batch[14].numpy())
    assert result["macro_normalized_entropy"] == pytest.approx(1.)
    assert result["macro_forced_fraction"] == pytest.approx(1/3)
    assert result["macro_choice_count"] == 2
    assert result["macro_top_probability"] == pytest.approx(.375)
    assert result["combat_normalized_entropy"] == pytest.approx(.46899559)
    assert result["combat_top_probability"] == pytest.approx(.9)
    assert result["combat_forced_fraction"] == 0
    forced = choice_diagnostics(stats[1:2], np.array([False]))
    assert forced["combat_forced_fraction"] is None
    assert forced["macro_forced_fraction"] == 1 and forced["macro_choice_count"] == 0
    assert forced["macro_normalized_entropy"] is forced["macro_top_probability"] is None
    json.dumps(forced, allow_nan=False)


def test_sparse_plan():
    batch = [synthetic("shop", choices=34, masked=(0, 17)), synthetic(cards=()),
             synthetic("rest_site", cards=(2,), choices=2), synthetic(combat=True)]
    arrays = f13.collate(batch)
    for a, b in zip(arrays[:23], f12.collate(batch), strict=True):
        np.testing.assert_array_equal(a, b)
    rows, decks, owners, tiles, index = arrays[23:]
    assert len(rows) == 4 and len(set(rows)) == 4
    np.testing.assert_array_equal(decks, [[1, 2, 3], [4, 0, 0]])
    np.testing.assert_array_equal(owners, [0, 0, 1])
    active = np.flatnonzero(index)
    np.testing.assert_array_equal(tiles.ravel()[index[active]-1], active)
    np.testing.assert_array_equal(active, [*range(1, 17), *range(18, 34), 38, 39])
    for case in (synthetic(choices=2, masked=[1]), synthetic("combat_play"), synthetic(cards=())):
        assert not f13.collate([case])[-1].any()


def probabilities(logits):
    exp = np.exp(logits.astype(np.float64) - logits.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def test_active_backends(initial, rows):
    with np.load(initial) as archive:
        raw = m13.load_weights(archive)
        ema = m13.load_weights(archive, ema=True)
    from benchmark_schema13 import subset_menu
    large = subset_menu(rows)
    assert len(large[1]) == 1024 and len(large[1][-1]) == ADDRESS.size + 11 * f13.RECORD.size
    large[2][[1, 1000]] = -1e6
    batches = [[large],
               [synthetic("rest_site"), synthetic("shop", cards=())],
               [synthetic("map_select"), synthetic(combat=True), synthetic("shop", cards=(2,))],
               [synthetic(combat=True), synthetic("rest_site", cards=(3,)), synthetic("shop"), rows[0]]]
    for weights in (activated(raw), activated(ema), activated(raw)):
        net = load_net(Net13, weights)
        for batch in batches:
            ref = m13.infer_numpy(weights, batch, all_values=True)
            result = [numpy_outputs(net, inputs(f13, batch, packed))[:3] for packed in (True, False)]
            for borrow in (False, True, True):
                result.append(tuple(x.copy() for x in n13.infer_native(n13.library(), weights, batch,
                                                                       all_values=True, borrow=borrow)))
            for logits, value, macro in result:
                np.testing.assert_allclose(logits, ref[0], atol=3.2e-4, rtol=0)
                np.testing.assert_allclose(probabilities(logits), probabilities(ref[0]), atol=2e-5, rtol=0)
                np.testing.assert_allclose([value, macro], ref[1:], atol=1e-5, rtol=0)
                np.testing.assert_array_equal(logits > -1e6, ref[0] > -1e6)


def test_trainability(initial):
    with np.load(initial) as archive:
        net = load_net(Net13, m13.load_weights(archive))
    batch = [synthetic("shop"), synthetic("rest_site", cards=(3, 1))]
    a = inputs(f13, batch)
    # Exercise every correction channel independently, including channels absent in the capture.
    a[9][:, 241:] = torch.randn((len(a[9]), 47), generator=torch.Generator().manual_seed(411))
    opt = torch.optim.SGD(net.parameters(), lr=1e-3)
    for step in (0, 1):
        opt.zero_grad()
        logits, value = net(*a)
        (logits[:, 1].sum() + value.sum()).backward()
        norms = [p.grad.norm().item() for p in (net.ctx_skip, net.deck_out, net.deck_q)]
        norms.extend(v.norm().item() for v in net.deck_kv.grad.chunk(2, 1))
        print("gradient norms skip/out/Q/K/V", step, norms)
        assert np.isfinite(norms).all() and min(norms[:2]) > 0
        assert torch.all(net.fields.grad[241:].norm(dim=1) > 0)
        if step:
            assert min(norms[2:]) > 0
        else:
            assert max(norms[2:]) == 0
            opt.step()


def test_deck_permutation_and_learning():
    torch.set_num_threads(1)
    torch.manual_seed(411)
    net = Net13(128, 4, layers=1)
    # Isolate the deck read: the inherited policy may otherwise solve some
    # labels just by reading the backbone's pooled deck token.
    with torch.no_grad():
        net.policy_out.zero_()
    for name, p in net.named_parameters():
        p.requires_grad_(name in ("deck_q", "deck_kv", "deck_out"))
    rng = np.random.default_rng(411)
    # Identical offers with opposite labels. Hold out deck sizes and permutations.
    def dataset(sizes):
        samples, labels = [], []
        for n in sizes:
            for label, (a, b) in enumerate(((1, 3), (3, 1))):
                cards = rng.permutation([a] * n + [b]).tolist()
                samples.append(synthetic(cards=cards, choices=2))
                labels.append(label)
        return inputs(f13, samples), torch.tensor(labels)

    train, labels = dataset(range(3, 9))
    test, target = dataset(range(9, 15))
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=0.01)
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(*train)[0], labels)
        loss.backward()
        opt.step()
    with torch.no_grad():
        accuracy = (net(*test)[0].argmax(1) == target).float().mean().item()
    assert accuracy >= 0.9
    pair = inputs(f13, [synthetic(cards=(1, 3, 1, 3)), synthetic(cards=(3, 1, 3, 1))])
    logits, _ = net(*pair)
    torch.testing.assert_close(logits[0], logits[1], rtol=0, atol=1e-5)
    with torch.no_grad():
        net.deck_out.zero_()
        ablated = (net(*test)[0].argmax(1) == target).float().mean().item()
    assert ablated == 0.5
    print("held-out deck-dependent accuracy", accuracy, "ablated", ablated)



def test_native_library_tracks_overrides_and_relative_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(n13, "_library", lambda mode, paths: tuple(map(Path, paths)))
    monkeypatch.setenv("PUBLIC_SCHEMA13_INFERENCE", "native")
    pinned = tmp_path / "pinned.dll"
    monkeypatch.setenv("PUBLIC_SCHEMA13_DLL", str(pinned))
    assert n13.library() == (pinned,)
    monkeypatch.setenv("PUBLIC_SCHEMA13_DLL", "local.dll")
    for folder in (tmp_path, tmp_path.parent):
        monkeypatch.chdir(folder)
        assert n13.library() == (folder / "local.dll",)
    monkeypatch.setenv("PUBLIC_SCHEMA13_INFERENCE", "numpy")
    assert n13.library() is None


def test_token_panels_match_prepacked_actor(initial, rows):
    candidate = Path(os.getenv("PUBLIC_SCHEMA13_DLL") or n13.DLL)
    dll = n13._library("native", (candidate.resolve(),))
    if not (candidate.match("schema13_tokens*.dll") or hasattr(dll, "schema13_panel_status")
            or hasattr(dll, "schema13_memo_hits")):
        pytest.skip("Set PUBLIC_SCHEMA13_DLL to the Schema 13 token panel build")
    with np.load(initial) as checkpoint:
        weights = activated(m13.load_weights(checkpoint, ema=True))
    shapes = m13.actor_shapes(256, 4)
    engines = []
    for path in (n13.DLL, candidate):
        dll = n13._library("native", (path.resolve(),))
        engine = n13.NativeForward(dll, (256, 8, 4), shapes)
        engine.bind(weights, shapes)
        engines.append(engine)
    for size in range(1, 5):
        for start in range(0, len(rows), size):
            batch = rows[start:start + size]
            old, new = (engine(batch, with_value=True, all_values=True, borrow=True) for engine in engines)
            for a, b in zip(old, new, strict=True):
                np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))

    # A large card-selection menu must not change another observation's
    # reduction order. Check the original one-row kernel on both sides
    # of 56 choices per domain, including rows large enough on their own.
    board, docs, prior, *_ = max((r for r in rows if r[0][0] == 1), key=lambda r: len(r[1]))

    def menu(n):
        return board, (list(docs) * n)[:n], np.tile(prior, n)[:n]

    for sizes in ((5, 50), (5, 51), (128, 5), (2, 128, 9), (9, 5, 2, 128)):
        batch = [menu(n) for n in sizes]
        for cache in (False, True):
            logits, values, macro = engines[1](batch, with_value=True, all_values=True, borrow=cache)
            for i, row in enumerate(batch):
                ref, v, m = engines[0]([row], with_value=True, all_values=True, borrow=False)
                assert logits[i, :sizes[i]].tobytes() == ref[0].tobytes()
                assert values[i].tobytes() == v[0].tobytes()
                assert macro[i].tobytes() == m[0].tobytes()


def test_single_board_reuse(initial, rows):
    """Compare changed history, priors, input tokens and model generations."""
    candidate = Path(os.getenv("PUBLIC_SCHEMA13_DLL") or n13.DLL)
    dll = n13._library("native", (candidate.resolve(),))
    if not hasattr(dll, "schema13_memo_hits"):
        pytest.skip("Set PUBLIC_SCHEMA13_DLL to a -ReuseBoards build")
    shapes = m13.actor_shapes(256, 4)
    with np.load(initial) as checkpoint:
        weights = activated(m13.load_weights(checkpoint, ema=True))
    reference = n13.NativeForward(n13._library("native", (n13.DLL.resolve(),)), (256, 8, 4), shapes)
    test = n13.NativeForward(dll, (256, 8, 4), shapes)

    def counters():
        return dll.schema13_memo_probes(test.handle), dll.schema13_memo_hits(test.handle)

    def compare(batch, *, borrow=True):
        expected, actual = (fw(batch, with_value=True, all_values=True, borrow=borrow) for fw in (reference, test))
        for x, y in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))
        return tuple(v.tobytes() for v in actual)

    # Old commands are stored before the token payload. Removing one of
    # these leaves every transformer input unchanged but affects the context.
    choices = [r for r in rows if r[0][0] and HEADER.unpack_from(r[0])[1] <= 40 and HEADER.unpack_from(r[0])[2] >= 2]
    assert choices
    board, docs, prior, *_ = choices[0]
    domain, groups, old = HEADER.unpack_from(board)
    offset = HEADER.size + 2 * groups
    trimmed = HEADER.pack(domain, groups, old - 1) + board[HEADER.size:offset] + board[offset + f12.RECORD.size:]
    for model in (weights, dict(weights, qkv0=-weights["qkv0"]), weights):
        for fw in (reference, test):
            fw.bind(model, shapes)
        assert counters() == (0, 0)
        first = compare([choices[0]])
        assert counters() == (1, 0)
        compare([(trimmed, docs, prior)])
        shifted = compare([(board, docs, prior + np.float32(0.5))])
        assert first[0] != shifted[0]
        assert counters() == (3, 2)
        compare([choices[0]], borrow=False)
        compare(choices[:2] if len(choices) >= 2 else choices * 2)
        compare([synthetic()])
        assert counters() == (3, 2)
        for row in choices[:32]:
            compare([row])
            compare([row])


def test_shared_panels_rebind_and_fallback(initial, rows):
    """Reuse only an exact model match. A previous reader survives a rebind."""
    from multiprocessing.shared_memory import SharedMemory

    candidate = Path(os.getenv("PUBLIC_SCHEMA13_DLL") or n13.DLL)
    dll = n13._library("native", (candidate.resolve(),))
    if not hasattr(dll, "schema13_panel_status"):
        pytest.skip("Set PUBLIC_SCHEMA13_DLL to a -SharePanels build")
    shapes = m13.actor_shapes(256, 4)
    with np.load(initial) as checkpoint:
        a = activated(m13.load_weights(checkpoint, ema=True))
    b = dict(a, qkv0=-a["qkv0"])
    writer, reader = (n13.NativeForward(dll, (256, 8, 4), shapes) for _ in range(2))
    control = n13.NativeForward(n13._library("native", (n13.DLL.resolve(),)), (256, 8, 4), shapes)

    def check(test, model):
        control.bind(model, shapes)
        for i in range(0, 16, 4):
            ref, actual = (fw(rows[i:i+4], with_value=True, all_values=True, borrow=False)
                           for fw in (control, test))
            for x, y in zip(ref, actual, strict=True):
                np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))

    writer.bind(a, shapes)
    reader.bind(a, shapes)
    assert writer.panel_status in ("reader", "publisher")
    assert reader.panel_status == "reader"
    writer.bind(b, shapes)
    check(reader, a)
    check(writer, b)
    reader.bind(b, shapes)
    assert reader.panel_status == "reader"
    check(reader, b)

    # Every constant block has the same bytes under any token packing order.
    # A name alone must never validate data, even if the mapping is large enough.
    names = [f"{stem}{i}" for stem in ("qkv", "out", "up", "down") for i in range(4)]
    uniform = dict(a)
    for name in names:
        uniform[name] = np.full_like(a[name], 1.0 / 8192)
    digest = hashlib.sha256()
    size = 0
    for name in names:
        digest.update(uniform[name].tobytes())
        size += uniform[name].nbytes
    mapping = SharedMemory(name="Local\\STS2ML-s13-v1-W" + digest.hexdigest(), create=True, size=size)
    try:
        # A fresh mapping is all zeroes. The actor must retain its private copy.
        writer.bind(uniform, shapes)
        assert writer.panel_status == "private"
        check(writer, uniform)
    finally:
        mapping.close()
        mapping.unlink()
    writer.bind(uniform, shapes)
    assert writer.panel_status == "publisher"
    check(writer, uniform)


def test_shared_panels_changing_generations(initial, rows):
    """A changed panel has a new publisher. Rebinding an unchanged one can reuse a reader."""
    from concurrent.futures import ThreadPoolExecutor

    candidate = Path(os.getenv("PUBLIC_SCHEMA13_DLL") or n13.DLL)
    dll = n13._library("native", (candidate.resolve(),))
    if not hasattr(dll, "schema13_panel_status"):
        pytest.skip("Set PUBLIC_SCHEMA13_DLL to a -SharePanels build")
    shapes = m13.actor_shapes(256, 4)
    with np.load(initial) as checkpoint:
        a = activated(m13.load_weights(checkpoint, ema=True))
    actors = [n13.NativeForward(dll, (256, 8, 4), shapes) for _ in range(8)]
    control = n13.NativeForward(n13._library("native", (n13.DLL.resolve(),)), (256, 8, 4), shapes)
    rng = np.random.default_rng(os.getpid())  # Avoid a mapping shared with a concurrent test.
    models = [dict(a, qkv0=a["qkv0"].copy()) for _ in range(3)]
    for model in models:
        model["qkv0"][0, :4] = rng.normal(0, .05, size=4)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i in (0, 1, 2, 0):
            weights = models[i]
            list(executor.map(lambda fw: fw.bind(weights, shapes), actors))
            assert sorted(actor.panel_status for actor in actors) == ["publisher"] + ["reader"] * 7
            control.bind(weights, shapes)
            expected = control(rows[:3], with_value=True, all_values=True, borrow=False)
            for actor in actors:
                result = actor(rows[:3], with_value=True, all_values=True, borrow=False)
                for x, y in zip(expected, result, strict=True):
                    np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))
            # The other seven handles keep these exact pages alive while one rebinds.
            for actor in actors:
                actor.bind(dict(weights), shapes)
                assert actor.panel_status == "reader"


def test_supervised_cpu_resume(pair, tmp_path):
    # The release machine also runs the main learner. Restrict only these test
    # processes to a single four-lane actor while exercising real hosts and IPC.
    (tmp_path / "sitecustomize.py").write_text(
        "import pipeline_state\npipeline_state.LANES = 4\npipeline_state.ACTORS = 2\n")
    output = tmp_path / "supervised"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tmp_path, settings.CODE))),
               PUBLIC_MODEL_SCHEMA="13", PUBLIC_SCHEMA13_INFERENCE="native",
               PUBLIC_SCHEMA13_DLL=os.getenv("PUBLIC_SCHEMA13_DLL") or str(n13.DLL),
               PUBLIC_ACTOR_LANES="4", PUBLIC_HORIZON="8", PUBLIC_MINIBATCH="8",
               # This miniature run uses no save-backed encounter replay.
               PUBLIC_PREFIGHT_HEAD="0",
               PUBLIC_LEARNER_BF16="0", PUBLIC_LINEAR_BF16="0", PUBLIC_ROLLOUT_MODE="overlap")
    for generation, start in ((1, ["--warm-start-pair", str(pair)]), (2, ["--continue"])):
        cmd = ["py", "-3.14", str(settings.CODE / "ppo_long.py"), str(output),
               "--runtime", str(RUNTIME), "--learner-device", "cpu", "--generations", str(generation),
               "--act-list", "seeded", "--available-gib", "2", "--checkpoint-every", "1", *start]
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        assert result.returncode == 0, (result.stderr, [p.read_text()[-2500:] for p in
            [*output.glob("segment-*.log"), *output.glob("train/learner.stderr")]])
        folder = output / "train"
        boundary = json.loads((folder / f"boundary-{generation}.json").read_text())
        assert boundary["version"] == generation and len(boundary["actors"]) == 2
        with np.load(folder / f"v{generation:03d}.npz") as archive:
            assert int(archive["ema_steps"]) == generation * 8
        metric = json.loads(next(folder.glob(f"metrics-{generation-1}-*.jsonl")).read_text())
        assert metric["behavior_version"] == 0 and metric["optimizer_steps"] == 8
        for key in ("ctx_tanh_saturation_by_channel", "ctx_skip_grad_norm_by_channel", "ctx_skip_rms_by_channel"):
            assert len(metric[key]) == 256 and np.isfinite(metric[key]).all()
        assert np.isfinite([metric["hl_gauss_loss"], metric["aux_loss"]]).all()
    assert json.loads((folder / "initialization.json").read_text())["adam_states"] == 0
    assert json.loads((folder / "warm-start.json").read_text())["source_sha256"] == m13.STAGED_SHA256



@pytest.mark.parametrize("perturb", [False, True])
def test_controlled_deck_swap(initial, perturb):
    samples = ARCHIVE.parent / "ema-eval/v9119/macro-states.json"
    cmd = ["py", "-3.14", str(settings.CODE / "schema13_deck_swap.py"), str(SOURCE), str(initial), str(samples)]
    result = subprocess.run(cmd + (["--perturb"] if perturb else []), capture_output=True, text=True,
                            timeout=120, env=dict(os.environ, PUBLIC_MODEL_SCHEMA="13",
                                                  PUBLIC_PATCH_RUNTIME=str(RUNTIME)))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    print("deck swap", perturb, report)
    assert report["pairs"] == 430
    if perturb:
        assert report["max_deck_ablation"] > 1e-4 and report["median_tv"][1] != report["median_tv"][2]
    else:
        assert report["max_probability_difference"] == report["max_deck_ablation"] == 0
        assert len(set(report["flips"])) == 1



def test_conversion_guards_and_independent_preview(tmp_path):
    kwargs = dict(generation=9345, runtime_identity={"test": True})
    with pytest.raises(ValueError, match="SHA-256"):
        m13.warm_start_s13_from_s12(SOURCE, expected_sha256="0" * 64, **kwargs)
    historical = ARCHIVE / "v9345.npz"
    with historical.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with pytest.raises(ValueError, match="ordinary-scale"):
        m13.warm_start_s13_from_s12(historical, expected_sha256=digest, **kwargs)
    with np.load(SOURCE) as src:
        data = dict(src)
    data["preview_mix"] = np.array([0], np.float32)
    data["ema__preview_mix"] = np.array([0.032488], np.float32)
    path = tmp_path / "source.npz"
    np.savez(path, **data)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    pair = m13.warm_start_s13_from_s12(path, expected_sha256=digest, **kwargs)
    for prefix in ("", "ema__"):
        src = m12.load_weights(data, ema=bool(prefix))
        np.testing.assert_array_equal(pair[prefix + "fields"], m12.projected_fields(src))
        for key in ("value", "value_bias", "aux_weight", "aux_bias"):
            np.testing.assert_array_equal(pair[prefix + key], src[key])
    for key in m13.RESIDUALS:
        np.testing.assert_array_equal(pair[key], pair["ema__" + key])
        assert not np.shares_memory(pair[key], pair["ema__" + key])
    with pytest.raises(FileExistsError):
        publish_pair(path, pair)
    with np.load(path) as src:
        assert int(src["schema"]) == 12


def test_native_abi():
    import ctypes as c
    dll = n13.library()
    assert dll.max_batch == 4 and dll.schema13_abi_version() == 0x000D0001
    assert dll.schema13_blas_config() == n12.library().schema12_blas_config()
    w = n13.NativeForward(dll, (256, 8, 4), m13.actor_shapes(256))
    assert len(w.names) == 51 and w.names[-4:] == m13.RESIDUALS
    bad = (c.c_int * 6)(1, 2, 3, 4, 5, 5)
    assert not dll.schema13_deck_roles(w.handle, bad, 6)
    assert not dll.schema13_deck_roles(w.handle, bad, 5)



@pytest.mark.parametrize("ema", [False, True])
def test_active_frozen_capture(initial, rows, ema):
    with np.load(SOURCE) as src, np.load(initial) as dst:
        source, active = m12.load_weights(src, ema=ema), activated(m13.load_weights(dst, ema=ema))
    errors = []
    for model, native, codec, cls, w in ((m12, n12, f12, Net12, source), (m13, n13, f13, Net13, active)):
        maxima = np.zeros(3)
        net = load_net(cls, w)
        for start in range(0, len(rows), 4):
            batch = rows[start:start + 4]
            ref = model.infer_numpy(w, batch, all_values=True)
            for out in (numpy_outputs(net, inputs(codec, batch))[:3],
                        native.infer_native(native.library(), w, batch, all_values=True, borrow=True)):
                maxima = np.maximum(maxima, [np.abs(ref[0] - out[0]).max(),
                    np.abs(probabilities(ref[0]) - probabilities(out[0])).max(),
                    np.abs(np.asarray(ref[1:]) - np.asarray(out[1:])).max()])
        errors.append(maxima)
    baseline, actual = errors
    print("cross-engine max logit/probability/value", ema, baseline, actual)
    # The existing FP32 GEMM/reduction order differs across engines. Allow the
    # paired baseline plus a small FP32 margin for the two added projections.
    assert actual[0] <= baseline[0] + 1e-4
    assert actual[1] <= 2e-5 and actual[2] < 1e-5



def test_all_eligible_frozen_menus(rows):
    from collections import Counter
    counts = Counter()
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        arrays = f13.collate(batch)
        indices = arrays[-1]
        for i, row in enumerate(batch):
            _, _, _, board = f12.decode(row[0])
            phase = board["ids"][0, 0]
            eligible = (not row[0][0] and phase in f13.PHASE_IDS and
                        np.any(board["ids"][:, 0] == f13.ROLE_IDS["deck_card"]) and
                        np.sum(row[2] > -1e6) >= 2)
            flat = arrays[12][i, :len(row[1])]
            np.testing.assert_array_equal(indices[flat] > 0, (row[2] > -1e6) & eligible)
            if eligible:
                counts[phase] += 1
    assert counts == {f13.ROLE_IDS["phase/" + name]: n for name, n in (
        ("card_reward", 12), ("shop", 8), ("rest_site", 11), ("card_select", 7), ("map_select", 13))}


def test_packed_residual_gradients(initial):
    with np.load(initial) as checkpoint:
        net = load_net(Net13, activated(m13.load_weights(checkpoint)))
    batch = [synthetic("shop"), synthetic(combat=True, cards=()), synthetic("rest_site", cards=(2,))]
    gradients = []
    for packed in (False, True):
        logits, value, macro, bins, aux = net(*inputs(f13, batch, packed), training_heads=True)
        loss = logits[:, 0].mean() + value.mean() + macro.mean() + bins.mean() + aux.mean()
        parameters = [getattr(net, key) for key in m13.RESIDUALS]
        gradients.append(torch.autograd.grad(loss, parameters))
    for padded, packed in zip(*gradients, strict=True):
        torch.testing.assert_close(padded, packed, rtol=2e-4, atol=1e-5)
