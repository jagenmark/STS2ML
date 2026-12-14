"""CPU parity gates. Use schema14_native_build.py --test with CPU Torch."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from schema14_heads import PublicPolicy, TrainingValue
from schema14_model import PublicTrunk
from schema14_native import ABI, PANEL_ABI, NativeActor
from schema14_tensor import build_vocab, collate_public


@pytest.fixture(scope="module")
def dll():
    if "S14_TEST_DLL" not in os.environ:
        pytest.skip("Run schema14_native_build.py --test for native parity")
    assert torch.get_num_threads() == 1
    return os.environ["S14_TEST_DLL"]


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1405)
        yield


def examples():
    reward = dict(macro=True, refs={("reward", 0): 3, ("reward", 1): 4},
                  records=[dict(kind="player", hp=.6), dict(kind="deck", card="A"),
                           dict(kind="deck", card="A"), dict(kind="offer", card="B"),
                           dict(kind="offer", card="C")])
    offers = dict(records=[dict(kind="take"), dict(kind="take"), dict(kind="skip")],
                  refs=[(3, -1), (4, -1), (-1, -1)], bindings=["B", "C", "skip"])
    combat = dict(macro=False, refs={("hand", 0): 0, ("enemy", 0): 1, ("potion", 0): 2},
                  records=[dict(kind="hand", cost=1), dict(kind="enemy", hp=13),
                           dict(kind="potion", name="fire")])
    turn = dict(records=[dict(kind="play", energy=-1), dict(kind="use"), dict(kind="end")],
                refs=[(0, 1), (2, 1), (-1, -1)], bindings=["attack", "potion", "end"])
    return [(combat, turn), (reward, offers)]


def compare(actor, trunk, policy, batch):
    out = actor.forward(batch)
    ref = trunk(batch)
    owner = batch["owner"]
    ref["logits"] = policy(ref["candidates"], batch["macro"][owner])
    assert out.keys() == ref.keys()
    errors = {}
    for key, tensor in ref.items():
        native = torch.from_numpy(out[key])
        torch.testing.assert_close(native, tensor, atol=1e-5, rtol=0)
        errors[key] = (native - tensor).abs().max().item()
    errors["probability"] = 0.
    for i in range(len(batch["macro"])):
        actual = torch.from_numpy(out["logits"])[owner == i].softmax(0)
        expected = ref["logits"][owner == i].softmax(0)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0)
        assert actual.argmax() == expected.argmax()
        errors["probability"] = max(errors["probability"], (actual - expected).abs().max().item())
    print(actor.config, errors)
    return out


@pytest.mark.parametrize("config", [dict(), dict(width=24, heads=3, layers=5, ffn=768)])
def test_full_public_forward(dll, config):
    pairs = examples()
    vocab = build_vocab(pairs)
    batch = collate_public(pairs, vocab)
    trunk = PublicTrunk(len(vocab), **config)
    policy = PublicPolicy(trunk.width)
    actor = NativeActor(dll, trunk, policy)
    assert actor._dll.schema14_abi_version() in (ABI, PANEL_ABI)
    assert not hasattr(actor._dll, "schema13_forward")
    out = compare(actor, trunk, policy, batch)
    # Padded keys must remain invisible in both attention operations.
    batch["public_ids"][~batch["valid"]] = 1
    batch["public_weights"][~batch["valid"]] = -2
    padded = actor.forward(batch)
    for name in out:
        np.testing.assert_array_equal(out[name], padded[name])
    # Permute both observations and legal commands including the external bindings.
    for _, menu in pairs:
        for field in ("records", "refs", "bindings"):
            menu[field].reverse()
    reversed_out = actor.forward(collate_public(pairs[::-1], vocab))
    np.testing.assert_allclose(reversed_out["logits"], out["logits"][::-1], atol=1e-5, rtol=0)


def test_exact_gelu_domains_and_new_snapshot(dll):
    trunk = PublicTrunk(8, width=8, heads=2, layers=1, ffn=16)
    policy = PublicPolicy(8)
    x = torch.randn(7, 64)[:, ::2]
    mixed = torch.tensor([False, True, False, False, True, True, False])
    actor = NativeActor(dll, trunk, policy)
    for flags in (mixed, torch.zeros_like(mixed), torch.ones_like(mixed)):
        torch.testing.assert_close(torch.from_numpy(actor.score(x, flags)), policy(x, flags),
                                   atol=1e-5, rtol=0)
    old = actor.score(x, mixed)
    policy.cand_mlp_m[2].bias.add_(2)
    np.testing.assert_array_equal(old, actor.score(x, mixed))
    fresh = NativeActor(dll, trunk, policy)
    np.testing.assert_allclose(fresh.score(x, mixed) - old, mixed.numpy()*2, atol=1e-6, rtol=0)
    policy.cand_mlp[1] = torch.nn.GELU(approximate="tanh")
    with pytest.raises(ValueError, match="GELU"):
        NativeActor(dll, trunk, policy)


def test_trunk_reload_and_single_owner(dll):
    pairs = examples()
    vocab = build_vocab(pairs)
    trunk = PublicTrunk(len(vocab), width=12, layers=1, heads=3, ffn=27)
    policy = PublicPolicy(12)
    actor = NativeActor(dll, trunk, policy)
    batch = collate_public(pairs[:1], vocab)
    before = actor.forward(batch)
    trunk.read.bias.add_(1)
    np.testing.assert_array_equal(before["logits"], actor.forward(batch)["logits"])
    fresh = NativeActor(dll, trunk, policy)
    after = compare(fresh, trunk, policy, batch)
    assert not np.allclose(before["logits"], after["logits"])
    compare(fresh, trunk, policy, collate_public(pairs[1:], vocab))


def test_reject_malformed_or_private_input(dll):
    pairs = examples()
    vocab = build_vocab(pairs)
    trunk = PublicTrunk(len(vocab), width=8, layers=1, heads=2, ffn=16)
    policy = PublicPolicy(8)
    actor = NativeActor(dll, trunk, policy)
    batch = collate_public(pairs, vocab)
    refs = batch["refs"].clone()
    refs[0, 1] = 4  # Valid only for the other owner.
    for change in (dict(refs=refs), dict(refs=refs-10), dict(macro=batch["macro"].long()),
                   dict(owner=torch.tensor([0, 1, 0, 1, 1, 1])), dict(future_ids=torch.ones(2, 1)),
                   dict(valid=torch.zeros_like(batch["valid"])), dict(public_ids=batch["public_ids"]+100),
                   dict(action_weights=batch["action_weights"]*torch.nan)):
        with pytest.raises(ValueError):
            actor.forward(dict(batch, **change))
    with pytest.raises(TypeError):
        NativeActor(dll, trunk, TrainingValue(8, 2, 8))
    with pytest.raises(ValueError, match="shape"):
        NativeActor(dll, trunk, PublicPolicy(16))
    policy.register_buffer("future", torch.ones(1))
    with pytest.raises(ValueError, match="keys"):
        NativeActor(dll, trunk, policy)
    trunk.cls[0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        NativeActor(dll, trunk, PublicPolicy(8))


def test_shared_native_panel_and_oversized_menu(dll):
    """Cover both full and partial 12-row tiles and a menu longer than its memory."""
    from schema14_collect import FrozenBehavior
    from schema14_workers import _load, _panel

    pairs = examples()
    vocab = build_vocab(pairs)
    trunk, policy = PublicTrunk(len(vocab)), PublicPolicy()
    actor = NativeActor(dll, trunk, policy)
    public, menu = pairs[0]
    public["records"] *= 6
    for field in ("records", "refs", "bindings"):
        menu[field] *= 9
    batch = collate_public(pairs, vocab)
    expected = compare(actor, trunk, policy, batch)
    with _panel(FrozenBehavior(actor, 7, "manifest", "vocab")) as descriptor:
        with _load(descriptor, dll, len(vocab), actor.config, "manifest", "vocab") as worker:
            assert worker.version == 7
            actual = worker.actor.forward(batch)
            for key, value in expected.items():
                np.testing.assert_array_equal(value, actual[key])
        with pytest.raises(RuntimeError, match="expired"):
            worker.actor.forward(batch)
        wrong = descriptor[:-1] + (0,)
        with pytest.raises(ValueError, match="publication ABI"):
            with _load(wrong, dll, len(vocab), actor.config, "manifest", "vocab"):
                pytest.fail("Wrong layout accepted")


def test_real_test_subject_forms_survive_native_history_pool(dll):
    import json
    from pathlib import Path
    from schema14_public import encode_public

    source = Path(__file__).resolve().parents[3] / "artifacts/test-subject-check-v26805/block0.json"
    if not source.exists():
        pytest.skip("Requires the Test Subject partial trace")
    trace = next(iter(json.loads(source.read_bytes()).values()))
    # Keep the current enemy fixed. Swap only the chronological assignment
    # of the previous visible forms, retaining the same rounds and ages.
    forms = {}
    for step in trace:
        enemy = step["enemy"]
        forms.setdefault(enemy["max_hp"], enemy)
    assert set(forms) == {111, 212, 313}
    menu = dict(records=[dict(kind="end_turn")], refs=[(-1, -1)], bindings=["end"])
    pairs = []
    for order in [(111, 212, 313), (212, 111, 313)]:
        turns = [dict(round=i+1, enemies=[forms[k]]) for i, k in enumerate(order)]
        state = dict(decision="combat_play", player={"hp": 42}, enemies=[forms[313]],
                     public_combat_history=turns)
        pairs.append((encode_public(state), menu))
    vocab = build_vocab(pairs)
    trunk, policy = PublicTrunk(len(vocab)), PublicPolicy()
    output = compare(NativeActor(dll, trunk, policy), trunk, policy, collate_public(pairs, vocab))
    assert np.abs(output["context"][0]-output["context"][1]).max() > 1e-6


def test_checked_single_menu_matches_generic_and_rejects_bad_indices(dll):
    from schema14_packed import Encoder
    pairs = examples()
    vocab = build_vocab(pairs)
    actor = NativeActor(dll, PublicTrunk(len(vocab)), PublicPolicy())
    for public, menu in pairs:
        batch, logits = actor.encode_and_score(Encoder(vocab), public, menu)
        np.testing.assert_array_equal(actor.forward(batch)["logits"], logits)
        with pytest.raises(TypeError):
            actor.encode_and_score(lambda p, m: batch, public, menu)
        # Simulate a bad upstream feature index without forging a trusted batch.
        invalid = {k: len(vocab) for k in vocab}
        with pytest.raises(ValueError):
            actor.encode_and_score(Encoder(invalid), public, menu)


def test_published_native_weights_are_already_packed(dll):
    from schema14_collect import FrozenBehavior
    from schema14_workers import _load, _panel

    pairs = examples()
    vocab = build_vocab(pairs)
    trunk, policy = PublicTrunk(len(vocab)), PublicPolicy()
    actor = NativeActor(dll, trunk, policy)
    if actor._dll.schema14_abi_version() != PANEL_ABI:
        pytest.skip("Requires the prepacked vector DLL")
    for group in (actor._trunk, actor._policy):
        for weight, panel in zip(group.arrays, group.panels, strict=True):
            if panel.ndim == 3:
                assert panel.shape == (weight.shape[0] // 32, weight.shape[1], 32)
                np.testing.assert_array_equal(panel.transpose(0, 2, 1).reshape(weight.shape), weight)
            assert not panel.flags.writeable
    # Four QKV, attention output, FFN up/down groups, then query, KV, read,
    # history projection and one hidden projection in each policy branch.
    assert sum(x.ndim == 3 for x in actor._trunk.panels) == 4 * trunk.layers + 4
    assert sum(x.ndim == 3 for x in actor._policy.panels) == 2
    batch = collate_public(pairs, vocab)
    expected = actor.forward(batch)
    behavior = FrozenBehavior(actor, 7, "test", "vocab")
    with _panel(behavior) as descriptor:
        with _load(descriptor, dll, len(vocab), actor.config, "test", "vocab") as reader:
            for group in (reader.actor._trunk, reader.actor._policy):
                assert all(x is y for x, y in zip(group.arrays, group.panels, strict=True))
            for key, array in reader.actor.forward(batch).items():
                np.testing.assert_array_equal(array, expected[key])
