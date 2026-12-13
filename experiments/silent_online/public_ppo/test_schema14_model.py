"""CPU tests for S14-02, from public record pairs to the routed policy."""

from itertools import permutations
import json

import pytest

torch = pytest.importorskip("torch")
from schema14_heads import PublicPolicy, TrainingValue
from schema14_model import PublicTrunk
from schema14_tensor import build_vocab, collate_public


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        yield


def reward(hp=0.25, deck=("A", "B"), offers=("A", "B", "A")):
    records = [dict(kind="player", hp=hp)]
    records.extend(dict(kind="deck", card=c) for c in deck)
    start = len(records)
    records.extend(dict(kind="reward", card=c, upgraded=c == "B") for c in offers)
    refs = {("reward", i): start + i for i in range(len(offers))}
    return (dict(records=records, refs=refs, macro=True),
            dict(records=[dict(kind="take") for _ in offers] + [dict(kind="skip")],
                 refs=[(i, -1) for i in refs.values()] + [(-1, -1)],
                 bindings=[*range(len(offers)), "skip"]))


def combat():
    records = [dict(kind="hand", card="strike"), dict(kind="enemy", hp=9),
               dict(kind="enemy", hp=4), dict(kind="potion", name="fire")]
    refs = {("hand", 0): 0, ("enemy", 0): 1, ("enemy", 1): 2, ("potion", 0): 3}
    return (dict(records=records, refs=refs, macro=False),
            dict(records=[dict(kind=k) for k in ("play", "play", "use", "end")],
                 refs=[(0, 1), (0, 2), (3, 1), (-1, -1)],
                 bindings=["play-left", "play-right", "use-left", "end"]))


def models(vocab):
    return PublicTrunk(len(vocab), width=16, layers=2, heads=4, ffn=32), PublicPolicy(16)


def forward(trunk, policy, batch):
    out = trunk(batch)
    logits = policy(out["candidates"], batch["macro"][batch["owner"]])
    return out, logits


def test_frozen_vocabulary_and_external_bindings():
    examples = [combat(), reward()]
    vocab = build_vocab(examples)
    original = collate_public(examples, vocab)
    assert original["owner"].tolist() == [0] * 4 + [1] * 4
    assert original["macro"].tolist() == [False, True]
    assert original["valid"].sum(1).tolist() == [4, 6]
    assert all(t.is_contiguous() for t in original.values())
    assert sorted(vocab.values()) == list(range(len(vocab)))
    assert build_vocab([reward(0.9, ("B", "A"), ("B", "A", "A")), combat()]) == vocab

    for public, menu in examples:
        public["refs"] = {("other", i): i for i in public["refs"].values()}
        menu["bindings"] = [object() for _ in menu["records"]]
        for side in public, menu:
            side["records"] = [dict(reversed(row.items())) for row in side["records"]]
    assert build_vocab(reversed(examples)) == vocab
    after = collate_public(examples, json.loads(json.dumps(vocab)))
    for key in original:
        assert torch.equal(original[key], after[key])


@pytest.mark.parametrize("bad", [-2, 4, True, 1.5])
def test_local_reference_bounds_before_padding(bad):
    examples = [combat(), reward()]
    vocab = build_vocab(examples)
    examples[0][1]["refs"][0] = (0, bad)
    with pytest.raises(ValueError, match="reference"):
        collate_public(examples, vocab)


def test_no_silent_fallbacks():
    vocab = build_vocab([reward()])
    for hp in [float("inf"), float("nan"), {}, None]:
        with pytest.raises(ValueError, match="finite"):
            collate_public([reward(hp)], vocab)
    with pytest.raises(ValueError, match="Unknown"):
        collate_public([reward(deck=("C",))], vocab)
    example = reward()
    example[1]["bindings"].pop()
    with pytest.raises(ValueError, match="aligned"):
        collate_public([example], vocab)
    with pytest.raises(ValueError, match="empty"):
        collate_public([], vocab)


@torch.no_grad()
def test_packed_matches_single_with_masked_garbage_and_local_refs():
    examples = [combat(), reward(), reward(deck=(), offers=("A",))]
    vocab = build_vocab(examples)
    trunk, policy = models(vocab)
    batch = collate_public(examples, vocab)
    batch["public_ids"][~batch["valid"]] = 1
    batch["public_weights"][~batch["valid"]] = 77.0
    out, logits = forward(trunk, policy, batch)
    assert out["candidates"].shape == (10, 64)
    _, first, second, owner_context = out["candidates"].chunk(4, dim=-1)
    assert torch.equal(owner_context, out["context"][batch["owner"]])
    assert torch.equal(first[0], first[1]) and torch.equal(second[0], second[2])
    assert not torch.equal(second[0], second[1])
    assert not first[batch["refs"][:, 0] == -1].count_nonzero()
    assert not second[batch["refs"][:, 1] == -1].count_nonzero()
    for i, example in enumerate(examples):
        single, scores = forward(trunk, policy, collate_public([example], vocab))
        rows = batch["owner"] == i
        torch.testing.assert_close(out["context"][i], single["context"][0])
        torch.testing.assert_close(out["candidates"][rows], single["candidates"])
        torch.testing.assert_close(logits[rows], scores)


@torch.no_grad()
def test_permuted_rewards_and_targets_preserve_context_logits_and_duplicate_mass():
    examples = [combat(), reward()]
    vocab = build_vocab(examples)
    trunk, policy = models(vocab)
    for public, menu in examples:
        original, logits = forward(trunk, policy, collate_public([(public, menu)], vocab))
        last = len(public["records"]) - 1
        rotated = dict(public, records=public["records"][::-1],
                       refs={key: last - i for key, i in public["refs"].items()})
        for order in permutations(range(len(logits))):
            shuffled = {key: [rows[i] for i in order] for key, rows in menu.items()}
            shuffled["refs"] = [tuple(last - i if i >= 0 else -1 for i in pair)
                                for pair in shuffled["refs"]]
            out, scores = forward(trunk, policy, collate_public([(rotated, shuffled)], vocab))
            undo = [shuffled["bindings"].index(binding) for binding in menu["bindings"]]
            torch.testing.assert_close(out["context"], original["context"])
            torch.testing.assert_close(scores[undo], logits)
            if public["macro"]:
                torch.testing.assert_close(scores[undo[0]], scores[undo[2]])
                torch.testing.assert_close(scores.softmax(0)[undo][[0, 2]].sum(),
                                           logits.softmax(0)[[0, 2]].sum())


def test_each_domain_and_critic_reach_shared_attention():
    examples = [combat(), reward()]
    vocab = build_vocab(examples)
    trunk, policy = models(vocab)
    critic = TrainingValue(4, 2, width=trunk.width)
    for example in examples:
        batch = collate_public([example], vocab)
        out, logits = forward(trunk, policy, batch)
        attention = trunk.blocks[0].qkv.weight
        private = torch.zeros(1, 1, dtype=torch.long)
        value = critic(out["context"], batch["macro"], future_ids=private, future_slots=private)
        grad, = torch.autograd.grad(value.sum(), attention, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.norm() > 0
        trunk.zero_grad(set_to_none=True)
        (-logits.log_softmax(0)[0]).backward()
        for name, p in trunk.named_parameters():
            if name.startswith("history."):
                assert p.grad is None  # These fixtures contain no history.
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert not trunk.feature.weight.grad[0].count_nonzero()
        for p in (attention, trunk.query.weight, trunk.kv.weight, trunk.read.weight):
            assert p.grad.norm() > 0


@torch.no_grad()
def test_hp_changes_relative_attention_to_deck_cards():
    examples = [reward(0.2), reward(0.8)]
    vocab = build_vocab(examples)
    trunk, _ = models(vocab)
    batch = collate_public(examples, vocab)
    # Compare the first choice's log odds of reading A over B. The other
    # records cancel from the softmax ratio. Only the player's HP changed.
    queries, memory = [], []
    with trunk.query.register_forward_hook(lambda m, args, out: queries.append(out)), \
            trunk.kv.register_forward_hook(lambda m, args, out: memory.append(out)):
        trunk(batch)
    k, _ = memory[0].chunk(2, dim=-1)
    q = queries[0][[0, 4]]
    odds = (q * (k[:, 1] - k[:, 2])).sum(-1) / trunk.width ** 0.5
    assert abs(odds[0] - odds[1]) > 1e-5


def test_deck_and_hp_reversal_generalizes_to_unseen_orders():
    # The repeated deck card wins at low HP. The other card wins at high HP.
    # Neither the deck nor HP alone identifies the label.
    cases = [(hp, (c, c, other)) for hp in (0.2, 0.8) for c, other in (("A", "B"), ("B", "A"))]
    train = [reward(hp, deck, ("A", "B")) for hp, deck in cases]
    vocab = build_vocab(train)
    batch = collate_public(train, vocab)
    trunk, policy = models(vocab)
    params = [*trunk.parameters(), *policy.parameters()]
    opt = torch.optim.Adam(params, lr=0.003)
    initial = trunk.blocks[0].qkv.weight.detach().clone()
    labels = torch.tensor([0, 1, 1, 0])
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        _, scores = forward(trunk, policy, batch)
        loss = torch.nn.functional.cross_entropy(scores.view(4, 3), labels)
        if loss.item() < 0.02:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    assert not torch.equal(initial, trunk.blocks[0].qkv.weight)
    assert loss.item() < 0.02
    held_out = [reward(hp, deck[::-1], ("B", "A")) for hp, deck in cases]
    with torch.no_grad():
        _, scores = forward(trunk, policy, collate_public(held_out, vocab))
        assert torch.equal(scores.view(4, 3).argmax(1), 1 - labels)


def test_configurable_depth_heads_and_ffn():
    with pytest.raises(ValueError, match="heads"):
        PublicTrunk(8, width=15, heads=4)
    examples = [combat()]
    vocab = build_vocab(examples)
    model = PublicTrunk(len(vocab), width=12, layers=5, heads=3, ffn=768)
    assert len(model.blocks) == 5 and model.blocks[-1].fc1.out_features == 768
    assert model(collate_public(examples, vocab))["candidates"].shape == (4, 48)


@torch.no_grad()
def test_default_reference():
    examples = [reward(), combat()]
    vocab = build_vocab(examples)
    trunk = PublicTrunk(len(vocab))
    assert (trunk.layers, trunk.width, trunk.heads, trunk.ffn) == (4, 256, 4, 512)
    out, logits = forward(trunk, PublicPolicy(), collate_public(examples, vocab))
    assert out["context"].shape == (2, 256)
    assert out["candidates"].shape == (8, 1024)
    assert logits.shape == (8,) and torch.isfinite(logits).all()


def test_history_projection_binds_card_order_turn_and_test_subject_form():
    from schema14_tensor import history_plan

    def case(cards=("A", "B"), forms=(111, 212, 313), rounds=(1, 2, 3)):
        public, menu = combat()
        history = [dict(role="history", age=2-i, kind="play_card", id=name, round=3)
                   for i, name in enumerate(cards)]
        enemies = [dict(role="past_enemy", age=3-i, id="MONSTER.TEST_SUBJECT",
                        max_hp=form, round=rounds[i], is_reviving=int(i < 2))
                   for i, form in enumerate(forms)]
        # Historical rows are unaddressable even when a selector follows them.
        public["records"] = [*history, *public["records"], *enemies]
        public["refs"] = {k: i+2 for k, i in public["refs"].items()}
        menu["refs"] = [tuple(i+2 if i >= 0 else i for i in pair) for pair in menu["refs"]]
        return public, menu

    cases = [case(), case(cards=("B", "A")), case(forms=(212, 111, 313)), case(rounds=(1, 3, 2))]
    vocab = build_vocab(cases)
    batch = collate_public(cases, vocab)
    assert batch["refs"][:4].tolist() == [list(pair) for pair in combat()[1]["refs"]]
    plan = history_plan(batch["valid"].numpy(), batch["history_age"].numpy())
    assert plan["short_valid"].sum(1).tolist() == [6]*4
    model, policy = models(vocab)
    memory = []
    with model.blocks[0].register_forward_pre_hook(lambda module, args: memory.append(args[0])):
        out, logits = forward(model, policy, batch)
    summary = memory[0][:, -2:]
    assert torch.equal(summary[0, 0], summary[2, 0])
    assert torch.equal(summary[0, 1], summary[1, 1])
    for i, group in [(1, 0), (2, 1), (3, 1)]:
        assert (summary[0, group] - summary[i, group]).abs().max() > 1e-4
        assert (out["context"][0] - out["context"][i]).abs().max() > 1e-6
    logits[:4].log_softmax(0)[0].backward()
    assert model.history.weight.grad.norm() > 0
    assert model.feature.weight.grad[vocab[json.dumps(["str", "id", "MONSTER.TEST_SUBJECT"])]].norm() > 0
    cases[0][1]["refs"][0] = (0, -1)
    with pytest.raises(ValueError, match="History"):
        collate_public(cases, vocab)
