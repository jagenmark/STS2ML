from copy import deepcopy

import pytest
import torch

from sts2rl.encoding import MAX_ACTIONS, MAX_STATE_TOKENS, NUMERIC_DIM, Vocabulary, collate_records
from sts2rl.model import MacroPolicyValue, ModelConfig, policy_value_loss


def record():
    return {
        "schema_version": 1,
        "run_id": "synthetic-run",
        "decision_id": "1",
        "source": "synthetic",
        "game_version": "synthetic",
        "split_group": "synthetic-group",
        "observation": {
            "character": "IRONCLAD",
            "decision_type": "card_reward",
            "ascension": 10,
            "act": 1,
            "floor": 3,
            "hp": 47,
            "max_hp": 80,
            "gold": 100,
            "deck": [{"id": "STRIKE", "upgrades": 0}, {"id": "BASH", "upgrades": 1}],
            "relics": ["BURNING_BLOOD", "TEST_RELIC"],
            "potions": ["TEST_POTION"],
            "state_quality": "synthetic",
        },
        "candidates": [
            {"action_id": "a", "kind": "take_card", "entity_id": "BASH", "upgrades": 0, "price": None},
            {"action_id": "b", "kind": "take_card", "entity_id": "STRIKE", "upgrades": 1, "price": None},
            {"action_id": "skip", "kind": "skip", "entity_id": None, "upgrades": None, "price": None},
        ],
        "chosen_action_id": "a",
        "outcome": 1.0,
        "metadata": {},
    }


def small_model(vocab):
    torch.manual_seed(7)
    return MacroPolicyValue(ModelConfig(len(vocab), d_model=32, n_heads=4, n_layers=1, ff_multiplier=2))


@pytest.fixture(autouse=True)
def one_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_vocabulary_is_stable_and_held_out_entities_are_unknown():
    training = record()
    changed = deepcopy(training)
    changed["observation"]["deck"].reverse()
    changed["candidates"].reverse()
    vocab = Vocabulary.build([training])
    assert vocab.to_dict() == Vocabulary.build([changed]).to_dict()
    assert Vocabulary.from_dict(vocab.to_dict()).to_dict() == vocab.to_dict()
    changed["observation"]["deck"][0]["id"] = "UNSEEN_HELD_OUT"
    batch = collate_records([changed], vocab)
    assert batch["state_tokens"][0, 0].item() == 1
    assert "entity:UNSEEN_HELD_OUT" not in vocab.token_to_id


def test_state_permutation_invariance_and_action_equivariance():
    original = record()
    permuted = deepcopy(original)
    permuted["observation"]["deck"].reverse()
    permuted["observation"]["relics"].reverse()
    permutation = [2, 0, 1]
    permuted["candidates"] = [permuted["candidates"][i] for i in permutation]
    vocab = Vocabulary.build([original])
    model = small_model(vocab).eval()
    with torch.no_grad():
        first = model(collate_records([original], vocab))
        second = model(collate_records([permuted], vocab))
    torch.testing.assert_close(second["value_logits"], first["value_logits"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        second["policy_logits"], first["policy_logits"][:, permutation], atol=1e-6, rtol=1e-5
    )


def test_padding_masks_actions_and_empty_decks_remain_finite():
    full = record()
    empty = deepcopy(full)
    empty["observation"].update(deck=[], relics=[], potions=[])
    empty["candidates"] = [empty["candidates"][0]]
    vocab = Vocabulary.build([full])
    model = small_model(vocab).eval()
    batch = collate_records([full, empty], vocab)
    outputs = model(batch)
    assert torch.isfinite(outputs["value_logits"]).all()
    assert torch.isfinite(outputs["policy_logits"][batch["action_mask"]]).all()
    assert torch.isneginf(outputs["policy_logits"][~batch["action_mask"]]).all()
    probabilities = outputs["policy_logits"].softmax(-1)
    assert probabilities[1, 0].item() == 1.0
    assert probabilities[1, 1:].sum().item() == 0.0
    alone = model(collate_records([empty], vocab))
    torch.testing.assert_close(alone["value_logits"][0], outputs["value_logits"][1], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_collate_exact_ragged_batch(dtype):
    full, empty = record(), record()
    full["candidates"][1]["price"] = 17
    full.update(chosen_action_id="b", outcome=0.123456789)
    empty["observation"] = {"character": "UNKNOWN", "decision_type": "card_reward"}
    empty["candidates"] = [empty["candidates"][-1]]
    empty.update(chosen_action_id=None, outcome=None)
    vocab = Vocabulary.build([full])
    token = vocab.token_to_id
    take = token["action_kind:take_card"]
    skip = token["action_kind:skip"]
    decision = token["decision:card_reward"]
    strike, bash, fire, relic, potion = [
        token[f"entity:{name}"]
        for name in ("STRIKE", "BASH", "BURNING_BLOOD", "TEST_RELIC", "TEST_POTION")
    ]
    zero = [0.0, 0.0]
    expected = {
        "state_tokens": [[0] * 5, [strike, bash, fire, relic, potion]],
        "state_types": [[0] * 5, [1, 1, 2, 2, 3]],
        "state_features": [[zero] * 5, [[0.0, 1.0], [1 / 3, 1.0], zero, zero, zero]],
        "state_mask": [[False] * 5, [True] * 5],
        "context_tokens": [[1, decision], [token["character:IRONCLAD"], decision]],
        "numeric": [
            [0.0] * NUMERIC_DIM,
            [1.0, 1, 1 / 3, 1, 3 / 60, 1, 0.47, 1, 0.8, 1, 0.1, 1, 0.04, 0.08, 0.2, 47 / 80, 1],
        ],
        "action_tokens": [[0, 0, 0], [bash, strike, 0]],
        "action_kinds": [[skip, 0, 0], [take, take, skip]],
        "action_features": [
            [[0.0] * 4] * 3,
            [[0.0, 1, 0, 0], [1 / 3, 1, 0.17, 1], [0.0] * 4],
        ],
        "action_mask": [[True, False, False], [True] * 3],
        "policy_targets": [-1, 1],
        "policy_mask": [False, True],
        "value_targets": [0.0, 0.123456789],
        "value_mask": [False, True],
    }
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        actual = collate_records([empty, full], vocab, device=torch.device("cpu"))
        tensors = {key: torch.tensor(values) for key, values in expected.items()}
        torch.testing.assert_close(actual, tensors, rtol=0, atol=0, check_stride=True)
    finally:
        torch.set_default_dtype(previous)


def test_collate_one_maximum_row_among_empty_states():
    empty, full = record(), record()
    empty["observation"].update(deck=[], relics=[], potions=[])
    empty["candidates"] = empty["candidates"][:1]
    full["observation"].update(deck=[{"id": "BASH"}] * MAX_STATE_TOKENS, relics=[], potions=[])
    full["candidates"] = [{"action_id": str(i), "kind": "skip"} for i in range(MAX_ACTIONS)]
    full["chosen_action_id"] = str(MAX_ACTIONS - 1)
    vocab = Vocabulary.build([full, empty])
    batch = collate_records([empty] * 128 + [full] + [empty] * 128, vocab)
    assert batch["state_mask"].sum(dim=1).tolist() == [0] * 128 + [MAX_STATE_TOKENS] + [0] * 128
    assert batch["action_mask"].sum(dim=1).tolist() == [1] * 128 + [MAX_ACTIONS] + [1] * 128
    assert batch["policy_targets"][128].item() == MAX_ACTIONS - 1
    assert batch["state_tokens"][128, -1].item() == vocab.encode("entity:BASH")
    assert not batch["state_tokens"][129].any()


def test_unknown_numeric_values_are_distinct_from_observed_zero():
    known = record()
    unknown = deepcopy(known)
    for key in ("ascension", "act", "floor", "hp", "max_hp", "gold"):
        known["observation"][key] = 0
        unknown["observation"][key] = None
    unknown["observation"]["deck"][0]["upgrades"] = None
    vocab = Vocabulary.build([known])
    batch = collate_records([known, unknown], vocab)
    assert batch["numeric"].shape == (2, NUMERIC_DIM)
    assert batch["numeric"][0, 1:12:2].sum().item() == 6
    assert batch["numeric"][1, 1:12:2].sum().item() == 0
    assert batch["state_features"][0, 0, 1].item() == 1
    assert batch["state_features"][1, 0, 1].item() == 0


def test_metadata_seed_and_outcomes_never_change_input_features():
    original = record()
    changed = deepcopy(original)
    for key in ("run_id", "decision_id", "source", "game_version", "split_group"):
        changed[key] = "private-unrelated-data"
    changed["metadata"] = {"draw_order": ["FUTURE_WIN"], "seed": "secret", "final_deck": ["WINNER"]}
    changed["observation"]["seed"] = "also-secret"
    changed["observation"]["draw_order"] = ["UNOBSERVED_CARD"]
    changed["chosen_action_id"] = "skip"
    changed["outcome"] = 0.0
    vocab = Vocabulary.build([original])
    assert Vocabulary.build([changed]).to_dict() == vocab.to_dict()
    first, second = collate_records([original], vocab), collate_records([changed], vocab)
    for key in first.keys() - {"policy_targets", "policy_mask", "value_targets", "value_mask"}:
        assert torch.equal(first[key], second[key]), key


def test_missing_value_labels_are_not_losses_and_missing_policy_labels_are_masked():
    example = record()
    example["outcome"] = None
    vocab = Vocabulary.build([example])
    model = small_model(vocab)
    batch = collate_records([example], vocab)
    assert not batch["value_mask"].item()
    losses = policy_value_loss(model(batch), batch)
    assert losses["value_loss"].item() == 0
    assert losses["policy_loss"].item() > 0
    example["chosen_action_id"] = None
    batch = collate_records([example], vocab)
    losses = policy_value_loss(model(batch), batch)
    assert batch["policy_targets"].item() == -1
    assert losses["loss"].item() == 0
    losses["loss"].backward()


def test_finite_gradients_and_learning_on_synthetic_labels():
    a, b = record(), record()
    b["observation"]["hp"] = 1
    b["observation"]["deck"] = [{"id": "STRIKE", "upgrades": 0}]
    b["chosen_action_id"] = "skip"
    b["outcome"] = 0.0
    vocab = Vocabulary.build([a, b])
    batch = collate_records([a, b], vocab)
    model = small_model(vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    initial = policy_value_loss(model(batch), batch)["loss"].item()
    for _ in range(30):
        optimizer.zero_grad()
        loss = policy_value_loss(model(batch), batch)["loss"]
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    final = policy_value_loss(model(batch), batch)["loss"].item()
    assert final < initial * 0.3
    assert model.parameter_count == model.count_parameters()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"action_id": ""}, "nonempty string"),
        ({"action_id": "b"}, "must be unique"),
        ({"price": float("inf")}, "action.price must be a finite number"),
        ({"upgrades": True}, "action.upgrades must be a finite number"),
    ],
)
def test_collate_validates_later_candidates(change, message):
    valid, invalid = record(), record()
    invalid["candidates"][2].update(change)
    with pytest.raises(ValueError, match=message):
        collate_records([valid, invalid], Vocabulary.build([valid]))


def test_no_silent_truncation_or_invalid_labels():
    example = record()
    vocab = Vocabulary.build([example])
    with pytest.raises(ValueError, match="truncation"):
        collate_records([example], vocab, max_state_tokens=1)
    with pytest.raises(ValueError, match="candidate actions"):
        collate_records([example], vocab, max_actions=1)
    example["chosen_action_id"] = "not-an-option"
    with pytest.raises(ValueError, match="not among"):
        collate_records([example], vocab)
    example["chosen_action_id"] = "a"
    example["observation"]["gold"] = float("nan")
    with pytest.raises(ValueError, match="finite number"):
        collate_records([example], vocab)


def test_masked_target_and_all_masked_actions_are_rejected():
    example = record()
    vocab = Vocabulary.build([example])
    batch = collate_records([example], vocab)
    model = small_model(vocab)
    batch["action_mask"][0, 0] = False
    outputs = model(batch)
    with pytest.raises(ValueError, match="masked candidate"):
        policy_value_loss(outputs, batch)
    batch["action_mask"][:] = False
    with pytest.raises(ValueError, match="at least one legal"):
        model(batch)
