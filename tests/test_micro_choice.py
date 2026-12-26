"""Compare effect selection with the original per-group reduction."""

import pytest
import torch

from sts2rl.micro import choose_micro_action
from sts2rl.native import NativeError, legal_actions
from sts2rl.teacher import equivalent_groups
from test_micro import state


def original_choice(obs, logits):
    actions = legal_actions(obs)
    indices = {a.id: i for i, a in enumerate(actions)}
    groups = equivalent_groups(obs, actions)
    best = max(groups, key=lambda group: float(torch.logsumexp(
        logits[[indices[a.id] for a in group]], dim=0)))
    return max(best, key=lambda a: float(logits[indices[a.id]]))


@pytest.fixture(params=[torch.float32, torch.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("scores", [
    [1, 3, 3, 2, 0],
    [float("nan"), 1, 2, 3, 4],
    [1, float("nan"), 2, 3, 4],
    [-float("inf"), 1, float("inf"), float("inf"), 4],
    [-float("inf")] * 5,
    [-0.0, 0.0, -1, -2, -3],
    [1, 1 + 2**-40, 0, 0, 0],
])
def test_combat_with_strided_padded_logits(dtype, scores):
    obs = state()
    obs["enemies"].append({**obs["enemies"][0], "index": 1})
    obs["player"]["potions"] = [{"index": 0, "target_type": "AnyEnemy", "can_use": True}]
    logits = torch.tensor([[v, 0] for v in scores + [float("inf")]], dtype=dtype)[:, 0]
    assert not logits.is_contiguous()
    assert choose_micro_action(obs, logits) == original_choice(obs, logits)


@pytest.mark.parametrize("count,limit,size", [(40, 2, 821), (10, 10, 1024)])
def test_large_selection(dtype, count, limit, size):
    combat = state()
    obs = {"decision": "card_select", "combat_state": combat, "player": combat["player"],
           "prompt": "Discard", "min_select": 0, "max_select": limit,
           "cards": [{**combat["hand"][0], "index": i} for i in range(count)]}
    assert len(legal_actions(obs)) == size
    logits = torch.arange(size + 1, dtype=dtype)
    assert choose_micro_action(obs, logits) == original_choice(obs, logits)


@pytest.mark.parametrize("mass", [[.3, .3, .4], [.25, .3, .45], [.1, .1, .8]])
def test_duplicate_starters(dtype, mass):
    obs = state()
    obs["hand"].append({**obs["hand"][0], "index": 1})
    logits = torch.tensor(mass, dtype=dtype).log()
    assert choose_micro_action(obs, logits) == original_choice(obs, logits)


@pytest.mark.parametrize("logits", [
    torch.tensor([[0.], [1.]]),
    torch.tensor([1., 2.], dtype=torch.float16),
    torch.tensor([2**30, 2**30 + 1]),
])
def test_other_supported_inputs_keep_group_reduction(logits):
    obs = state()
    assert choose_micro_action(obs, logits) == original_choice(obs, logits)


@pytest.mark.parametrize("logits,error", [
    (torch.tensor(1.), IndexError),
    (torch.ones(1), IndexError),
    (torch.ones(2, 2), ValueError),
    (torch.empty(2, device="meta"), RuntimeError),
    ([0., 1.], TypeError),
])
def test_invalid_logits(logits, error):
    for choose in (original_choice, choose_micro_action):
        with pytest.raises(error):
            choose(state(), logits)


def test_snapshot_and_legal_action_validation():
    obs = state()
    logits = torch.zeros(2)
    first = choose_micro_action(obs, logits)
    obs["energy"] -= 1
    assert choose_micro_action(obs, logits) == original_choice(obs, logits) != first
    obs["hand"][0]["target_type"] = "unknown"
    with pytest.raises(NativeError, match="Unsupported target type"):
        choose_micro_action(obs, logits)


def test_missing_starter_identity_still_fails_grouping():
    obs = state()
    del obs["hand"][0]["id"]
    for choose in (original_choice, choose_micro_action):
        with pytest.raises(KeyError, match="id"):
            choose(obs, torch.zeros(2))
