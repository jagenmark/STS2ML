"""ARCH-11 binding, permutation and trainability checks. No simulator."""

import itertools
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from schema14_reward import RewardReference, encode


def menu(ids, hp=20):
    cards = [dict(id=k, cost=1, upgrades=0, index=i) for i, k in enumerate(ids)]
    state = dict(decision="card_reward", cards=cards, can_skip=True,
                 player=dict(hp=hp, max_hp=100, deck=cards[:2], deck_size=2))
    actions = [SimpleNamespace(kind="select_card_reward", args=dict(card_index=i))
               for i in range(len(cards))]
    actions.append(SimpleNamespace(kind="skip_card_reward", args={}))
    return state, actions


def test_bindings():
    state, actions = menu("AAB")
    state["cards"][2].update(upgrades=1, enchantment="Nimble", enchantment_amount=2)
    offer, commands = encode(state, reversed(actions))
    assert offer.choices[0] is None and offer.choices[1].amount == 2
    assert offer.choices[2] == offer.choices[3]
    assert commands[2] is actions[1] and commands[3] is actions[0]
    for bad in (actions[1:], actions + actions[:1]):
        with pytest.raises(ValueError):
            encode(state, bad)
    with pytest.raises(ValueError):
        encode(dict(state, reward_alternatives=["gold"]), actions)


def test_duplicate_upgrade_empty_deck_and_hidden_state():
    state, actions = menu("AAA")
    state["player"].update(deck=[], deck_size=0)
    state["cards"][2]["upgrades"] = 1
    offer, _ = encode(state, actions)
    assert encode(dict(state, seed=17, hidden_order=[2, 1]), actions)[0] == offer
    assert offer.choices[2] != offer.choices[0]
    z, v, weights = RewardReference("A")(offer)
    assert z[0] == z[1] and weights.shape == (4, 0) and v.isfinite()


def test_learn_choice_and_remap_every_order():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        model = RewardReference("ABC")
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    examples = [encode(*menu("ABC", hp))[0] for hp in (20, 80)]
    for _ in range(60):
        logits = torch.stack([model(o)[0] for o in examples])
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
        opt.zero_grad()
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        opt.step()
    with torch.no_grad():
        assert not torch.allclose(model(examples[0])[2], model(examples[1])[2])
        for expected, offer in enumerate(examples):
            base, value, _ = model(offer)
            for order in itertools.permutations(range(3)):
                state, actions = menu(["ABC"[i] for i in order], int(100 * offer.health))
                state["player"]["deck"] = list(reversed(menu("ABC")[0]["player"]["deck"]))
                rotated, commands = encode(state, actions)
                z, v, _ = model(rotated)
                undo = [order.index(i) for i in range(3)] + [3]
                torch.testing.assert_close(z[undo], base)
                torch.testing.assert_close(v, value)
                assert commands[z.argmax().item()].args == {"card_index": order.index(expected)}


def test_archived_reward_permutations(monkeypatch):
    import strategy_cases as cases

    path = cases.REPO / "artifacts/public-ppo-schema13-v114-main/ema-eval/v21293/macro-states.json"
    if not path.exists() or not cases.SOURCE.exists():
        pytest.skip("Requires the local v21293 archive and certified Python bridge")
    monkeypatch.syspath_prepend(str(cases.SOURCE))
    legal = cases.legal_actions()
    states = [item["state"] for item in json.loads(path.read_bytes())]
    states = [s for s in states if s["decision"] == "card_reward" and not s.get("reward_alternatives")]
    assert len(states) == 86
    cards = [c for s in states for c in s["cards"] + s["player"]["deck"]]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        model = RewardReference([c["id"] for c in cards], [c.get("enchantment") or "" for c in cards])
    count = 0
    with torch.no_grad():
        for state in states:
            original, _ = encode(state, legal(state))
            logits, value, _ = model(original)
            for order in itertools.permutations(range(len(state["cards"]))):
                cards = [dict(state["cards"][j], index=i) for i, j in enumerate(order)]
                rotated = dict(state, cards=cards)
                offer, _ = encode(rotated, legal(rotated))
                z, v, _ = model(offer)
                undo = [order.index(i) for i in range(len(order))]
                if state["can_skip"]:
                    undo.append(len(order))
                assert tuple(offer.choices[i] for i in undo) == original.choices
                torch.testing.assert_close(z[undo], logits, rtol=0, atol=1e-5)
                torch.testing.assert_close(v, value, rtol=0, atol=1e-5)
                count += 1
    assert count == 552
