"""Offline sequencing contract, feature ablations and CPU inference checks."""
from copy import deepcopy
import os
from types import SimpleNamespace

import pytest

from schema14_actions import encode_actions, visit_actions
from schema14_macro import vocabulary as baseline
from schema14_public import encode_public
from schema14_sequencing import ALL, GROUPS, encode, extend_rows, vocabulary


def opening():
    def card(index, name, cost, kind="Skill", target="Self", **stats):
        return dict(index=index, id="CARD." + name, type=kind, can_play=True, cost=cost,
                    target_type=target, stats=stats, sequence=dict(play_count=1))
    hand = [card(7, "BURST", 0, skills=2), card(3, "EXPOSE", 0, target="AnyEnemy", power=2),
            card(4, "BLADE_DANCE", 0, cards=3), card(6, "ACROBATICS", 0, cards=3),
            card(2, "WRAITH_FORM", 3, "Power", wraithformpower=1, intangiblepower=2),
            card(8, "POUNCE", 2, "Attack", "AnyEnemy", damage=14)]
    hand[0]["upgrades"] = 1
    for card, price in zip(hand, [1, 0, 1, 1, 3, 2], strict=True):
        preview = card["sequence"]
        preview["cost_without_free"] = price
        if card["target_type"] == "AnyEnemy":
            del preview["play_count"]
            preview["target_plays"] = [dict(target_index=i, play_count=1) for i in (0, 9)]
    enemies = [dict(index=9, id="MONSTER.SHRINKER_BEETLE", hp=16, block=12,
                    powers=[dict(id="POWER.ARTIFACT_POWER", amount=2)]),
               dict(index=0, id="MONSTER.SHRINKER_BEETLE", hp=10, block=0)]
    return dict(decision="combat_play", player=dict(hp=31), hand=hand, enemies=enemies,
                player_powers=[dict(id="POWER.FREE_SKILL_POWER", amount=1)], energy=3)


def legal(state):
    actions = []
    visit_actions(state, lambda kind, args, *refs, **kw: actions.append(
        SimpleNamespace(kind=kind, args=args)), potion_extension=True)
    return actions[::-1]


def hands(pair):
    return {r["id"]: r for r in pair[0]["records"] if r["role"] == "hand"}


def test_groups_and_bindings():
    state = opening()
    before = deepcopy(state)
    commands = legal(state)
    public = encode_public(state)
    old = public, encode_actions(state, commands, public)
    assert encode(state, commands, groups=()) == old
    for groups in [ALL, *[{name} for name in ALL]]:
        pair = encode(state, commands, groups=groups)
        found = set()
        for prior, after in zip(old, pair, strict=True):
            assert prior["refs"] == after["refs"]
            assert len(prior["records"]) == len(after["records"])
            for a, b in zip(prior["records"], after["records"], strict=True):
                assert a.items() <= b.items()
                found.update(b.keys() - a.keys())
        assert found == {k for group in groups for k in GROUPS[group]}
        assert all(a is b for a, b in zip(commands, pair[1]["bindings"], strict=True))
    assert state == before
    with pytest.raises(ValueError):
        encode(state, commands, groups=["everything"])
    with pytest.raises(ValueError):
        encode(state, commands[:-1])


def test_effects_and_targets_are_public_and_aligned():
    state = opening()
    state["hand"][1]["sequence"]["target_plays"][1]["play_count"] = 2
    state["enemies"][1]["powers"] = [dict(id="POWER.ARTIFACT_POWER", visible=False, amount=9)]
    pair = encode(state, legal(state))
    hand = hands(pair)
    assert hand["CARD.BURST"]["grants_skill_replays"] == 2
    assert hand["CARD.WRAITH_FORM"]["dex_loss_per_turn"] == 1
    assert hand["CARD.ACROBATICS"]["draw_count"] == hand["CARD.BLADE_DANCE"]["shivs_created"] == 3
    assert "draw_count" not in hand["CARD.BLADE_DANCE"]
    assert hand["CARD.ACROBATICS"]["discard_count"] == 1
    assert hand["CARD.EXPOSE"]["consumes_free"] == 1
    menu = pair[1]
    for cmd, row in zip(menu["bindings"], menu["records"], strict=True):
        if cmd.args.get("card_index") == 3:
            assert (row["block_removed"], row["artifact_removed"], row["vulnerable_applied"]) == (
                (12, 2, 4) if cmd.args["target_index"] == 9 else (0, 0, 2))
        else:
            assert not set(row).intersection(GROUPS["target"])
    other = dict(state, seed="hidden", future_ids=[100], hidden_draw_order=[1, 3])
    assert encode(other, legal(other)) == pair
    state["hand"][1]["sequence"]["target_plays"].append(dict(target_index=9, play_count=2))
    with pytest.raises(ValueError, match="Ambiguous"):
        encode(state, legal(state))


@pytest.mark.parametrize("index", [False, 0.0, -1])
def test_bad_preview_addresses(index):
    state = opening()
    state["hand"][1]["sequence"]["target_plays"][0]["target_index"] = index
    with pytest.raises(ValueError, match="Ambiguous"):
        encode(state, legal(state))


def test_followups_and_unknown_prices():
    state = opening()
    state["energy"] = 0
    state["hand"][4]["can_play"] = state["hand"][5]["can_play"] = False

    def rows():
        return hands(encode(state, legal(state)))

    assert rows()["CARD.BURST"]["affordable_skill_followups"] == 1
    state["player_powers"][0]["amount"] = 2
    assert rows()["CARD.BURST"]["affordable_skill_followups"] == 3
    state["hand"][0]["sequence"]["play_count"] = 2
    state["player_powers"].append(dict(id="POWER.BURST_POWER", amount=1))
    assert rows()["CARD.BURST"]["affordable_skill_followups"] == 1
    state["hand"][2]["costs_x"] = True
    assert "cost_without_free" not in rows()["CARD.BLADE_DANCE"]
    assert "affordable_skill_followups" not in rows()["CARD.BURST"]
    for card in state["hand"]:
        del card["sequence"]
    assert "cost_without_free" not in rows()["CARD.EXPOSE"]
    assert all("play_count" not in r for r in encode(state, legal(state))[1]["records"])


def test_burst_counts_legal_cards_once_and_abstains_on_void_form():
    state = opening()
    assert hands(encode(state, legal(state)))["CARD.BURST"]["affordable_skill_followups"] == 3
    for enemy in state["enemies"]:
        enemy["targetable"] = False
    assert hands(encode(state, legal(state)))["CARD.BURST"]["affordable_skill_followups"] == 2
    state["player_powers"] = [dict(id="POWER.VOID_FORM_POWER", amount=1)]
    assert "affordable_skill_followups" not in hands(encode(state, legal(state)))["CARD.BURST"]


@pytest.mark.parametrize("name", ["SMOGGY", "ENCORE", "RINGING", "SLOTH", "VELVET_CHOKER"])
def test_skill_or_card_caps(name):
    state = opening()
    if name == "VELVET_CHOKER":
        state["player"]["relics"] = [dict(id="RELIC.VELVET_CHOKER")]
    else:
        state["player_powers"].append(dict(id=f"POWER.{name}_POWER", amount=1))
    assert "affordable_skill_followups" not in hands(encode(state, legal(state)))["CARD.BURST"]


def test_reward_screen_unchanged():
    state = dict(decision="card_reward", player=dict(hp=31), can_skip=True,
                 cards=[dict(id="CARD.BURST", stats=dict(skills=1))])
    actions = legal(state)
    public = encode_public(state)
    assert encode(state, actions) == (public, encode_actions(state, actions, public))


def test_append_only():
    old, info = baseline()
    new, meta = vocabulary()
    assert len(new) == len(old) + 32 == 25826
    assert old.items() <= new.items()
    assert sorted(new.values()) == list(range(len(new)))
    assert info["vocab_sha256"] != meta["vocab_sha256"]
    assert baseline() == (old, info)


def test_cpu_zero_init_and_gradient():
    torch = pytest.importorskip("torch")
    from schema14_heads import PublicPolicy
    from schema14_value import ValueBranch
    from schema14_model import PublicTrunk
    from schema14_packed import Encoder
    from schema14_tensor import collate_public

    state = opening()
    state["player_powers"].append(dict(id="POWER.BURST_POWER", amount=1))
    for c in state["hand"]:
        if c["type"] == "Skill":
            if c["target_type"] == "AnyEnemy":
                for target in c["sequence"]["target_plays"]:
                    target["play_count"] = 2
            else:
                c["sequence"]["play_count"] = 2
    actions = legal(state)
    new = encode(state, actions)
    old = encode(state, actions, groups=())
    vocab, _ = vocabulary()
    original, _ = baseline()
    dense = collate_public([new], vocab)
    packed = Encoder(vocab)(*new)
    for key, value in packed.items():
        assert torch.equal(dense[key], torch.from_numpy(value))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1514)
        trunk = PublicTrunk(len(original), mode_emb=True)
        policy = PublicPolicy()
        value = ValueBranch(3, 2, hl_gauss=True)
        extended = PublicTrunk(len(vocab), mode_emb=True)
    weights = trunk.state_dict()
    weights["feature.weight"] = extend_rows(weights["feature.weight"])
    extended.load_state_dict(weights)
    assert torch.count_nonzero(extended.feature.weight[len(original):]) == 0
    with pytest.raises(ValueError):
        extend_rows(extended.feature.weight)

    def forward(net, batch):
        out = net(batch)
        logits = policy(out["candidates"], batch["macro"][batch["owner"]])
        values = value(out["context"], batch["macro"], future_ids=torch.tensor([[1]]),
                       future_slots=torch.tensor([[0]]))
        return logits, *values

    with torch.no_grad():
        reference = forward(trunk, collate_public([old], original))
    actual = forward(extended, dense)
    for a, b in zip(reference, actual, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=0)
    actual[0].sum().backward()
    grad = extended.feature.weight.grad[len(original):]
    assert torch.isfinite(grad).all() and (grad.abs().sum(1) > 0).all()


@pytest.mark.skipif(not os.getenv("S14_SEQUENCE_NATIVE"), reason="Optional private FP32 panel actor")
def test_native_sequence_parity():
    torch = pytest.importorskip("torch")
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    from schema14_tensor import collate_public

    state = opening()
    vocab, _ = vocabulary()
    actions = legal(state)
    batch = collate_public([encode(state, actions)], vocab)
    old, _ = baseline()
    control = collate_public([encode(state, actions, groups=())], old)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(15)
        trunk, policy = PublicTrunk(len(vocab)), PublicPolicy()
        path = os.environ["S14_SEQUENCE_NATIVE"]
        actor = NativeActor(path, trunk, policy)
        native = actor.forward(batch)
        ref = trunk(batch)
        ref["logits"] = policy(ref["candidates"], batch["macro"][batch["owner"]])
        for key in ref:
            torch.testing.assert_close(torch.from_numpy(native[key]), ref[key], atol=1e-5, rtol=0)
        # Also compare old vs. zero-extended weights on the same actor backend.
        before = PublicTrunk(len(old))
        base = NativeActor(path, before, policy).forward(control)
        weights = before.state_dict()
        weights["feature.weight"] = extend_rows(weights["feature.weight"])
        trunk.load_state_dict(weights)
        after = NativeActor(path, trunk, policy).forward(batch)
        for key in base:
            torch.testing.assert_close(torch.from_numpy(base[key]), torch.from_numpy(after[key]),
                                       atol=1e-5, rtol=0)


def test_visible_power_stacks_are_shared_across_the_hand():
    state = opening()
    state["player_powers"] += [
        dict(id="POWER.FREE_SKILL_POWER", amount=2),
        dict(id="POWER.FREE_SKILL_POWER", amount=9, visible=False),
        dict(id="POWER.BURST_POWER", amount=1),
        dict(id="POWER.BURST_POWER", amount=-1),
        dict(id="POWER.BURST_POWER", amount=2, visible=False),
    ]
    pair = encode(state, legal(state))
    hand = hands(pair)
    for name in ("CARD.EXPOSE", "CARD.BURST", "CARD.BLADE_DANCE"):
        assert hand[name]["free_charges"] == 3
    assert hand["CARD.POUNCE"]["free_charges"] == 0
    flags = [row["consumes_skill_replay"] for row in pair[1]["records"]
             if "consumes_skill_replay" in row]
    assert flags and not any(flags)
