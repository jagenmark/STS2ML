"""ARCH-09 offer selection, reindexing and historical pairing. No host launches."""

from copy import deepcopy
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import schema14_offers as offers
import schema14_pairing as pairing
import strategy_cases as cases


def fixture():
    deck = [dict(id="strike", type="attack", upgrades=0, cost=1)]
    player = dict(hp=62, max_hp=70, deck=deck, deck_size=1, relics=[], schema12_enemy_hp_loss=8,
                  schema12_end_combat_hp=62 / 70)
    state = dict(decision="card_reward", context=dict(act=1), player=player, can_skip=True,
                 cards=[dict(index=i, id=k) for i, k in enumerate("ABC")])
    data = json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    root = dict(hp=62, deck=deck, relics=[], actions=["A", "B", "C", "skip_card_reward"],
                index=0, reward=1, floor=2, seed="example", digest=hashlib.sha256(data).hexdigest(),
                probability=[.25] * 4)
    state.update(observed_history=[], macro_context={}, root_signals=[])
    return root, state


def test_edits_leave_real_offer_untouched():
    _, original = fixture()
    before = deepcopy(original)
    donor = dict(original["player"]["deck"][0], id="dagger")
    _, hp, swap, both = offers.contrasts(original, {"strike": donor})
    assert original == before and hp["player"]["deck"] == before["player"]["deck"]
    assert swap["player"]["hp"] == 62 and both["player"]["deck"] == [donor]
    assert hp["player"]["hp"] == both["player"]["hp"] == 16
    assert hp["player"]["schema12_end_combat_hp"] == 16 / 70
    assert len(offers.contrasts(original, {"strike": dict(donor, upgrades=1)})) == 2


def test_alignment_uses_physical_bindings(monkeypatch):
    _, state = fixture()
    monkeypatch.setattr(cases, "bindings", lambda _: (["A", "B", "C", "skip"], []))

    def encode(view):
        assert [c["index"] for c in view["cards"]] == [0, 1, 2]
        names = [c["id"] for c in view["cards"]] + ["skip"]
        return names, [], (view["player"]["hp"], names, np.array([-.015 * i for i in range(4)], np.float32))

    monkeypatch.setattr(cases, "encode", encode)
    rows, undo = offers.encode_grid(offers.contrasts(state, {}))
    assert len(rows) == 12 and len(set(map(tuple, undo))) == 6
    for (_, docs, _), inverse in zip(rows, undo, strict=True):
        assert [docs[i] for i in inverse] == ["A", "B", "C", "skip"]
    assert [c["id"] for c in state["cards"]] == list("ABC")


def test_direct_sensitivity_requires_every_order():
    undo = np.tile(np.arange(4), (12, 1))
    trace = {i: dict(choices=np.arange(4) + i * 4, direct=np.array([i % 2, 0, 0, 0]),
                     attention=np.tile([i % 2, 1 - i % 2], (4, 1))) for i in range(12)}
    assert offers.sensitivity(trace, undo, 0, 2)["both_all"]
    trace[11]["attention"] = trace[10]["attention"]
    assert not offers.sensitivity(trace, undo, 0, 2)["both_all"]
    trace[11]["choices"][0] = 0
    with pytest.raises(ValueError, match="choice map"):
        offers.sensitivity(trace, undo, 0, 2)


def test_presentation_errors():
    scores = np.tile([0., 1., 3., 2.], (6, 1))
    assert offers.reversal_error(np.vstack([scores, scores[:, ::-1]]), np.ones(12)) == 0
    with pytest.raises(ValueError, match="reversal"):
        offers.reversal_error(np.vstack([scores, scores]), np.ones(12))
    assert not offers.movement(scores)["flip"]
    scores[-1, 3] = 4
    assert offers.movement(scores)["skip_flip"]


def test_fixed_direct_read_is_per_binding():
    undo = np.tile(np.arange(4), (6, 1))
    undo[1] = [1, 0, 2, 3]
    z = np.tile([0., 1., 0., 0.], (6, 1))
    trace = {i: dict(direct=np.zeros(4)) for i in range(6)}
    z[1, 0] += 2
    trace[1]["direct"][1] = 2
    assert offers.movement(z)["flip"]
    assert not offers.fixed_read(z, trace, undo, 1)["flip"]
    z[2, 3] += 2
    assert offers.fixed_read(z, trace, undo, 1)["flip_survives"]


@pytest.mark.parametrize("damage", ["observation", "binding", "probability", "clean"])
def test_prefix_stops_before_root(monkeypatch, damage):
    root, view = fixture()
    if damage == "observation":
        view["player"]["hp"] = 61
    if damage == "probability":
        root["probability"] = [.4, .2, .2, .2]
    actions = [SimpleNamespace(kind="select_card_reward", args={"card_index": j}) for j in range(3)]
    actions.append(SimpleNamespace(kind="skip_card_reward", args={}))
    if damage == "binding":
        actions.reverse()
    row = (b"board", [bytes([j]) for j in range(4)], np.zeros(4, np.float32))
    game = SimpleNamespace(phase="card_reward", progress=lambda: (1, 2), reset=lambda _: None,
                           _game=SimpleNamespace(_observation_digest=lambda: root["digest"]),
                           _pending=(None, actions), _encode=lambda v: row)
    encode = game._encode
    live = dict(view, observed_history=SimpleNamespace(export=lambda: []))
    game.features = lambda include_teacher: (None, game._encode(live))
    monkeypatch.setitem(sys.modules, "numeric", SimpleNamespace(infer_np=lambda *a, **k: np.zeros((1, 4))))
    monkeypatch.setitem(sys.modules, "ppo_actor", SimpleNamespace(distribution=offers.probe.distribution))
    if damage == "clean":
        entry = pairing.prefix(game, None, root, lambda: None)
        assert entry["state"] == view and entry["wire"] == offers.probe.digest_row(row)
    else:
        with pytest.raises(ValueError, match="observation|mismatch"):
            pairing.prefix(game, None, root, lambda: None)
    assert game._encode is encode


def test_pairs_do_not_select_by_outcome_or_pool_repeats():
    win, death, late = dict(a1=True, win=True), dict(a1=False, win=False), dict(a1=True, win=False)
    root = dict(outcomes=[[win, win], [win, late], [death, death], [death, win]])
    card = np.tile([0., 3., 2., 1.], (6, 1))
    skip = np.tile([0., 3., 2., 4.], (6, 1))
    first = pairing.comparison(root, dict(baseline=skip, context=card, candidate=skip))
    second = pairing.comparison(root, dict(baseline=card, context=skip, candidate=skip))
    assert first["win"] == [1, -1] and second["a1"] == [-1, 0]
    assert first["switches"] == dict(context=True, candidate=False)
    skip[4] = card[4]
    assert pairing.comparison(root, dict(baseline=skip)) is None
    skip[4, 3] = skip[4, 1]
    assert pairing.stable_top(skip) is None
    counts = pairing.paired_counts([first, second, None])
    assert counts["stable"] == 2 and counts["win"]["split"] == 2
    assert counts["a1"]["tied"] == 2 and counts["win"]["alternative_both"] == 0
    assert counts["win"]["uncertainty"]["bootstrap95"] == [0., 0.]


def test_bootstrap_groups_by_root():
    assert pairing.uncertainty([[1, 1]]) is None
    stats = pairing.uncertainty([[1, 1], [0, -1]])
    assert stats["mean"] == .25
    assert stats["bootstrap95"] == stats["leave_one_out"] == [-.5, 1.]


def test_local_pilot_inventory():
    if not pairing.PILOT.exists():
        pytest.skip("Needs the local historical branch receipts")
    assert len(pairing.roots()) == 24


def test_local_archived_grid(monkeypatch):
    if not cases.ARCHIVE.exists() or not cases.SOURCE.exists():
        pytest.skip("Needs local public archives and certified source")
    from policy_options import ACTIVE
    if ACTIVE != {"commit_smith": True} or str(cases.SOURCE) not in sys.path:
        pytest.skip("Call strategy_probe.offline_process before imports")
    monkeypatch.syspath_prepend(str(cases.SOURCE))
    sample = list(offers.independent_offers())
    assert len(sample) == 55 and sum(v == 21293 for v, _ in sample) == 25
    rows, undo = offers.encode_grid(offers.contrasts(sample[0][1], {}))
    assert len(rows) == 12 and len(set(map(tuple, undo))) == 6
