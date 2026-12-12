"""Small offline ARCH-09 checks. No simulator, GPU or training checkpoint."""

from io import BytesIO
import json
import struct

import numpy as np
import pytest
import torch

import schema13_features as wire
import schema13_model as model
from schema10_features import ADDRESS, HEADER
from schema13_packed import pool_plan
from schema13_torch import Net13
from schema14_deck import DeckNet
import strategy_cases
import strategy_probe


@pytest.fixture(scope="module")
def pair():
    raw = model.initialize(427, width=128, heads=4, layers=1)
    # A trained Schema 13 policy can have both existing residuals active.
    rng = np.random.default_rng(907)
    for name in ("deck_out", "ctx_skip", "aux_weight"):
        raw[name][:] = rng.normal(0, .2 if name == "deck_out" else .01, raw[name].shape)
    ema = {"ema__" + k: raw[k] for k in model.shapes(128, 1)}
    for k in ("policy_out", "deck_out", "value", "aux_weight"):
        ema["ema__" + k] = -raw[k]
    return dict(raw, **ema, ema_steps=np.array(17))


def menu(hp=10, deck="AAB", *, size=2, masked=(), phase="card_reward", combat=False, offers=None):
    """Controlled Schema 13 records with a duplicate, an upgrade and a skip."""
    record = wire.record
    ids = {"A": "CARD.BACKFLIP", "B": "CARD.DEADLY_POISON"}
    groups = [record("phase/" + phase, {}), record("player", dict(hp=hp, max_hp=70))]
    docs = []
    for i, ident in enumerate(offers or ["CARD.FINISHER"] * (size - 1)):
        card = dict(id=ident, index=i)
        docs.append(ADDRESS.pack(len(groups), -1) + record("action/select_card_reward", card))
        groups.append(record("selectable", card))
    docs.append(ADDRESS.pack(-1, -1) + record("action/skip_card_reward", {}))
    groups.append(record("deck", {}) + b"".join(
        record("deck_card", dict(id=ids[c], upgrades=int(c == "B"))) for c in deck))
    if deck:
        groups.append(record("pile_attention", {}))
    lengths = [len(g) // wire.RECORD.size for g in groups]
    raw = HEADER.pack(combat, len(groups), 0) + struct.pack(f"<{len(groups)}H", *lengths) + b"".join(groups)
    priors = -.015 * np.arange(len(docs), dtype=np.float32)
    priors[list(masked)] = -1e6
    return raw, docs, priors


def mixed():
    return [menu(deck=""), menu(size=35, masked=(0, 17)), menu(combat=True),
            menu(56, "B", phase="rest_site"), menu(masked=(1,)), menu(61, "ABBA"),
            menu(phase="event_choice")]


def inputs(rows, layout="padded"):
    arrays = wire.collate(rows)
    if layout != "padded":
        if layout == "compact":
            plan = pool_plan(arrays[16:23], gather_gradient=True)
            arrays = (*arrays[:16], *plan, *arrays[23:])
        offsets = np.pad(arrays[4].sum(1).cumsum(), (1, 0)).astype(np.int32)
        arrays = (*arrays, offsets)
    return tuple(map(torch.from_numpy, arrays))


def activate(net):
    rng = np.random.default_rng(34)
    with torch.no_grad():
        net.gate.copy_(torch.from_numpy(rng.normal(0, .05, net.gate.shape)))
    return net


def original(w):
    base = Net13(128, 4, layers=1)
    base.load_state_dict({k: torch.from_numpy(w[k]) for k in base.state_dict()})
    return base


@pytest.mark.parametrize("ema", [False, True])
def test_import_and_reload(pair, ema):
    rows = mixed()
    buffer = BytesIO()
    np.savez(buffer, **pair)
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as archive:
        net = DeckNet(archive, ema=ema)
    w = model.load_weights(pair, ema=ema)
    base = original(w)
    assert net.gate.count_nonzero() == 0 and net.gate.numel() == 128 * model.RANK
    for k, p in base.named_parameters():
        assert torch.equal(getattr(net, k), p)
    for old, new in zip(model.infer_numpy(w, rows, all_values=True), net.infer_numpy(rows, all_values=True), strict=True):
        np.testing.assert_array_equal(old, new)
    restored = DeckNet(pair, ema=not ema)
    restored.load_state_dict(net.state_dict())
    for layout in ("padded", "packed", "compact"):
        args = inputs(rows, layout)
        old = base(*args, training_heads="prefight")
        new = restored(*args, training_heads="prefight")
        assert all(torch.equal(x, y) for x, y in zip(old, new, strict=True))
    with pytest.raises(RuntimeError, match="candidate_gate"):
        DeckNet(pair, source="candidate").load_state_dict(net.state_dict())


def test_bad_import(pair):
    with pytest.raises(ValueError, match="Incompatible"):
        DeckNet(dict(pair, schema=12))
    with pytest.raises(ValueError, match="deck_q"):
        DeckNet(dict(pair, ema__deck_q=pair["deck_q"][:, :-1]), ema=True)
    with pytest.raises(KeyError, match="ema__deck_out"):
        DeckNet({k: v for k, v in pair.items() if k != "ema__deck_out"}, ema=True)


@pytest.mark.parametrize("source", ["context", "candidate"])
def test_nonzero_masks_ownership_and_gradients(pair, source):
    rows = mixed()
    net = activate(DeckNet(pair, source=source))
    trace = {}
    reference = net.infer_numpy(rows, all_values=True, trace=trace)
    assert list(trace) == [1, 3, 5]
    assert [len(t["direct"]) for t in trace.values()] == [33, 2, 2]
    assert (trace[3]["attention"] == 1).all()
    for i, row in enumerate(rows):
        single = net.infer_numpy([row], all_values=True)
        np.testing.assert_allclose(reference[0][i, :len(row[1])], single[0][0], atol=1e-5, rtol=0)
    gradients = []
    for layout in ("padded", "packed", "compact"):
        args = inputs(rows, layout)
        actual = net(*args, all_values=True)
        for out, expected in zip(actual, reference, strict=True):
            np.testing.assert_allclose(out.detach().numpy(), expected, atol=1e-5, rtol=0)
        valid, prior = args[13], args[15]
        assert torch.equal(actual[0][~valid], prior[~valid])
        gradients.append(torch.autograd.grad(actual[0][valid].sum(), (net.gate, net.deck_q, net.deck_kv)))
    for group in zip(*gradients, strict=True):
        for grad in group:
            assert torch.isfinite(grad).all() and grad.norm() > 0
            torch.testing.assert_close(group[0], grad, atol=1e-5, rtol=2e-4)
    restored = DeckNet(pair, source=source)
    restored.load_state_dict(net.state_dict())
    np.testing.assert_array_equal(reference[0], restored.infer_numpy(rows))
    old = model.infer_numpy(pair, rows, all_values=True)
    for i in (0, 2, 4, 6):
        np.testing.assert_array_equal(old[0][i], reference[0][i])
    np.testing.assert_array_equal(old[1:], reference[1:])
    assert not np.array_equal(old[0][1], reference[0][1])
    # No eligible decks anywhere. Exercise the early return in both paths.
    empty = [rows[0], rows[2], rows[4], rows[6]]
    np.testing.assert_array_equal(net.infer_numpy(empty), model.infer_numpy(pair, empty))
    args = inputs(empty)
    assert torch.equal(net(*args)[0], original(pair)(*args)[0])


def test_zero_output_projection_delays_gate_gradient(pair):
    # Schema 13 initializes deck_out at zero on a cold start. In that case the
    # output can learn immediately, while the gate must wait for a nonzero read.
    net = DeckNet(dict(pair, deck_out=np.zeros_like(pair["deck_out"])))
    args = inputs([menu()])
    loss = net(*args)[0][0, 0]
    gate, output = torch.autograd.grad(loss, (net.gate, net.deck_out))
    assert gate.count_nonzero() == 0 and output.norm() > 0
    with torch.no_grad():
        net.deck_out.add_(output, alpha=-.01)
    gate, = torch.autograd.grad(net(*args)[0][0, 0], (net.gate,))
    assert torch.isfinite(gate).all() and gate.norm() > 0


def test_permutations(pair):
    net = activate(DeckNet(pair))
    raw, docs, prior = menu(size=5, masked=(1,))
    order = [4, 2, 0, 1, 3]
    moved = raw, [docs[i] for i in order], prior[order]
    rows = [(raw, docs, prior), moved, menu(deck="BAA", size=5, masked=(1,))]
    logits, values = net(*inputs(rows))
    torch.testing.assert_close(logits[0, order], logits[1], atol=1e-5, rtol=0)
    torch.testing.assert_close(logits[0], logits[2], atol=1e-5, rtol=0)
    torch.testing.assert_close(values, values[0].expand_as(values), atol=1e-5, rtol=0)


def test_learn_context_deck_interaction(pair):
    # Artificial XOR task. Remove the ordinary policy head and position offsets
    # so the direct deck read alone has to reverse a preference with HP.
    def grid(pairs):
        offers = ("CARD.FINISHER", "CARD.REFLEX")
        rows = [menu(hp, deck, offers=cards, masked=(2,)) for levels in pairs
                for cards in (offers, offers[::-1]) for deck in ("AAB", "ABB") for hp in levels]
        for _, _, prior in rows:
            prior[:2] = 0
        return inputs(rows)

    train = grid([(1, 70), (5, 60)])
    test = grid([(3, 63), (4, 67)])
    target = torch.tensor([0, 1, 1, 0, 1, 0, 0, 1] * 2)
    for source in ("candidate", "context"):
        net = DeckNet(pair, source=source)
        net.requires_grad_(False)
        net.policy_out.zero_()
        net.gate.requires_grad_(True)
        opt = torch.optim.Adam([net.gate], lr=.003)
        baseline = net(*test)[0].detach()
        assert (baseline.argmax(1) == target).sum() == 8
        # Fit the same signed margin in both presentations. Maximizing average
        # confidence can sacrifice one rotation to strengthen an easier one.
        for step in range(128):
            opt.zero_grad()
            scores = net(*train)[0]
            loss = (scores[:, 0] - scores[:, 1] - .1 * (1 - 2 * target)).square().mean()
            loss.backward()
            assert torch.isfinite(net.gate.grad).all()
            if step == 0:
                assert net.gate.grad.norm() > 0
            opt.step()
        assert net.gate.norm() > 0
        scores = net(*test)[0]
        correct = (scores.argmax(1) == target).sum().item()
        margins = (scores[:, 0] - scores[:, 1]) * (1 - 2 * target)
        print(source, "held-out correct", correct, "minimum signed margin", margins.min().item())
        assert correct == (16 if source == "context" else 8)
        if source == "context":
            assert margins.min() > .01
        with torch.no_grad():
            net.gate.zero_()
        assert torch.equal(net(*test)[0], baseline)


@pytest.fixture
def panel(monkeypatch):
    import numeric
    from policy_options import ACTIVE

    if not strategy_cases.ARCHIVE.is_file() or not strategy_cases.SOURCE.is_dir():
        pytest.skip("Needs the ARCH-08 v16916 public archive and certified Python helpers")
    if numeric.SCHEMA != 13 or wire.ID_VERSION != 3 or ACTIVE != {"commit_smith": True}:
        pytest.skip("Run with strategy_probe.offline_process() before model imports")
    monkeypatch.syspath_prepend(str(strategy_cases.SOURCE))
    return strategy_cases.cases(strategy_cases.sources())


@torch.no_grad()
def test_arch08_context_and_attention(pair, panel):
    evidence = strategy_cases.REPO / "docs/evidence/strategy-encoding-v1.json"
    frozen = json.loads(evidence.read_bytes())["cases"]
    for case in panel:
        info, cells = strategy_probe.prepare(case)
        assert json.loads(json.dumps(info)) == frozen[case.name]
        for rotated in range(2 if info["reindexed_sha256"] else 1):
            rows = [cell[3][1] if rotated else cell[2] for cell in cells.values()]
            keys, _, _, rotation = cells["base"]
            focus, reference = (keys.index(k) for k in (case.focus, case.reference))
            if rotated:
                focus, reference = rotation[0][focus], rotation[0][reference]
            args = inputs(rows)
            for ema in (False, True):
                w = model.load_weights(pair, ema=ema)
                net = DeckNet(pair, ema=ema)
                np.testing.assert_array_equal(net.infer_numpy(rows), model.infer_numpy(w, rows))
                for a, b in zip(original(w)(*args, training_heads=True), net(*args, training_heads=True), strict=True):
                    assert torch.equal(a, b)
                for source in ("candidate", "context"):
                    net = activate(DeckNet(pair, ema=ema, source=source))
                    trace = {}
                    logits = net.infer_numpy(rows, trace=trace)
                    torch_logits = net(*args)[0].numpy()
                    np.testing.assert_allclose(torch_logits, logits, rtol=0, atol=1e-5)
                    if case.collision:
                        np.testing.assert_array_equal(logits[0], logits[1])
                        continue
                    direct = np.stack([trace[i]["direct"] for i in range(4)])
                    margin = direct[:, focus] - direct[:, reference]
                    states = list(case.states.values())
                    for i in (0, 1):
                        before, after = trace[i], trace[i + 2]
                        assert rows[i][1] == rows[i + 2][1]
                        assert states[i]["player"]["deck"] == states[i + 2]["player"]["deck"]
                        delta = np.max(abs(before["attention"][focus] - after["attention"][focus]))
                        change = abs(margin[i] - margin[i + 2])
                        if source == "context":
                            assert delta > 1e-5 and change > 1e-5
                        else:
                            assert delta == change == 0


def test_private_data_never_enters_gate(pair, panel):
    state = panel[0].states["base"]
    for key in ("seed", "save", "rng", "future_rewards"):
        with pytest.raises(ValueError, match="Unreviewed observation fields"):
            strategy_cases.encode(dict(state, **{key: 42}))
    cards = state["player"]["deck"]
    assert cards != cards[::-1]
    rows = []
    for i, pile in enumerate((cards, cards[::-1])):
        public = dict(state, pile_order="unordered", draw_pile=pile, discard_pile=[], exhaust_pile=[],
                      play_pile=[], player_powers=[dict(visible=False, amount=i)])
        row = strategy_cases.encode(public)[2]
        rows.append((*row, dict(seed=i, save=f"private-{i}")))
    assert strategy_probe.digest_row(rows[0]) == strategy_probe.digest_row(rows[1])
    for a, b in zip(inputs(rows[:1]), inputs(rows[1:]), strict=True):
        assert torch.equal(a, b)
    net = activate(DeckNet(pair))
    for out in net(*inputs(rows), training_heads="prefight"):
        assert torch.equal(out[0], out[1])
    for out in net.infer_numpy(rows, all_values=True):
        np.testing.assert_array_equal(out[0], out[1])
