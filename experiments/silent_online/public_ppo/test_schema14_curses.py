"""CPU checks for the curse contract. No host or training checkpoint."""
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import hashlib
import tempfile

import pytest

from schema14_curses import MARKER, encode, vocabulary
from schema14_sequencing import encode as baseline_encode, vocabulary as baseline
from test_schema14_sequencing import legal, opening


def selection():
    cards = [dict(id="CARD.SHAME", type="Curse", keywords=["Unplayable"]),
             dict(id="CARD.STRIKE_SILENT", type="Attack"),
             dict(id="CARD.CLUMSY", type="Curse", keywords=["Unplayable", "Ethereal"]),
             dict(id="CARD.GUILTY", type="Curse", keywords=["Unplayable"], stats={"combats": 3})]
    return dict(decision="card_select", card_selection=dict(kind="remove"), player=dict(hp=31, deck=cards),
                min_select=1, max_select=1, cards=cards)


@pytest.mark.parametrize("name,kind,words,stats,removable,expected", [
    ("SHAME", "Curse", ["Unplayable"], {"frail": 1}, True, True),
    ("DOUBT", "curse", ["Unplayable"], {}, True, True),
    ("INJURY", "CURSE", [], None, True, True),
    ("SPORE_MIND", "Curse", ["Exhaust"], {}, True, True),
    ("DEBT", "Curse", ["Unplayable"], {"gold": 10}, True, True),
    ("POOR_SLEEP", "Curse", ["Unplayable", "Retain"], {}, True, True),
    ("CLUMSY", "Curse", ["Ethereal"], {}, True, False),
    ("GUILTY", "Curse", ["Unplayable"], {"combats": 5}, True, False),
    ("GUILTY", "Curse", [], {"Combats": 0}, True, False),
    ("ASCENDERS_BANE", "Curse", ["Ethereal", "Eternal"], {}, False, False),
    ("OTHER", "Curse", ["Eternal"], {}, True, False),
    ("OTHER", "Curse", [], {}, False, False),
    ("STRIKE_SILENT", "Attack", [], {}, True, False),
    ("DEFEND_SILENT", "Skill", [], {}, True, False),
])
def test_public_fields(name, kind, words, stats, removable, expected):
    state = selection()
    state["cards"][0].update(id="CARD." + name, type=kind, keywords=words, stats=stats,
                             is_removable=removable, index=19)
    before = deepcopy(state)
    public, _ = encode(state, legal(state))
    for ref in (("deck", 0), ("selectable", 19)):
        row = public["records"][public["refs"][ref]]
        assert ("curse_persistence" in row) is expected
    assert state == before


def test_roles_and_pile_grouping():
    state = opening()
    curse, _, _, guilty = selection()["cards"]
    state["hand"].append(dict(curse, index=12, can_play=False))
    state["known_draw"] = [curse, guilty]
    for key in ("draw_pile", "discard_pile", "play_pile", "exhaust_pile"):
        state[key] = [curse, guilty, curse]
    public, _ = encode(state, legal(state))
    marked = [r for r in public["records"] if "curse_persistence" in r]
    assert sorted(r["role"] for r in marked) == sorted(
        ["hand", "known_draw", "draw_pile", "discard_pile", "play_pile", "exhaust_pile"])
    assert all(r["id"] == "CARD.SHAME" and r.get("count", 2) == 2 for r in marked)
    state["draw_pile"][0] = dict(curse, is_removable=False)
    public, _ = encode(state, legal(state))
    assert not any("curse_persistence" in r for r in public["records"] if r["role"] == "draw_pile")
    for phase, role in (("card_reward", "reward"), ("shop", "shop_card")):
        state = dict(decision=phase, player=dict(hp=31, gold=55, potions=[]),
                     cards=[dict(curse, index=5, cost=1, is_stocked=True)])
        public, _ = encode(state, legal(state))
        assert public["records"][public["refs"][role, 5]]["curse_persistence"] == "permanent_removable"


def test_append_only():
    old, info = baseline()
    new, meta = vocabulary()
    assert len(old) == new[MARKER] == 25826
    assert new == {**old, MARKER: 25826}
    assert meta["size"] == 25827 and info["vocab_sha256"] != meta["vocab_sha256"]
    assert baseline() == (old, info)


def test_restore_checks_arch15_once_with_sequencing_intact():
    from types import SimpleNamespace
    from schema14_collect import Collector, _digest
    from schema14_main import CURSE_MANIFEST, SEQUENCE_MANIFEST
    from schema14_private import from_initial_save

    state = opening()
    state["hand"].append(dict(selection()["cards"][0], index=13, can_play=False))
    frame = SimpleNamespace(steps=1, done=False, state=state, actions=legal(state))
    env = SimpleNamespace(restore=lambda snapshot: frame, snapshot=lambda: {"steps": 1})
    source = Collector(env, lane=0, seed=141, vocab=baseline()[0], manifest=SEQUENCE_MANIFEST)
    source._frame, source._step, source._last_version = frame, 1, 123
    source._record = from_initial_save(None, lane=0, trajectory=0, vocab=())
    old = source.checkpoint()
    new = vocabulary()[0]

    def target():
        return Collector(env, lane=0, seed=141, vocab=new, manifest=CURSE_MANIFEST)

    def convert(data, marker):
        row = dict(data, manifest=CURSE_MANIFEST, vocab_hash=_digest(new), source_menu=marker)
        row.pop("sha256")
        return dict(row, sha256=_digest(row))

    current = target()
    current.restore(convert(old, "arch15"))
    after = current.checkpoint()
    assert "source_menu" not in after and old["active"]["menu"] != after["active"]["menu"]
    resumed = target()
    resumed.restore(after)
    assert resumed.checkpoint() == after
    with pytest.raises(ValueError, match="menu or bindings"):
        target().restore(convert(after, "arch15"))
    with pytest.raises(ValueError, match="source menu"):
        target().restore(convert(old, "arch14"))


def test_removal_logits_values_and_gradient():
    torch = pytest.importorskip("torch")
    from schema14_heads import PublicPolicy
    from schema14_learner import Observation
    from schema14_model import PublicTrunk
    from schema14_packed import Encoder, compact, gather
    from schema14_sequencing import MARKER as sequence_marker
    from schema14_tensor import collate_public
    from schema14_value import ValueBranch

    state = selection()
    actions = legal(state)
    old, new = baseline()[0], vocabulary()[0]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        trunk = PublicTrunk(len(old), mode_emb=True)
        extended = PublicTrunk(len(new), mode_emb=True)
        policy = PublicPolicy()
        value = ValueBranch(3, 2, hl_gauss=True)
    trunk.dense_extension_start = extended.dense_extension_start = old[sequence_marker]
    weights = trunk.state_dict()
    weights["feature.weight"] = torch.nn.functional.pad(weights["feature.weight"], (0, 0, 0, 1))
    extended.load_state_dict(weights)

    def evaluate(net, pair, vocab):
        dense = collate_public([pair], vocab)
        packed = Encoder(vocab)(*pair)
        assert all(torch.equal(dense[k], torch.from_numpy(v)) for k, v in packed.items())
        obs = compact(Observation(0, 0, 0, *pair, (1,), (0,)), packed)
        outputs = []
        for batch in (dense, gather([obs], sparse=True)):
            out = net(batch)
            logits = policy(out["candidates"], batch["macro"][batch["owner"]])
            values = value(out["context"], batch["macro"], future_ids=torch.tensor([[1]]),
                           future_slots=torch.tensor([[0]]))
            outputs.append((logits, *values))
        torch.testing.assert_close(*outputs, atol=2e-6, rtol=0)
        return outputs

    with torch.no_grad():
        reference = evaluate(trunk, baseline_encode(state, actions), old)
    actual = evaluate(extended, encode(state, actions), new)
    for a, b, tol in zip(reference, actual, (2e-6, 0), strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=0)
    for logits, *_ in actual:
        extended.zero_grad()
        (logits[-1] - logits[-2]).backward()
        grad = extended.feature.weight.grad[-1]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_checkpoint_round_trip():
    torch = pytest.importorskip("torch")
    from schema14_collect import _digest
    from schema14_curse_migrate import change, CURSE_MANIFEST
    from schema14_env import _COMBAT_RUNTIME, _COMBAT_SHA
    from schema14_main import MODE_DLL, SEQUENCE_MANIFEST, checkpoint_plan
    from schema14_mode_migrate import identity, verify
    from schema14_pipeline import Plan, Shape, _factory
    from schema14_private import build_private_vocab, SLOTS
    from schema14_sequence_bundle import SIGNATURE
    from schema14_sequence_migrate import KEY
    from schema14_training import ScratchTraining

    old, info = baseline()
    plan = Plan(micro_rows=256, half_life=10_000_000)
    private = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    contract = dict(format=2, history="gelu-age-v1", runtime=dict(host=_COMBAT_SHA, public=info,
                    sequence_bundle=SIGNATURE), shape=dict(asdict(Shape()), mode_emb=True),
                    dll=hashlib.sha256(MODE_DLL.read_bytes()).hexdigest(), lanes=24, plan=asdict(plan),
                    seed=141, capture_private=True, private_vocab=private, slots=SLOTS, vocab=old)
    assert identity(contract) == SEQUENCE_MANIFEST
    factory = partial(_factory, old, len(private), Shape(), mode_emb=True, hl_gauss=True)
    version = 30016
    run = ScratchTraining(factory, seed=141, manifest=SEQUENCE_MANIFEST, aux234=True,
                          plan=checkpoint_plan(plan, SEQUENCE_MANIFEST, version))
    run.advance_stage()
    run.advance_stage()
    run.version, run.decisions, run.optimizer_steps = version, version * 98304, version * 24
    for p in run.learner.parameters():
        p.grad = torch.full_like(p, 0.01)
    run.optimizer.step()
    run.optimizer.zero_grad()
    run.ema[KEY][1].fill_(2)
    run.aux.controller.microbatches = 1234
    for lane in range(24):
        row = dict(lane=lane, seed=141 + lane, manifest=SEQUENCE_MANIFEST, vocab_hash=_digest(old),
                   private_hash=_digest(private), last_version=version - 2, capture_private=True,
                   practice={}, active=dict(menu="old") if lane else None)
        run.streams[lane] = dict(row, sha256=_digest(row))
    t = run.checkpoint()
    index = list(dict(run.learner.named_parameters())).index(KEY)
    del run
    with pytest.raises(ValueError):
        change(dict(contract=dict(contract, seed=1), training=t))
    with pytest.raises(ValueError):
        change(dict(contract=contract, training={k: v for k, v in t.items() if k != "aux234"}))
    result = change(dict(contract=contract, training=t))
    with tempfile.TemporaryFile() as file:
        torch.save(result, file)
        file.seek(0)
        loaded = torch.load(file, weights_only=True, map_location="cpu")
    assert identity(loaded["contract"]) == CURSE_MANIFEST
    after = loaded["training"]
    verify(result["training"], after)
    verify(t["aux234"], after["aux234"])
    assert "source_menu" not in after["streams"][0]
    assert after["streams"][1]["source_menu"] == "arch15"
    assert "source_menu" not in t["streams"][1]

    def tensors(data):
        moments = data["optimizer"]["state"][index]
        return (data["raw"][KEY], data["ema"][KEY], data["behavior"][KEY.removeprefix("actor.")],
                moments["exp_avg"], moments["exp_avg_sq"])

    for a, b in zip(tensors(t), tensors(after), strict=True):
        assert len(a) == 25826 and len(b) == 25827
        assert torch.equal(a, b[:-1]) and not torch.count_nonzero(b[-1])
