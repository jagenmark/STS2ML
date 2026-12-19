"""Event contracts, decisions, slot permutations and learner gradients (CPU)."""
import csv
from copy import deepcopy
from pathlib import Path

import pytest
import torch

import schema14_curses as base
from schema14_env import legal_actions
from schema14_event_rules import ANCIENTS, GIFTS, RULES, SPECIAL
from schema14_events import MARKER, encode, resolve, transaction, vocabulary
from schema14_heads import PublicPolicy
from schema14_model import PublicTrunk
from schema14_sequence_lane import SequenceLane
from schema14_tensor import collate_public


def fixture():
    options = [dict(index=i, text_key="THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION",
                    offer=dict(potion=k, slot=2*i, rarity="CARD_RARITY.COMMON", type="CARD_TYPE.SKILL"))
               for i, k in enumerate(("FLEX_POTION", "ENERGY_POTION"))]
    potions = [dict(index=i, id="POTION." + o["offer"]["potion"]) for i, o in enumerate(options)]
    player = dict(hp=67, max_hp=70, gold=437, potions=potions, potion_slots=[0, -1, 1], deck=[])
    return dict(decision="event_choice", event_id="EVENT.THE_FUTURE_OF_POTIONS",
                options=options, targets=[], player=player)


def test_pinned_actions():
    evidence = Path(__file__).resolve().parents[3] / "docs/evidence"
    catalog = {s.split(" | ")[0][2:] for s in (evidence / "event-catalog.md").read_text(
        encoding="utf8").splitlines() if s.startswith("| ") and not s.startswith(("| Event ID", "| ---"))}
    assert catalog == RULES.keys() | ANCIENTS | SPECIAL.keys()
    with (evidence / "event-options.csv").open(encoding="utf8") as file:
        options = list(csv.DictReader(file))
    assert len(options) == 273
    assert {r["option"].split(".")[-1] for r in options if r["event"] in ANCIENTS} == GIFTS.keys()
    for r in options:
        assert resolve(r["event"], r["option"]), r
    old, _ = base.vocabulary()
    vocab, info = vocabulary()
    assert old.items() <= vocab.items() and vocab[MARKER] >= len(old)
    assert info["size"] == len(vocab)


def test_potion_permutation_and_learning():
    state = fixture()
    original = deepcopy(state)
    public, menu = encode(state, legal_actions(state))
    assert original == state
    assert [public["records"][i]["event.item.potion"] for i, _ in menu["refs"]] == [
        "FLEX_POTION", "ENERGY_POTION"]
    swapped = deepcopy(state)
    swapped["options"].reverse()
    for i, o in enumerate(swapped["options"]):
        o["index"] = i
    vocab, _ = vocabulary()
    torch.manual_seed(2026)
    trunk = PublicTrunk(len(vocab), width=32, heads=2, layers=1, ffn=64)
    policy = PublicPolicy(32)
    with torch.no_grad():
        trunk.feature.weight[len(base.vocabulary()[0]):].zero_()

    def logits(s):
        p, m = encode(s, legal_actions(s))
        p["mode"] = 1
        b = collate_public([(p, m)], vocab)
        return policy(trunk(b)["candidates"], b["macro"][b["owner"]]).flatten()

    scores = logits(state)
    torch.testing.assert_close(scores[0], scores[1])
    # Deliberately train only the two new item rows, with a synthetic label.
    # This proves a learnable distinction, not a strategic preference.
    grad, = torch.autograd.grad(scores[0] - scores[1], trunk.feature.weight)
    with torch.no_grad():
        for name in ("FLEX_POTION", "ENERGY_POTION"):
            i = vocab[f'["str", "event.item.potion", "{name}"]']
            assert grad[i].norm() > 0
            trunk.feature.weight[i].add_(grad[i] / grad[i].norm())
    learned = logits(state)
    assert learned[0] > learned[1]
    torch.testing.assert_close(logits(swapped), learned.flip(0), atol=1e-5, rtol=1e-5)


def test_duplicate_belt_and_stale_preview():
    s = fixture()
    s["player"]["potions"][1]["id"] = "POTION.FLEX_POTION"
    s["options"][1]["offer"].update(potion="FLEX_POTION", type="CARD_TYPE.ATTACK")
    lane = SequenceLane(None)
    frame = lane._decision(s)
    assert "targets" not in frame and all("offer" not in o for o in frame["options"])
    public, menu = encode(lane.event_state(frame), legal_actions(frame))
    assert [public["records"][i]["event.type"] for i, _ in menu["refs"]] == ["Skill", "Attack"]
    assert sum(r.get("event.inventory", 0) for r in public["records"]) == 2
    lane._decision(s)
    with pytest.raises(ValueError, match="stale"):
        lane.event_state(frame)
    s["options"][1]["offer"]["slot"] = 1
    with pytest.raises(ValueError, match="Empty"):
        encode(s, legal_actions(s))


def test_costs_targets_and_pages():
    player = fixture()["player"]
    targets = [dict(type="Attack", cost=3, upgraded=True, enchanted=False, tags=["SLITHER", "SOWN"]),
               dict(type="Power", cost=2, upgraded=False, enchanted=False, tags=["SOWN", "upgrade"]),
               dict(type="Skill", cost=1, upgraded=False, enchanted=True, tags=["upgrade"])]
    def option(e, key, page="INITIAL", **data):
        row = dict(text_key=f"{e}.pages.{page}.options.{key}", vars=data)
        return transaction(e, row, player, targets, {"records": []})

    baths = option("ABYSSAL_BATHS", "IMMERSE", MaxHp=2, Damage=3)
    assert baths["event.hp_after"] == 66 and baths["event.max_hp_after"] == 72
    assert option("MUSEUM_OF_TORTURE", "BREAK_OUT", MaxHp=6)["event.hp_after"] == 64
    assert option("PAEL", "PAELS_CLAW")["event.amount"] == 1
    assert option("PAEL", "PAELS_GROWTH")["event.amount"] == 4
    bridge = dict(text_key="OVERCOME", offer=dict(card="STRIKE_SILENT", upgrades=1))
    lost = transaction("SLIPPERY_BRIDGE", bridge, player, targets, {"records": []})
    assert lost["event.item.card"] == "STRIKE_SILENT" and lost["event.displayed_upgrades"] == 1
    eat = option("SAPPHIRE_SEED", "EAT", Heal=9)
    assert eat["event.effective_heal"] == 3 and eat["event.target.eligible"] == 2
    plant = option("SAPPHIRE_SEED", "PLANT")
    assert plant["event.target.power"] == plant["event.target.cost_2"] == 1
    assert "event.heal" not in plant
    snake = option("WOOD_CARVINGS", "SNAKE")
    assert snake["event.target.eligible"] == snake["event.target.cost_3"] == 1
    assert option("MORPHIC_GROVE", "GROUP")["event.gold"] == -437
    assert option("TRIAL", "GUILTY", "MERCHANT")["event.random_relics"] == 2
    assert option("TRIAL", "GUILTY", "NOBLE")["event.effective_heal"] == 3
    assert option("TABLET_OF_TRUTH", "DECIPHER", "DECIPHER_4", DecipherMaxHpLoss=6)["event.upgrade_all"] == 1
    with pytest.raises(ValueError, match="Unreviewed"):
        option("TRIAL", "GUILTY", "UNKNOWN")
    data = dict(Gold=100, Potion="FLEX_POTION.title", Relic="ANCHOR.title")
    gold, potion, relic = [option("RANWID_THE_ELDER", k, **data) for k in ("GOLD", "POTION", "RELIC")]
    assert gold["event.gold_after"] == 337 and "event.item.relic" not in gold
    assert "event.gold" not in potion and potion["event.item.potion"] == "FLEX_POTION"
    assert "event.item.potion" not in relic and relic["event.random_relics"] == 2
    assert relic["event.item.relic"] == "ANCHOR"


def test_locked_and_non_event():
    s = fixture()
    s["options"][0].update(is_locked=True, offer=None)
    p, m = encode(s, legal_actions(s))
    assert len(m["bindings"]) == 1 and "event.offer" not in p["records"][p["refs"]["option", 0]]
    rest = dict(decision="rest_site", player=s["player"], options=[dict(index=0, id="REST")])
    actions = legal_actions(rest)
    assert encode(rest, actions) == base.encode(rest, actions)


def test_transfer_and_exploration():
    from schema14_event_probe import aliases, explore, share
    state = fixture()
    public, menu = encode(state, legal_actions(state))
    public["mode"] = 1
    vocab, _ = vocabulary()
    batch = collate_public([(public, menu)], vocab)
    mapping = aliases(vocab)
    assert share(batch, mapping, vocab[MARKER], 0) is batch
    trial = share(batch, mapping, vocab[MARKER], 0.25)
    idx = vocab['["str", "id", "POTION.FLEX_POTION"]']
    mask = trial["public_ids"] == idx
    assert sorted(trial["public_weights"][mask].tolist()) == [0.25, 1]
    assert (batch["public_ids"] == idx).sum() == 1
    assert explore([1]).tolist() == [1]
    assert explore([0.6, 0.4]).tolist() == [0.6, 0.4]
    assert explore([0, 1, 0]).tolist() == pytest.approx([0.05, 0.9, 0.05])


def test_transition(tmp_path):
    import json
    from types import SimpleNamespace as NS
    from schema14_main import EVENT_MANIFEST, event_start, publication_count
    path = tmp_path / "event-start.json"
    receipt = dict(version=29728, manifest=EVENT_MANIFEST, terms=len(vocabulary()[0]))
    path.write_text(json.dumps(receipt))
    start = event_start(tmp_path, EVENT_MANIFEST, 29728, 29600)
    run = NS(version=start, aux234=True, aux=NS(enabled=(2, 3, 4), controller=NS(microbatches=12)))
    assert publication_count(run, 29488, curse=29600, event=start) == 4
    for changes in (dict(version=29600), dict(version=29727), dict(terms=25827), dict(manifest="stale")):
        path.write_text(json.dumps(dict(receipt, **changes)))
        with pytest.raises(ValueError):
            event_start(tmp_path, EVENT_MANIFEST, 29728, 29600)


def test_event_training_replay():
    from functools import partial
    from types import SimpleNamespace as NS
    import numpy as np
    from schema14_collect import Collector, _digest
    from schema14_event_probe import exploration_bias, transfer_gain
    from schema14_learner import Learner, _policy
    from schema14_macro import MapMemory
    from schema14_packed import Encoder, GpuGeneration
    from schema14_private import SLOTS
    from schema14_shard import encode as wire, decode_flat, FlatBatch, decode
    from schema14_value import ValueBranch

    class Env:
        def reset(self, seed):
            self.macro_memory = MapMemory()
            state = fixture()
            state.update(context=dict(act=1, floor=5))
            return NS(state=state, actions=legal_actions(state), steps=0, done=False)

        def event_state(self, state):
            return state

        def step(self, action):
            return NS(steps=1, done=True, reward=1.)

    vocab, _ = vocabulary()
    logits = np.array([0., -14.])
    behavior = NS(actor=NS(vocab=len(vocab), forward=lambda b: dict(logits=logits)),
                  manifest="event", vocab_hash=_digest(vocab), version=128)
    encoder = Encoder(vocab)
    args = dict(lane=0, seed=3, vocab=vocab, manifest="event")
    collector = Collector(Env(), **args)
    rows = collector.collect(2, behavior, encoder=encoder)
    stream = collector.checkpoint()
    restored = Collector(Env(), **args)
    restored.restore(stream)
    assert restored.checkpoint() == stream
    assert transfer_gain(128, 0) == 0.5
    assert transfer_gain(1000, 0) == 1 and transfer_gain(99, 100) == 0
    assert exploration_bias([0, 0]) is None and exploration_bias([1]) is None
    # Split the same menu across a checkpoint. Only its first appearance qualifies.
    class Repeat(Env):
        def step(self, action):
            frame = self.reset(None)
            self.position = getattr(self, "position", 0) + 1
            frame.steps, frame.reward = self.position, 0.
            return frame

        def snapshot(self):
            return {}

        def restore(self, snapshot):
            return self.step(None)

    first = Collector(Repeat(), **args)
    assert "event_bias" in first.collect(1, behavior, encoder=encoder)[0].observation.public["packed"]
    resumed = Collector(Repeat(), **args)
    resumed.restore(first.checkpoint())
    assert "event_bias" not in resumed.collect(1, behavior, encoder=encoder)[0].observation.public["packed"]
    data = wire(rows, stream)
    decoded, _ = decode(data, 0, 128, "event")
    shard, _ = decode_flat(data, 0, 128, "event")
    assert sorted(shard.weights[shard.ids == vocab['["str", "id", "POTION.FLEX_POTION"]']]) == [0.5, 0.5, 1, 1]
    generation = GpuGeneration(FlatBatch([shard]), "cpu")
    prepared = generation.slice(torch.tensor([1, 0]))
    bias = prepared[1]["event_bias"].reshape(2, 2)
    raw = torch.tensor([logits.tolist()] * 2, requires_grad=True)
    scores, entropy = _policy(raw + bias, prepared[1]["actions"])
    torch.testing.assert_close(scores, torch.tensor([r.behavior_logp for r in rows[::-1]]))
    assert entropy.isfinite().all() and (raw + bias).softmax(1)[0, 1].item() == pytest.approx(0.1, abs=1e-5)
    (raw + bias).log_softmax(1)[0, 1].backward()
    assert raw.grad[0, 1] > 0.89
    learner = Learner(partial(collate_public, vocab=vocab),
                      PublicTrunk(len(vocab), width=12, layers=1, heads=3, ffn=19),
                      PublicPolicy(12), ValueBranch(3, SLOTS, 12))
    dense = learner([r.observation for r in decoded[::-1]], padded=True)[0]
    packed = learner._prepared(prepared, [])[0]
    torch.testing.assert_close(dense, packed, atol=1e-5, rtol=1e-5)
    packed[:, 1].sum().backward()
    idx = vocab['["str", "id", "POTION.ENERGY_POTION"]']
    assert learner.actor.trunk.feature.weight.grad[idx].norm() > 0
