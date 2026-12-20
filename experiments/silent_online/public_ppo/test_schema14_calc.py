"""ARCH-16 tactical combat calculator, vocab, parity and migration tests (CPU)."""
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import hashlib
import json
import tempfile
from types import SimpleNamespace

import pytest

from schema14_calc import (
    CATEGORICAL_FIELDS,
    MARKER,
    NUMERIC_FIELDS,
    PREFIX,
    encode,
    enrich,
    vocabulary,
)
from schema14_events import encode as event_encode, vocabulary as event_vocabulary
from schema14_tensor import _terms
from test_schema14_sequencing import legal, opening


def _make_combat_state():
    """Rich multi-enemy combat state exercising every calc.* feature group."""
    hand = [
        dict(
            index=0,
            id="CARD.STRIKE_SILENT",
            type="Attack",
            can_play=True,
            cost=1,
            target_type="AnyEnemy",
            stats=dict(damage=10),
            damage_by_target=[
                dict(target_index=10, damage=12),
                dict(target_index=11, damage=10),
                dict(target_index=12, damage=10),
            ],
            sequence=dict(target_plays=[
                dict(target_index=10, play_count=1),
                dict(target_index=11, play_count=2),
                dict(target_index=12, play_count=1),
            ]),
        ),
        dict(
            index=1,
            id="CARD.DEFEND_SILENT",
            type="Skill",
            can_play=True,
            cost=1,
            target_type="Self",
            stats=dict(block=5, calculatedblock=8),
            sequence=dict(play_count=2),
        ),
        dict(
            index=2,
            id="CARD.DAGGER_SPRAY",
            type="Attack",
            can_play=True,
            cost=2,
            target_type="AllEnemies",
            stats=dict(damage=6, calculateddamage=10),
            sequence=dict(play_count=1),
        ),
        dict(
            index=3,
            id="CARD.MALAISE",
            type="Skill",
            can_play=True,
            cost=0,
            costs_x=True,
            target_type="AnyEnemy",
            stats={},
        ),
        dict(
            index=4,
            id="CARD.FLECHETTES",
            type="Attack",
            can_play=False,
            cost=4,
            target_type="AnyEnemy",
            stats={},
        ),
    ]
    enemies = [
        dict(
            index=10,
            id="MONSTER.SHRINKER_BEETLE",
            hp=10,
            block=2,
            intents=[dict(type="Attack", damage=6, hits=2, total_damage=12)],
            powers=[dict(id="POWER.POISON_POWER", amount=10, visible=True)],
        ),
        dict(
            index=11,
            id="MONSTER.LOUSE_PROGENITOR",
            hp=18,
            block=0,
            intents=[dict(type="Attack", damage=5, hits=3)],  # no total_damage -> 15
            powers=[
                dict(id="POWER.POISON_POWER", amount=4, visible=True),
                dict(id="POWER.POISON_POWER", amount=99, visible=False),  # ignored
            ],
        ),
        dict(
            index=12,
            id="MONSTER.FLAIL_KNIGHT",
            hp=8,
            block=0,
            intents=[dict(type="Buff")],
            powers=[
                dict(id="POWER.INTANGIBLE_POWER", amount=1, visible=True),
                dict(id="POWER.POISON_POWER", amount=10, visible=True),
            ],
        ),
        dict(
            index=13,
            id="MONSTER.MECHA_KNIGHT",
            hp=5,
            block=0,
            is_reviving=True,
            intents=[dict(type="Attack", damage=99, hits=1, total_damage=99)],
        ),
        dict(
            index=14,
            id="MONSTER.SNEAKY_GREMLIN",
            hp=0,
            block=0,
            intents=[dict(type="Attack", damage=50, hits=1, total_damage=50)],
        ),
    ]
    return dict(
        decision="combat_play",
        player=dict(hp=20, block=5),
        player_powers=[],
        enemies=enemies,
        hand=hand,
        energy=3,
    )


def _assert_all_terms_in_vocab(public, menu, vocab):
    for row in (*public["records"], *menu["records"]):
        for term, _ in _terms(row):
            assert term in vocab, f"Missing term in vocab: {term}"


def test_vocabulary_append_only_and_metadata():
    old, old_info = event_vocabulary()
    new, new_info = vocabulary()
    expected_delta = 2 * len(NUMERIC_FIELDS) + sum(len(v) for v in CATEGORICAL_FIELDS.values())
    assert len(new) == len(old) + expected_delta
    assert expected_delta == 77
    assert old.items() <= new.items()
    assert new[MARKER] >= len(old)
    assert new_info["size"] == len(new)
    assert new_info["vocab_sha256"] != old_info["vocab_sha256"]
    assert isinstance(new_info["calc"], str) and len(new_info["calc"]) == 64
    assert event_vocabulary() == (old, old_info)


def test_combat_features_multi_enemy_lethal_poison_aoe_block():
    state = _make_combat_state()
    before = deepcopy(state)
    actions = legal(state)
    public, menu = encode(state, actions)
    assert state == before

    vocab, _ = vocabulary()
    _assert_all_terms_in_vocab(public, menu, vocab)

    # Context record checks
    ctx = public["records"][0]
    assert ctx["role"] == "context"
    # Enemy 10: 12 (2 hits), Enemy 11: 15 (3 hits); reviving & dead ignored
    assert ctx[PREFIX + "incoming_damage"] == 27
    assert ctx[PREFIX + "incoming_hits"] == 5
    assert ctx[PREFIX + "unblocked_damage"] == 22  # 27 - 5 block
    assert ctx[PREFIX + "block_covers_all"] == 0
    assert ctx[PREFIX + "end_turn_hp_loss"] == 22
    assert ctx[PREFIX + "hp_after_turn"] == 0
    assert ctx[PREFIX + "end_turn_lethal"] == 1
    assert ctx[PREFIX + "energy_bucket"] == "3"
    assert ctx[PREFIX + "alive_enemies"] == 3
    assert ctx[PREFIX + "attacking_enemies"] == 2
    assert ctx[PREFIX + "playable_cards"] == 4

    # Enemy records
    e10 = public["records"][public["refs"]["enemy", 10]]
    assert e10[PREFIX + "effective_hp"] == 12
    assert e10[PREFIX + "enemy_incoming_damage"] == 12
    assert e10[PREFIX + "poison_stacks"] == 10
    assert e10[PREFIX + "poison_kills_eot"] == 1
    assert e10[PREFIX + "hp_after_poison"] == 0

    e11 = public["records"][public["refs"]["enemy", 11]]
    assert e11[PREFIX + "effective_hp"] == 18
    assert e11[PREFIX + "enemy_incoming_damage"] == 15
    assert e11[PREFIX + "poison_stacks"] == 4
    assert e11[PREFIX + "poison_kills_eot"] == 0
    assert e11[PREFIX + "hp_after_poison"] == 14

    e12 = public["records"][public["refs"]["enemy", 12]]
    assert e12[PREFIX + "effective_hp"] == 8
    assert e12[PREFIX + "enemy_incoming_damage"] == 0
    assert e12[PREFIX + "poison_stacks"] == 10
    assert e12[PREFIX + "poison_kills_eot"] == 0  # Intangible protects
    assert e12[PREFIX + "hp_after_poison"] == 0

    # Hand records
    h0 = public["records"][public["refs"]["hand", state["hand"][0]["index"]]]
    assert h0[PREFIX + "cost_bucket"] == "1"
    assert h0[PREFIX + "energy_after_card"] == 2
    assert PREFIX + "block_preview" not in h0

    h1 = public["records"][public["refs"]["hand", 1]]
    assert h1[PREFIX + "cost_bucket"] == "1"
    assert h1[PREFIX + "block_preview"] == 8  # calculatedblock wins over block
    assert h1[PREFIX + "block_covers_unblocked"] == 0
    assert h1[PREFIX + "unblocked_after_card"] == 14
    assert h1[PREFIX + "energy_after_card"] == 2

    h3 = public["records"][public["refs"]["hand", 3]]
    assert h3[PREFIX + "cost_bucket"] == "x"
    assert PREFIX + "energy_after_card" not in h3

    h4 = public["records"][public["refs"]["hand", 4]]
    assert h4[PREFIX + "cost_bucket"] == "4plus"
    assert PREFIX + "energy_after_card" not in h4  # unplayable

    # Menu records
    by_cmd = {
        (b.kind, tuple(sorted(b.args.items()))): r
        for b, r in zip(menu["bindings"], menu["records"], strict=True)
    }

    # Strike -> enemy 10 (preview 12 * 1 = 12 == eff_hp 12 -> kills & stops 12)
    s10 = by_cmd[("play_card", (("card_index", 0), ("target_index", 10)))]
    assert s10[PREFIX + "action_kills_target"] == 1
    assert s10[PREFIX + "target_hp_after"] == 0
    assert s10[PREFIX + "action_stops_damage"] == 12

    # Strike -> enemy 11 (preview 10 * 2 plays = 20 >= eff_hp 18 -> kills & stops 15)
    s11 = by_cmd[("play_card", (("card_index", 0), ("target_index", 11)))]
    assert s11[PREFIX + "action_kills_target"] == 1
    assert s11[PREFIX + "target_hp_after"] == 0
    assert s11[PREFIX + "action_stops_damage"] == 15

    # Strike -> enemy 12 (Intangible -> does NOT kill, omits action_stops_damage)
    s12 = by_cmd[("play_card", (("card_index", 0), ("target_index", 12)))]
    assert s12[PREFIX + "action_kills_target"] == 0
    assert s12[PREFIX + "target_hp_after"] == 0
    assert PREFIX + "action_stops_damage" not in s12

    # Defend (calculatedblock=8, play_count=2 -> action_block=16, action_saves_hp=16)
    defend = by_cmd[("play_card", (("card_index", 1),))]
    assert defend[PREFIX + "action_block"] == 16
    assert defend[PREFIX + "action_saves_hp"] == 16

    # Dagger Spray (AllEnemies, calculateddamage=10, play_count=1):
    # e10 eff_hp=12 (no), e11 eff_hp=18 (no), e12 eff_hp=8 (Intangible -> no) -> 0
    spray = by_cmd[("play_card", (("card_index", 2),))]
    assert spray[PREFIX + "aoe_kills_count"] == 0

    # End turn
    end = by_cmd[("end_turn", ())]
    assert end[PREFIX + "end_turn_lethal"] == 1
    assert end[PREFIX + "end_turn_hp_loss"] == 22
    assert end[PREFIX + "end_turn_unblocked"] == 22


def test_aoe_kills_and_buffer_intangible_defense():
    state = _make_combat_state()
    state["hand"][2]["stats"]["calculateddamage"] = 18
    state["player_powers"] = [
        dict(id="POWER.INTANGIBLE_POWER", amount=1),
        dict(id="POWER.BUFFER_POWER", amount=2),
    ]
    state["player"]["block"] = 1
    state["energy"] = 5
    public, menu = encode(state, legal(state))
    ctx = public["records"][0]
    # 5 hits capped to 1 each -> 5 hits of 1; 2 Buffer absorbs 2 -> 3 damage; -1 block = 2 HP loss
    assert ctx[PREFIX + "incoming_damage"] == 27
    assert ctx[PREFIX + "unblocked_damage"] == 26
    assert ctx[PREFIX + "end_turn_hp_loss"] == 2
    assert ctx[PREFIX + "hp_after_turn"] == 18
    assert ctx[PREFIX + "end_turn_lethal"] == 0
    assert ctx[PREFIX + "energy_bucket"] == "4plus"

    spray = next(
        r for b, r in zip(menu["bindings"], menu["records"], strict=True)
        if b.kind == "play_card" and b.args["card_index"] == 2
    )
    # Kills e10 (12) and e11 (18), NOT e12 (Intangible)
    assert spray[PREFIX + "aoe_kills_count"] == 2

    # Block covers unblocked when player has high block
    state["player"]["block"] = 30
    state["energy"] = 0
    public2, menu2 = encode(state, legal(state))
    ctx2 = public2["records"][0]
    assert ctx2[PREFIX + "unblocked_damage"] == 0
    assert ctx2[PREFIX + "block_covers_all"] == 1
    assert ctx2[PREFIX + "energy_bucket"] == "0"
    end2 = next(r for b, r in zip(menu2["bindings"], menu2["records"], strict=True) if b.kind == "end_turn")
    assert end2[PREFIX + "end_turn_unblocked"] == 0
    assert end2[PREFIX + "end_turn_hp_loss"] == 0
    assert end2[PREFIX + "end_turn_lethal"] == 0


    # Block-before-Buffer: 10 block absorbs first hit (6), 4 block left reduces second hit (20 -> 16),
    # 1 Buffer cancels that 16 unblocked hit -> 0 HP loss!
    state3 = _make_combat_state()
    state3["player"] = dict(hp=15, block=10)
    state3["player_powers"] = [dict(id="POWER.BUFFER_POWER", amount=1)]
    state3["enemies"] = [
        dict(index=10, id="MONSTER.SHRINKER_BEETLE", hp=30, block=0,
             intents=[dict(type="Attack", damage=6, hits=1, total_damage=6)]),
        dict(index=11, id="MONSTER.LOUSE_PROGENITOR", hp=30, block=0,
             intents=[dict(type="Attack", damage=20, hits=1, total_damage=20)]),
    ]
    public3, _ = encode(state3, legal(state3))
    ctx3 = public3["records"][0]
    assert ctx3[PREFIX + "end_turn_hp_loss"] == 0
    assert ctx3[PREFIX + "end_turn_lethal"] == 0


def test_whole_hand_knapsack_block_damage_and_free_waiver():
    state = _make_combat_state()
    # Energy=2: Defend (cost 1, block 8) + Leg Sweep-like (cost 2, block 14) -> max_block=14 (not 22)
    # With 1 Free Skill waiver -> Leg Sweep becomes 0-cost -> max_block = 14 + 8 = 22!
    state["player"] = dict(hp=20, block=0)
    state["energy"] = 2
    state["enemies"] = [
        dict(index=10, id="MONSTER.SHRINKER_BEETLE", hp=12, block=0,
             intents=[dict(type="Attack", damage=20, hits=1, total_damage=20)]),
        dict(index=11, id="MONSTER.LOUSE_PROGENITOR", hp=10, block=0,
             intents=[dict(type="Attack", damage=0, hits=0, total_damage=0)]),
    ]
    state["hand"] = [
        dict(index=0, id="CARD.DEFEND_SILENT", type="Skill", can_play=True, cost=1,
             target_type="Self", stats={"calculatedblock": 8}),
        dict(index=1, id="CARD.LEG_SWEEP", type="Skill", can_play=True, cost=2,
             target_type="AnyEnemy", stats={"calculatedblock": 14},
             sequence={"cost_without_free": 2}),
        dict(index=2, id="CARD.STRIKE_SILENT", type="Attack", can_play=True, cost=1,
             target_type="AnyEnemy", stats={},
             damage_by_target=[dict(target_index=10, damage=12), dict(target_index=11, damage=12)]),
        dict(index=3, id="CARD.NEUTRALIZE", type="Attack", can_play=True, cost=0,
             target_type="AnyEnemy", stats={},
             damage_by_target=[dict(target_index=10, damage=10), dict(target_index=11, damage=10)]),
    ]
    public, _ = encode(state, legal(state))
    ctx = public["records"][0]
    assert ctx[PREFIX + "hand_max_block"] == 14
    assert ctx[PREFIX + "hand_can_full_block"] == 0
    assert ctx[PREFIX + "hand_min_hp_loss"] == 6
    assert ctx[PREFIX + "hand_can_survive"] == 1
    assert ctx[PREFIX + "hand_max_damage"] == 22  # Strike (12, cost 1) + Neutralize (10, cost 0)
    assert ctx[PREFIX + "hand_max_kills"] == 2    # 10 + 12 == 22
    assert ctx[PREFIX + "hand_can_kill_all"] == 1

    # Add 1 Free Skill waiver -> Leg Sweep cost waived -> max_block = 22 >= 20!
    state["player_powers"] = [dict(id="POWER.FREE_SKILL_POWER", amount=1)]
    state["hand"][1]["cost"] = 0
    public_free, _ = encode(state, legal(state))
    ctx_free = public_free["records"][0]
    assert ctx_free[PREFIX + "hand_max_block"] == 22
    assert ctx_free[PREFIX + "hand_can_full_block"] == 1
    assert ctx_free[PREFIX + "hand_min_hp_loss"] == 0


def test_block_covers_unblocked_and_enemy_buffer_protects_poison():
    state = _make_combat_state()
    state["player"]["block"] = 20  # unblocked = 27 - 20 = 7
    state["enemies"][0]["powers"] = [
        dict(id="POWER.POISON_POWER", amount=20),
        dict(id="POWER.BUFFER_POWER", amount=1),
    ]
    state["enemies"][1]["powers"] = []  # no poison -> poison keys omitted
    public, menu = encode(state, legal(state))
    h1 = public["records"][public["refs"]["hand", 1]]
    assert h1[PREFIX + "block_covers_unblocked"] == 1
    assert h1[PREFIX + "unblocked_after_card"] == 0
    defend = next(
        r for b, r in zip(menu["bindings"], menu["records"], strict=True)
        if b.kind == "play_card" and b.args["card_index"] == 1
    )
    assert defend[PREFIX + "action_saves_hp"] == 7  # min(7, 16)
    e10 = public["records"][public["refs"]["enemy", 10]]
    assert e10[PREFIX + "poison_kills_eot"] == 0
    e11 = public["records"][public["refs"]["enemy", 11]]
    assert PREFIX + "poison_stacks" not in e11
    assert PREFIX + "poison_kills_eot" not in e11
    assert PREFIX + "hp_after_poison" not in e11


@pytest.mark.parametrize("energy,bucket", [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "4plus"), (9, "4plus")])
def test_energy_and_cost_buckets(energy, bucket):
    state = opening()
    state["energy"] = energy
    state["hand"][0]["cost"] = energy
    public, menu = encode(state, legal(state))
    assert public["records"][0][PREFIX + "energy_bucket"] == bucket
    h0 = public["records"][public["refs"]["hand", state["hand"][0]["index"]]]
    assert h0[PREFIX + "cost_bucket"] == bucket
    assert h0[PREFIX + "energy_after_card"] == 0
    vocab, _ = vocabulary()
    _assert_all_terms_in_vocab(public, menu, vocab)


def test_macro_noop_and_missing_optional_fields():
    rest = dict(decision="rest_site", player=dict(hp=30, max_hp=70), options=[dict(index=0, id="REST")])
    actions = legal(rest)
    assert encode(rest, actions) == event_encode(rest, actions)

    # Minimal combat state with missing optional fields
    minimal = dict(
        decision="combat_play",
        player=dict(hp=10),
        hand=[dict(index=0, id="CARD.STRIKE_SILENT", type="Attack", can_play=True, target_type="AnyEnemy")],
        enemies=[dict(index=0, id="MONSTER.FAT_GREMLIN", hp=12)],
    )
    public, menu = encode(minimal, legal(minimal))
    assert public["records"][0][PREFIX + "incoming_damage"] == 0
    assert public["records"][0][PREFIX + "energy_bucket"] == "0"
    vocab, _ = vocabulary()
    _assert_all_terms_in_vocab(public, menu, vocab)

    # Direct enrich no-op check on macro
    p, m = event_encode(rest, actions)
    assert enrich(rest, p, m) == (p, m)


def test_zero_init_parity_and_gradient():
    torch = pytest.importorskip("torch")
    from schema14_heads import PublicPolicy
    from schema14_learner import Observation
    from schema14_model import PublicTrunk
    from schema14_packed import Encoder, compact, gather
    from schema14_sequencing import MARKER as sequence_marker
    from schema14_tensor import collate_public
    from schema14_value import ValueBranch

    old, _ = event_vocabulary()
    new, _ = vocabulary()
    delta = len(new) - len(old)

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(123)
        trunk = PublicTrunk(len(old), mode_emb=True)
        extended = PublicTrunk(len(new), mode_emb=True)
        policy = PublicPolicy()
        value = ValueBranch(3, 2, hl_gauss=True)
    trunk.dense_extension_start = extended.dense_extension_start = old[sequence_marker]
    weights = trunk.state_dict()
    weights["feature.weight"] = torch.nn.functional.pad(weights["feature.weight"], (0, 0, 0, delta))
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
            values = value(
                out["context"], batch["macro"],
                future_ids=torch.tensor([[1]]),
                future_slots=torch.tensor([[0]]),
            )
            outputs.append((logits, *values))
        torch.testing.assert_close(*outputs, atol=2e-6, rtol=0)
        return outputs

    # Combat state parity + gradient into calc.* rows
    combat = _make_combat_state()
    c_actions = legal(combat)
    with torch.no_grad():
        ref_combat = evaluate(trunk, event_encode(combat, c_actions), old)
    act_combat = evaluate(extended, encode(combat, c_actions), new)
    for a, b, tol in zip(ref_combat, act_combat, (2e-6, 0), strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=0)

    for logits, *_ in act_combat:
        extended.zero_grad()
        (logits[0] - logits[-1]).backward()
        new_grad = extended.feature.weight.grad[len(old):]
        assert torch.isfinite(new_grad).all() and new_grad.abs().sum() > 0

    # Macro state parity
    macro = dict(
        decision="event_choice",
        event_id="EVENT.NEOW",
        options=[dict(index=0, text_key="NEOW.pages.INITIAL.options.CURSED_PEARL", vars=dict(Gold=100))],
        targets=[],
        player=dict(hp=60, max_hp=70, gold=99, potions=[], potion_slots=[-1, -1], deck=[]),
    )
    m_actions = legal(macro)
    with torch.no_grad():
        ref_macro = evaluate(trunk, event_encode(macro, m_actions), old)
        act_macro = evaluate(extended, encode(macro, m_actions), new)
    for a, b, tol in zip(ref_macro, act_macro, (2e-6, 0), strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=0)


def test_checkpoint_migration_roundtrip():
    torch = pytest.importorskip("torch")
    from schema14_calc_migrate import change
    from schema14_collect import _digest
    from schema14_env import _COMBAT_RUNTIME, _COMBAT_SHA
    from schema14_event_bundle import SIGNATURE
    from schema14_main import CALC_MANIFEST, EVENT_MANIFEST, MODE_DLL, checkpoint_plan
    from schema14_mode_migrate import identity, verify
    from schema14_pipeline import Plan, Shape, _factory
    from schema14_private import SLOTS, build_private_vocab
    from schema14_sequence_migrate import KEY
    from schema14_training import ScratchTraining

    old, info = event_vocabulary()
    plan = Plan(micro_rows=256, half_life=10_000_000)
    private = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    contract = dict(
        format=2,
        history="gelu-age-v1",
        runtime=dict(host=_COMBAT_SHA, public=info, sequence_bundle=SIGNATURE),
        shape=dict(asdict(Shape()), mode_emb=True),
        dll=hashlib.sha256(MODE_DLL.read_bytes()).hexdigest(),
        lanes=24,
        plan=asdict(plan),
        seed=141,
        capture_private=True,
        private_vocab=private,
        slots=SLOTS,
        vocab=old,
    )
    assert identity(contract) == EVENT_MANIFEST
    factory = partial(_factory, old, len(private), Shape(), mode_emb=True, hl_gauss=True)
    version = 30160
    run = ScratchTraining(
        factory,
        seed=141,
        manifest=EVENT_MANIFEST,
        aux234=True,
        plan=checkpoint_plan(plan, EVENT_MANIFEST, version),
    )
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
        row = dict(
            lane=lane,
            seed=141 + lane,
            manifest=EVENT_MANIFEST,
            vocab_hash=_digest(old),
            private_hash=_digest(private),
            last_version=version - 2,
            capture_private=True,
            practice={},
            event_start=30096,
            event_visit=None,
            active=dict(menu="old") if lane else None,
        )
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

    assert identity(loaded["contract"]) == CALC_MANIFEST
    after = loaded["training"]
    verify(result["training"], after)
    verify(t["aux234"], after["aux234"])
    assert after["manifest"] == CALC_MANIFEST
    assert "source_menu" not in after["streams"][0]
    assert after["streams"][1]["source_menu"] == "event"
    assert after["streams"][1]["event_start"] == 30096
    assert after["streams"][1]["event_visit"] is None
    assert "source_menu" not in t["streams"][1]

    def tensors(data):
        moments = data["optimizer"]["state"][index]
        return (
            data["raw"][KEY],
            data["ema"][KEY],
            data["behavior"][KEY.removeprefix("actor.")],
            moments["exp_avg"],
            moments["exp_avg_sq"],
        )

    for a, b in zip(tensors(t), tensors(after), strict=True):
        assert len(a) == 27634 and len(b) == 27711
        assert torch.equal(a, b[:-77]) and not torch.count_nonzero(b[-77:])


def test_collector_restore_from_event_menu():
    from schema14_collect import Collector, _digest
    from schema14_main import CALC_MANIFEST, EVENT_MANIFEST
    from schema14_private import from_initial_save

    state = _make_combat_state()
    frame = SimpleNamespace(steps=1, done=False, state=state, actions=legal(state))
    env = SimpleNamespace(restore=lambda snapshot: frame, snapshot=lambda: {"steps": 1})
    old_vocab = event_vocabulary()[0]
    new_vocab = vocabulary()[0]

    source = Collector(env, lane=0, seed=141, vocab=old_vocab, manifest=EVENT_MANIFEST)
    source._frame, source._step, source._last_version = frame, 1, 30158
    source._event_start, source._event_visit = 30096, None
    source._record = from_initial_save(None, lane=0, trajectory=0, vocab=())
    old_ckpt = source.checkpoint()

    def target():
        return Collector(env, lane=0, seed=141, vocab=new_vocab, manifest=CALC_MANIFEST)

    def convert(data, marker):
        row = dict(data, manifest=CALC_MANIFEST, vocab_hash=_digest(new_vocab), source_menu=marker)
        row.pop("sha256")
        return dict(row, sha256=_digest(row))

    current = target()
    current.restore(convert(old_ckpt, "event"))
    after = current.checkpoint()
    assert "source_menu" not in after
    assert old_ckpt["active"]["menu"] != after["active"]["menu"]
    resumed = target()
    resumed.restore(after)
    assert resumed.checkpoint() == after
    with pytest.raises(ValueError, match="menu or bindings"):
        target().restore(convert(after, "event"))
    with pytest.raises(ValueError, match="source menu"):
        target().restore(convert(old_ckpt, "curse"))


def test_hybrid_and_engine_retry_support_calc_manifest(tmp_path):
    import sys
    from pathlib import Path
    import schema14_hybrid as h

    pair, arc = tmp_path / "paired-evals", tmp_path / "ema-archive"
    pair.mkdir()
    arc.mkdir()
    (arc / "v30208.json").write_text(json.dumps(dict(sha256="test")))
    games = [dict(seed=f"S14_EVAL_{i:07d}") for i in range(192)]
    report = dict(
        games=192,
        decisions=123,
        half_life=10,
        manifest=h.CALC_MANIFEST,
        schema=14,
        checkpoint="v30208",
        act_list="seeded",
        weights="ema",
        menu_rules=h._SNAPSHOT,
    )
    (pair / "v30208-192.json").write_text(json.dumps(dict(report, sampled=games, greedy=games)))
    panel = h.Hybrid(tmp_path, 30208)
    panel.validate(report)
    assert "schema14_calc.py" in panel.protocol["sources"]
    assert "schema14_events.py" in panel.protocol["sources"]
    assert "schema14_curses.py" in panel.protocol["sources"]
    assert "schema14_sequencing.py" in panel.protocol["sources"]

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        from schema14_engine_retry import archive_size
    finally:
        sys.path.pop(0)
    from schema14_main import CURSE_MANIFEST, EVENT_MANIFEST, SEQUENCE_MANIFEST

    train = tmp_path / "train"
    train.mkdir()
    (train / "sequence-start.json").write_text(json.dumps(dict(version=29488, manifest=SEQUENCE_MANIFEST)))
    (train / "curse-start.json").write_text(json.dumps(dict(version=29600, manifest=CURSE_MANIFEST, terms=25827)))
    (train / "event-start.json").write_text(json.dumps(dict(version=30096, manifest=EVENT_MANIFEST, terms=27634)))
    assert archive_size(train, h.CALC_MANIFEST, 30208) == 566


def test_ext_emb_boost_taper_and_isolation():
    torch = pytest.importorskip("torch")
    from schema14_training import _apply_ext_emb_boost

    before_full = torch.zeros((6, 4), dtype=torch.float32)
    before_full[0] = torch.tensor([10.0, 0.0, 0.0, 0.0])
    before_full[1] = torch.tensor([16.0, 0.0, 0.0, 0.0])
    before_full[2] = torch.tensor([0.0, 0.0, 0.0, 0.0])   # norm 0 -> 20x
    before_full[3] = torch.tensor([3.0, 0.0, 0.0, 0.0])   # norm 3 -> 10.5x
    before_full[4] = torch.tensor([6.0, 0.0, 0.0, 0.0])   # norm 6 -> 1.0x
    before_full[5] = torch.tensor([0.0, 0.0, 0.0, 0.0])   # unused (delta=0) -> stays 0

    delta = torch.tensor([
        [0.1, 0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    weight = (before_full + delta).clone()
    before_ext = before_full[2:].clone()
    _apply_ext_emb_boost(weight, before_ext, start_row=2, max_boost=20.0, target_norm=6.0)

    assert torch.allclose(weight[:2], before_full[:2] + delta[:2])
    assert torch.allclose(weight[2], torch.tensor([0.20, 0.0, 0.0, 0.0]))
    assert torch.allclose(weight[3], torch.tensor([3.105, 0.0, 0.0, 0.0]))
    assert torch.allclose(weight[4], torch.tensor([6.01, 0.0, 0.0, 0.0]))
    assert torch.equal(weight[5], torch.zeros(4))
