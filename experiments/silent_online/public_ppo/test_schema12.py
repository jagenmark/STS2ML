import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import settings  # set BLAS threads before importing NumPy
import numpy as np
import pytest

import numeric
import schema11_features as s11
import schema11_model as model11
import schema12_features as s12
import schema12_model as model12
import schema12_native as native12
from convert_s11_to_s12 import convert_s11_to_s12
from schema10_features import ADDRESS, transform


ARTIFACTS = settings.REPO / "artifacts"
# Immutable pre-Step-3 conversion retained in the Schema 12 staging area.
CHECKPOINT = ARTIFACTS / "public-ppo-schema12-fp32/v142355-s12.npz"
PARITY4 = Path(os.getenv("STS2_SCHEMA12_TEST_RUNTIME",
                         ARTIFACTS / "public-ppo-schema11-v114-parity4-staging")).resolve()


def action(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


def card(name, index, **fields):
    return {"id": f"CARD.{name}", "index": index, "cost": 1, "type": "Skill", **fields}


def field(record, name):
    return record["fields"][s12.FIELD_INDEX[name]]


def encoded_record(role, item):
    return np.frombuffer(s12.model_record(role, item), dtype=s12.DTYPE)[0]


def test_packed_history_only_replaces_the_age_field():
    history = s12.CommandHistory()
    assert history.packed12() == (b"", b"")
    for i in range(s12.base.HISTORY_LIMIT + 3):
        history._append("play_card", dict(round=i // 3, card_index=i, phase="combat_play", age=-1))
        length = len(history._commands)
        expected = [s12.cached_record(f"history/{kind}", key | {("age", length - j)})
                    for j, (kind, _, key) in enumerate(history._commands)]
        assert history.packed12() == (b"".join(expected[:-1]), expected[-1])


def test_repeated_public_record_preserves_nested_mutations_and_type():
    payload = dict(hp=10, public_odds={"unknown": [0.2, 0.3]})
    before = s12.record("player", payload)
    assert s12.record("player", payload) == before
    payload["public_odds"]["unknown"][0] = 0.8
    assert s12.record("player", payload) == s12._record("player", payload) != before
    payload["hp"] = "10"
    assert s12.record("player", payload) == s12._record("player", payload)


def test_append_only_index_layout():
    assert {key: s12.FIELD_INDEX[key] for key in s11.FIELD_INDEX} == s11.FIELD_INDEX
    assert tuple(s12.FIELD_INDEX[key] for key in s12.ADDED_TYPED) == tuple(range(s11.FIELDS, s12.FIELDS))
    assert s12.ROLE_IDS == s11.ROLE_IDS and s12.MODEL_IDS == s11.MODEL_IDS
    assert model12.shapes(256)["fields"] == (s12.FIELDS, 256)


def test_enemy_target_index_has_no_legacy_feature():
    target = dict(id="MONSTER.TEST_SUBJECT", index=0, hp=40)
    inherited = encoded_record("enemy", target)
    for key in ("target_index", "schema12_target_index"):
        observed = encoded_record("enemy", dict(target, **{key: 0}))
        np.testing.assert_array_equal(observed["fields"][:s11.FIELDS], inherited["fields"][:s11.FIELDS])
        assert field(observed, "schema12_target_index") == transform(0)


def test_current_and_preview_x_bonus_are_independent():
    description = "Enemy loses X{IfUpgraded:show:+1} Strength."
    base = card("MALAISE", 0, after_upgrade={"description": description}, upgrades=0)
    upgraded = dict(base, description=description, after_upgrade=None, upgrades=1)
    before, after = [encoded_record("deck_card", item) for item in (base, upgraded)]
    assert field(before, "current_x_bonus") == transform(0)
    assert field(before, "delta_x_bonus") == pytest.approx(transform(1))
    assert field(after, "current_x_bonus") == pytest.approx(transform(1))
    assert field(after, "delta_x_bonus") == 0


def test_card_and_intent_features(monkeypatch):
    monkeypatch.setattr(s12.base, "deck_summary", lambda _: {})
    burst = card("BURST", 0, stats={"Skills": 2}, can_play=True)
    poison = card("DEADLY_POISON", 1, stats={"poisonpower": 5}, can_play=False)
    curse = card("REGRET", 2, type="Curse", keywords=["Unplayable"], can_play=False)
    state = dict(decision="combat_play", context=dict(second_boss_id="QUEEN_BOSS"), energy=3,
                 player=dict(hp=30, block=0, deck=[curse]),
                 hand=[burst, poison, curse], enemies=[dict(index=1, hp=9, block=0,
                 intents=[dict(type="StatusCard", status_count=2)])])
    row = numeric.encode_fields(state, [action("play_card", card_index=0)], schema=12)
    _, _, _, board = s12.decode(row[0])
    by_role = {role: board[board["ids"][:, 0] == s12.ROLE_IDS[role]]
               for role in ("phase/combat_play", "intent", "hand", "deck_card")}
    phase = by_role["phase/combat_play"][0]
    for key in ("second_boss_id", "second_boss_QUEEN_BOSS"):
        assert field(phase, key) == 1
    assert field(phase, "second_boss_TEST_SUBJECT_BOSS") == 0
    assert field(phase, "skills_in_hand") == pytest.approx(transform(2))
    assert field(phase, "playable_skills") == pytest.approx(transform(1))
    assert field(by_role["intent"][0], "status_count") == pytest.approx(transform(2))
    assert field(by_role["hand"][0], "skills") == pytest.approx(transform(2))
    for key in ("is_curse", "unplayable"):
        assert field(by_role["deck_card"][0], key) == pytest.approx(transform(1))
    candidate = np.frombuffer(row[1][0], dtype=s12.DTYPE, offset=ADDRESS.size)[0]
    assert field(candidate, "skills") == pytest.approx(transform(2))


@pytest.mark.parametrize("kind", ["play_card", "use_potion"])
@pytest.mark.parametrize("power,lethal", [
    (None, True), ("ADAPTABLE", False), ("ARTIFACT", False), ("INTANGIBLE", False),
])
def test_poison_lethal_is_bound_to_the_chosen_target(monkeypatch, kind, power, lethal):
    monkeypatch.setattr(s12.base, "deck_summary", lambda _: {})
    powers = [dict(id="POWER.POISON_POWER", amount=4)]
    if power:
        powers.append(dict(id=f"POWER.{power}_POWER", amount=1))
    state = dict(decision="combat_play", player=dict(hp=50, block=0,
                 potions=[dict(id="POTION.POISON_POTION", index=0, vars={"PoisonPower": 6})]),
                 hand=[card("DEADLY_POISON", 0, stats={"poisonpower": 5})], energy=3,
                 enemies=[dict(index=0, hp=9, block=20, powers=powers),
                          dict(index=1, hp=40, block=0)])
    key = "card_index" if kind == "play_card" else "potion_index"
    actions = [action(kind, target_index=i, **{key: 0}) for i in range(2)]
    _, docs, *_ = numeric.encode_fields(state, actions, schema=12)
    candidate = [np.frombuffer(doc, dtype=s12.DTYPE, offset=ADDRESS.size)[0] for doc in docs]
    assert field(candidate[0], "poison_lethal") == pytest.approx(transform(lethal))
    assert field(candidate[1], "poison_lethal") == transform(False)


def test_outbreak_counts_the_immediate_tick_and_the_enemy_turn(monkeypatch):
    monkeypatch.setattr(s12.base, "deck_summary", lambda _: {})
    state = dict(decision="combat_play", energy=3, player=dict(hp=30, block=0),
                 hand=[card("OUTBREAK", 0, target_type="AllEnemies", stats={"poisonpower": 9})],
                 enemies=[dict(index=0, hp=17, block=7)])
    _, docs, *_ = numeric.encode_fields(state, [action("play_card", card_index=0)], schema=12)
    candidate = np.frombuffer(docs[0], dtype=s12.DTYPE, offset=ADDRESS.size)[0]
    assert field(candidate, "poison_lethal") == pytest.approx(transform(True))


@pytest.mark.parametrize("ema", [False, True])
def test_conversion_pads_raw_ema_and_older_fields(ema):
    raw = model11.initialize(88, 128, 4)
    old_fields = raw["fields"][:-1].copy()
    raw["fields"] = old_fields
    if ema:
        raw.update({f"ema__{key}": raw[key] for key in model11.shapes(128)})
        raw["ema_steps"] = np.array(24)
    result = convert_s11_to_s12(raw)
    loaded = model12.load_weights(result, ema=ema)
    np.testing.assert_array_equal(loaded["fields"][:len(old_fields)], old_fields)
    assert not loaded["fields"][len(old_fields):].any()
    assert raw["fields"] is old_fields and int(raw["schema"]) == 11
    if ema:
        assert int(result["ema_steps"]) == 24
        np.testing.assert_array_equal(result["ema__fields"], result["fields"])


def host_rows(work, schema):
    from rollout import Rollout
    from verify_schema11 import install

    rows = []
    seen = set()
    deck = ["MALAISE", "BURST", "REGRET", "DEADLY_POISON", "POISONED_STAB",
            "BOUNCING_FLASK", "DEFEND_SILENT", "STRIKE_SILENT", "DISMANTLE", "EXPOSE"]
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("STS2_OBSERVATION_SCHEMA", str(schema))
        monkeypatch.setenv("DOTNET_TieredCompilation", "0")
        monkeypatch.setattr(numeric, "SCHEMA", schema)
        game = Rollout(work, act_list="seeded")
        try:
            for fight, cards, steps in (
                ("AEONGLASS_BOSS", deck, ("end_turn",) * 7),
                ("TEST_SUBJECT_BOSS", ["GRAND_FINALE"] * 5, ("GRAND_FINALE",) * 3 + ("end_turn",) * 2),
                ("INFESTED_PRISMS_ELITE", deck, ("end_turn",) * 6),
                ("QUEEN_BOSS", deck, ("end_turn",) * 6),
                ("SHRINKER_BEETLE_WEAK", ["DISMANTLE", "EXPOSE", "KNIFE_TRAP", "BURST", "DEADLY_POISON"],
                 ("EXPOSE", "DISMANTLE")),
                ("SHRINKER_BEETLE_WEAK", ["DAGGER_SPRAY", "FLECHETTES", "FINISHER", "DEFEND_SILENT", "DEFLECT"],
                 ("DAGGER_SPRAY",)),
            ):
                game.reset("SCHEMA12-PARITY")
                save_path = work / "test-save.json"
                result = game._game._request(dict(cmd="write_continue_save", path=str(save_path)))
                assert result["success"], result
                save = json.loads(save_path.read_bytes())
                save["current_act_index"] = 2
                install(game, cmd="load_save", json=json.dumps(save))
                if game._state["context"].get("second_boss_id") in s12.SECOND_BOSSES:
                    seen.add("second_boss")
                rows.append(game.features(include_teacher=False)[1])
                game._game._request(dict(cmd="set_player", hp=500, max_hp=500, deck=cards))
                install(game, cmd="enter_room", type="monster", encounter=fight)
                for step in (*steps, None):
                    state = game._state
                    untouched = numeric.wire(state)
                    ticket, row = game.features(include_teacher=False)
                    assert numeric.wire(state) == untouched
                    rows.append(row)
                    if any("schema12_legacy_repeat" in hit for card in state.get("hand", ())
                           for hit in card.get("damage_by_target") or ()):
                        seen.add("hit_counts")
                    for target in state.get("enemies", ()):
                        if target.get("schema12_target_index") == 1:
                            seen.add("second_target")
                        if target.get("is_reviving"):
                            seen.add("reviving")
                        if any(intent.get("status_count") == 2 for intent in target["intents"] or ()):
                            seen.add("status_count")
                    if step is None:
                        break
                    if step == "end_turn":
                        index = next(i for i, a in enumerate(game._pending[1]) if a.kind == step)
                    else:
                        index = next(i for i, a in enumerate(game._pending[1]) if a.kind == "play_card"
                                     and state["hand"][a.args["card_index"]]["id"] == f"CARD.{step}")
                    game.step(ticket, index)
        finally:
            game.close()
    if schema == 12:
        assert seen == {"second_boss", "second_target", "reviving", "status_count", "hit_counts"}
    return rows


def archived_s11():
    with np.load(CHECKPOINT, allow_pickle=False) as archive:
        weights = dict(archive, schema=np.array(11))
    for name in ("fields", "ema__fields"):
        weights[name] = weights[name][:s11.FIELDS].copy()
    return weights


@pytest.fixture(scope="module")
def real_rows(tmp_path_factory):
    if numeric.SCHEMA != 12 or settings.PATCH_RUNTIME != PARITY4 or not CHECKPOINT.is_file():
        pytest.skip("Select Schema 12 and parity4 with the staged v142355 checkpoint")
    work = tmp_path_factory.mktemp("schema12")
    # The certified root projection uses the frozen Python 3.14 extensions.
    # The CPU learner runs on 3.11 and consumes the exact same actor rows.
    script = """
import pickle
import sys
from pathlib import Path
from test_schema12 import host_rows
work = Path(sys.argv[1])
with (work / "rows.pkl").open("wb") as stream:
    pickle.dump(tuple(host_rows(work / str(schema), schema) for schema in (11, 12)), stream)
"""
    result = subprocess.run(["py", "-3.14", "-c", script, str(work)],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return pickle.loads((work / "rows.pkl").read_bytes())


def max_errors(actual, expected):
    return tuple(float(np.max(np.abs(a - b))) for a, b in zip(actual, expected, strict=True))


def batches(rows, width=4):
    return [rows[i:i + width] for i in range(0, len(rows), width)]


def opposite_domain(rows):
    return [(bytes([1 - row[0][0]]) + row[0][1:], *row[1:]) for row in rows]


def legacy_parity(pairs):
    for older, newer in pairs:
        domain, groups, history, board, refs, candidates, prior = next(s11.decoded_rows([older]))
        new_domain, new_groups, new_history, new_board, new_refs, new_candidates, new_prior = next(
            s12.decoded_rows([newer]))
        assert domain == new_domain
        assert refs == new_refs
        np.testing.assert_array_equal(groups, new_groups)
        np.testing.assert_array_equal(prior, new_prior)
        for old, new in zip((history, board, *candidates), (new_history, new_board, *new_candidates), strict=True):
            np.testing.assert_array_equal(old["ids"], new["ids"])
            np.testing.assert_array_equal(old["fields"], new["fields"][:, :s11.FIELDS])


@pytest.mark.parametrize("ema", [False, True], ids=["raw", "ema"])
def test_staged_checkpoint_zero_init(real_rows, ema, monkeypatch):
    torch = pytest.importorskip("torch")
    from schema11_torch import Net11
    from schema12_torch import Net12

    torch.set_num_threads(1)
    monkeypatch.setenv("PUBLIC_SCHEMA12_INFERENCE", "native")
    dll = native12.library()
    assert b"COOPERLAKE" in dll.schema12_blas_config() or b"SKYLAKEX" in dll.schema12_blas_config()
    rows11, rows12 = real_rows
    legacy_parity(zip(rows11, rows12, strict=True))
    assert any(doc["fields"][0, s12.FIELDS:].any()
               for *_, docs, _ in s12.decoded_rows(rows12) for doc in docs)
    archive = archived_s11()
    w11 = model11.load_weights(archive, ema=ema)
    w12 = model12.load_weights(convert_s11_to_s12(archive), ema=ema)
    net11, net12 = Net11(256, 8), Net12(256, 8)
    load_torch(net11, w11)
    load_torch(net12, w12)
    for backend, infer11, infer12 in (
        ("NumPy", lambda rows: model11.infer_numpy(w11, rows, all_values=True),
         lambda rows: model12.infer_numpy(w12, rows, all_values=True)),
        ("Torch", lambda rows: torch_infer(net11, s11, rows), lambda rows: torch_infer(net12, s12, rows)),
        ("native", lambda rows: model11.infer_numpy(w11, rows, all_values=True),
         lambda rows: native12.infer_native(dll, w12, rows, all_values=True)),
    ):
        maxima = np.zeros(3)
        for a, b in zip(batches(rows11), batches(rows12), strict=True):
            lhs, rhs = infer11(a), infer12(b)
            # Select V_combat on the natural macro rows as well.
            combat = np.array([bool(row[0][0]) for row in a])
            lhs = lhs[0], np.where(combat, lhs[1], infer11(opposite_domain(a))[1]), lhs[2]
            rhs = rhs[0], np.where(combat, rhs[1], infer12(opposite_domain(b))[1]), rhs[2]
            maxima = np.maximum(maxima, max_errors(lhs, rhs))
            for i, row in enumerate(a):
                n = len(row[1])
                assert np.argmax(lhs[0][i, :n]) == np.argmax(rhs[0][i, :n])
        print(f"{backend} zero-init ({ema=}) max logits/V_combat/V_macro = {maxima} on {len(rows12)} states")
        # Native compares a prepacked OpenBLAS forward against S11 NumPy.
        value_limit = 2e-5 if backend == "native" else 1e-5
        assert (maxima < (5e-5, value_limit, value_limit)).all()


def load_torch(net, weights):
    import torch

    net.load_state_dict({key: torch.from_numpy(weights[key]) for key in net.state_dict()})


def torch_infer(net, codec, rows):
    import torch

    with torch.no_grad():
        return tuple(value.numpy() for value in net(*map(torch.from_numpy, codec.collate(rows)), all_values=True))


def test_cpu_torch_numpy_and_native(real_rows, monkeypatch):
    torch = pytest.importorskip("torch")
    from schema12_torch import Net12
    import ppo_learner
    from ppo_learner import GenerationBatch10

    torch.set_num_threads(1)
    monkeypatch.setenv("PUBLIC_SCHEMA12_INFERENCE", "native")
    dll = native12.library()
    assert b"COOPERLAKE" in dll.schema12_blas_config() or b"SKYLAKEX" in dll.schema12_blas_config()
    archive = archived_s11()
    w12 = model12.load_weights(convert_s11_to_s12(archive), ema=True)
    # Nonzero feature weights exercise the newly appended projection rows.
    active = dict(w12, fields=w12["fields"].copy(), preview_mix=np.ones(1, np.float32))
    active["fields"][s11.FIELDS:] = np.random.default_rng(42).normal(
        0, 0.02, active["fields"][s11.FIELDS:].shape)
    # Actors must be able to infer with no auxiliary parameters at all.
    actor_weights = {key: value for key, value in active.items() if not key.startswith("aux_")}
    net12 = Net12(256, 8)
    load_torch(net12, active)
    native_errors, torch_errors = np.zeros(3), np.zeros(3)
    for rows in batches(real_rows[1]):
        reference = model12.infer_numpy(actor_weights, rows, all_values=True)
        native = native12.infer_native(dll, actor_weights, rows, with_value=True, all_values=True, borrow=False)
        learner = torch_infer(net12, s12, rows)
        for result in (native, learner):
            np.testing.assert_allclose(result[0], reference[0], atol=1e-4, rtol=0)
            for i, row in enumerate(rows):
                n = len(row[1])
                actual = result[0][i, :n]
                expected = reference[0][i, :n]
                np.testing.assert_allclose(torch.from_numpy(actual).softmax(0).numpy(),
                                           torch.from_numpy(expected).softmax(0).numpy(), atol=2e-5, rtol=0)
            for value, expected in zip(result[1:], reference[1:], strict=True):
                np.testing.assert_allclose(value, expected, atol=5e-6, rtol=0)
        native_errors = np.maximum(native_errors, max_errors(native, reference))
        torch_errors = np.maximum(torch_errors, max_errors(learner, reference))
    print(f"active S12 max logits/value/macro vs NumPy, native = {native_errors}, Torch = {torch_errors}")

    monkeypatch.setattr(ppo_learner, "SCHEMA", 12)
    load_torch(net12, w12)
    data = GenerationBatch10(real_rows[1][:8], device="cpu")
    logits, value, _ = net12(*data.select(np.arange(8)), all_values=True)
    (logits.sum() + value.sum()).backward()
    assert torch.count_nonzero(net12.fields.grad[s11.FIELDS:]) > 0
    assert net12.preview_mix.grad.abs().item() > 0

    groups = [rows for rows in batches(real_rows[1]) if len(rows) == 4]
    for backend, infer in (
        ("native", lambda rows: native12.infer_native(dll, actor_weights, rows, with_value=True, all_values=True, borrow=True)),
        ("NumPy", lambda rows: model12.infer_numpy(actor_weights, rows, all_values=True)),
    ):
        for rows in groups:
            infer(rows)
        rounds = 20
        start = perf_counter()
        for _ in range(rounds):
            for rows in groups:
                infer(rows)
        states_per_second = rounds * len(groups) * 4 / (perf_counter() - start)
        print(f"{backend} 4-lane throughput: {states_per_second:.0f} states/s, "
              f"{4e3 / states_per_second:.3f} ms/batch")

def power(name, amount=1):
    return dict(id=f"POWER.{name}_POWER", amount=amount)


def enemy(name, hp=40, damage=0, hits=1, powers=(), index=0, **extra):
    intents = [dict(type="Attack", damage=damage, base_damage=damage, hits=hits)] if damage else []
    return dict(id=f"MONSTER.{name}", hp=hp, block=0, index=index,
                intents=intents, powers=powers, **extra)


def effects(enemies, hand=(), powers=(), *, energy=3, hp=40, block=0):
    return s12.Effects(dict(decision="combat_play", player=dict(hp=hp, block=block), round=1,
                           energy=energy, max_energy=3, hand=hand, enemies=enemies, player_powers=powers))


def test_test_subject_keeps_next_turn_draw_and_energy_while_reviving():
    subject = enemy("TEST_SUBJECT", hp=0, index=-1, powers=[power("ADAPTABLE")],
                    is_reviving=True, targetable=False)
    result = effects([subject]).end_turn()
    assert result["lethal"] == result["player_hp_loss"] == 0
    assert (result["draw"], result["energy_after"]) == (5, 3)


def test_decimillipede_reattach_blocks_lethal_until_all_segments_are_defeated():
    first = enemy("DECIMILLIPEDE_SEGMENT_FRONT", hp=5, powers=[power("REATTACH"), power("POISON", 5)])
    second = enemy("DECIMILLIPEDE_SEGMENT_BACK", hp=7, powers=[power("REATTACH")], index=1)
    spray = dict(card("DAGGER_SPRAY", 0), type="Attack", target_type="AllEnemies",
                 damage_by_target=[dict(target_index=0, damage=3, repeat=2),
                                   dict(target_index=1, damage=3, repeat=2)])
    calculator = effects([first, second])
    assert calculator.end_turn()["lethal"] == 0
    assert calculator.play(spray, None)["lethal"] == 0
    assert calculator.play(spray, None)["hits"] == 4
    second["hp"] = 6
    assert calculator.play(spray, None)["lethal"] == 2


def test_queen_poison_or_attack_suppresses_amalgam():
    queen = enemy("QUEEN", hp=7, powers=[power("POISON", 7)], index=1)
    amalgam = enemy("TORCH_HEAD_AMALGAM", damage=9, hits=2)
    result = effects([amalgam, queen]).end_turn()
    assert result["player_hp_loss"] == 0
    assert not ({"draw", "energy_after"} & result.keys())
    queen["powers"] = ()
    attack = dict(card("STRIKE_SILENT", 0), type="Attack",
                  damage_by_target=[dict(target_index=1, damage=7)])
    result = effects([amalgam, queen], hand=[attack, card("BURN", 1)]).play(attack, queen)
    assert result["player_hp_loss"] == result["incoming_damage"] == 0
    assert effects([amalgam, queen]).end_turn()["player_hp_loss"] == 18


def test_wither_and_burn_run_through_block_before_the_attacks():
    hand = [card("WITHER", 0, stats={"damage": 5}), card("BURN", 1), card("BURN", 2, upgrades=1)]
    attack = enemy("AEONGLASS", damage=7)
    assert effects([attack], hand=hand, block=4).end_turn()["player_hp_loss"] == 14
    assert effects([attack], hand=hand, block=4, powers=[power("INTANGIBLE")]).end_turn()["player_hp_loss"] == 0


@pytest.mark.parametrize(("artifact", "expected"), [(0, 5), (1, 7), (2, 10)])
def test_malaise_strength_then_weak_and_artifact(artifact, expected):
    target = enemy("TEST_SUBJECT", damage=10, powers=[power("ARTIFACT", artifact)] if artifact else [])
    result = effects([target]).play(card("MALAISE", 0, costs_x=True), target)
    assert result["incoming_damage"] == expected
    assert result["player_hp_loss"] == expected


def test_leg_sweep_wraith_form_burst_vital_spark_and_enrage():
    target = enemy("TEST_SUBJECT", damage=10, hits=2, powers=[power("ENRAGE", 2)])
    prism = enemy("INFESTED_PRISM", powers=[power("VITAL_SPARK", 2)], index=1)
    leg = card("LEG_SWEEP", 0, stats=dict(block=5, weakpower=2))
    form = dict(card("WRAITH_FORM", 1), type="Power")
    assert effects([target]).play(leg, target)["player_hp_loss"] == 13
    assert effects([target]).play(form, None)["player_hp_loss"] == 2
    assert effects([target, prism]).play(leg, target)["incoming_damage"] == 18
    tainted = dict(leg, affliction_state={"id": "AFFLICTION.TAINTED"})
    assert effects([target, prism]).play(tainted, target)["incoming_damage"] == 20
    buffs = [power("BURST"), power("AFTERIMAGE", 2), power("SHADOWMELD")]
    backflip = card("BACKFLIP", 0, stats=dict(block=5, cards=2))
    result = effects([target], powers=buffs).play(backflip, None)
    assert (result["block_gain"], result["draw"], result["incoming_damage"]) == (18, 4, 28)


def test_shadow_step_discards_other_cards_and_resolves_sly():
    shadow_step = card("SHADOW_STEP", 0)
    hand = [shadow_step, card("TACTICIAN", 1, keywords=["Sly"]), card("REFLEX", 2, keywords=["Sly"]),
            card("DEFEND_SILENT", 3)]
    result = effects([enemy("QUEEN")], hand=hand).play(shadow_step, None)
    assert (result["discard"], result["sly"], result["energy_after"], result["draw"]) == (3, 2, 3, 2)


@pytest.mark.parametrize(("vulnerable", "hits"), [(False, 1), (True, 2)])
def test_dismantle_requires_vulnerable(vulnerable, hits):
    target = enemy("TEST_SUBJECT", powers=[power("VULNERABLE")] if vulnerable else [])
    preview = dict(target_index=0, damage=8, repeat=2)
    dismantle = card("DISMANTLE", 0, target_type="AnyEnemy", damage_by_target=[preview])
    assert effects([target]).play(dismantle, target, preview)["hits"] == hits


@pytest.mark.parametrize(("upgraded", "applied"), [(0, 5), (1, 7)])
def test_burst_deadly_poison_consumes_artifact_then_applies_poison(upgraded, applied):
    target = enemy("TEST_SUBJECT", hp=applied, powers=[power("ARTIFACT")])
    deadly = card("DEADLY_POISON", 0, upgrades=upgraded)
    result = effects([target], powers=[power("BURST")]).play(deadly, target)
    assert (result["poison_applied"], result["poison_before_attack"], result["poison_lethal"]) == (
        applied, applied, True)


@pytest.mark.parametrize(("from_var", "upgrade", "damage"), [(True, 0, 10), (False, 1, 12)])
def test_knife_trap_previews_exhausted_shivs_and_after_image(from_var, upgrade, damage):
    trap = card("KNIFE_TRAP", 0, upgrades=upgrade, stats={"calculatedshivs": 2} if from_var else {})
    target = dict(enemy("TEST_SUBJECT", hp=7), block=2)
    calc = effects([target], powers=[power("AFTERIMAGE", 2)])
    calc.board["exhaust_pile"] = [card("SHIV", 1), card("SHIV", 2, upgrades=1), card("BACKFLIP", 3)]
    result = calc.play(trap, target)
    assert [result[k] for k in ("hits", "preview_damage", "net_damage", "enemy_hp_after", "lethal", "block_gain")] == [
        2, damage, 7, 0, 1, 6]


def test_envenom_counts_only_unblocked_hits_and_consumes_artifact():
    target = dict(enemy("TEST_SUBJECT", hp=13, powers=[power("ARTIFACT")]), block=4)
    attack = dict(card("DAGGER_SPRAY", 0), type="Attack", target_type="AllEnemies",
                  damage_by_target=[dict(target_index=0, damage=4, repeat=4)])
    result = effects([target], powers=[power("ENVENOM", 2)]).play(attack, None)
    assert (result["poison_applied"], result["poison_before_attack"], result["poison_lethal"]) == (4, 1, True)
    result = effects([dict(target, block=16)], powers=[power("ENVENOM", 2)]).play(attack, None)
    assert (result["poison_applied"], result["poison_before_attack"], result["poison_lethal"]) == (0, 0, False)


@pytest.mark.parametrize("adaptable", [False, True])
def test_thorns_interrupts_multi_hit_and_respects_adaptable(adaptable):
    target = dict(enemy("TEST_SUBJECT", hp=3, damage=5, hits=4,
                        powers=[power("ADAPTABLE")] if adaptable else []), block=2)
    result = effects([target], powers=[power("THORNS", 3)], block=4).end_turn()
    assert (result["hits"], result["incoming_damage"], result["player_hp_loss"]) == (1, 5, 1)
    assert result["lethal"] == int(not adaptable)
    assert result.get("draw", 0) == (5 if adaptable else 0)
    barricaded = dict(target, powers=[*target["powers"], power("BARRICADE")])
    kept = effects([barricaded], powers=[power("THORNS", 3)], block=4).end_turn()
    assert (kept["hits"], kept["incoming_damage"], kept["player_hp_loss"]) == (2, 10, 6)


@pytest.mark.parametrize("retainer", ["keyword", "temporary", "plans", "pyramid", "phantom"])
def test_retained_cards_cap_next_turn_draw(retainer):
    hand = [card("SHIV" if retainer == "phantom" else "BACKFLIP", i) for i in range(8)]
    buffs = [power("DRAW_CARDS_NEXT_TURN", 2)]
    if retainer == "keyword":
        hand = [dict(c, keywords=["Retain"]) for c in hand]
    if retainer == "temporary":
        hand = [dict(c, retain_this_turn=True) for c in hand]
    if retainer == "plans":
        buffs.append(power("WELL_LAID_PLANS"))
    if retainer == "phantom":
        buffs.append(power("PHANTOM_BLADES"))
    hand.append(card("BURN", 8, keywords=["Ethereal"]))
    calc = effects([enemy("TEST_SUBJECT")], hand=hand, powers=buffs)
    if retainer == "pyramid":
        calc.relics["RUNIC_PYRAMID"] = {}
    assert calc.end_turn()["draw"] == 2


@pytest.mark.parametrize("effects_class", [s11.Effects, s12.Effects])
def test_expertise_retain_hand_power_caps_draw(effects_class):
    hand = [card("BACKFLIP", i) for i in range(8)]
    state = effects([enemy("TEST_SUBJECT")], hand=hand, powers=[power("RETAIN_HAND", 2)]).state
    preview = effects_class(state).end_turn()
    assert preview["discard_end_turn"] == 0
    assert preview["draw"] == 2
    assert not preview["uncertain"]


@pytest.mark.parametrize("effects_class", [s11.Effects, s12.Effects])
@pytest.mark.parametrize("attacks,energy,uncertain", [(None, 3, True), (-1, 3, True), (0, 4, False), (1, 3, False)])
def test_art_of_war_distinguishes_unknown_from_played(effects_class, attacks, energy, uncertain):
    state = effects([enemy("TEST_SUBJECT")]).state
    state["root_signals"] = {"counts": {"attacks_this_turn": attacks}}
    preview = effects_class(state)
    preview.relics["ART_OF_WAR"] = {}
    result = preview.end_turn()
    assert result["energy_after"] == energy and result["uncertain"] is uncertain


def test_public_odds_uses_v114_prism_cycle_in_schema12_only():
    from public_odds import OddsMemory

    observation = dict(context=dict(act_name="Hive"), decision="combat_play", player={},
                       enemies=[enemy("INFESTED_PRISM")])
    old = OddsMemory().inputs(observation, schema=11)["monster_rules"][0]
    new = OddsMemory().inputs(observation, schema=12)["monster_rules"][0]
    assert old["transitions"][0] == "JAB_MOVE -> RADIATE_MOVE"
    assert new["transitions"][:2] == ["JAB_MOVE -> JAB_MOVE_2", "JAB_MOVE_2 -> WHIRLWIND_MOVE"]
    assert [intent["kind"] for intent in new["moves"][3]["intents"]] == ["SingleAttack", "Debuff", "Buff"]


def test_public_odds_updates_v114_event_pool_and_keeps_legacy_encoding(monkeypatch):
    from public_odds import OddsMemory

    observation = dict(context=dict(act=2, act_name="Underdocks", floor=1), decision="map_select",
                       player=dict(hp=40, max_hp=70, gold=200, relics=[], potions=[], deck=[]), choices=[])
    odds = OddsMemory()
    legacy = odds.inputs(observation)
    patch = odds.inputs(observation, schema=12)
    added = {"MUSEUM_OF_TORTURE", "WATERFALL_OF_OBVIOUS_SECRETS", "WUPPY_IN_TROUBLE"}
    assert added <= set(patch["event_odds"]) - set(legacy["event_odds"])
    act1 = dict(observation, context=dict(observation["context"], act=1))
    assert "MUSEUM_OF_TORTURE" not in odds.inputs(act1, schema=12)["event_odds"]
    assert sum(patch["event_odds"].values()) == pytest.approx(1)
    target = enemy("ROCKET")
    rules = odds.inputs(dict(observation, decision="combat_play", enemies=[target]), schema=12)
    assert rules["monster_rules"][0]["transitions"][0] == "CALCULATING_MOVE -> PRECISE_SMASH_MOVE"

    # Use the runtime vocabulary when present. Its event identities include the new pool.
    if "EVENT.MUSEUM_OF_TORTURE" in s12.MODEL_IDS:
        monkeypatch.setattr(s12.base, "deck_summary", lambda _: {})
        rows11 = [numeric.encode_fields(dict(observation, macro_context={"public_odds": legacy}), [], schema=11)]
        state = dict(observation, macro_context={"public_odds": legacy, "_schema12_public_odds": patch})
        rows12 = [numeric.encode_fields(state, [], schema=12)]
        legacy_parity(zip(rows11, rows12, strict=True))
        _, _, _, tokens = s12.decode(rows12[0][0])
        assert tokens["fields"][:, s12.FIELDS:].any()


def test_eval_assigns_192_seeds_once_and_retries_only_their_owners(monkeypatch):
    import importlib.util

    if sys.version_info < (3, 12):
        result = subprocess.run(["py", "-3.14", "-m", "pytest", "-q",
                                 f"{__file__}::test_eval_assigns_192_seeds_once_and_retries_only_their_owners"],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        return

    directory = ARTIFACTS / "public-ppo-schema10-v114-main/ema-eval"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("schema12_eval", directory / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, evaluator)
    spec.loader.exec_module(evaluator)
    monkeypatch.setenv("PUBLIC_ACTOR_LANES", "4")
    monkeypatch.setenv("PUBLIC_MODEL_SCHEMA", "12")
    attempts = []

    class Pool:
        def __init__(self, *, max_workers):
            assert 0 < max_workers <= 6

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def map(self, _, assignments, work, checkpoint, caps, valuation):
            received = []
            attempts.append(received)
            for (owner, indices), cap in zip(assignments, caps):
                assert all(i % 24 // 4 == owner for i in indices)
                received.extend(indices)
                yield [dict(seed=evaluator.SEEDS[i], steps=i, status="step_limit"
                            if cap == 3000 and i in (2, 15, 191) else "terminal") for i in indices], {}

    monkeypatch.setattr(evaluator, "ProcessPoolExecutor", Pool)
    panel = evaluator.run_panel(None, 6, False)
    assert len(panel) == 192
    assert sum(row["status"] == "step_limit" for row, _ in panel) == 3
    assert len(attempts) == 1
    attempts.clear()
    assert len(evaluator.run_panel(None, 6, False, long_diagnostic=True)) == 192
    assert sorted(attempts[0]) == list(range(192))
    assert sorted(attempts[1]) == [2, 15, 191]


@pytest.mark.parametrize("option", ["REROLL", "SACRIFICE"])
def test_schema12_reward_alternatives_are_legal_and_encoded(option, monkeypatch):
    if numeric.SCHEMA != 12:
        pytest.skip("Select Schema 12")
    from rollout import legal_actions

    state = dict(decision="card_reward", player={}, cards=[card("BACKFLIP", 0)], can_skip=True,
                 reward_alternatives=[option])
    actions = legal_actions(state, "same observation")
    assert [(a.kind, a.args) for a in actions] == [
        ("select_card_reward", {"card_index": 0}), ("skip_card_reward", {}),
        ("choose_card_reward_alternative", {"option_id": option}),
    ]
    assert actions[-1].command()["args"]["option_id"] == option
    _, docs, *_ = numeric.encode_fields(state, actions, schema=12)
    assert docs[-1] != docs[-2]
    history = s12.CommandHistory()
    history.observe(state, actions[-1].command())
    assert history.packed12()[1]
    monkeypatch.setattr(numeric, "SCHEMA", 11)
    assert len(legal_actions(state, "same observation")) == 2


def test_runtime_rejects_early_parity4_and_accepts_rebuilt_host(tmp_path):
    if numeric.SCHEMA != 12 or settings.PATCH_RUNTIME != PARITY4:
        pytest.skip("Select Schema 12 and parity4")
    from rollout import require_schema12_observation

    early = tmp_path / "host.dll"
    early.write_bytes("second_boss_id status_count".encode("utf-16-le"))
    with pytest.raises(ValueError, match="schema12_enemy_hp_loss"):
        require_schema12_observation(early)
    require_schema12_observation(settings.runtime_host(PARITY4))


def test_aux_targets_stop_at_fights_episodes_and_shard_cuts():
    from schema12_aux import observe_transition, targets_for_lane

    def state(turn, hp, floor, loss=0):
        return dict(decision="combat_play" if turn else "card_reward",
                    round=turn, player=dict(hp=hp, max_hp=50, schema12_enemy_hp_loss=loss,
                                            schema12_end_combat_hp=hp / 50 if not turn else None),
                    context=dict(room_type="Boss" if floor >= 15 else "Monster"))

    states = [(1, 47, 14, 0), (2, 44, 14, 3), (2, 41, 14, 6), (3, 40, 14, 7),
              (0, 39, 14, 8), (1, 39, 15, 0), (2, 38, 15, 1), (0, 36, 15, 3),
              (0, 0, 16, 0)]
    records = []
    for i, (before, after) in enumerate(zip(states, states[1:])):
        last = i == len(states) - 2
        obs = observe_transition(state(*before), state(*after), floor=before[2], final_floor=after[2],
                                 terminal=last, won=False)
        records.append(dict(aux_transition=obs, cut=last, done=last))
    value, mask = targets_for_lane(records)
    np.testing.assert_allclose(value[0], [.78, np.arcsinh(4), np.arcsinh(1), np.arcsinh(2), 1, 0])
    assert mask[0].all()
    assert mask[1].tolist() == [True, True, False, True, True, True]
    assert mask[3].tolist() == [True, False, False, True, True, True]
    assert mask[4].tolist() == [False, False, False, True, True, True]
    assert value[-1, 4] == 0 and mask[-1, 4]
    cut = [records[0], dict(records[1], cut=True)]
    assert not targets_for_lane(cut)[1].any()


def test_aux_ignores_self_damage_and_final_boss_reward_has_no_next_boss():
    from schema12_aux import observe_transition, targets_for_lane

    combat = dict(context=dict(room_type="Boss"), decision="combat_play", round=1,
                  player=dict(hp=20, schema12_enemy_hp_loss=2))
    after_self_damage = dict(combat, player=dict(hp=17, schema12_enemy_hp_loss=2))
    reward = dict(context=dict(room_type="Boss", schema12_final_boss_cleared=True), decision="card_reward",
                  player=dict(hp=28, schema12_enemy_hp_loss=2, schema12_end_combat_hp=0.34))
    won = dict(decision="game_over", player={"hp": 28})
    states = [combat, after_self_damage, reward, reward, won]
    records = []
    for i, (start, end) in enumerate(zip(states, states[1:])):
        terminal = i == 3
        step = observe_transition(start, end, floor=50, final_floor=50, terminal=terminal, won=terminal)
        assert step["damage"] == 0
        records.append(dict(aux_transition=step, done=terminal, cut=terminal))
    result, known = targets_for_lane(records)
    assert known[:, 4].all()
    assert result[:, 4].tolist() == [1, 1, 0, 0]
    assert result[1, 0] == pytest.approx(0.34)
    assert targets_for_lane([dict(records[2], cut=True)])[1][0, 4]


def test_isolated_encounter_aux_across_shards_and_resume():
    from schema12_aux import EpisodeBackfill, observe_transition, targets_for_lane

    pending = EpisodeBackfill()
    pending.restore("practice", [["AA==", "AQ==", 5, True, False], ["AA==", "AQ==", 6, False, False]])
    combat = dict(decision="combat_play", round=1)
    over = dict(decision="game_over", player={"schema12_end_combat_hp": 0.0})
    step = observe_transition(combat, over, floor=7, final_floor=7, terminal=True, won=False)
    end = dict(aux_transition=step, done=True, cut=True, seed="practice", isolated_encounter=True)
    start = dict(end, done=False, cut=False, aux_transition=dict(step, fight_end=False, end_hp=None))
    records = [start, end, dict(end, seed="fresh", isolated_encounter=False)]
    _, mask = targets_for_lane(records)
    assert mask[:, [0, 3, 4, 5]].tolist() == [[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]]
    assert pending.collect(records, mask) == []
    assert not pending.pending
    pending.restore("practice", [["AA==", "AQ==", 5, True, False], ["AA==", "AQ==", 6, False, False]])
    boss = [dict(end, practice_boss=True)]
    entry, = pending.collect(boss, targets_for_lane(boss)[1])
    assert entry[2] == (False, False, False, False, True, False)
    assert not pending.pending
    survived = dict(end, done=False, practice_boss=True, aux_transition=dict(step, boss_clear=True))
    assert targets_for_lane([survived])[1][0].tolist() == [1, 0, 0, 0, 1, 0]
    assert targets_for_lane([dict(end, done=False)])[1][0].tolist() == [1, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("interrupted", [False, True])
def test_episode_aux_backfills_early_acts_only_after_verified_finish(interrupted):
    from schema12_aux import EpisodeBackfill, observe_transition, pack_backfill, targets_for_lane

    def transition(floor, *, boss_clear=False, terminal=False, won=False, interrupted=False):
        state = b"\x01boss" if boss_clear else b"\x00macro" + bytes([floor])
        before = (dict(decision="combat_play", round=1, context=dict(room_type="Boss")) if boss_clear
                  else dict(decision="map_select"))
        aux = observe_transition(before, dict(decision="game_over" if terminal else "map_select"),
                                 floor=floor, final_floor=51 if terminal else floor, terminal=terminal, won=won)
        return dict(row=(state, [b"action"], np.zeros(1)), aux_transition=aux,
                    cut=True, done=terminal, interrupted=interrupted, seed="same-run")

    pending = EpisodeBackfill()
    act1, act2 = [transition(3)], [transition(17, boss_clear=True), transition(24)]
    act2[0]["cut"] = False
    for shard in (act1, act2):
        values, mask = targets_for_lane(shard)
        assert not mask[:, 5].any()
        assert pending.collect(shard, mask) == []
    resumed = EpisodeBackfill()
    resumed.restore("same-run", json.loads(json.dumps(pending.snapshot())))
    final = [transition(51, boss_clear=not interrupted, terminal=True,
                        won=not interrupted, interrupted=interrupted)]
    result = resumed.collect(final, targets_for_lane(final)[1])
    assert not resumed.pending
    if interrupted:
        assert not result and not targets_for_lane(final)[1][0, 5]
    else:
        batch = pack_backfill(result)
        np.testing.assert_array_equal(batch["backfill_mask"], [[0, 0, 0, 1, 1, 1]] * 2)
        np.testing.assert_allclose(batch["backfill_target"][:, 3:],
                                   [[np.arcsinh(48), 1, 1], [np.arcsinh(27), 1, 1]])


def test_distribution_loss_and_all_aux_column_masks():
    torch = pytest.importorskip("torch")
    from ppo_learner import schema12_aux_loss, schema12_critic_losses
    from schema12_torch import Net12

    net = Net12(128, 4, layers=1)
    targets = torch.tensor([-40., -1., 0., 8., 50.])
    labels = net.gauss_labels(targets)
    assert labels.shape == (5, model12.VALUE_BINS)
    assert model12.VALUE_MAX == 14 and model12.VALUE_SIGMA**2 == pytest.approx(0.06103806)
    torch.testing.assert_close(labels.sum(-1), torch.ones(5))
    assert labels[0, 0] == labels[-1, -1] == 1
    assert (labels >= 0).all()
    distributions = torch.randn(5, 2, model12.VALUE_BINS, requires_grad=True)
    combat = torch.tensor([True, False, True, False, True])
    value, continuation = schema12_critic_losses(distributions, combat, labels, labels)
    (value + continuation).backward()
    assert torch.isfinite(distributions.grad).all()
    assert (distributions.grad[combat, 1].norm(dim=-1) > 0).all()
    assert not torch.count_nonzero(distributions.grad[~combat, 1])
    assert (distributions.grad[:, 0].norm(dim=-1) > 0).all()
    prediction = torch.zeros(6, 6, requires_grad=True)
    mask = torch.eye(6, dtype=torch.bool)
    schema12_aux_loss(prediction, torch.ones_like(prediction), mask, torch.ones(6)).backward()
    assert torch.equal(prediction.grad != 0, mask)

def test_schema12_cpu_actor_and_learner_update(tmp_path, monkeypatch):
    if numeric.SCHEMA != 12 or settings.PATCH_RUNTIME != PARITY4 or not CHECKPOINT.is_file():
        pytest.skip("Select Schema 12 and parity4 with the staged v142355 checkpoint")
    torch = pytest.importorskip("torch")
    from concurrent.futures import Future

    import ppo_learner
    from pipeline_state import EpisodeSteps
    from schema10_torch import EMA
    from schema12_torch import Net12

    torch.set_num_threads(1)
    monkeypatch.setenv("PUBLIC_ACTOR_LANES", "2")
    monkeypatch.setattr(ppo_learner, "LANES", 2)
    raw = convert_s11_to_s12(archived_s11())
    weights = model12.load_weights(raw, ema=True)
    snapshot = tmp_path / "weights.npz"
    np.savez(snapshot, **weights)
    # The frozen feature kernels run on 3.14 and the CPU Torch environment
    # runs on 3.11. Use the same actor shard interface as the live topology.
    actor_code = """
import sys
from pathlib import Path
from ppo_actor import Actor
import numpy as np

class TestActor(Actor):
    def reset(self, lane, split, index):
        super().reset(lane, split, index)
        if lane == 1:
            result = self.games[lane]._game._request(
                dict(cmd='set_player', hp=1, deck=['BURN'] * 7)
            )
            if result.get('type') == 'error':
                raise ValueError(result)


snapshot = Path(sys.argv[1])
actor = TestActor(0, snapshot.parent / 'work', snapshot.parent)
try:
    with np.load(snapshot, allow_pickle=False) as archive:
        actor.collect(1, dict(archive))
finally:
    actor.close()
"""
    actor_run = subprocess.run(["py", "-3.14", "-c", actor_code, str(snapshot)],
                               capture_output=True, text=True, timeout=120)
    assert actor_run.returncode == 0, actor_run.stdout + actor_run.stderr
    with np.load(tmp_path / "g001-actor00.npz", allow_pickle=False) as archive:
        shard = dict(archive)
    assert shard["aux_mask"].any(axis=0).all()
    assert shard["aux_target"].dtype == np.float32
    from schema12_aux import pack_backfill

    i = int(np.flatnonzero(~shard["combat"])[0])
    x = numeric.unpack(shard["x"], shard["xo"])[i]
    doc = numeric.unpack(shard["a"], shard["ao"])[shard["offsets"][i]]
    shard.update(pack_backfill([((x, doc), (0, 0, 0, 4, 1, 1), (False, False, False, True, True, True))]))

    net = Net12()
    net.load_state_dict({key: torch.from_numpy(weights[key]) for key in net.state_dict()})
    ema, opt = EMA(net), ppo_learner.adam_optimizer(net.parameters())
    ready = Future()
    ready.set_result(shard)
    result = ppo_learner.update({0: ready}, 1, net, opt, EpisodeSteps(), np.random.default_rng(42),
                                ema=ema, diagnostics=False)
    assert result["optimizer_steps"] == ema.steps == 2
    assert result["aux_backfill_rows"] == 1 and result["unique"] == 256
    measured = {key: result[key] for key in ("hl_gauss_loss", "aux_loss", "policy_grad_norm", "value_grad_norm",
                                             "macro_continuation_grad_norm", "aux_grad_norm")}
    print(f"CPU update, auxiliary coverage={shard['aux_mask'].sum(0).tolist()}: {measured}")
    assert all(np.isfinite(value) and value > 0 for value in measured.values())
    ratio = result["aux_grad_norm"] / result["policy_grad_norm"]
    # The current auxiliary coefficients are three times the original calibration.
    assert .30 <= ratio <= .75
    assert (net.aux_weight.grad.norm(dim=-1) > 0).all()
    assert torch.isfinite(net.value.grad).all()


def test_schema12_astra_recheck_four_effect_edge_cases():
    # 1. Envenom + Skewer: 3 unblocked hits of 8 against 27 HP with Envenom 1 -> 3 HP left, 3 Poison -> poison_lethal=True
    skewer = card("SKEWER", 0, type="Attack", cost=0, costs_x=True, stats={"damage": 8},
                  damage_by_target=[dict(target_index=0, damage=8, repeat=1)])
    calc = effects([enemy("TEST_SUBJECT", hp=27)], hand=[skewer], powers=[power("ENVENOM", 1)], energy=3)
    out = calc.play(skewer, calc.targets[0][0])
    assert out["hits"] == 3
    assert out["poison_applied"] == 3
    assert out["poison_lethal"] is True

    # 2. Thorns vs multi-hit: normal enemy block clears before enemy attacks -> 3 HP, 2 block, Thorns 3 dies on hit 1
    attacker = dict(enemy("TEST_SUBJECT", hp=3, damage=5, hits=3), block=2)
    calc = effects([attacker], powers=[power("THORNS", 3)])
    end = calc.end_turn()
    assert end["hits"] == 1
    assert end["incoming_damage"] == 5

    # 3. Retain + Infinite Blades: 9 retained cards + 1 Shiv at start of turn fills 10-card hand -> draw=0
    hand = [card("DEFEND_SILENT", i, keywords=["Retain"]) for i in range(9)]
    calc = effects([enemy("TEST_SUBJECT")], hand=hand, powers=[power("INFINITE_BLADES", 1)])
    end = calc.end_turn()
    assert end["shivs"] == 1
    assert end["draw"] == 0

    # 4. Knife Trap + Paper Krane: Paper Krane only weakens enemy attacks, not player Weak Shivs (int(4*0.75)=3)
    trap = card("KNIFE_TRAP", 0, type="Skill", stats={"calculatedshivs": 1})
    calc = effects([enemy("TEST_SUBJECT", hp=20)], hand=[trap], powers=[power("WEAK", 1)])
    calc.board["exhaust_pile"] = [card("SHIV", 1, type="Attack")]
    calc.relics["PAPER_KRANE"] = {"vars": {"DamageMultiplier": 0.6}}
    out = calc.play(trap, calc.targets[0][0])
    assert out["preview_damage"] == 3

