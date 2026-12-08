import json
import os
from copy import deepcopy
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
CHECKPOINT = ARTIFACTS / "public-ppo-schema11-v114-main/train/v142355.npz"
SAMPLES = ARTIFACTS / "public-ppo-schema11-v114-main/ema-eval/v142355/macro-states.json"
PARITY4 = ARTIFACTS / "public-ppo-schema11-v114-parity4-staging"


def action(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


def card(name, index, **fields):
    return {"id": f"CARD.{name}", "index": index, "cost": 1, "type": "Skill", **fields}


def field(record, name):
    return record["fields"][s12.FIELD_INDEX[name]]


def encoded_record(role, item):
    return np.frombuffer(s12.model_record(role, item), dtype=s12.DTYPE)[0]


def test_append_only_index_layout():
    assert {key: s12.FIELD_INDEX[key] for key in s11.FIELD_INDEX} == s11.FIELD_INDEX
    assert tuple(s12.FIELD_INDEX[key] for key in s12.ADDED_TYPED) == tuple(range(s11.FIELDS, s12.FIELDS))
    assert s12.ROLE_IDS == s11.ROLE_IDS and s12.MODEL_IDS == s11.MODEL_IDS
    assert model12.shapes(256)["fields"] == (s12.FIELDS, 256)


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


def legacy_view(state):
    """Project a parity4 observation to the host's Schema 11 wire format."""
    state = deepcopy(state)
    for board in (state, state.get("combat_state")):
        if board is not None:
            board.get("context", {}).pop("second_boss_id", None)
            for enemy in board.get("enemies") or ():
                for intent in enemy.get("intents") or ():
                    intent.pop("status_count", None)
    return state


def host_states(work):
    from rollout import Rollout, legal_actions
    from verify_schema11 import install

    game = Rollout(work, act_list="seeded")
    try:
        game.reset("SCHEMA12-PARITY")
        save_path = work / "test-save.json"
        result = game._game._request(dict(cmd="write_continue_save", path=str(save_path)))
        assert result["success"], result
        save = json.loads(save_path.read_bytes())
        save["current_act_index"] = 2
        install(game, cmd="load_save", json=json.dumps(save))
        assert game._state["context"]["second_boss_id"] in s12.SECOND_BOSSES
        yield game._state, legal_actions(game._state, game._game._observation_digest())
        game._game._request(dict(cmd="set_player", hp=500, max_hp=500,
                                deck=["MALAISE", "BURST", "REGRET", "DEADLY_POISON", "POISONED_STAB",
                                      "BOUNCING_FLASK", "DEFEND_SILENT", "STRIKE_SILENT"]))
        install(game, cmd="enter_room", type="monster", encounter="AEONGLASS_BOSS")
        found_status = False
        for _ in range(6):
            state = game._state
            fingerprint = game._game._observation_digest()
            actions = legal_actions(state, fingerprint)
            yield state, actions
            if any(intent.get("status_count") == 2 for enemy in state["enemies"] for intent in enemy["intents"]):
                found_status = True
            game._state = game._game.step(next(a for a in actions if a.kind == "end_turn"))
        assert found_status
    finally:
        game.close()


@pytest.fixture(scope="module")
def real_rows(tmp_path_factory):
    if numeric.SCHEMA != 12 or settings.PATCH_RUNTIME != PARITY4 or not CHECKPOINT.is_file() or not SAMPLES.is_file():
        pytest.skip("Select Schema 12 and parity4 with the archived v142355 checkpoint and EMA samples")
    from rollout import legal_actions, native

    assert os.environ["STS2_OBSERVATION_SCHEMA"] == "12"
    states = list(host_states(tmp_path_factory.mktemp("schema12") / "host"))
    archived = json.loads(SAMPLES.read_bytes())
    states.extend((state, legal_actions(state, native.digest(state))) for state in
                  (sample["state"] for sample in archived[::8]))
    rows11, rows12 = [], []
    for state, actions in states:
        state = numeric.public_board(state)
        history = state.get("observed_history")
        state["observed_history"] = s12.CommandHistory(history)
        for schema, rows, view in ((11, rows11, legacy_view(state)), (12, rows12, state)):
            rows.append(numeric.encode_fields(view, actions, schema=schema))
    return rows11, rows12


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
def test_live_checkpoint_zero_init(real_rows, ema):
    rows11, rows12 = real_rows
    legacy_parity(zip(rows11, rows12, strict=True))
    with np.load(CHECKPOINT, allow_pickle=False) as archive:
        w11 = model11.load_weights(archive, ema=ema)
        w12 = model12.load_weights(convert_s11_to_s12(archive), ema=ema)
    maxima = np.zeros(3)
    for a, b in zip(batches(rows11), batches(rows12), strict=True):
        lhs = model11.infer_numpy(w11, a, all_values=True)
        rhs = model12.infer_numpy(w12, b, all_values=True)
        # Flip the routing bit to select V_combat on the natural macro rows.
        lhs_flip = model11.infer_numpy(w11, opposite_domain(a), all_values=True)
        rhs_flip = model12.infer_numpy(w12, opposite_domain(b), all_values=True)
        combat = np.array([bool(row[0][0]) for row in a])
        lhs = lhs[0], np.where(combat, lhs[1], lhs_flip[1]), lhs[2]
        rhs = rhs[0], np.where(combat, rhs[1], rhs_flip[1]), rhs[2]
        maxima = np.maximum(maxima, max_errors(lhs, rhs))
    print(f"zero-init ({ema=}) max logits/V_combat/V_macro = {maxima} on {len(rows12)} states")
    assert (maxima < 1e-5).all()


def test_cpu_torch_numpy_and_native(real_rows, monkeypatch):
    torch = pytest.importorskip("torch")
    from schema12_torch import Net12
    from schema11_torch import Net11
    import ppo_learner
    from ppo_learner import GenerationBatch10

    torch.set_num_threads(1)
    monkeypatch.setenv("PUBLIC_SCHEMA12_INFERENCE", "native")
    dll = native12.library()
    assert b"COOPERLAKE" in dll.schema12_blas_config() or b"SKYLAKEX" in dll.schema12_blas_config()
    with np.load(CHECKPOINT, allow_pickle=False) as archive:
        w11 = model11.load_weights(archive, ema=True)
        w12 = model12.load_weights(convert_s11_to_s12(archive), ema=True)
    # Nonzero feature weights exercise the newly appended projection rows.
    active = dict(w12, fields=w12["fields"].copy())
    active["fields"][s11.FIELDS:] = np.random.default_rng(42).normal(
        0, 0.02, active["fields"][s11.FIELDS:].shape)
    net11, net12 = Net11(256, 8), Net12(256, 8)

    def torch_infer(net, codec, rows):
        with torch.no_grad():
            return tuple(value.numpy() for value in net(*map(torch.from_numpy, codec.collate(rows)), all_values=True))

    def load(net, weights):
        net.load_state_dict({key: torch.from_numpy(weights[key]) for key in net.state_dict()})

    load(net11, w11)
    load(net12, w12)
    zero = np.zeros(3)
    for a, b in zip(batches(real_rows[0]), batches(real_rows[1]), strict=True):
        zero = np.maximum(zero, max_errors(torch_infer(net11, s11, a), torch_infer(net12, s12, b)))
    print(f"Torch zero-init max logits/value/macro = {zero}")
    assert (zero < 1e-5).all()

    load(net12, active)
    class LegacyStride(native12.NativeForward):
        fields = s11.FIELDS

    native_errors, torch_errors = np.zeros(3), np.zeros(3)
    config = (256, 8, 4)
    expected11 = model11.shapes(256)
    legacy = LegacyStride(dll, config, expected11)
    legacy.bind(w11, expected11)
    native_zero = np.zeros(3)
    for older, rows in zip(batches(real_rows[0]), batches(real_rows[1]), strict=True):
        # Both ABIs share the same C math and differ in the packed record stride.
        zero11 = legacy(older, with_value=True, all_values=True, borrow=False)
        zero12 = native12.infer_native(dll, w12, rows, with_value=True, all_values=True, borrow=False)
        native_zero = np.maximum(native_zero, max_errors(zero11, zero12))
        reference = model12.infer_numpy(active, rows, all_values=True)
        native = native12.infer_native(dll, active, rows, with_value=True, all_values=True, borrow=False)
        native_errors = np.maximum(native_errors, max_errors(native, reference))
        torch_errors = np.maximum(torch_errors, max_errors(torch_infer(net12, s12, rows), reference))
    print(f"native zero-init max logits/value/macro = {native_zero}")
    print(f"active S12 max logits/value/macro vs NumPy, native = {native_errors}, Torch = {torch_errors}")
    assert (native_zero < 1e-5).all()
    limits = (5e-5, 5e-6, 5e-6)
    assert (native_errors < limits).all()
    assert (torch_errors < limits).all()

    monkeypatch.setattr(ppo_learner, "SCHEMA", 12)
    load(net12, w12)
    data = GenerationBatch10(real_rows[1][:4], device="cpu")
    _, value, _ = net12(*data.select(np.arange(4)), all_values=True)
    value.sum().backward()
    assert torch.count_nonzero(net12.fields.grad[s11.FIELDS:]) > 0

    groups = [rows for rows in batches(real_rows[1]) if len(rows) == 4]
    for backend, infer in (
        ("native", lambda rows: native12.infer_native(dll, active, rows, with_value=True, all_values=True, borrow=True)),
        ("NumPy", lambda rows: model12.infer_numpy(active, rows, all_values=True)),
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
