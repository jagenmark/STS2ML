"""CPU parity and observation checks on a separately built v0.114 Schema 11 host."""

import json
import os
from pathlib import Path
import tempfile

import settings  # set BLAS threads before importing NumPy
import numpy as np

from rollout import Rollout
from macro import MacroMemory
from schema10_features import sizes as sizes10
from schema11_features import (
    FIELD_INDEX, ROLE_IDS, Effects, decode, decoded_rows, model_payload, model_record,
)


def install(game, **command):
    state, fingerprint = game._game._request_observation(command)
    if state.get("type") == "error":
        raise ValueError(state)
    game._game._install_observation(state, fingerprint)
    game._state = state
    game.macro = MacroMemory(state)


def step(game, kind, **args):
    ticket, _ = game.features(include_teacher=False)
    index = next(i for i, action in enumerate(game._pending[1]) if action.kind == kind
                 and all(action.args.get(key) == value for key, value in args.items()))
    game.step(ticket, index)


def choose(game, option):
    index = next(row["index"] for row in game._state["options"]
                 if row.get("option_id", row.get("text_key", "").rsplit(".", 1)[-1]) == option)
    step(game, "choose_option", option_index=index)


def play(game, name):
    card = next(row for row in game._state["hand"] if row["id"] == f"CARD.{name}")
    ticket, _ = game.features(include_teacher=False)
    index = next(i for i, action in enumerate(game._pending[1]) if action.kind == "play_card"
                 and action.args["card_index"] == card["index"])
    game.step(ticket, index)


def take(game, rows, expected_selection=None):
    _, row, teacher_row = game.features(include_teacher=False, schema10_pair=True)
    assert row[2].tobytes() == teacher_row[2].tobytes()
    _, groups, history, board = decode(row[0])
    assert len(history) == max(0, len(game.observed_history.commands) - 1)
    assert 0 <= len(groups) - sizes10(teacher_row[0])[1] <= 4
    roots = board[np.cumsum(groups, dtype=np.int64) - groups]
    if expected_selection:
        field = FIELD_INDEX[f"selection_{expected_selection}"]
        pick = np.isin(roots["ids"][:, 0], [ROLE_IDS["selectable"], ROLE_IDS["macro"]])
        assert pick.sum() >= 2 and np.all(roots["fields"][pick, field] > 0)
        (*_, candidates, _) = next(decoded_rows([row]))
        assert all(candidate["fields"][0, field] > 0 for candidate in candidates)
    rows.append((row, len(groups), sizes10(teacher_row[0])[1]))
    return roots


def fixtures(path):
    rows = []
    game = Rollout(path / "host")
    try:
        game.reset("SCHEMA11-SMITH")
        deck = ["MALAISE", "ACCURACY", "SERPENT_FORM", "KNIFE_TRAP", "HIDDEN_DAGGERS", "STORM_OF_STEEL",
                "NEUTRALIZE", "DEFEND_SILENT", "BULLET_TIME", "FOOTWORK", "DEADLY_POISON", "AFTERIMAGE", "CHILL"]
        game._game._request(dict(cmd="set_player", deck=deck, gold=1000))
        take(game, rows)
        install(game, cmd="enter_room", type="rest_site")
        take(game, rows)
        choose(game, "SMITH")
        take(game, rows, "smith")
        payload = {card["id"].partition(".")[2]: model_payload(card) for card in game._state["cards"]}
        assert payload["MALAISE"]["delta_x_bonus"] == 1
        assert payload["ACCURACY"]["delta_dynamic_positive"] == 2
        assert payload["SERPENT_FORM"]["delta_dynamic_total"] == 2
        assert payload["KNIFE_TRAP"]["upgrade_changes_rule"] and payload["KNIFE_TRAP"]["changed_dynamic_vars"] == 0
        assert all(payload[name]["upgrades_card_variant"] for name in ("HIDDEN_DAGGERS", "STORM_OF_STEEL"))
        for name, field in (("NEUTRALIZE", "damage"), ("NEUTRALIZE", "weak"), ("DEFEND_SILENT", "block"),
                            ("BULLET_TIME", "cost"), ("FOOTWORK", "dexterity"), ("DEADLY_POISON", "poison")):
            assert payload[name][f"delta_{field}"] != 0, (name, payload[name])
        assert payload["AFTERIMAGE"]["added_innate"] and payload["CHILL"]["removed_exhaust"]
        card = next(card for card in game._state["cards"] if card["id"] == "CARD.MALAISE")
        preview = card["after_upgrade"]
        revised = dict(card, after_upgrade=dict(preview, description=preview["description"] + " Added prose."))
        assert model_record("selectable", card) == model_record("selectable", revised)
        step(game, "select_cards")
        take(game, rows)
        install(game, cmd="enter_room", type="shop")
        take(game, rows)
        step(game, "remove_card")
        take(game, rows, "remove")

        for option, kind in (("BIRD", "transform"), ("SNAKE", "enchant")):
            game.reset(f"SCHEMA11-{kind}")
            install(game, cmd="enter_room", type="event", event="WOOD_CARVINGS")
            choose(game, option)
            roots = take(game, rows, kind)
            assert game._state["card_selection"]["kind"] == kind
            if kind == "enchant":
                assert game._state["card_selection"]["enchantment_id"] == "ENCHANTMENT.SLITHER"
                macro = roots[roots["ids"][:, 0] == ROLE_IDS["macro"]][0]
                assert macro["fields"][FIELD_INDEX["selection_enchantment_SLITHER"]] > 0

        game.reset("SCHEMA11-SHOP-5")
        game._game._request(dict(cmd="set_player", gold=1000))
        install(game, cmd="enter_room", type="shop")
        mirror = next(relic for relic in game._state["relics"] if relic["id"] == "RELIC.DOLLYS_MIRROR")
        step(game, "buy_relic", relic_index=mirror["index"])
        take(game, rows, "duplicate")
        assert game._state["card_selection"]["kind"] == "duplicate"

        game.reset("SCHEMA11-DISCARD-RETAIN")
        game._game._request(dict(cmd="set_player", deck=["HAND_TRICK", "SNAP", "SURVIVOR",
                                                        "DEFEND_SILENT", "STRIKE_SILENT"]))
        install(game, cmd="enter_room", type="monster", encounter="SHRINKER_BEETLE_WEAK")
        take(game, rows)
        play(game, "HAND_TRICK")
        take(game, rows, "unknown")
        select_defend(game)
        play(game, "SNAP")
        take(game, rows, "retain")
        assert next(card for card in game._state["cards"] if card["id"] == "CARD.DEFEND_SILENT")["sly_this_turn"]
        select_defend(game)
        play(game, "SURVIVOR")
        roots = take(game, rows, "discard")
        defend = next(card for card in game._state["cards"] if card["id"] == "CARD.DEFEND_SILENT")
        assert defend["sly_this_turn"] and "Sly" not in (defend.get("keywords") or ())
        assert defend["retain_this_turn"]
        selectable = roots[roots["ids"][:, 0] == ROLE_IDS["selectable"]]
        assert selectable[defend["index"]]["fields"][FIELD_INDEX["retain_this_turn"]] > 1
        assert selectable[defend["index"]]["fields"][FIELD_INDEX["sly_this_turn"]] > 1

        game.reset("SCHEMA11-WLP")
        game._game._request(dict(cmd="set_player", deck=["WELL_LAID_PLANS", *["STRIKE_SILENT"] * 4]))
        install(game, cmd="enter_room", type="monster", encounter="SHRINKER_BEETLE_WEAK")
        assert Effects(game._state).end_turn()["discard_end_turn"] == 5
        play(game, "WELL_LAID_PLANS")
        assert Effects(game._state).end_turn()["discard_end_turn"] == 0
        step(game, "end_turn")
        assert sum(c["id"] == "CARD.STRIKE_SILENT" for c in game._state["hand"]) == 4
        take(game, rows)

        for act, encounter in ((2, "DECIMILLIPEDE_ELITE"), (3, "SOUL_NEXUS_ELITE")):
            game.reset(f"SCHEMA11-ACT{act}")
            save_path = path / f"act{act}.json"
            game._game._request(dict(cmd="write_continue_save", path=str(save_path)))
            save = json.loads(save_path.read_text(encoding="utf-8"))
            save["current_act_index"] = act - 1
            loaded = Rollout(path / f"loaded{act}")
            try:
                install(loaded, cmd="load_save", json=json.dumps(save))
                assert loaded._state["context"]["act"] == act
                take(loaded, rows)
                loaded._game._request(dict(cmd="set_player", hp=5000, max_hp=5000))
                install(loaded, cmd="enter_room", type="monster", encounter=encounter)
                for _ in range(3):
                    take(loaded, rows)
                    step(loaded, "end_turn")
            finally:
                loaded.close()
        return rows
    finally:
        game.close()


def select_defend(game):
    index = next(card["index"] for card in game._state["cards"] if card["id"] == "CARD.DEFEND_SILENT")
    step(game, "select_cards", indices=str(index))


def parity(rows):
    import torch
    from ppo_learner import GenerationBatch10
    from schema11_model import infer_numpy
    from schema11_native import infer_native, library
    from service import Net, weights

    torch.manual_seed(173)
    torch.set_num_threads(1)
    dll = library()
    assert dll is not None, "Build and select the native Schema 11 DLL"
    # Include explicit illegal choices in addition to unequal candidate lengths.
    indexed = []
    for i, row in enumerate(rows):
        board, docs, prior, extra = row
        prior = prior.copy()
        if i % 2 == 0 and len(prior) > 1:
            prior[-1] = -1e6
        indexed.append((board, docs, prior, extra))
    batch = GenerationBatch10(indexed, "cpu")
    results = {}
    for width in (128, 192, 256):
        model = Net(width, width // 32, layers=4)
        checkpoint = weights(model)
        scores = {}
        for length in range(1, dll.max_batch + 1):
            errors = np.zeros(3)
            for i in range(len(rows)):
                ix = [(i + j) % len(rows) for j in range(length)]
                sample = [indexed[j] for j in ix]
                inputs = batch.select(ix)
                with torch.no_grad():
                    pytorch = tuple(t.numpy() for t in model(*inputs, all_values=True))
                numpy = infer_numpy(checkpoint, sample, all_values=True)
                c = infer_native(dll, checkpoint, sample, with_value=True, all_values=True, borrow=i % 2 == 0)
                mask, prior = inputs[13].numpy(), inputs[15].numpy()
                for actual in (pytorch, numpy, c):
                    assert np.array_equal(actual[0] > -1e6, mask)
                    np.testing.assert_array_equal(actual[0][~mask], prior[~mask])
                for left, right in ((pytorch, numpy), (numpy, c), (pytorch, c)):
                    errors = np.maximum(errors, [np.max(np.abs(a - b)) for a, b in zip(left, right, strict=True)])
            assert np.all(errors < 1e-5), (width, length, errors)
            scores[length] = errors.tolist()
        results[width] = scores
        _, value, _ = model(*batch.select(range(len(rows))), all_values=True)
        value.sum().backward()
        assert torch.all(model.pool_query.grad.abs().amax(1) > 0)
    return results


if __name__ == "__main__":
    if os.getenv("PUBLIC_MODEL_SCHEMA") != "11" or not settings.PATCH_RUNTIME:
        raise SystemExit("Set PUBLIC_MODEL_SCHEMA=11 and PUBLIC_PATCH_RUNTIME to the Schema 11 runtime")
    with tempfile.TemporaryDirectory() as work:
        tested = fixtures(Path(work))
    rows, student, teacher = zip(*tested, strict=True)
    print(json.dumps(dict(rows=len(rows), schema10=[np.mean(teacher), np.percentile(teacher, 95)],
                          schema11=[np.mean(student), np.percentile(student, 95)],
                          max_errors=parity(rows)), indent=2))
