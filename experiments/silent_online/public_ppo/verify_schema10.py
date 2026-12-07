"""Schema 10 unit, ROCm parity and fixed live-engine checks."""

import gc
import gzip
import json
import math
import sys
import tempfile
import unittest
import weakref
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from settings import REPO
import numpy as np

from numeric import SCHEMA, candidate_fields, encode_fields, infer_np, public_board
from schema10_credit import entropy_weights, split_advantages, standardize
from schema10_effects import Effects, damage_after, entry, powers
from schema10_features import (
    ADDRESS, DTYPE, FIELD_INDEX, HISTORY_LIMIT, MODEL_IDS, ROLE_IDS, VOCAB,
    CommandHistory, collate, decode, map_routes, sizes, transform,
)


def action(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


def card(name, index=0, **extra):
    return dict(id=f"CARD.{name}", index=index, cost=1, type="Skill", **extra)


def enemy(name="SHRINKER_BEETLE", **extra):
    return {**dict(index=0, id=f"MONSTER.{name}", hp=8, max_hp=12, block=4), **extra}


def fixture():
    strike = card("STRIKE_SILENT", damage_by_target=[dict(target_index=0, damage=6, repeat=2)])
    player = dict(hp=20, max_hp=70, block=4, gold=12, deck=[], potions=[], relics=[])
    state = dict(decision="combat_play", player=player, enemies=[enemy()], energy=3, max_energy=3,
                 hand=[strike], round=3,
                 draw_pile=[], discard_pile=[], exhaust_pile=[], play_pile=[], pile_order="unordered")
    return state, [action("play_card", card_index=0, target_index=0), action("end_turn")]


def candidate_values(doc):
    return np.frombuffer(doc, DTYPE, count=1, offset=ADDRESS.size)[0]["fields"]


class CreditTests(unittest.TestCase):
    def test_two_clocks_with_terminal(self):
        adv, continuation = split_advantages(
            [1, 2, 3, 7], [1, 4, 5, 2], [4, 5, 2, 0],
            [False, False, False, True], [False, False, False, True],
            [False, True, True, False], [True, True, False, False],
            [1, 0, 0, 2], [0, 0, 2, 0], gamma=0.5, lam=0.8,
        )
        np.testing.assert_allclose(adv, [8, 0.1, -1, 5])
        np.testing.assert_array_equal(continuation, [0, 6, 4, 0])

    def test_cut_bootstraps_on_correct_clock(self):
        for next_combat, macro_value in ((True, 3.0), (False, 6.0)):
            adv, continuation = split_advantages(
                [1, 2], [1, 4], [4, 6], [False, False], [False, True],
                [False, True], [True, next_combat], [1, 0], [0, macro_value],
                gamma=0.5, lam=0.8,
            )
            np.testing.assert_allclose(adv, [5, 1])
            np.testing.assert_array_equal(continuation, [0, 5])

    def test_combat_to_macro_advantage_increases_by_gamma(self):
        from ppo_learner import GAMMA

        def credit(next_macro):
            adv, _ = split_advantages(
                [0.25, 0], [1.5, 0.75], [0.75, 0], [False, True], [False, True],
                [True, False], [False, False], [0, 0.75], [next_macro, 0],
                gamma=GAMMA, lam=0.95,
            )
            return adv[0]

        self.assertAlmostEqual(float(credit(1.75) - credit(0.75)), 0.995, places=6)

    def test_separate_standardization_and_entropy(self):
        import torch

        combat = np.array([True, False, True, False, False])
        np.testing.assert_allclose(
            standardize(np.array([1.0, 101, 3, 102, 103]), combat),
            [-1, -np.sqrt(1.5), 1, 0, np.sqrt(1.5)], atol=1e-7,
        )
        np.testing.assert_array_equal(standardize(np.ones(5), combat), np.zeros(5))
        map_select = np.array([False, True, False, False, False])
        entropy = torch.arange(5, dtype=torch.float32, requires_grad=True)
        penalty = -(torch.from_numpy(entropy_weights(combat, map_select)) * entropy).mean()
        penalty.backward()
        torch.testing.assert_close(entropy.grad, -torch.tensor([0.01, 0.05, 0.01, 0.02, 0.02]) / 5)


class FormatTests(unittest.TestCase):
    def test_exact_vocabulary(self):
        from settings import PATCH_RUNTIME
        from schema10_features import BASE_ROLE_NAMES, BASE_VOCAB, model_id

        audit_path = (PATCH_RUNTIME.parent / "catalog-v0114.json" if PATCH_RUNTIME else
                      REPO / "artifacts/public-ppo-schema10-verify/model-catalog.json")
        audit = json.loads(audit_path.read_bytes())
        from public_odds import WIKI

        self.assertEqual(VOCAB["game_sha256"], audit["game_sha256"])
        wiki = {f"{family}.{i}" for key, family in (
            ("encounters", "ENCOUNTER"), ("events", "EVENT"), ("monsters", "MONSTER")
        ) for i in WIKI[key]}
        expected = {"MONSTER.UNKNOWN"} | wiki | {model for family in audit["catalog"].values() for model in family}
        if PATCH_RUNTIME:
            self.assertEqual(set(MODEL_IDS), expected | set(BASE_VOCAB["models"]))
            self.assertEqual(list(MODEL_IDS)[:len(BASE_VOCAB["models"])], BASE_VOCAB["models"])
            self.assertEqual(tuple(ROLE_IDS)[:len(BASE_ROLE_NAMES)], BASE_ROLE_NAMES)
        else:
            self.assertEqual(set(MODEL_IDS), expected)
        self.assertEqual(len(MODEL_IDS), len(set(MODEL_IDS.values())))
        self.assertEqual(len(ROLE_IDS), len(set(ROLE_IDS.values())))
        for family in audit["catalog"].values():
            self.assertTrue(all(model_id({"id": name}) == MODEL_IDS[name] > 0 for name in family))
        for left, right in (
            ("combat_state/enemies/intents", "combat_state/player/name"),
            ("combat_state/draw_pile", "max_select"), ("bound/relic", "prompt"),
            ("args", "combat_state/context"),
        ):
            self.assertNotEqual(ROLE_IDS[left], ROLE_IDS[right])
        self.assertNotEqual(MODEL_IDS["CARD.NEUTRALIZE"], MODEL_IDS["CARD.BLADE_OF_INK"])
        self.assertNotEqual(MODEL_IDS["CARD.SHADOW_STEP"], MODEL_IDS["CARD.STRANGLE"])
        self.assertEqual(VOCAB["shop_titles"]["CARD"]["Blade of Ink"], "CARD.BLADE_OF_INK")

    def test_history_is_16_actual_commands_and_round_trips(self):
        state, actions = fixture()
        history = CommandHistory()
        for i in range(30):
            state["round"] = i
            history.observe(state, dict(action="play_card", args=actions[0].args))
        state["observed_history"] = history
        self.assertEqual(len(history.commands), HISTORY_LIMIT)
        self.assertEqual(history.commands[0][1]["round"], 14)
        self.assertEqual(history.packed(), CommandHistory(json.loads(json.dumps(history.export()))).packed())
        raw, *_ = encode_fields(state, actions)
        self.assertEqual(sizes(raw)[2], 16)

    def test_pool_counts_and_owner_binding(self):
        state, actions = fixture()
        state["enemies"].append(enemy("AXEBOT", index=1))
        state["enemies"][0]["powers"] = [dict(id="POWER.POISON_POWER", amount=2, display_amount=2)]
        state["draw_pile"] = [card("BLADE_OF_INK") for _ in range(3)]
        raw, candidates, *_ = encode_fields(state, actions)
        phase, counts, _, board = decode(raw)
        self.assertEqual(phase, 1)
        self.assertEqual(len(board) - len(counts), 4)
        self.assertEqual(sum(counts), len(board))
        pile = board[board["ids"][:, 0] == ROLE_IDS["draw_pile"]][0]
        self.assertAlmostEqual(float(pile["fields"][0]), math.log1p(3))
        card_ref, target_ref = ADDRESS.unpack_from(candidates[0])
        self.assertEqual((card_ref, target_ref), (2, 3))
        state["enemies"][0]["powers"], state["enemies"][1]["powers"] = [], state["enemies"][0]["powers"]
        other, *_ = encode_fields(state, actions)
        self.assertNotEqual(raw, other)

    def test_discard_sly_and_unknown_are_typed(self):
        state, actions = fixture()
        prompt = dict(
            decision="card_select", player=state["player"], combat_state=state,
            cards=[card("TACTICIAN", upgrades=1, keywords=["Sly"]), card("DEFEND_SILENT", index=1)],
            selection_source={"id": "CARD.SURVIVOR"},
        )
        _, docs, *_ = encode_fields(prompt, [action("select_cards", indices="0"), action("select_cards", indices="1")])
        a, b = map(candidate_values, docs)
        self.assertAlmostEqual(float(a[FIELD_INDEX["energy_gain"]]), transform(2))
        self.assertAlmostEqual(float(a[FIELD_INDEX["sly"]]), transform(1), places=6)
        self.assertEqual(float(b[FIELD_INDEX["sly"]]), transform(0))
        self.assertEqual(float(b[FIELD_INDEX["net_damage"]]), 0.0)
        self.assertEqual(
            damage_after(10, 4, 6, 2, {"BUFFER": 1})[:2], (4, 0)
        )
        _, docs, *_ = encode_fields(state, actions)
        a = candidate_values(docs[0])
        for key, value in (("enemy_block_after", 0), ("net_damage", 8), ("enemy_hp_after", 0), ("lethal", 1)):
            self.assertAlmostEqual(float(a[FIELD_INDEX[key]]), transform(value), places=6)

    def test_end_turn_poison_kill_prevents_attack(self):
        state, actions = fixture()
        state["player_powers"] = [dict(id="POWER.ACCELERANT_POWER", amount=1)]
        state["enemies"] = [
            enemy(hp=5, block=10, intends_attack=True, intents=[dict(type="Attack", damage=30)],
                  powers=[dict(id="POWER.POISON_POWER", amount=3)]),
            enemy("AXEBOT", index=1, intends_attack=True, intents=[dict(type="Attack", damage=3, hits=2)]),
        ]
        result = Effects(state).action(actions[1].kind, {})
        self.assertEqual((result["poison_before_attack"], result["lethal"]), (5, 1))
        self.assertEqual((result["incoming_damage"], result["player_hp_after"], result["player_block_after"]), (6, 18, 0))

    def test_end_turn_clears_remaining_block_at_player_start(self):
        state, _ = fixture()
        state["player"]["block"] = 10
        state["enemies"][0].update(intends_attack=True, intents=[dict(type="Attack", damage=4)])
        out = Effects(state).end_turn()
        self.assertEqual((out["player_hp_after"], out["player_block_after"], out["energy_after"]), (20, 0, 3))
        self.assertFalse(out["uncertain"])
        state["player_powers"] = [dict(id="POWER.BLUR_POWER", amount=1)]
        self.assertEqual(Effects(state).end_turn()["player_block_after"], 6)

    def test_unhandled_powers_and_end_turn_cards_are_uncertain(self):
        state, actions = fixture()
        play = actions[0]
        for owner, field in ((state, "player_powers"), (state["enemies"][0], "powers")):
            owner[field] = [{"id": "POWER.UNMODELED_POWER", "amount": 1}]
            self.assertTrue(Effects(state).action(play.kind, candidate_fields(state, play))["uncertain"])
            self.assertTrue(Effects(state).end_turn()["uncertain"])
            del owner[field]
        for card_type in ("Curse", "Status"):
            state["hand"].append(dict(id="CARD.UNMODELED_CARD", type=card_type))
            self.assertTrue(Effects(state).end_turn()["uncertain"])
            state["hand"].pop()

    def test_map_counts_reachable_rooms_and_paths(self):
        def node(row, col, kind, *children):
            return dict(row=row, col=col, type=kind, children=[dict(row=r, col=c) for r, c in children])

        start = node(1, 0, "Unknown", (2, 0), (2, 1), (2, 2))
        boss = dict(row=4, col=0, type="Boss", id="VANTOM_BOSS")
        odds = dict(hallway_odds={"SHRINKER_BEETLE_WEAK": 0.25})
        state, _ = fixture()
        state = dict(decision="map_select", player=state["player"], choices=[start], map_rows=[
            [start], [node(2, 0, "Elite", (3, 0)), node(2, 1, "RestSite", (3, 1)), node(2, 2, "Shop")],
            [node(3, 0, "Elite", (4, 0)), node(3, 1, "RestSite", (4, 0))],
        ], map_boss=boss, macro_context=dict(public_odds=odds))
        route = map_routes(state)[1, 0]
        self.assertEqual((route["paths_to_boss"], route["room_Boss"]), (2, 1))
        self.assertEqual((route["distance_elite"], route["distance_shop"], route["distance_rest"]), (1, 1, 1))
        self.assertEqual(tuple(route[k] for k in (
            "min_elites_on_path", "max_elites_on_path", "max_rests_on_path", "rest_before_first_elite"
        )), (0, 2, 2, True))
        raw, candidates, *_ = encode_fields(state, [action("select_map_node", row=1, col=0)])
        _, _, _, board = decode(raw)
        macro = board[board["ids"][:, 0] == ROLE_IDS["macro"]][0]
        odd = board[board["ids"][:, 0] == ROLE_IDS["hallway_odds"]][0]
        self.assertEqual(macro["ids"][1], MODEL_IDS["ENCOUNTER.VANTOM_BOSS"])
        self.assertEqual(odd["ids"][1], MODEL_IDS["ENCOUNTER.SHRINKER_BEETLE_WEAK"])
        self.assertAlmostEqual(float(odd["fields"][FIELD_INDEX["probability"]]), transform(0.25), places=6)
        for field in ("paths_to_boss", "min_elites_on_path", "max_elites_on_path", "max_rests_on_path",
                      "rest_before_first_elite"):
            self.assertAlmostEqual(float(candidate_values(candidates[0])[FIELD_INDEX[field]]),
                                   transform(route[field]), places=6)

        ancient = node(0, 3, "Ancient")
        self.assertEqual(map_routes(dict(state, choices=[ancient, start]))[0, 3]["paths_to_boss"], 2)
        next_boss = node(5, 0, "Boss")
        self.assertEqual(map_routes(dict(state, choices=[next_boss]))[5, 0]["paths_to_boss"], 1)

    def test_map_route_cache_releases_the_observation(self):
        class Node(dict):
            pass

        node = Node(row=1, col=0, type="Boss")
        observed = weakref.ref(node)
        enabled = gc.isenabled()
        gc.disable()
        try:
            self.assertEqual(map_routes({"map_rows": [[node]], "choices": [node]})[1, 0]["paths_to_boss"], 1)
            del node
            self.assertIsNone(observed())
        finally:
            if enabled:
                gc.enable()


class LearnerTests(unittest.TestCase):
    def test_numpy_rocm_logp_and_values(self):
        import torch
        from service import Net, weights

        if not (torch.cuda.is_available() and torch.version.hip):
            self.skipTest("ROCm is required for GPU parity")
        torch.manual_seed(173)
        torch.backends.cuda.matmul.allow_tf32 = False
        state, actions = fixture()
        macro = dict(player=state["player"], decision="card_reward", cards=[card("BLADE_OF_INK")])
        choices = [action("select_card_reward", card_index=0), action("skip_card_reward")]
        rows = [encode_fields(state, actions), encode_fields(macro, choices),
                encode_fields(state, actions[-1:])]
        for width in (64, 96, 128):
            with self.subTest(width=width), torch.no_grad():
                net = Net(width, 4).cuda()
                inputs = tuple(torch.as_tensor(item, device="cuda") for item in collate(rows))
                logits, value, continuation = net(*inputs, all_values=True)
                expected = infer_np(weights(net), rows, all_values=True)
                np_logits, np_value, np_continuation = expected
                lp = logits.log_softmax(-1).cpu().numpy()
                np_lp = np_logits - np.log(np.exp(np_logits).sum(-1, keepdims=True))
                err = max(np.abs(lp - np_lp).max(), np.abs(value.cpu().numpy() - np_value).max(),
                          np.abs(continuation.cpu().numpy() - np_continuation).max())
                self.assertLess(err, 1e-4)

    def test_warm_start_ema_preserves_prefix_and_rejects_bad_shapes(self):
        from schema10_features import BASE_ROLE_NAMES, BASE_VOCAB, ID_VERSION
        from schema10_model import ema_warm_start, shapes

        expected = shapes(128)
        original = {**expected, "role": (len(BASE_ROLE_NAMES) + 1, 128),
                    "identity": (len(BASE_VOCAB["models"]) + 1, 128)}
        checkpoint = dict(schema=10, id_version=BASE_VOCAB["version"], width=128, heads=4, layers=3,
                          ema_steps=24, **{f"ema__{k}": np.full(shape, 0.125, dtype=np.float32)
                                         for k, shape in original.items()})
        checkpoint["identity"] = np.zeros(original["identity"], dtype=np.float32)
        warm = ema_warm_start(checkpoint, 128, 4, 3, seed=31129)
        self.assertEqual(int(warm["id_version"]), ID_VERSION)
        for key, shape in expected.items():
            self.assertEqual(warm[key].shape, shape)
            np.testing.assert_array_equal(warm[key][:original[key][0]], checkpoint[f"ema__{key}"])
            if shape != original[key]:
                appended = warm[key][original[key][0]:]
                self.assertGreater(float(np.max(np.abs(appended))), 0)
                self.assertLess(float(np.max(np.abs(appended))), 0.12)
        checkpoint["ema__role"] = checkpoint["ema__role"][1:]
        with self.assertRaisesRegex(ValueError, "Invalid EMA warm-start tensor role"):
            ema_warm_start(checkpoint, 128, 4, 3, seed=31129)

    def test_ema_does_not_change_raw_and_resumes(self):
        import torch
        from ppo_actor import evaluation_weights
        from ppo_learner import save
        from schema10_torch import EMA
        from service import Net, load

        torch.manual_seed(7)
        net, witness = Net(64, 4), Net(64, 4)
        witness.load_state_dict(net.state_dict())
        adam = torch.optim.Adam(net.parameters(), lr=1e-3)
        control = torch.optim.Adam(witness.parameters(), lr=1e-3)
        ema = EMA(net)
        initial = {k: v.clone() for k, v in ema.shadow.items()}

        def step(model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            sum(p.square().mean() for p in model.parameters()).backward()
            optimizer.step()

        step(net, adam)
        ema.update()
        step(witness, control)
        for k, p in net.named_parameters():
            torch.testing.assert_close(p, witness.state_dict()[k], rtol=0, atol=0)
            torch.testing.assert_close(ema.shadow[k], initial[k].lerp(p.detach(), 0.001), rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            save(net, path, 1, ema=ema)
            torch.save(adam.state_dict(), path / "adam.pt")
            with np.load(path / "v001.npz") as file:
                weights = dict(file)
            raw = evaluation_weights(path / "v001.npz", "raw")
            averaged = evaluation_weights(path / "v001.npz", "ema")
            self.assertEqual(int(averaged["ema_steps"]), 1)
            for name in ema.parameters:
                np.testing.assert_array_equal(raw[name], weights[name])
                np.testing.assert_array_equal(averaged[name], weights[f"ema__{name}"])
            self.assertFalse(np.array_equal(averaged["identity"], raw["identity"]))
            restored = Net(64, 4)
            load(restored, weights)
            resumed = EMA(restored, weights)
            other = torch.optim.Adam(restored.parameters())
            other.load_state_dict(torch.load(path / "adam.pt", weights_only=True))
            step(net, adam)
            ema.update()
            step(restored, other)
            resumed.update()
            self.assertEqual(ema.steps, resumed.steps)
            for name, value in net.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
                torch.testing.assert_close(ema.shadow[name], resumed.shadow[name], rtol=0, atol=0)


class ArchivedEffectTests(unittest.TestCase):
    def test_v5118_certain_effects_match_engine(self):
        archive = REPO / "artifacts/public-ppo-schema10-verify"
        shards = REPO / "artifacts/public-ppo-schema9-speed-v5118/profile-a"
        known = {(1, 43): ("player_hp_after", 46), (1, 55): ("player_hp_after", 42),
                 (9, 177): ("enemy_hp_after", 59)}
        counts = Counter()
        failures = []
        reproduced = {}
        for actor in range(12):
            with gzip.open(archive / f"replay-{actor:02}.json.gz") as file:
                replay = json.load(file)
            with np.load(shards / f"g5118-actor{actor:02}.npz") as file:
                commands, seeds, steps = (file[key] for key in ("command", "seed", "episode_step"))
            records = replay["records"]
            for i, raw in enumerate(commands):
                counts["commands"] += 1
                before, legal, _ = records[i]
                command = json.loads(raw)
                kind, args = command["action"], command["args"]
                if kind not in ("end_turn", "play_card", "use_potion") or before["decision"] != "combat_play":
                    continue
                following = replay["bootstraps"].get(str(i))
                if following is None and i + 1 < len(records) and seeds[i] == seeds[i + 1] and steps[i] + 1 == steps[i + 1]:
                    following = records[i + 1]
                if following is None or following[0]["decision"] != "combat_play":
                    continue
                after = following[0]
                if kind == "end_turn" and after["round"] <= before["round"]:
                    continue
                self.assertIn([kind, args], legal)
                board = public_board(before)
                bound = candidate_fields(board, action(kind, **args))
                out = Effects(board).action(kind, bound)
                actual = dict(energy_after=after["energy"], player_hp_after=after["player"]["hp"],
                              player_block_after=after["player"]["block"])
                target = bound.get("target")
                if target:
                    same = [e for e in board["enemies"] if e["id"] == target["id"]]
                    survivors = [e for e in after["enemies"] if e["id"] == target["id"]]
                    if len(same) == len(survivors) == 1:
                        hp, block = survivors[0]["hp"], survivors[0]["block"]
                        actual.update(enemy_hp_after=hp, enemy_block_after=block,
                                      net_damage=target["hp"] - hp)
                if kind == "end_turn":
                    actual.update(enemy_hp_after=sum(e["hp"] for e in after["enemies"]),
                                  enemy_block_after=sum(e["block"] for e in after["enemies"]))
                label = (actor, i)
                if label in known:
                    field, value = known[label]
                    self.assertEqual(actual[field], value)
                    self.assertTrue(out["uncertain"], label)
                    reproduced[label] = value
                if out["uncertain"]:
                    counts["uncertain"] += 1
                    continue
                counts["certain"] += 1
                diffs = {k: (out[k], v) for k, v in actual.items() if k in out and out[k] != v}
                if diffs:
                    failure = dict(actor=actor, step=i, kind=kind, card=entry(bound.get("card", {})),
                                   enemies=[entry(e) for e in board["enemies"]],
                                   relics=[entry(r) for r in board["player"]["relics"]], differences=diffs)
                    failures.append(failure)
        self.assertEqual(counts["commands"], 3072)
        self.assertEqual(len(reproduced), len(known))
        self.assertGreater(counts["certain"], 0)
        print(f"v5118 effect audit: {dict(counts)}, {len(failures)} certain transitions differ")
        self.assertEqual(failures, [])

    def test_engine_transitions(self):
        trials = (
            ("TRAIN_V92_DEFAULT_0336", 156, {"hits": 0, "net_damage": 0, "enemy_hp_after": 16}),
            ("TRAIN_V92_DEFAULT_0336", 529, {"hits": 2, "net_damage": 18, "enemy_hp_after": 42}),
            ("V78CF_SEEDED_0065", 555, {"poison_applied": 10, "energy_after": 4}),
            ("CSV41DEV_DEFAULT_0206", 28, {"player_block_after": 0}),
            ("CSV41DEV_DEFAULT_0206", 42, {"player_hp_after": 56}),
            ("TRAIN_V92_DEFAULT_0007", 196, {"energy_after": 4}),
        )
        for seed, step, expected in trials:
            with self.subTest(seed=seed, step=step):
                path = REPO / f"NIGHT/phantom-shiv-carry/ordinary/traces/{seed}-v92.json.gz"
                with gzip.open(path) as file:
                    trace = json.load(file)
                before, after = trace["frames"][step:step + 2]
                command = trace["actions"][step]["command"]
                a = action(command["action"], **command["args"])
                bound = candidate_fields(public_board(before), a)
                out = Effects(public_board(before)).action(a.kind, bound)
                for field, value in expected.items():
                    self.assertEqual(out[field], value)
                compare_after(seed, expected, before, after, bound)


def live_evidence():
    from ppo_timed import original_fields
    from rollout import Rollout
    from settings import PATCH_RUNTIME

    if PATCH_RUNTIME:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            return {**live_sly_and_potion(path / "sly"), **live_gamble_and_outmaneuver(path),
                    **live_patch_rooms(path), "Kaiser Crab": live_kaiser_crab(path / "kaiser")}

    trials = {
        "CSV41DEV_DEFAULT_0206": {
            5: ("block", {"block_gain": 8, "player_block_after": 8, "energy_after": 2}),
            6: ("discard", {"discard": 1, "sly": 0, "energy_after": 2}),
            26: ("lethal", {"net_damage": 2, "enemy_hp_after": 0, "lethal": 1}),
            41: ("poison", {"poison_applied": 5, "poison_before_attack": 5}),
            62: ("poison tick", {"poison_before_attack": 5, "enemy_hp_after": 30, "energy_after": 3}),
            64: ("shiv", {"shivs_into_hand": 1, "player_block_after": 6}),
            112: ("enemy attack", {"player_hp_after": 62, "player_hp_loss": 4,
                                   "player_block_after": 0, "incoming_damage": 9, "lethal": 1}),
            250: ("Accelerant", {"accelerant_gain": 1}),
        },
        "TRAIN_V92_DEFAULT_0007": {
            431: ("damage through block", {"net_damage": 13, "enemy_hp_after": 62, "enemy_block_after": 0}),
        },
        "TRAIN_V92_SEEDED_1021": {
            269: ("energy and unknown draw", {"energy_gain": 1, "energy_after": 6, "draw": 2, "draw_unknown": True}),
        },
    }
    results = {}
    with tempfile.TemporaryDirectory() as work:
        for n, (seed, checks) in enumerate(trials.items()):
            key = f"{seed}-v92.json.gz"
            with gzip.open(REPO / "NIGHT/phantom-shiv-carry/ordinary/traces" / key) as file:
                trace = json.load(file)
            game = Rollout(Path(work) / f"lane-{n}")
            try:
                game._game.act_list = "seeded" if "_SEEDED_" in seed else "default"
                game.reset(seed)
                for step in range(max(checks) + 1):
                    recorded = trace["actions"][step]["command"]
                    kind, args = recorded["action"], recorded["args"]
                    before = game._state
                    assert original_fields(before) == trace["frames"][step], (seed, step)
                    ticket, row = game.features()
                    choices = game._pending[1]
                    match = next((i for i, a in enumerate(choices) if (a.kind, a.args) == (kind, args)), None)
                    if match is None and game.phase == "card_select":
                        indices = [int(i) for i in args.get("indices", "").split(",") if i]
                        selected = set(indices)
                        while game._state is before:
                            next_index = before["cards"][game.cursor]["index"]
                            move = "include_card" if next_index in selected else "omit_card"
                            (ix,) = [i for i, a in enumerate(game._pending[1]) if a.kind == move]
                            command, _ = game.step(ticket, ix)
                            if game._state is before:
                                ticket, _ = game.features()
                        assert json.loads(command) == recorded, (seed, step)
                        assert step not in checks
                    else:
                        assert match is not None, (seed, step, recorded)
                        command, _ = game.step(ticket, match)
                        assert json.loads(command) == recorded
                    after = game._state
                    assert original_fields(after) == trace["frames"][step + 1], (seed, step + 1)
                    if step in checks:
                        label, expected = checks[step]
                        bound = candidate_fields(public_board(before), action(kind, **args))
                        derived = Effects(dict(public_board(before), previous_choice=None)).action(kind, bound)
                        encoded = candidate_values(row[1][match])
                        for k, v in expected.items():
                            assert derived[k] == v, (label, k, derived)
                            np.testing.assert_allclose(encoded[FIELD_INDEX[k]], transform(v), rtol=1e-6)
                        compare_after(label, expected, before, after, bound)
                        results[label] = dict(seed=seed, step=step, command=recorded, fields=expected)
            finally:
                game.close()
        results.update(live_sly_and_potion(Path(work) / "sly"))
        results.update(live_gamble_and_outmaneuver(Path(work)))
    return results


def live_patch_rooms(work):
    from rollout import Rollout
    from macro import MacroMemory

    results = {}
    for kind, requested in (("shop", ("buy_card", "buy_relic", "buy_potion", "remove_card")),
                            ("event", ("choose_option",))):
        game = Rollout(work / kind)
        try:
            game.reset("PATCH114_CONTRACT")
            game._game._request(dict(cmd="set_player", gold=1000))
            room = dict(cmd="enter_room", type=kind)
            if kind == "event":
                room["event"] = "CRYSTAL_SPHERE"
            game._state, fingerprint = game._game._request_observation(room)
            game._game._install_observation(game._state, fingerprint)
            game.macro = MacroMemory(game._state)
            if kind == "event":
                assert game._state["event_id"] == "EVENT.CRYSTAL_SPHERE"
            else:
                for category, family in (("cards", "CARD"), ("potions", "POTION"), ("relics", "RELIC")):
                    assert all(item["id"].startswith(family + ".") and item["id"] in MODEL_IDS
                               for item in game._state[category] if item["is_stocked"])
            for expected in requested:
                ticket, _ = game.features()
                index = next(i for i, a in enumerate(game._pending[1]) if a.kind == expected)
                gold = game._state["player"]["gold"]
                command, _ = game.step(ticket, index)
                if expected == "remove_card":
                    assert game.phase == "card_select"
                    ticket, _ = game.features()
                    selection = next(i for i, a in enumerate(game._pending[1]) if a.kind == "select_cards")
                    game.step(ticket, selection)
                assert game._state["player"]["gold"] < gold
                results[expected] = dict(command=json.loads(command), phase=game.phase,
                                         gold_spent=gold - game._state["player"]["gold"])
        finally:
            game.close()
    return results


def live_kaiser_crab(work):
    """Boss entry previously hit missing Godot setters and skipped the fight."""
    from rollout import Rollout

    seed = "PPO10_31129_TRAIN_0000328"
    game = Rollout(work)
    try:
        game.reset(seed)
        state = game._game._request(dict(cmd="enter_room", type="combat", encounter="KAISER_CRAB_BOSS"))
        assert state["decision"] == "combat_play", state
        assert state["context"]["room_type"] == "Boss", state["context"]
        enemies = {enemy["id"]: enemy["hp"] for enemy in state["enemies"]}
        assert enemies.keys() == {"MONSTER.CRUSHER", "MONSTER.ROCKET"} and min(enemies.values()) > 0
        return dict(seed=seed, decision=state["decision"], enemies=enemies)
    finally:
        game.close()


def live_sly_and_potion(work):
    from macro import MacroMemory
    from rollout import Rollout

    seed = "SCHEMA10_SLY_0000"
    game = Rollout(work)
    results = {}
    try:
        game.reset(seed)
        game._game._request(dict(
            cmd="set_player", potions=["ENERGY_POTION"],
            deck=["SURVIVOR", "TACTICIAN", "DEFEND_SILENT", "DEFEND_SILENT", "DEFEND_SILENT", "STRIKE_SILENT"],
        ))
        game._state, fingerprint = game._game._request_observation(
            dict(cmd="enter_room", type="combat", encounter="SHRINKER_BEETLE_WEAK")
        )
        game._game._install_observation(game._state, fingerprint)
        game.macro = MacroMemory(game._state)
        trial = [
            ("energy potion", "use_potion", None, {"energy_gain": 2, "energy_after": 5}),
            ("discard setup", "play_card", "CARD.SURVIVOR", {"sly_available": 1}),
            ("Sly Tactician", "select_cards", "CARD.TACTICIAN",
             {"discard": 1, "sly": 1, "energy_gain": 1, "energy_after": 5}),
        ]
        for label, kind, ident, expected in trial:
            ticket, row = game.features()
            state = public_board(game._state)
            for i, a in enumerate(game._pending[1]):
                if a.kind != kind:
                    continue
                bound = candidate_fields(state, a)
                chosen = [bound["card"]] if "card" in bound else bound.get("selected", ())
                if ident and [c["id"] for c in chosen] != [ident]:
                    continue
                break
            else:
                raise AssertionError((label, kind, ident))
            values = candidate_values(row[1][i])
            for name, value in expected.items():
                np.testing.assert_allclose(values[FIELD_INDEX[name]], transform(value), rtol=1e-6)
            command, _ = game.step(ticket, i)
            if "energy_after" in expected:
                assert game._state["energy"] == expected["energy_after"]
            if label != "discard setup":
                results[label] = dict(seed=seed, fixture=True, command=json.loads(command), fields=expected)
    finally:
        game.close()
    return results


def live_gamble_and_outmaneuver(work):
    from rollout import Rollout
    from macro import MacroMemory

    def start(game, seed, deck):
        game.reset(seed)
        game._game._request(dict(cmd="set_player", deck=deck))
        game._state, fingerprint = game._game._request_observation(
            dict(cmd="enter_room", type="combat", encounter="SHRINKER_BEETLE_WEAK")
        )
        game._game._install_observation(game._state, fingerprint)
        game.macro = MacroMemory(game._state)

    def play(game, name):
        (card,) = [c for c in game._state["hand"] if c["id"] == f"CARD.{name}"]
        ticket, row = game.features()
        (index,) = [i for i, a in enumerate(game._pending[1]) if a.kind == "play_card"
                    and a.args["card_index"] == card["index"]]
        command, _ = game.step(ticket, index)
        return candidate_values(row[1][index]), json.loads(command)

    results = {}
    gamble = Rollout(work / "gamble")
    try:
        deck = ["CALCULATED_GAMBLE", "REFLEX", *["DEFEND_SILENT"] * 12]
        for i in range(16):
            seed = f"SCHEMA10_GAMBLE_{i:04d}"
            start(gamble, seed, deck)
            hand = {c["id"] for c in gamble._state["hand"]}
            if {"CARD.CALCULATED_GAMBLE", "CARD.REFLEX"} <= hand:
                break
        else:
            raise AssertionError("Fixture must start with Gamble and Reflex")
        discard = len(gamble._state["hand"]) - 1
        expected = discard + 2
        fields, command = play(gamble, "CALCULATED_GAMBLE")
        np.testing.assert_allclose(fields[FIELD_INDEX["draw"]], transform(expected), rtol=1e-6)
        np.testing.assert_allclose(fields[FIELD_INDEX["discard"]], transform(discard), rtol=1e-6)
        assert len(gamble._state["hand"]) == expected
        results["Calculated Gamble + Reflex"] = dict(seed=seed, fixture=True, command=command,
                                                      fields=dict(draw=expected, discard=discard))
    finally:
        gamble.close()

    game = Rollout(work / "outmaneuver")
    try:
        seed = "SCHEMA10_OUTMANEUVER_0000"
        start(game, seed, ["OUTMANEUVER", *["DEFEND_SILENT"] * 5])
        fields, command = play(game, "OUTMANEUVER")
        np.testing.assert_allclose(fields[FIELD_INDEX["next_turn_energy_gain"]], transform(2), rtol=1e-6)
        assert powers(game._state["player_powers"])["ENERGY_NEXT_TURN"] == 2
        ticket, row = game.features()
        (index,) = [i for i, a in enumerate(game._pending[1]) if a.kind == "end_turn"]
        expected = game._state["max_energy"] + 2
        np.testing.assert_allclose(candidate_values(row[1][index])[FIELD_INDEX["energy_after"]],
                                   transform(expected), rtol=1e-6)
        game.step(ticket, index)
        assert game._state["energy"] == expected
        results["Outmaneuver"] = dict(seed=seed, fixture=True, command=command,
                                      fields=dict(next_turn_energy_gain=2, energy_after_next_turn=expected))
    finally:
        game.close()
    return results


def compare_after(label, expected, before, after, bound):
    view = after.get("combat_state") or after
    if "accelerant_gain" in expected:
        assert (powers(view.get("player_powers")).get("ACCELERANT", 0)
                - powers(before.get("player_powers")).get("ACCELERANT", 0)) == expected["accelerant_gain"]
    for field, key in (("player_block_after", "block"), ("player_hp_after", "hp"), ("energy_after", "energy")):
        if field in expected:
            actual = view[key] if key == "energy" else view["player"][key]
            assert actual == expected[field], (label, field, actual)
    if "shivs_into_hand" in expected:
        def count(s):
            return sum(c["id"] == "CARD.SHIV" for c in s["hand"])
        assert count(view) - count(before) == expected["shivs_into_hand"]
    if "discard" in expected:
        from collections import Counter

        old = Counter(c["id"] for c in before["combat_state"]["discard_pile"])
        new = Counter(c["id"] for c in view["discard_pile"])
        chosen = Counter(c["id"] for c in bound["selected"])
        assert chosen.total() == expected["discard"] and new - old >= chosen
    if "enemy_hp_after" in expected or "poison_applied" in expected:
        chosen = bound.get("target")
        if chosen:
            survivors = [e for e in view["enemies"] if e["id"] == chosen["id"]]
            if expected.get("lethal"):
                assert not survivors
                assert chosen["hp"] == expected["net_damage"]
                return
            (target,) = survivors
            if "net_damage" in expected:
                assert chosen["hp"] - target["hp"] == expected["net_damage"]
            if "enemy_block_after" in expected:
                assert target["block"] == expected["enemy_block_after"]
            if "poison_applied" in expected:
                actual = powers(target.get("powers")).get("POISON", 0) - powers(chosen.get("powers")).get("POISON", 0)
                assert actual == expected["poison_applied"]
        else:
            (target,) = view["enemies"]
            assert before["enemies"][0]["hp"] - target["hp"] == expected["poison_before_attack"]
        if "enemy_hp_after" in expected:
            assert target["hp"] == expected["enemy_hp_after"]


if __name__ == "__main__":
    if SCHEMA != 10:
        raise SystemExit("Set PUBLIC_MODEL_SCHEMA=10")
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        result = live_evidence()
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{len(result)} fixed engine cases passed")
    else:
        from certified import source

        sys.path.insert(0, str(source()))
        unittest.main()
