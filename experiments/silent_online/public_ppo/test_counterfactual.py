"""Deterministic Rollout doubles only. No model, native session, or artifact access."""

import base64
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from counterfactual import Trial, digest, pairing, pick, wire
from counterfactual_report import group, summarize
from counterfactual_run import capture, play, read


def action(kind, **args):
    return SimpleNamespace(kind=kind, args=args)


def policy(row):
    # Source always heals. Only a forced SMITH sees the upgrade menu.
    return {b"rest_site": [0., 1.], b"card_select": [0., 1.],
            b"map_select": [1.], b"combat_play": [.25, .75]}[row[0]]


class Fixture:
    """Two upgradable copies with a non-upgradable card between them."""

    def __init__(self):
        self.restores = 0
        self.fault = None
        self._game = self

    def reset(self, seed):
        self.specification = dict(ascension=10, act_list="seeded", seed=seed)
        self.history = []
        self._state = dict(player=dict(hp=20, max_hp=70, gold=89,
                           deck=[dict(id=name, upgrades=0, after_upgrade={} if name == "A" else None)
                                 for name in "ABA"], relics=[dict(id="TENT")], potions=[dict(id="P")]),
                           context=dict(act=3, floor=15, room_type="Map"),
                           options=[dict(index=5, option_id="HEAL"), dict(index=2, option_id="SMITH")])
        self.phase = "map_select"

    def progress(self):
        s = self._state
        return (3, s["context"]["floor"], s["context"]["room_type"],
                s.get("victory"), s.get("abandoned", False))

    def _observation_digest(self):
        return digest([self.phase, self._state])

    def features(self, *, include_teacher):
        assert not include_teacher
        choices = {
            "map_select": [action("select_map_node", row=1, col=1)],
            "rest_site": [action("choose_option", option_index=2), action("choose_option", option_index=5)],
            "card_select": [action("select_cards", indices="0"), action("select_cards", indices="1")],
            "combat_play": [action("use_potion"), action("end_turn")],
        }[self.phase]
        if self.phase == "card_select" and self.fault == "skip":
            choices[0] = action("skip_select")
        if self.restores and self.phase == "rest_site" and self.fault == "menu":
            choices.reverse()
        if self.phase == "rest_site" and self.fault == "heal_only":
            choices[0] = action("leave_room")
        token = object()
        self._pending = token, choices
        return token, (self.phase.encode(), [a.kind.encode() for a in choices], [0.] * len(choices), None)

    def step(self, ticket, index):
        assert ticket is self._pending[0]
        a = self._pending[1][index]
        self._pending = None
        command = dict(action=a.kind, args=a.args)
        self.history.append(command)
        s, c, player = self._state, self._state["context"], self._state["player"]
        if self.phase == "map_select":
            self.phase = "rest_site"
            c["room_type"] = "RestSite"
        elif self.phase == "rest_site" and index == 0:
            s.update(cards=[dict(index=i, id="A", upgrades=0) for i in range(2)],
                     min_select=1, max_select=1, card_selection=dict(kind="smith"))
            self.phase = "card_select"
        elif self.phase in ("rest_site", "card_select"):
            if self.phase == "rest_site":
                player["hp"] += 20 + int(self.restores and self.fault == "drift")
            elif self.fault == "timeout":
                raise TimeoutError("private RPC content")
            else:
                player["deck"][0 if self.fault == "wrong_card" else index * 2]["upgrades"] += 1
            self.phase = "combat_play"
            c.update(floor=16, room_type="Boss")
        elif c["floor"] == 16:
            if self.fault == "missing_boss" and player["deck"][2]["upgrades"]:
                c.update(room_type="Monster")
            c.update(floor=17)
        else:
            self.phase = "game_over"
            s.update(victory=bool(player["deck"][2]["upgrades"]), abandoned=self.fault == "abandon")
        return wire(command), self._observation_digest()


class Adapter:
    @staticmethod
    def snapshot_memory(game):
        return dict(previous=game.history[-1], size=len(game.history))

    @staticmethod
    def snapshot_game(game):
        return dict(fork=dict(specification=game.specification, history=game.history,
                              expected_digest=game._observation_digest()), state=game._state)

    @staticmethod
    def capture_continue_save(game, path):
        assert game.phase == "map_select"
        raw = wire(dict(rng=dict(seed=game.specification["seed"]), hidden="PRIVATE")).encode()
        return dict(continue_save=base64.b64encode(zlib.compress(raw)).decode(), map_relics=[["TENT", 1]])

    @staticmethod
    def snapshot_saved_encounter(game, save, start):
        return dict(save, specification=game.specification, commands=game.history[start:],
                    state=game._state, expected_digest=game._observation_digest())

    @staticmethod
    def restore_game(game, saved):
        game.restores += 1
        fork = saved.get("fork", saved)
        game.specification = fork["specification"]
        game.history = fork.get("history", fork.get("commands"))
        if "continue_save" in saved:
            assert game.history[0]["action"] == "select_map_node"
            assert saved["map_relics"] == [["TENT", 1]]
        game._state = saved["state"]
        game.phase = "rest_site"
        assert game._observation_digest() == fork["expected_digest"]
        if game.fault == "memory":
            game.history.append({})


def setup(cap=20, save=False):
    game = Fixture()
    trial = Trial(Adapter, policy, dict(checkpoint="abc"), cap, Path("fake") if save else None)
    package = trial.capture(game, "SOURCE", 1)
    return trial, game, json.loads(wire(package))


class TrialTests(unittest.TestCase):
    def test_map_seed_must_match_private_save_before_rpc(self):
        trial, game, package = setup(save=True)
        game.reset("OTHER")
        package["data"]["roots"][0]["saved"].update(Adapter.capture_continue_save(game, None))
        package["sha256"] = digest(package["data"])
        with self.assertRaisesRegex(ValueError, "engine RNG seed"):
            trial.play(game, package, 2, [], {})
        self.assertEqual(game.restores, 0)

    def test_round_trip_and_frozen_copy(self):
        for save in (False, True):
            trial, game, package = setup(save=save)
            before = deepcopy(package)
            records, inputs = [], {}
            trial.play(game, package, 2, records, inputs)
            self.assertEqual(package, before)
            self.assertEqual(game.restores, 5)
            self.assertEqual(records[0]["audit_steps"], 3)
            row, = inputs.values()
            self.assertEqual(row["arms"], {"HEAL": 1, "SMITH": 0})
            for pair in records[0]["pairs"]:
                heal, smith = pair["HEAL"], pair["SMITH"]
                self.assertEqual(heal["post_choice"]["hp"], 40)
                self.assertEqual(smith["post_choice"]["hp"], 20)
                self.assertEqual(smith["upgrade"]["deck_index"], 2)
                self.assertEqual(smith["upgrade"]["prompt_index"], 1)
                self.assertEqual([heal["win"], smith["win"]], [False, True])
                self.assertEqual(pair["rng"]["shared_draws"], 2)
                self.assertIsNone(pair["rng"]["first_command_difference"])
                self.assertEqual(pair["rng"]["first_post_state_difference"], 0)

    def test_order_independence(self):
        trial, game, package = setup()
        root, = package["data"]["roots"]
        first, trace = trial.branch(game, "SOURCE", root, 1, "SMITH")
        trial.branch(game, "SOURCE", root, 2, "HEAL")
        second, again = trial.branch(game, "SOURCE", root, 1, "SMITH")
        self.assertEqual(trace, again)
        self.assertEqual(first["upgrade"], second["upgrade"])
        self.assertEqual(pairing(trace, [])["unmatched_draws"], 2)
        self.assertGreater(len({pick([.5, .5], "continuation", "SOURCE", 1, i, 0)
                                for i in range(32)}), 1)

    def test_no_intervention_on_changed_public_identity_or_future(self):
        for fault in ("menu", "drift", "memory"):
            trial, game, package = setup()
            game.fault = fault
            records = []
            with self.assertRaises(ValueError):
                trial.play(game, package, 2, records, {})
            self.assertEqual(records, [])
            self.assertEqual(game.restores, 1)

    def test_reject_mutated_package_identity_seed_or_policy(self):
        for fault in ("checksum", "identity", "seed", "probability"):
            trial, game, package = setup()
            if fault == "checksum":
                package["data"]["roots"].clear()
            elif fault == "seed":
                package["data"]["seed"] = "other"
                package["sha256"] = digest(package["data"])
            elif fault == "identity":
                trial.identity["checkpoint"] = "changed"
            else:
                trial.policy = lambda row: [.5, .5]
            with self.assertRaises(ValueError):
                trial.play(game, package, 2, [], {})

    def test_host_failures_do_not_become_losses(self):
        for fault in ("wrong_card", "skip", "missing_boss", "timeout"):
            trial, game, package = setup()
            game.fault = fault
            records = []
            with self.assertRaisesRegex(ValueError, "Branch failure"):
                trial.play(game, package, 2, records, {})
            arm = records[0]["pairs"][0]["SMITH"]
            self.assertEqual(arm["status"], "error")
            self.assertNotIn("win", arm)
            self.assertNotIn("private RPC", wire(records))

    def test_abandoned_and_no_site(self):
        trial, game, package = setup()
        game.fault = "abandon"
        root, = package["data"]["roots"]
        self.assertEqual(trial.branch(game, "SOURCE", root, 0, "HEAL")[0]["status"], "error")
        game.fault = "heal_only"
        self.assertEqual(trial.capture(game, "OTHER", 1)["data"]["status"], "no_site")

    def test_terminal_on_last_step_and_unpaired_cap(self):
        trial, game, package = setup(cap=4)
        records = []
        trial.play(game, package, 2, records, {})
        pair = records[0]["pairs"][0]
        self.assertEqual(pair["HEAL"]["status"], "terminal")
        self.assertEqual(pair["SMITH"]["status"], "cap")
        summary, labels = summarize([dict(seed="SOURCE", status="captured", sites=records)], 2)
        self.assertEqual(summary["seeds"]["capped_seeds"], 1)
        self.assertFalse(any(labels.values()))
        split = summary["splits"][group("SOURCE")[1]]
        self.assertEqual(split["pair_counts_including_caps"], {"neither": 2, "SMITH_caps": 2})
        self.assertEqual(split["caps_as_losses"]["smith_minus_heal"], 0)
        self.assertEqual(split["complete_only"]["n"], 0)

    def test_cluster_weights_splits_and_uncertainty(self):
        trial, game, package = setup()
        sites = []
        trial.play(game, package, 2, sites, {})
        seeds = [str(i) for i in range(32)]
        train = [s for s in seeds if group(s)[1] == "train"]
        test = next(s for s in seeds if group(s)[1] == "test")

        def receipt(seed, count, win):
            rows = []
            for step in range(count):
                row = dict(deepcopy(sites[0]), step=step, site=digest([seed, step]))
                for pair in row["pairs"]:
                    pair["SMITH"]["win"] = win
                rows.append(row)
            return dict(seed=seed, status="captured", sites=rows)

        batch = [receipt(train[0], 2, True), receipt(train[1], 1, False), receipt(test, 1, True)]
        summary, labels = summarize(batch, 2)
        sample = summary["splits"]["train"]["complete_only"]
        self.assertEqual(sample["n"], 2)
        self.assertEqual(sample["smith_minus_heal"], .5)
        self.assertEqual(sample["bootstrap95"], [0., 1.])
        self.assertEqual(labels["train"][0]["group"], labels["train"][1]["group"])
        self.assertNotIn(labels["test"][0]["group"], [r["group"] for r in labels["train"]])
        self.assertIsNone(labels["test"][0]["preference"])
        self.assertAlmostEqual(labels["test"][0]["bounded95"][0], -0.92064558)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(batch + batch, 2)
        batch[0]["sites"][0]["pairs"][0]["repeat"] = 1
        with self.assertRaisesRegex(ValueError, "repeat"):
            summarize(batch, 2)

    @patch("counterfactual_run.shutil.disk_usage", return_value=SimpleNamespace(free=20 * 2**30))
    def test_file_pipeline_leakage_and_failure(self, _):
        trial, game, _ = setup(save=True)
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            path = Path(work)
            config = dict(seeds=1, first=2, cap=20, sites=1, save_backed=True)
            capture(game, trial, path, config)
            manifest = read(path / "manifest.json")
            out = path / "ok"
            out.mkdir()
            play(game, trial, out, manifest, path, 2)
            split = group("RL05_CAMP_0000002")[1]
            row, = read(out / f"{split}-inputs.json").values()
            self.assertEqual(set(row), {"board", "candidates", "prior", "arms"})
            raw = read(path / "RL05_CAMP_0000002.json")["data"]["roots"][0]["saved"]["continue_save"]
            for file in out.glob("*"):
                self.assertNotIn("PRIVATE", file.read_text())
                self.assertNotIn(raw, file.read_text())
            game.fault = "timeout"
            bad = path / "bad"
            bad.mkdir()
            with self.assertRaises(ValueError):
                play(game, trial, bad, manifest, path, 2)
            self.assertTrue((bad / "failure.json").exists())
            self.assertFalse(list(bad.glob("*targets*")))
            self.assertNotIn("private RPC", (bad / "failure.json").read_text())


if __name__ == "__main__":
    unittest.main()
