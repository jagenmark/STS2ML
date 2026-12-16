"""Synthetic tests only. Never open a game, a checkpoint or a GPU context."""

from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_sequence_report as report

sys.path.insert(0, str(report.panel.base.t.CODE))
import pimc_public_sequence as seq


def action(i):
    return SimpleNamespace(kind="play_card", args={"card_index": i})


def root_job():
    root = SimpleNamespace(
        digest="a" * 64,
        actions=[action(0), action(1)],
        observation={"hand": [{"index": 0, "id": "CARD.A"}, {"index": 1, "id": "CARD.B"}]},
    )
    job = dict(
        baseline=0,
        standard=1,
        actions=[["play_card", {}], ["play_card", {}]],
        case=dict(stage="act3_boss1", panel="first", index=3),
        rounds=[
            dict(
                candidates=[0, 1],
                world_indices=[0, 1],
                extra_turns=0,
                paired_deltas={"1": [0.1, 0.2]},
            )
        ],
    )
    return root, job


def choose_fixture(*, mismatch=False, reverse=False):
    root, job = root_job()

    def response(w, r, a, seed, work, rank=False):
        if mismatch and seed == 5:
            return dict(key="b" * 64)
        return dict(key="a" * 64, proof=123, alternatives=[(2, "CARD.C"), (3, "CARD.D")])

    def forecast(w, r, plan, seed, proof, depth):
        if len(plan) == 1:
            return dict(two=0.0, steps=7)
        if seed >= 2 and reverse:
            return dict(two=-1.0 if plan == (0, 2) else 5.0, steps=6)
        return dict(two=0.1 if plan == (0, 2) else 0.05, steps=6)

    with (
        patch.object(seq, "response", side_effect=response),
        patch.object(seq.study, "forecast", side_effect=forecast),
    ):
        plan, audit = seq.choose(None, root, job, [0, 1], [2, 3, 4, 5], lambda: None)
    return plan, audit, job


class SequenceTests(unittest.TestCase):
    def test_minimum_coverage_and_safety_rules_are_distinct(self):
        def group(n, endpoint):
            return dict(
                positions=128,
                available=32,
                selected=n,
                worlds=32 * n,
                applied=32 * n,
                censored_pairs=0,
                vs_standard={endpoint: {"estimate": [0.0, -0.1, 0.0]}},
            )

        a = group(6, "alive")
        b = group(7, "won")
        for change, expected in (
            ({}, "feasible_for_independent_validation"),
            (dict(available=31), "retain_insufficient_coverage"),
            (group(6, "won"), "retain_insufficient_coverage"),
            (dict(applied=182), "retain_mismatch"),
            (dict(censored_pairs=1), "hold_censored"),
            (
                dict(vs_standard={"won": {"estimate": [-0.2, -0.3, -0.1]}}),
                "retain_adverse_interval",
            ),
        ):
            self.assertEqual(report.decision(dict(act2=a, act3=b | change)), expected)

    def test_missing_endpoints_are_never_counted_as_losses(self):
        lost = dict(capped=False, won=False)
        won = dict(capped=False, won=True)
        first = dict(standard=lost, opening=won, result=won)
        second = dict(standard=won, opening=won, result=dict(capped=True, won=None))
        self.assertEqual(
            report.successes([first, second], "won"),
            dict(standard=1, opening=2, result=None),
        )

    def test_distinguish_reversal_from_error_deduction(self):
        rows = [dict(audit=dict(candidates=[], reason="unavailable"))]
        for score in (-0.1, 0.0, 0.001, 0.005):
            rows.append(
                dict(audit=dict(candidates=[{}], reason="weak", matched=[0, 0, 0, 4 * score]))
            )
        rows.append(dict(audit=dict(candidates=[{}], reason="confirmed", matched=[0.1] * 4)))
        self.assertEqual(
            report.rejection_counts(rows, 0.005),
            dict(
                candidate_pairs=5,
                confirmed_or_weak=5,
                no_positive_mean=2,
                small_positive_mean=1,
                failed_after_error_deduction=1,
            ),
        )

    def test_recorded_sessions_must_span_one_consecutive_sample(self):
        usage = dict(
            samples=22,
            peak_private_mib=350,
            peak_working_set_sum_mib=444,
            min_free_gib=[18.4, 5.1, 9.3],
        )
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a.json", Path(t) / "b.json"
            first = dict(pin="bound", start=0, count=5, outcome="headroom", usage=usage)
            last = dict(pin="bound", start=5, count=16, outcome="complete", usage=usage)
            a.write_text(json.dumps(first))
            b.write_text(json.dumps(last))
            self.assertEqual(len(report.sessions([b, a], "bound", 16)), 2)
            for alteration in (
                dict(start=4),
                dict(start=6),
                dict(outcome="error"),
                dict(count=15),
                dict(pin="wrong"),
                dict(usage=dict(usage, samples=0)),
            ):
                b.write_text(json.dumps(last | alteration))
                with self.assertRaises(ValueError):
                    report.sessions([a, b], "bound", 16)

    def test_resume_rejects_gaps_stops_incomplete_writes_and_wrong_pins(self):
        p = report.panel
        cfg = {"size": 8}
        pin = p.base.checksum(cfg)
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(p, "LAB", Path(t)),
            patch.object(p, "input_row", return_value={"case": "test"}),
        ):
            self.assertEqual(p.verified_prefix(cfg), 0)
            p.q.atomic(p.out(1), dict(pin=pin, index=1, case="test"))
            with self.assertRaises(ValueError):
                p.verified_prefix(cfg)
            p.q.atomic(p.out(0), dict(pin=pin, index=0, case="test"))
            self.assertEqual(p.verified_prefix(cfg), 2)
            with self.assertRaises(ValueError):
                p.verified_prefix(dict(cfg, size=16))
            for name in ("STOP", "case-002.partial"):
                f = Path(t) / name
                f.touch()
                with self.assertRaises(ValueError):
                    p.verified_prefix(cfg)
                f.unlink()

    def test_live_mode_rejects_parallel_and_unverified_starts(self):
        p = report.panel
        for workers, trace in [(2, "checked"), (1, None)]:
            with self.assertRaises(ValueError):
                p.live_blocks(SimpleNamespace(workers=workers, replay=trace), 100.0)
        for path in ["..", "../outside", ""]:
            with self.assertRaises(ValueError):
                p.verified_trace(path)

    def test_scored_plan_uses_only_the_actual_response_and_counts_fallback(self):
        class Episode:
            steps = 0
            won = False

            def observe(self, game, was_in_combat):
                self.won = game._state.get("victory", False)

        class Game:
            def restore(self, root, seed):
                self.key = "a" * 64 if seed == 100 else "b" * 64
                self._game = SimpleNamespace(history=[])
                self.phase = "combat_play"
                self._state = dict(round=1)
                self._pending = (None, [action(0), action(1)])

            def features(self):
                return None, self.key

            def step(self, ticket, move):
                self._game.history.append({"action": "play_card", "index": move})
                if len(self._game.history) == 2:
                    self.phase = "game_over"
                    self._state = dict(victory=move == 1, player={"hp": 11 if move else 0})

        game = Game()
        lane = SimpleNamespace(game=game, restore=game.restore, features=game.features)
        worker = SimpleNamespace(
            search_lanes=lambda: (lane,),
            budget=SimpleNamespace(gamma=1, greedy=False, lanes=1),
            profile=SimpleNamespace(samples={}),
            inference=SimpleNamespace(run=lambda rows: [(seq.np.array([100.0, -100.0]), 0.0, 0.0)]),
        )
        root = SimpleNamespace(episode=Episode(), stage="act3_boss2", observation={"round": 1})
        plan = seq.Plan(0, 1, "a" * 64)
        with (
            patch.object(seq, "streams", return_value=([], [], [100, 101], [20, 21])),
            patch.object(seq, "choose", return_value=(plan, dict(work=Counter()))),
            patch.object(seq, "public_key", side_effect=lambda g, row: row),
            patch.object(seq.study, "fingerprint", side_effect=lambda g, row: row),
        ):
            result = seq.score(worker, root, dict(case={}, standard=1), lambda: None)
        matched, missed = result["rows"]
        self.assertTrue(matched["applied"] and matched["result"]["won"])
        self.assertFalse(matched["opening"]["won"])
        self.assertEqual(matched["second"], dict(sample=0, choice=1))
        self.assertFalse(missed["applied"] or missed["result"]["won"])
        self.assertEqual(missed["opening"], missed["result"])
        self.assertEqual(missed["second"], dict(sample=0, choice=0))
        self.assertEqual(result["audit"]["replayed"], 0)
        self.assertEqual(
            dict(result["audit"]["work"]),
            dict(verification_steps=5, continuations=6, continuation_steps=12),
        )

    def test_only_legal_card_alternatives_excluding_greedy(self):
        actions = [action(i) for i in range(5)]
        actions[3].kind = "use_potion"
        self.assertEqual(seq.alternatives(actions, [1, 5, 4, 3, 2]), [2, 4])
        self.assertEqual(seq.alternatives(actions, [1, 5, 4, 9, 2]), [1, 2])
        self.assertEqual(seq.alternatives(actions[:1], [9]), [])

    def test_exact_key_depends_on_menu_memory_and_actor_input(self):
        game = SimpleNamespace(_public_input={"round": 1}, _pending=(None, [action(0), action(1)]))
        history = dict(previous="hit")
        with (
            patch.object(seq, "snapshot_memory", return_value=history),
            patch.object(seq.study, "row_digest", side_effect=lambda row: row),
        ):
            key = seq.public_key(game, "r1")
            game._pending[1].reverse()
            self.assertNotEqual(seq.public_key(game, "r1"), key)
            game._pending[1].reverse()
            self.assertNotEqual(seq.public_key(game, "r2"), key)
            history["previous"] = "draw"
            self.assertNotEqual(seq.public_key(game, "r1"), key)
            history["previous"] = "hit"
            self.assertEqual(seq.public_key(game, "r1"), key)
            game._public_input["round"] = 2
            self.assertNotEqual(seq.public_key(game, "r1"), key)

    def test_response_miss_resumes_sample_without_forcing_the_second_card(self):
        p = seq.Plan(0, 1, "match")
        game = SimpleNamespace(
            phase="combat_play", _state={"round": 1}, _pending=(None, [action(0), action(1)])
        )
        with patch.object(seq, "public_key", return_value="match"):
            self.assertEqual(p.execute(game, None, 1, 0), (1, True))
            self.assertEqual(p.execute(game, None, 2, 0), (0, False))
            game.phase = "card_select"
            self.assertEqual(p.execute(game, None, 1, 0), (0, False))
            game.phase = "combat_play"
            game._pending[1][1].kind = "end_turn"
            with self.assertRaises(ValueError):
                p.execute(game, None, 1, 0)
        with patch.object(seq, "public_key", return_value="miss"):
            self.assertEqual(p.execute(game, None, 1, 0), (0, False))

    def test_locked_plan_separates_screen_confirmation_and_holdout(self):
        root, _ = root_job()
        streams = seq.streams(root, seq.v.Budget())
        self.assertEqual([len(x) for x in streams], [2, 4, 32, 32])
        current = set(z for g in streams for z in g)
        self.assertEqual(len(current), 70)
        for group in seq.study.worlds(root, seq.v.Budget()).values():
            self.assertTrue(current.isdisjoint(group))
        with patch.object(seq.v, "world_seed", return_value=1), self.assertRaises(ValueError):
            seq.streams(root, seq.v.Budget())

    def test_confirmation_does_not_reselect_on_reversal_or_unknown_response(self):
        plan, audit, _ = choose_fixture()
        self.assertEqual(plan, seq.Plan(0, 2, "a" * 64))
        self.assertEqual(audit["reason"], "confirmed")
        for kwargs, reason in (
            (dict(reverse=True), "weak"),
            (dict(mismatch=True), "confirmation_menu"),
        ):
            plan, audit, job = choose_fixture(**kwargs)
            self.assertIsNone(plan)
            self.assertEqual(audit["reason"], reason)
            self.assertEqual(audit["selected"], 0)
            report.check(
                dict(case=job["case"], audit=audit, rows=[]), job, dict(screen=0.005, worlds=32)
            )

    def test_receipt_rejects_tampering_and_missing_outcomes(self):
        plan, audit, job = choose_fixture()

        def receipt(win):
            return dict(steps=11, capped=False, won=win, alive=win, hp=20 if win else 0, used=1)

        w = dict(
            applied=True,
            standard=receipt(False),
            opening=receipt(False),
            result=receipt(True),
            second=dict(sample=0, choice=plan.second),
        )
        audit["work"].update(continuations=96, continuation_steps=1056, verification_steps=23)
        audit["replayed"] = 0
        row = dict(case=job["case"], audit=audit, rows=[deepcopy(w) for _ in range(32)])
        cfg = dict(screen=0.005, worlds=32)
        report.check(row, job, cfg)
        self.assertEqual(
            report.effect([row, dict(case=job["case"], rows=[])], "opening", "won")["estimate"][0],
            50.0,
        )
        row["rows"][0]["applied"] = False
        with self.assertRaises(ValueError):
            report.check(row, job, cfg)
        row["rows"][0]["applied"] = True
        row["rows"][0]["second"]["choice"] = 3
        with self.assertRaises(ValueError):
            report.check(row, job, cfg)
        row["rows"][0]["second"]["choice"] = plan.second
        audit["replayed"] = 1
        with self.assertRaises(ValueError):
            report.check(row, job, cfg)
        audit["replayed"] = 0
        audit["selected"] = 1
        with self.assertRaises(ValueError):
            report.check(row, job, cfg)
        audit["selected"] = 0
        row["rows"].pop()
        with self.assertRaises(ValueError):
            report.check(row, job, cfg)

    def test_native_check_comparison_requires_both_replays_and_a_fresh_sample(self):
        plan = seq.Plan(0, 1, "0" * 64)

        def replay(worker, root, missed, world, seed, check, trace):
            self.assertEqual(missed, seq.Plan(0, 1, "0" * 63 + "1"))
            self.assertEqual((world, seed), (7, 9))
            trace.update(choice=0, sample=0)
            return {"steps": 17}, False

        def response(w, r, a, seed, counter):
            counter["public_probes"] += 1
            return {"key": plan.public_key, "proof": "visible"}

        args = None, None, plan, 7, 9, lambda: None, {"steps": 17}, {"steps": 11}
        with (
            patch.object(seq, "response", side_effect=response),
            patch.object(seq.study, "follow", return_value={"steps": 11}) as f,
            patch.object(seq, "conditional", side_effect=replay),
        ):
            self.assertEqual(seq.recheck(*args, dict(choice=1, sample=0)), 29)
            with self.assertRaises(ValueError):
                seq.recheck(*args, dict(choice=1, sample=1))
            f.return_value = {"steps": 9}
            with self.assertRaises(ValueError):
                seq.recheck(*args, dict(choice=1, sample=0))

    def test_expired_slot_cannot_launch(self):
        for when, n in (("01:04:29", 256), ("01:04:30", 128), ("01:07:30", 64), ("01:08:40", 0)):
            stamp = datetime.fromisoformat("2026-12-13T" + when + "+01:00").timestamp()
            self.assertEqual(report.panel.size_at(stamp, report.panel.q.LIMIT), n)
            self.assertEqual(report.panel.size_at(stamp + 86400, report.panel.q.LIMIT + 86400), n)

    def test_explicit_private_window_checks_pause_reserve_and_cutoff(self):
        p = report.panel
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(p, "LAB", Path(t)),
            patch.object(p.q, "LAB", Path(t)),
            patch.object(p.base, "PAUSE", Path(t) / "flag"),
            patch.object(p.base, "resources", return_value=[24.0, 15.0, 20.0]) as free,
            patch.object(p.time, "time", return_value=100.0),
        ):
            p.base.PAUSE.write_bytes(b"hold")
            p.guard(b"hold", 200, True)
            for args in ((b"hold", 100, False), (b"hold", 160, True), (b"changed", 200, True)):
                with self.assertRaises(p.q.Paused):
                    p.guard(*args)
            free.return_value = [23.5, 15.0, 20.0]
            with self.assertRaises(p.q.Paused):
                p.guard(b"hold", 200, True)
            free.return_value = [24.0, 15.0, 20.0]
            (p.LAB / "STOP").touch()
            with self.assertRaises(p.q.Paused):
                p.guard(b"hold", 200, True)


if __name__ == "__main__":
    unittest.main()
