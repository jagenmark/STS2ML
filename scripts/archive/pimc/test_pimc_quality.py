"""Engine-free checks for private PIMC-02. Run on the project's CPython 3.14."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_quality as q
import pimc_quality_report as report
sys.path.insert(0, str(q.base.t.CODE))
import pimc_quality_eval as study
from expert_search import confirm


def make_row(i, stage="act3_boss1", n=4):
    def game(win):
        return dict(steps=20, capped=False, alive=win, hp=32 if win else 0, used=0, left=2,
                    fight_steps=10, won=win if stage.startswith("act3") else None)
    arms = dict.fromkeys(report.ARMS, "0")
    arms.update(standard="1", proposal="1")
    return dict(case=dict(index=i, panel="first" if i%2 else "second", stage=stage),
                moves=arms, outcomes={"0":[game(True) for _ in range(n)], "1":[game(False) for _ in range(n)]})


class QualityTests(unittest.TestCase):
    def test_hash_sampling_cannot_observe_outcomes_or_use_two_positions_from_one_seed(self):
        rows = []
        for i in range(40):
            roots = [dict(fight=[2, 1, "Elite"], stage="other", digest=str(i)),
                     dict(fight=[2, 2, "Boss"], stage="other", digest="b"+str(i)),
                     dict(fight=[3, 3, "Boss"], stage="act3_boss1", digest="c"+str(i)),
                     dict(fight=[3, 4, "Boss"], stage="act3_boss2", digest="d"+str(i))]
            rows.append(dict(index=i, arms={"default": dict(roots=roots)}))
        selected = q.choose(rows, 5)
        for row in rows:
            arm = row["arms"]["default"]
            arm["win"] = False
            for root in arm["roots"]:
                root.update(baseline=1, choice=2, switch=True)
        self.assertEqual(selected, q.choose(rows[::-1], 5))
        self.assertEqual(len({case["index"] for case in selected}), 20)
        with self.assertRaises(ValueError):
            q.choose(rows, 11)

    def test_fresh_world_separation(self):
        root = SimpleNamespace(digest="a"*64)
        streams = study.worlds(root,study.v.Budget())
        self.assertEqual(len(streams["rng"]), 32)
        self.assertEqual(streams, study.worlds(root,study.v.Budget()))
        self.assertEqual(len({i for group in streams.values() for i in group}), 91)
        with patch.object(study.v, "world_seed", return_value=7), self.assertRaises(ValueError):
            study.worlds(root,study.v.Budget())

    def test_lock_does_not_reselect_on_verification(self):
        screen = dict(extra_turns=0, world_indices=[0,1], candidates=[0,1,2],
                      paired_deltas={"1":[.1,.2], "2":[.03,.04]})
        verification = dict(extra_turns=0, world_indices=[2,3,4,5], candidates=[0,1,2],
                            paired_deltas={"1":[-.1]*4, "2":[1.]*4})
        result = confirm([screen,verification], 0, .005)
        self.assertEqual((result["winner"], result["reason"]), (1, "reversed"))
        verification["world_indices"][0] = 0
        with self.assertRaises(ValueError):
            confirm([screen,verification], 0, .005)

    def test_forecast_does_not_know_the_holdout(self):
        streams = study.worlds(SimpleNamespace(digest="b"*64), study.v.Budget())
        self.assertFalse(set(streams["standard"]) & set(streams["holdout"]))
        self.assertEqual(study.margin([.02]*4), .02)
        self.assertAlmostEqual(study.margin([1.,0.,0.,0.]), 0.)
        with self.assertRaises(ValueError):
            study.margin([0.,float("nan")])

    def test_line_proof_required_for_second_action(self):
        with patch.object(study, "fingerprint", return_value="shown"):
            self.assertEqual(study.choice((0,3), 1, None, None, "shown"), 3)
            with self.assertRaises(ValueError):
                study.choice((0,3), 1, None, None, "changed")

    def test_world_integrity_and_censoring_bounds(self):
        rows = [make_row(i) for i in range(4)]
        self.assertEqual(report.checked_worlds(rows[0],4), 0)
        damaged = deepcopy(rows[0])
        damaged["outcomes"]["0"].pop()
        with self.assertRaises(ValueError):
            report.checked_worlds(damaged,4)
        damaged = deepcopy(rows[0])
        damaged["outcomes"]["1"][0]["won"] = True
        with self.assertRaises(ValueError):
            report.checked_worlds(damaged,4)
        item = rows[0]["outcomes"]["0"][0]
        item.update(won=None,capped=True)
        self.assertEqual(report.checked_worlds(rows[0],4), 1)
        w = report.stratified(rows,32)
        d = report.contrast(rows,"locked","standard","won",w)
        self.assertEqual(d["bounds_pp"], [93.75,100.])
        self.assertEqual(d["censored_pairs"],1)
        self.assertEqual(report.contrast(rows,"locked","sampled","won",w)["bounds_pp"],[0.,0.])

    def test_paired_resampling_counts_positions(self):
        rows = [make_row(i) for i in range(8)]
        rows[0]["outcomes"]["0"] = deepcopy(rows[0]["outcomes"]["1"])
        group = report.group(rows,draws=256)
        effect = group["arms"]["locked"]["vs_standard"]["won"]
        self.assertEqual(effect["better_roots"],7)
        self.assertEqual(effect["gained"],28)
        self.assertEqual(effect["estimate"][0],87.5)
        for row in rows:
            for arm in row["outcomes"].values():
                arm.extend(deepcopy(arm))
        repeated = report.group(rows,draws=256)["arms"]["locked"]["vs_standard"]["won"]
        self.assertEqual(effect["estimate"],repeated["estimate"])

    def test_potion_slice_follows_actual_standard_choice_after_reselection(self):
        row = make_row(1)
        row.update(standard_kind="use_potion", reselected=True,
                   audit=dict(kinds=["play_card", "play_card"],
                              verify=dict(screen=.3, gain=-.1)))
        row["moves"]["proposal"] = "2"
        row["outcomes"]["2"] = deepcopy(row["outcomes"]["0"])
        diagnostic = report.diagnose([row], "won")
        self.assertEqual(diagnostic["play_potion"]["effect"]["lost"], 4)
        self.assertEqual(diagnostic["passed_screen"]["effect"]["lost"], 0)
        self.assertEqual(diagnostic["different_finalist"]["n"], 1)
        self.assertEqual(diagnostic["standard_only"]["n"], 1)

    def test_boss1_clear_is_distinct_from_run_win(self):
        row = make_row(1)
        for game in row["outcomes"]["1"]:
            game.update(alive=True, hp=15)
        self.assertEqual(report.checked_worlds(row, 4), 0)
        effect = report.group([row], detail=True, draws=64)["arms"]["locked"]["vs_standard"]
        self.assertEqual(effect["alive"]["estimate"][0], 0.)
        self.assertEqual(effect["won"]["estimate"][0], 100.)
        self.assertEqual(effect["hp"]["estimate"][0], 17.)

    def test_private_artifact_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"case.z"
            q.atomic(path, dict(pin="A", obs={"z":2,"a":3}))
            self.assertEqual(list(q.read(path,"A")["obs"]), ["z","a"])
            with self.assertRaises(ValueError):
                q.read(path,"B")
            raw = path.read_bytes()
            path.write_bytes(bytes([raw[0]^1])+raw[1:])
            with self.assertRaises(ValueError):
                q.read(path,"A")

    def test_stop_on_reduced_headroom_or_change_of_pause(self):
        with tempfile.TemporaryDirectory() as t, patch.object(q,"LAB",Path(t)), patch.object(
                q,"LIMIT",float("inf")), patch.object(q.base,"PAUSE",Path(t)/"main_flag"), patch.object(
                q.base,"resources", return_value=[24.,15.,12.]) as free:
            q.base.PAUSE.write_bytes(b"active")
            q.guard(b"active")
            with self.assertRaises(q.Paused):
                q.guard(b"other")
            for res in ([23.55,9.,12.],[24.,7.1,8.],[24.,9.,7.]):
                free.return_value = res
                with self.assertRaises(q.Paused):
                    q.guard(b"active")
            free.return_value = [24.,8.,8.]
            (q.LAB/"STOP").touch()
            with self.assertRaises(q.Paused):
                q.guard(b"active")


if __name__ == "__main__":
    unittest.main()
