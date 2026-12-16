"""Single-core synthetic checks. Does not import the runtime or read private data."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pimc_scaling as s


def receipt():
    key = dict(digest="abc", j=1, mode="pilot", pin="def")
    arms = {}
    for i, name in enumerate(s.ARMS):
        n = int(i >= 2)
        arms[name] = dict(alive=True, hp=i+1, left=1, used=0, trace=[["abc", 0, i]],
                          decisions=[[0, "proof"]] if n else [], searches=n, skipped=0, sims=n,
                          sim_steps=n, cpu=.1, seconds=.2, search_ms=n)
    return dict(key=key, arms=arms)


class Pilot(unittest.TestCase):
    def test_select(self):
        rows = [dict(case=dict(index=i, digest=str(i), stage=stage), moves={"sampled": "0"},
                     outcomes={"0": [dict(alive=j < hits) for j in range(32)]})
                for k, stage in enumerate(s.q.STAGES) for hits in [0, 7, 12, 14, 25, 30]
                for i in [k*32+hits]]
        selected = s.select(rows)
        self.assertEqual(len(selected), 16)
        self.assertEqual({c["screen"] for c in selected}, {7, 12, 14, 25})
        self.assertEqual(tuple(c["stage"] for c in selected[:4]), s.q.STAGES)
        rows[1]["case"]["index"] = rows[2]["case"]["index"]
        with self.assertRaises(ValueError):
            s.select(rows)

    def test_streams(self):
        seed = lambda *x: hashlib.sha256(repr(x).encode()).hexdigest()
        a, b = [s.streams(seed, "abc", mode) for mode in ("calibrate", "pilot")]
        self.assertTrue(set(a["entry"]).isdisjoint(b["entry"]))
        with self.assertRaises(ValueError):
            s.streams(lambda *x: 1, "abc", "pilot")

    def test_budget(self):
        @dataclass
        class Budget:
            halving_schedule: tuple = ((4, 2), (2, 4))
            extra_worlds: int = 4
            close_gap: float = .02
        self.assertEqual(s.scaled(Budget(), 16), Budget(((4, 32), (2, 64)), 64))
        self.assertEqual(s.scaled(Budget(), 1), Budget())

    def test_past(self):
        src = (s.host.ANCHOR + ' JsonElement.DeepEquals sim.PimcSampleWorld('
               'cmd.GetProperty("world_seed").GetUInt64(), root.Checkpoint);')
        changed = s.host.patch(src)
        self.assertLess(changed.index("past.GetProperty"), changed.index("JsonElement.DeepEquals"))
        self.assertLess(changed.index("DispatchCommand"), changed.index("world_seed"))
        with self.assertRaises(ValueError):
            s.host.patch(src.replace("world_seed", "other"))

    def test_resume(self):
        r = receipt()
        with TemporaryDirectory() as d:
            f = Path(d)/"one.json"
            f.with_suffix(".partial").write_bytes(b"interrupted")
            s.publish(f, r)
            s.validate(s.read(f), r["key"])
            with self.assertRaises(ValueError):
                s.publish(f, r)
            with self.assertRaises(ValueError):
                s.validate(r, dict(r["key"], j=2))
            f.write_bytes(f.read_bytes().replace(b"proof", b"wrong"))
            with self.assertRaises(ValueError):
                s.read(f)

    def test_prefix(self):
        for mutation in (dict(trace=[["abc", 1, 2]]), dict(trace=[["abc", 0, 0]]),
                         dict(decisions=[]), dict(decisions=[[1, "x"]])):
            r = receipt()
            r["arms"]["4x"].update(mutation)
            with self.assertRaises(ValueError):
                s.validate(r, r["key"])

    def test_paired(self):
        rows = [(dict(index=i, stage=stage), receipt()) for i, stage in enumerate(s.q.STAGES)]
        rows[0][1]["arms"]["16x"].update(alive=False, hp=0)
        data = s.summary(rows, draws=40)["16x-sampled"]
        self.assertEqual(data["alive"]["delta"], -.25)
        self.assertEqual(data["hp"]["pairs"], 3)
        self.assertEqual(data["hp"]["ci"], [4, 4])
        rows.append(deepcopy(rows[-1]))
        rows[-1][1]["arms"]["16x"]["decisions"][0][1] = "leak"
        with self.assertRaises(ValueError):
            s.summary(rows, draws=40)
