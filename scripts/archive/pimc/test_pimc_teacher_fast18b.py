"""Light fixture checks. The command 'check' also exercises the actual engine and actor."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pimc_teacher_fast18b as teacher


class IsolatedTeacherTests(unittest.TestCase):
    def test_environment_is_process_local_and_explicit(self):
        env = dict(PUBLIC_COMMIT_SMITH_FROM="19926", PUBLIC_DIRECT_SMITH="1", PUBLIC_SCHEMA13_DLL="training",
                   PUBLIC_SCHEMA13_ROW_REFS="0", STS2_PIMC_TURN_SNAPSHOT="1", SILENT_TEST="1")
        with patch.dict(os.environ, env), patch.object(sys, "path", sys.path.copy()), patch.object(
            sys, "dont_write_bytecode", False
        ):
            teacher.configure()
            for key in ("PUBLIC_COMMIT_SMITH_FROM", "PUBLIC_DIRECT_SMITH", "PUBLIC_SCHEMA13_DLL", "SILENT_TEST"):
                self.assertNotIn(key, os.environ)
            for key in ("COMMIT_SMITH", "PIMC_BODY_CACHE", "SCHEMA13_ROW_REFS", "SCHEMA13_DIRECT_PIPE",
                        "SCHEMA13_FASTWIRE"):
                self.assertEqual(os.environ["PUBLIC_" + key], "1")
            self.assertEqual(os.environ["STS2_PIMC_TURN_SNAPSHOT"], "0")
            self.assertEqual(Path(os.environ["PUBLIC_PATCH_RUNTIME"]), teacher.RUNTIME)

    def test_private_destination_and_reserve(self):
        for name in ("", ".", "../main", "x/y", r"x\y", "C:", "z" * 41):
            with self.assertRaises(ValueError):
                teacher.output_path(name)
        self.assertEqual(teacher.output_path("audit-1").parent, teacher.ART)
        with patch.object(teacher.shutil, "disk_usage", return_value=SimpleNamespace(free=23.35 * 2**30)):
            teacher.reserve(23)
            for floor in (9, 23.3, float("nan")):
                with self.assertRaises(ValueError):
                    teacher.reserve(floor)

    @unittest.skipUnless(os.name == "nt", "Windows host")
    def test_stage_copies_once_and_rejects_rewritten_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            runtime = Path(tmp) / "new"
            host = base / teacher.HOST
            host.parent.mkdir(parents=True)
            host.write_bytes(b"engine")
            actor = base / "search-panels1.dll"
            actor.write_bytes(b"actor")
            manifest = dict(files={teacher.HOST: teacher.digest(host)})
            src = base / "runtime.json"
            src.write_text(json.dumps(manifest), encoding="utf-8")
            manifest["teacher_profile"] = "fast18b-reuse-v1"
            manifest["files"][teacher.ACTOR] = teacher.digest(actor)
            payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
            with patch.multiple(teacher, BASE=base, LAB=base, RUNTIME=runtime, links=lambda: {},
                                BASE_SHA=teacher.digest(src), HOST_SHA=teacher.digest(host),
                                ACTOR_SHA=teacher.digest(actor), MANIFEST_SHA=hashlib.sha256(payload).hexdigest()):
                with redirect_stdout(io.StringIO()):
                    teacher.stage()
                with self.assertRaises(FileExistsError):
                    teacher.stage()
                staged = runtime / teacher.ACTOR
                self.assertFalse(staged.samefile(actor))
                staged.write_bytes(b"different actor")
                self.assertEqual(actor.read_bytes(), b"actor")
                with self.assertRaisesRegex(ValueError, "schema13_actor.dll"):
                    teacher.verify_runtime()
                manifest["files"][teacher.ACTOR] = teacher.digest(staged)
                (runtime / "runtime.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "runtime.json"):
                    teacher.verify_runtime()

    def test_complete_replay_includes_world_score_and_target(self):
        stats = {"winner": 3, "reason": "confirmed"}
        target = {"row": "A"}
        jobs = [(3, 42)]
        scores = [1.25]
        drive = lambda lanes, jobs: scores
        pimc = SimpleNamespace(drive=drive)

        def teach(*args, **kwargs):
            pimc.drive([], jobs)
            return stats, target

        search = SimpleNamespace(pimc=pimc, teach=teach)
        worker = SimpleNamespace(profile=SimpleNamespace(samples={"engine_ms": [0., 0.]}))
        value = json.dumps([stats, target, [(jobs, scores)]], sort_keys=True)
        proof = dict(digest=hashlib.sha256(value.encode()).hexdigest(), owner="G", request="Q",
                     action=3, gate="confirmed", jobs=1, steps=2)
        args = search, worker, {"digest": "Q"}, 1, "ema", proof
        with patch.dict(sys.modules, expert_stream=SimpleNamespace(owner_digest=lambda job: "G")):
            self.assertEqual(teacher.check_call(*args), (stats, target))
            for obj, key, wrong in ((scores, 0, 1.26), (jobs, 0, (3, 43)), (target, "row", "B"),
                                    (proof, "owner", "H"), (proof, "steps", 3)):
                old, obj[key] = obj[key], wrong
                with self.assertRaisesRegex(ValueError, "Teacher mismatch"):
                    teacher.check_call(*args)
                self.assertIs(pimc.drive, drive)
                obj[key] = old

    @unittest.skipUnless(teacher.REFERENCE.is_file(), "Local reference panel")
    def test_reference_agrees_between_four_variants_and_two_orders(self):
        refs = teacher.reference()
        self.assertEqual(len(refs), 96)
        self.assertEqual(sum(r["steps"] for r in refs.values()), 6104)
        self.assertEqual(sum(r["jobs"] for r in refs.values()), 642)
        self.assertEqual(sum(r["gate"] == "confirmed" for r in refs.values()), 10)


if __name__ == "__main__":
    unittest.main()
