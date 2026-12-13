"""Small standard-library fixtures. Never start a subprocess, simulator or learner."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import perf04 as run
import perf04_protocol as rules
from perf04_probe import transform, verify_loaded


class LoadedStateTest(unittest.TestCase):
    def test_prefight_adam_counts_state_without_sizing_optimizer(self):
        torch = SimpleNamespace(is_tensor=lambda x: False, get_rng_state=lambda: 1,
                                cuda=SimpleNamespace(get_rng_state=lambda: 2))
        head = SimpleNamespace(state_dict=lambda: {"weight": 4})
        aux = SimpleNamespace(state={0: {}, 1: {}}, state_dict=lambda: {"step": 7})
        opt = SimpleNamespace(state={0: {}}, state_dict=lambda: {"step": 3},
                              prefight=head, prefight_adam=aux)
        net = SimpleNamespace(named_parameters=lambda: [("w", 3)])
        ema = SimpleNamespace(steps=48, shadow={"w": 5})
        saved = dict(adam=opt.state_dict(), prefight=head.state_dict(), prefight_adam=aux.state_dict(),
                     generation=1, decisions=24576, cpu=1, gpu=2)
        checkpoint = {"w": 3, "ema__w": 5}
        with patch.dict(sys.modules, torch=torch):
            receipt = verify_loaded(net, ema, opt, saved, checkpoint)
            self.assertEqual((receipt["adam"], receipt["prefight_adam"]), (1, 2))
            saved["prefight_adam"]["step"] = 8
            with self.assertRaises(ValueError):
                verify_loaded(net, ema, opt, saved, checkpoint)


V = rules.START


def pin(i):
    return sha256(str(i).encode()).hexdigest()


def stats(candidate, dll, pid):
    return dict(pid=pid, dll=dll, readers=["ResponsePipe" if candidate else "TextIOWrapper"] * 3,
                replay_sha=pin(pid), restores=1, menus={k: pin(k) for k in ("a", "p", "offsets")})


def actor_rows(dlls):
    return [dict(name=name, window=w, ordinal=w, differences={}, decisions=3072,
                 actors=[dict(actor=i, perf04=stats(name == "B", dlls[name], i),
                              hashes=[{k: pin(k) for k in rules.FIELDS} for _ in range(3)]) for i in range(8)])
            for name in "AB" for w in range(3)]


def update(v, t, candidate=False, dll="A", reference=False):
    row = dict(version=v, rollout_id=v, behavior_version=v-1, behavior_sha=pin(v-1),
               sha=pin(v+1), minibatch_order_sha256=pin(v), unique=24576,
               combat_decisions=20000, macro_decisions=4576, optimizer_steps=48,
               epochs=2, minibatch=1024, horizon=1024, gamma=1., gae_lambda=.95,
               ema_steps=48*(v+1), learning_rate=5e-5, shared_shards=7, shard_bytes=123,
               learner_fast_packed=True, learner_gather_plans=48 if candidate else 0,
               actor_panel_status=["reader"]*7+["publisher"] if candidate else ["private"]*8,
               segment_restore_resets=0, replay_save_capture_failures=0, replay_save_restore_failures=0,
               gradient_norm_max=1., policy_grad_norm=.3, value_grad_norm=.2, entropy=.45, loss_mean=.01,
               hl_gauss_loss=3., update_seconds=.6, learner_start=t, learner_end=t+.6, barrier=t-.1,
               dispatch=t-.5, prefight_rows=10, behavior_logp_max_error=.00013,
               vram_peak_reserved=1000, vram_peak_allocated=700,
               behavior_value_max_error=.00001, behavior_macro_value_max_error=.00004,
               perf04=[stats(candidate, dll, i) for i in range(8)])
    if candidate and (v+1) % rules.INTERVAL:
        row.update(next_prefetch_submitted=7, next_prefetch_ready=6, next_prefetch_deferred=1)
    if reference:
        row["clip_reference"] = dict(learner=v, actor=v-1, rows=24576, seconds=.1, minimum=.1,
                                     maximum=5., mean=.99, relative_ess=.97, outside=.03)
    return row


def sample(t=0):
    return dict(t=t, busy_cpu=6*t, tree_cpu=5*t, available=12, committed=20, private=8,
                commit=21, conflicts=[], disk=28, temp=.08, cpu=8, graphics=4)


def write_log(path, items):
    with path.open("a") as out:
        for item in items:
            print(json.dumps(item), file=out)


def publish(train, v):
    for i in (v-1, v):
        (train / f"v{i}.npz").write_bytes(str(i).encode())
    (train / f"opt-{v}.pt").write_bytes(b"fixture")
    protocol = dict(schema=13, commit_smith=True)
    (train / "protocol.json").write_text(json.dumps(protocol))
    weights = {role: dict(version=i, sha256=pin(i)) for role, i in (("current", v), ("previous", v-1))}
    run.save(train / f"boundary-{v}.json",
             dict(version=v, marks=[v], actors=[dict(lanes=[None, None])]*12, weights=weights,
                  protocol_snapshot=protocol, optimizer_sha256=pin("fixture")))


def fake_job(root, job, manifest, start, hashes, stream):
    for t in range(10):
        print(json.dumps(sample(t)), file=stream)
    tag, phase = job["tag"], job["phase"]
    folder = root / tag
    if phase == "gate":
        folder.mkdir()
        write_log(folder / "rollouts.jsonl", actor_rows(manifest["dlls"]))
        return 9.
    train = folder / "train"
    candidate = tag.startswith("B") or phase == "pilot"
    count = {"pilot": rules.SMOKE, "timed": 7 if candidate else 6, "resume": rules.RESUME}[phase]
    wall = 8. if candidate else 8.5
    dll = job["env"]["PUBLIC_SCHEMA13_DLL"]
    journal = [dict(event="supervisor", generation=start, inference="native", commit_smith=True,
                    target_unique_per_second=None, inference_library=dll, runtime=str(run.HOST),
                    checkpoint_every=run.INTERVAL, private_gib=16, available_gib=3, seconds=run.SECONDS,
                    target=V+run.CAP),
               dict(event="start", generation=start, segment=phase)]
    timed = phase == "timed"
    if timed:
        journal.append(dict(event="boundary_requested", reason="duration", seconds=run.SECONDS))
    journal.append(dict(event="end", segment=phase, reason="duration" if timed else None, seconds=wall-.1,
                        start_generation=start, end_generation=start+count, emergency=False, returncode=0))
    write_log(folder / "segments.jsonl", journal)
    run.save(train / f"perf04-loaded-{start}.json",
             dict(generation=start, decisions=start*run.BATCH, ema_steps=start*48, adam=42, prefight_adam=4, shadow=42))
    data = []
    for i in range(count):
        v = start + i
        row = update(v, 1 + i*(.9 if candidate else 1.), candidate, dll, manifest["objective"] == "learner")
        if phase == "pilot":
            row["perf04_gradient"] = dict(repeat=1e-6, gather=2e-6, exact_forward=True, elements=32)
        data.append(row)
        if (v+1) % run.INTERVAL == 0 or i == count-1:
            publish(train, v+1)
    write_log(train / f"metrics-{start}-{phase}.jsonl", data)
    write_log(train / f"episodes-{start}-{phase}.jsonl", [dict(status="terminal")])
    return wall


class Perf04(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dll = self.root.parent / "perf04_shared.dll"

    def test_pinned_pause_marker(self):
        marker = self.root / "STOP"
        with patch.object(run, "MAIN", self.root):
            marker.write_bytes(b"Manual pause requested at v21618 on 2026-12-12. Do not remove STOP or restart training without a new user decision.\r\n")
            run.pause()
            marker.write_bytes(b"Manual pause requested at v21619")
            with self.assertRaisesRegex(ValueError, "manual pause"):
                run.pause()

    def test_isolated_commands(self):
        for objective in ("actor", "learner"):
            with patch("subprocess.Popen", side_effect=AssertionError):
                plan = run.plan(self.root, objective, self.dll)
            self.assertFalse(list(self.root.iterdir()))
            self.assertEqual(len(plan["jobs"]), 10)
            jobs = [j for j in plan["jobs"] if j["phase"] == "timed"]
            self.assertEqual([j["tag"] for j in jobs], list(rules.ORDER))
            for job in jobs:
                self.assertIn("--continue", job["argv"])
                self.assertNotIn("--half-speed", job["argv"])
                self.assertTrue(Path(job["argv"][4]).is_relative_to(self.root))
                self.assertEqual(job["env"]["PUBLIC_SCHEMA13_DLL"], plan["dlls"][job["tag"][0]])
                self.assertEqual(set(job["env"]) & run.OPTIONS.keys(),
                                 set(run.OPTIONS) if job["tag"].startswith("B") else set())
            self.assertEqual(run.command(plan["jobs"][3], V+203)[-1], str(V+207))
            generated = plan["generated"]
            self.assertNotEqual(generated["code"]["ppo_learner.py"], generated["probe"]["ppo_learner.py"])
            self.assertEqual(generated["code"]["ppo_learner.py"] == run.digest(run.CODE / "ppo_learner.py"),
                             objective == "actor")
        with self.assertRaises(ValueError):
            transform("ppo_learner.py", b"unreviewed", "actor")
        with self.assertRaises(ValueError):
            run.plan(self.root, "actor", run.DLL)
        for name in ("..", "../train", "C:\\main", "STOP", ""):
            with self.assertRaises(ValueError):
                run.output(name)

    def test_no_inherited_switches(self):
        with patch.dict(os.environ, {"PUBLIC_COMMIT_SMITH_FROM": "1", "PUBLIC_EARLY_READ": "1",
                                     "SILENT_NIGHT_TARGET": "1", "PYTHONPATH": "foreign"}):
            self.assertFalse(any(k.startswith(run.SCRUB) for k in run.environment({})))

    def test_resource_guards(self):
        self.assertEqual(sum(rules.budget().values()), 22.625)
        rules.resources(sample(), initial=rules.budget())
        for key, value in (("disk", 22), ("commit", 20), ("available", 10), ("cpu", 26), ("graphics", 16)):
            with self.assertRaises(ValueError):
                rules.resources(dict(sample(), **{key: value}), initial=rules.budget())
        for key, value in (("disk", 12), ("temp", 2), ("private", 16), ("conflicts", [4]),
                           ("available", 2.9), ("commit", 4.9), ("private", float("nan"))):
            with self.assertRaises(ValueError):
                rules.resources(dict(sample(), **{key: value}))

    def test_receipt_failures(self):
        def chain(reference=False):
            return rules.Chain(V, {f"v{i}.npz": pin(i) for i in (V-1, V)}, False, "A",
                               "learner" if reference else "actor")
        chain().append(update(V, 1))
        for key, value in (("behavior_sha", pin(V)), ("replay_save_restore_failures", 1),
                           ("segment_restore_resets", 1), ("learner_gather_plans", 1), ("shared_shards", 9),
                           ("behavior_logp_max_error", .03), ("loss_mean", float("nan")), ("ema_steps", 0)):
            with self.assertRaises(ValueError):
                chain().append(dict(update(V, 1), **{key: value}))
        with self.assertRaises(ValueError):
            chain(True).append(update(V, 1))
        c = chain(True)
        with self.assertRaisesRegex(ValueError, "ESS"):
            for i in range(3):
                row = update(V+i, 1+i, reference=True)
                row["clip_reference"]["relative_ess"] = .73
                c.append(row)
        with self.assertRaises(ValueError):
            rules.check_gradient(dict(repeat=1.e-6, gather=3.1e-6, exact_forward=True, elements=1))
        with self.assertRaises(ValueError):
            run.episodes([{"status": "host_error"}])

    def test_incremental_and_stale_hash(self):
        path = self.root / "tail"
        path.write_bytes(b'{}\n{"test"')
        self.assertEqual(run.incremental(path, 0), ([{}], 3))
        with self.assertRaises(ValueError):
            run.rows(path)
        publish(self.root, V)
        run.boundary(self.root, V)
        (self.root / f"opt-{V}.pt").write_bytes(b"corrupted")
        with self.assertRaises(ValueError):
            run.boundary(self.root, V)

    def test_monitor_requests_only_private_stop(self):
        manifest = run.plan(self.root, "actor", self.dll)
        job = manifest["jobs"][2]
        self.assertEqual(job["tag"], "A1")
        (self.root / "A1").mkdir()
        main = self.root / "paused"
        main.mkdir()
        (main / "STOP").write_text("Manual pause requested")
        with (patch.object(run, "MAIN", main), patch.object(run, "sample", return_value=dict(sample(), temp=3)),
              patch("subprocess.CREATE_NEW_PROCESS_GROUP", 512, create=True),
              patch("subprocess.Popen") as popen, (self.root / "samples").open("x") as stream):
            popen.return_value.poll.return_value = None
            with self.assertRaisesRegex(ValueError, "Temporary"):
                run.monitor(self.root, job, manifest, V, manifest["expected"], stream)
            popen.return_value.wait.assert_called_once_with()
            popen.return_value.kill.assert_not_called()
        self.assertTrue((self.root / "A1/STOP").is_file())
        self.assertTrue((self.root / "STOP").is_file())
        self.assertEqual((main / "STOP").read_text(), "Manual pause requested")

    def test_actor_binding_and_load(self):
        dlls = {"A": "a", "B": "b"}
        records = actor_rows(dlls)
        rules.actor_gate(records, dlls)
        records[-1]["actors"][0]["perf04"]["menus"]["a"] = pin(-1)
        with self.assertRaises(ValueError):
            rules.actor_gate(records, dlls)
        blocks = {tag: dict(metrics=[update(V+i, i+1) for i in range(5)],
                            samples=[sample(i) for i in range(6)], wall=1900.) for tag in rules.ORDER}
        self.assertEqual(rules.crossover(blocks)["decision"], "retain_saved_settings")
        blocks["A2"]["metrics"][1]["minibatch_order_sha256"] = pin(-1)
        with self.assertRaises(ValueError):
            rules.crossover(blocks)

    def test_local_ordinary_gradient(self):
        m = run.quick_plan(self.root, "actor", self.dll, local_refresh=True, ordinary_gradient=True)
        for job in m["jobs"][1:]:
            self.assertNotIn("PUBLIC_SCHEMA13_GATHER_GRADIENT", job["env"])
            self.assertEqual(job["env"]["PUBLIC_CRITIC_REFRESH"], "local")
            self.assertEqual(job["env"]["PUBLIC_SCHEMA13_DIRECT_PIPE"], "1")
        probe = dict(exact_forward=True, elements=32, repeat=1e-6, ordinary=2e-6)
        rules.check_gradient(probe, ordinary=True)
        with self.assertRaises(ValueError):
            rules.check_gradient(dict(probe, ordinary=4e-6), ordinary=True)

    def test_quick_handoff(self):
        with self.assertRaises(ValueError):
            run.quick_plan(self.root, "learner", self.dll)
        manifest = run.quick_plan(self.root, "actor", self.dll)
        for job in manifest["jobs"][1:]:
            self.assertIn(str(self.root / "B0"), job["argv"])
            self.assertEqual(job["env"]["PUBLIC_SCHEMA13_DLL"], str(self.dll))
        self.reconstruct(manifest, quick=True)

    def test_complete_reconstruction_and_tamper(self):
        self.reconstruct(run.plan(self.root, "learner", self.dll))

    def reconstruct(self, manifest, quick=False):
        source = self.root / "fixture"
        source.mkdir()
        publish(source, V)
        manifest.update(snapshot={}, external={}, expected=run.boundary(source, V))
        fake = SimpleNamespace(copy_boundary=lambda _, dest, v: shutil.copytree(source, dest))
        with (patch.dict(sys.modules, ppo_long=fake), patch.object(run, "monitor", fake_job),
              patch.object(run, "inputs", return_value={}), patch.object(run, "preflight", return_value=sample()),
              patch.object(run, "INTERVAL", 2), patch.object(rules, "INTERVAL", 2),
              patch.object(run, "SECONDS", 7), patch.object(rules, "SECONDS", 7),
              patch("subprocess.Popen", side_effect=AssertionError)):
            result = run.process(self.root, manifest, live=True)
            if quick:
                self.assertEqual(result["decision"], "candidate_checks_passed")
                self.assertEqual(run.process(self.root, manifest), result)
                (self.root / "B0" / "train" / f"opt-{V+rules.SMOKE}.pt").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    run.process(self.root, manifest)
                return
            self.assertEqual(result["decision"], "request_separate_review")
            self.assertEqual(result["warm_intervals"], 4)
            self.assertEqual(result["blocks"]["A1"]["disk_shards"], 6)
            self.assertEqual(run.process(self.root, manifest), result)
            (self.root / "A1" / "train" / f"opt-{V+6}.pt").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                run.process(self.root, manifest)


if __name__ == "__main__":
    unittest.main()
