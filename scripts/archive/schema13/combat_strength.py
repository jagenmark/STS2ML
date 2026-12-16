"""RL-01 private strength pair. Requires a clean, owned pause and external restart owner."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import learning_pair as lp
from learning_pair import perf, practice, require
import policy_pilot as pilot

SECONDS, MATCH, FIRST = 3600, 384, 9643000
PANELS = {"time": 4096, "decisions": 1024}
STOP = b"RL-01 elapsed"


def plan(name, start):
    spec = lp.plan(name, "volume", True, start=start)
    spec["jobs"][1] = lp.plan(name, "selection", True, start=start)["jobs"][1]
    spec.update(phase="strength", updates=None, warmup=0, seconds=SECONDS, match=MATCH,
                first=FIRST, panels=PANELS, controller=perf.digest(Path(__file__)))
    spec["budget_gib"].update(hosts=2.6, reserve=10, copies_and_endpoints=1.5)
    spec["required_gib"] = sum(spec["budget_gib"].values())
    for job in spec["jobs"]:
        argv = job["argv"]
        for flag, value in [("--generations", start+2500), ("--checkpoint-every", start+MATCH),
                            ("--seconds", SECONDS+300)]:
            argv[argv.index(flag)+1] = str(value)
    return spec


class Clock:
    def __init__(self, spec):
        self.spec = spec
        self.seen = self.offset = 0
        self.chosen = {}
        self.stopped = False
        start = spec["start"]
        self.chain = [spec["inputs"]["pins"][f"v{i}.npz"] for i in (start-1, start)]

    def observe(self, folder):
        marker = folder/"STOP"
        require(marker.read_bytes() == STOP if self.stopped else not marker.exists(), "Foreign stop")
        if self.stopped:
            return
        train = folder/"train"
        for path in train.glob("metrics-*.jsonl"):
            with path.open("rb") as stream:
                stream.seek(self.offset)
                while (line := stream.readline()).endswith(b"\n"):
                    self.offset = stream.tell()
                    m = json.loads(line)
                    if not self.seen:
                        self.origin = m["dispatch"]
                    elapsed = m["learner_end"] - self.origin
                    require(m["version"] == self.spec["start"]+self.seen and
                            m["behavior_sha"] == self.chain[-2], "Invalid behavior chain")
                    self.chain.append(m["sha"])
                    self.seen += 1
                    if elapsed > SECONDS:
                        with marker.open("xb") as f:
                            f.write(STOP)
                        self.stopped = True
                        return
                    if self.seen == MATCH or elapsed >= SECONDS-60:
                        kind = "decisions" if self.seen == MATCH else "time"
                        source = train/f"v{m['version']+1}.npz"
                        dest = folder/f"{kind}.npz"
                        shutil.copyfile(source, dest)
                        require(perf.digest(dest) == m["sha"], "Snapshot mismatch")
                        self.chosen[kind] = dict(version=m["version"]+1, sha=m["sha"], seconds=elapsed)
                    if self.seen % 50 == 0:
                        print(folder.name, self.seen, elapsed, flush=True)

    def finish(self, folder, job):
        self.observe(folder)
        train = folder/"train"
        start = self.spec["start"]
        last = lp.rows(folder/"segments.jsonl")[-1]
        require(self.stopped and last["event"] == "end" and last["reason"] == "user"
                and not last["emergency"] and not last["returncode"], "Unclean segment")
        data = lp.rows(next(train.glob("metrics-*.jsonl")))
        require(last["end_generation"] == start+len(data) and self.chosen.keys() == PANELS.keys()
                and self.chosen["time"]["version"] == start+self.seen-1, "Invalid endpoints")
        lp.audit_metrics(data, job, True, start, len(data))
        audit = lp.read_arm(train, practice.Allocation(**job["allocation"]), start, len(data))
        perf.save(folder/"endpoints.json", dict(selected=self.chosen, audit=audit,
                                                resume=perf.boundary(train, start+len(data))))


def evaluation_code(spec):
    """Keep practice instrumentation confined to training workers."""
    lp.verify_sources(spec)
    root = Path(spec["root"])
    code = root / "eval-code"
    timed = "ppo_timed.py"
    raw = (practice.CODE / timed).read_text(encoding="utf-8")
    require(practice.instrument(raw).encode() == (root / "code" / timed).read_bytes(),
            "Cannot reproduce the frozen training actor")
    if not code.exists():
        shutil.copytree(root / "code", code)
        (code / timed).write_bytes(raw.encode())
    expected = dict(spec["sources"]["code"])
    expected[timed] = lp.reg07.sha(raw.encode())
    require(not perf.linked(code) and {p.name: perf.digest(p) for p in code.iterdir()} == expected,
            "Evaluation code changed")
    return code


def evaluate(spec):
    root = Path(spec["root"])
    code = evaluation_code(spec)
    pins = spec["inputs"]["pins"]
    env = {k:v for k,v in perf.environment({}).items() if not k.startswith("COMBAT_PRACTICE_")}
    env.update(PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PUBLIC_MODEL_SCHEMA="13",
               PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_FASTWIRE="1",
               PUBLIC_ACTOR_LANES="2", PUBLIC_ACT_LIST="seeded", PUBLIC_COMMIT_SMITH="1",
               PUBLIC_SCHEMA13_DLL=str(perf.DLL), PUBLIC_PATCH_RUNTIME=str(perf.HOST),
               DOTNET_TIEREDCOMPILATION="0")

    def guard():
        return (lp.paused(spec) and not (root/"STOP").exists()
                and shutil.disk_usage(root).free > 13.75*perf.GIB)

    def group(task):
        kind, arm, first = task
        folder = root/f"{kind}-{arm}-{first}"
        model = root/arm/f"{kind}.npz"
        sha = perf.read(root/arm/"endpoints.json")["selected"][kind]["sha"]
        require(guard() and perf.digest(model) == sha, "Evaluation preflight")
        cmd = [sys.executable, "-B", "-u", code/"decision_panel.py", folder, model, "--weights", "ema",
               "--runtime", perf.HOST, "--dll", perf.DLL, "--lanes", "2", "--first", str(first),
               "--seeds", "128", "--block", "16", "--modes", "sample", "--min-gib", "5.5"]
        with folder.with_suffix(".log").open("xb") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            while proc.poll() is None:
                time.sleep(3)
                if not guard() and folder.exists():
                    (folder/"STOP").touch()
        require(proc.returncode == 0 and guard(), "Evaluation stopped")
        path = folder/"manifest.json"
        cfg = perf.read(path)
        require(cfg["checkpoint_sha256"] == sha and cfg["policy_options"] == {"commit_smith":True}
                and cfg["actor_dll_sha256"] == pins[perf.DLL.name] and cfg["weights"] == "ema"
                and cfg["host_sha256"] == pins["Sts2Headless.dll"]
                and cfg["action_selection"] == {"sample":[1.,1.]}, "Panel mismatch")
        games = []
        for i in range(first, first+128, 16):
            block = perf.read(folder/f"sample-{i:07d}.json")
            require(block["manifest"] == perf.digest(path) and len(block["rows"]) == 16, "Block")
            games.extend(block["rows"])
        pilot.validate(games, dict(first=first, seeds=128))
        return arm, games

    lp.verify_sources(spec)
    for kind, count in PANELS.items():
        arms = ("control", "candidate")
        tasks = [(kind, a, i) for i in range(FIRST, FIRST+count, 128) for a in arms]
        data = {a:[] for a in arms}
        with ThreadPoolExecutor(6) as pool:
            for a, games in pool.map(group, tasks, buffersize=6):
                data[a].extend(games)
        for games in data.values():
            pilot.validate(games, dict(first=FIRST, seeds=count))
        result = pilot.paired_win_summary(*data.values())
        result["wins"] = {a:sum(g["win"] for g in data[a]) for a in arms}
        result["caps"] = {a:sum(g["status"]=="step_limit" for g in data[a]) for a in arms}
        perf.save(root/f"{kind}-result.json", result)
        print(kind, result, flush=True)
    lp.verify_sources(spec)
    require(lp.inputs(spec) == spec["inputs"], "Changed source")
