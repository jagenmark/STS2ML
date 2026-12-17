"""Read staged Schema 14 EMA exports and recommend a mix for human review."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

PPO = Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"
sys.path.insert(0, str(PPO))
import schema14_ema_archive as archive
import schema14_gap as gap
sys.path.pop(0)

CURRENT = {k: v / gap.TOTAL for k, v in gap.SHARES.items()}
RULES = dict(high=.5, low=.1, trainable=.2, step=.05)
NAMES = {enemy.replace("_", " ").title(): enemy for enemy in gap.ELITES.values()}
NAMES.update({"Aeonglass": "MONSTER.AEONGLASS",
              "Test Subject": "MONSTER.TEST_SUBJECT",
              "Queen with Torch Head Amalgam": "MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM",
              "Crusher and Rocket": "MONSTER.CRUSHER|MONSTER.ROCKET"})


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        out.write(encode(value) + "\n")
    os.replace(out.name, path)


def on_ac(root=Path("/sys/class/power_supply")):
    for online in root.glob("*/online"):
        try:
            if online.read_text().strip() == "1":
                return True
        except OSError:
            continue
    return False


def safe(path):
    resolved = Path(path).expanduser().resolve()
    if "artifacts" in {p.lower() for p in resolved.parts}:
        raise ValueError("Use a separate staging directory outside artifacts")
    return resolved


def remote(spec):
    if not re.fullmatch(r"[\w][\w.@-]*:(?:[A-Za-z]:)?[\w./-]+", spec):
        raise ValueError("Expected SSH alias:path without spaces")
    if set(spec.lower().split(":", 1)[1].split("/")) & {"artifacts", ".."}:
        raise ValueError("Unsafe staging path")
    return spec.rstrip("/")


def scp(src, dest):
    subprocess.run(["scp", "-B", "--", str(src), str(dest)], check=True, timeout=300)


class Source:
    def __init__(self, spec):
        self.ssh = ":" in spec and not Path(spec).drive
        self.root = remote(spec) if self.ssh else safe(spec)

    def latest(self):
        if self.ssh:
            host, folder = self.root.split(":", 1)
            listing = subprocess.run(["sftp", "-b", "-", host], check=True, text=True,
                                     input=f"ls -1 {folder}/ema-archive/\n",
                                     stdout=subprocess.PIPE, timeout=60).stdout.splitlines()
        else:
            listing = (self.root / "ema-archive").glob("v*.json")
        versions = (int(m[1]) for p in listing if (m := re.fullmatch(r"v([1-9]\d*)\.json", Path(p).name)))
        return max(versions, default=None)

    def fetch(self, name, dest):
        if self.ssh:
            scp(f"{self.root}/{name}", dest)
        else:
            shutil.copyfile(safe(self.root / name), dest)


def runner(exe, request):
    command = [sys.executable, exe] if exe.endswith(".py") else [exe]
    result = subprocess.run(command, input=encode(request), text=True, capture_output=True,
                            timeout=1800, check=True, env=dict(os.environ, OMP_NUM_THREADS="1",
                                                            CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES=""))
    return json.loads(result.stdout)


def measure(rows, track, model, run, cache, cache_path, power, k):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        start = row["start"]
        key = digest(start)
        name = row["encounter"]
        index, floor = row["index"], row["act_floor"]
        if (not isinstance(start, dict) or not start or not isinstance(name, str) or not name.strip()
                or key in seen or any(type(n) is not int or n < 0 for n in (index, floor))):
            raise ValueError("Invalid or duplicate opening")
        seen.add(key)
        if track == "fresh":
            if type(row["greedy_alive"]) is not bool:
                raise ValueError("Require original greedy outcome")
            if row["greedy_alive"]:
                continue

        def attempt(method, number=0):
            if not power():
                raise InterruptedError("AC disconnected")
            request = dict(method=method, start=start, opening_sha256=key)
            if method != "solver":
                request.update(model)
            if number:
                request["rng"] = [16080, index, number, floor]
            result = run(request)
            if (result.get("verified") is not True or result.get("opening_sha256") != key
                    or type(result.get("alive")) is not bool
                    or (method != "solver" and result.get("ema_sha256") != model["ema_sha256"])):
                raise ValueError("Unverified replay")
            return result["alive"]

        greedy = attempt("greedy")
        if track == "fresh" and greedy:
            raise ValueError("Fresh loss failed greedy replay")
        if track == "anchor":
            if key not in cache:
                cache[key] = attempt("solver")
                save(cache_path, dict(results=cache, sha256=digest(cache)))
            solver = cache[key]
            if type(solver) is not bool:
                raise ValueError("Invalid solver cache")
        else:
            solver = attempt("solver")
        samples = [attempt("sampled", i) for i in range(1, k + 1)]
        groups[NAMES.get(name, name)].append((greedy, any(samples), solver))
    return groups


def summarize(groups, previous=None):
    table = {}
    for name, outcomes in sorted(groups.items()):
        wins = [sum(x) for x in zip(*outcomes)]
        n = len(outcomes)
        g, b, s = (x / n for x in wins)
        old = (previous or {}).get(name)
        progress = g - old["greedy"] if old else None
        train, solver, macro = (wins[1] - wins[0]) / n, (wins[2] - wins[0]) / n, (n - wins[2]) / n
        streak = (old["streak"] + 1 if old and progress <= 0 and solver >= RULES["high"]
                  and train <= RULES["low"] else 0)
        flags = []
        if train >= RULES["trainable"]:
            flags.append("trainable_micro")
        if streak >= 2:
            flags.append("suspected_perfect_info_ceiling")
        if macro >= RULES["high"]:
            flags.append("macro_bottleneck")
        table[name] = dict(n=len(outcomes), greedy=g, best_of_k=b, solver=s, trainable_gap=train,
                           solver_gap=solver, macro_gap=macro, learning_progress=progress,
                           streak=streak, flags=flags)
    return table


def propose(anchor, fresh):
    # Equal votes per encounter and track. Preserve human and exploration shares.
    weights = CURRENT.copy()
    votes = defaultdict(int)
    for table in (anchor, fresh):
        for name, row in table.items():
            bucket = ("elite" if name in gap.ELITES.values() else
                      "target" if name in gap.TARGET | gap.REPLAY else None)
            if bucket:
                flags = row["flags"]
                if "macro_bottleneck" in flags or "suspected_perfect_info_ceiling" in flags:
                    votes[bucket] -= 1
                elif "trainable_micro" in flags and name not in gap.REPLAY - gap.TARGET:
                    votes[bucket] += 1
    for bucket, vote in votes.items():
        if vote:
            change = RULES["step"] if vote > 0 else -RULES["step"]
            weights[bucket] = round(weights[bucket] + change, 6)
            weights["seed"] = round(weights["seed"] - change, 6)
    return weights


def summary(report):
    lines = [f"v{report['version']}  REVIEW ONLY  sampled k={report['k']}",
             "Shares  " + "  ".join(f"{key} {v:.0%}->{report['proposed'][key]:.0%}"
                                    for key, v in report["current"].items()),
             "track encounter n greedy best solver train_gap solver_gap macro_gap progress flags"]
    for track in ("anchor", "fresh"):
        for name, row in report[track].items():
            values = " ".join("-" if row[key] is None else f"{row[key]:.2f}" for key in
                              ("greedy", "best_of_k", "solver", "trainable_gap", "solver_gap",
                               "macro_gap", "learning_progress"))
            lines.append(f"{track} {name} {row['n']} {values} {','.join(row['flags'])}")
    lines.append("Fresh is conditioned on greedy losses. Solver failure does not prove impossibility.")
    return "\n".join(lines)


def cycle(args, source, run, power=on_ac, push=scp):
    if not args.ignore_ac and not power():
        return "Skipped on battery or unknown AC status"
    root = safe(args.state)
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with lock(root, args.dry_run):
        state_path = root / "state.json"
        state = read(state_path) if state_path.exists() else {}
        last = state.get("version")

        def upload():
            if args.push_to and state.get("pending"):
                path = root / f"recommendation-v{state['version']}.json"
                if archive._digest(path) != state["pending"]:
                    raise ValueError("Changed pending report")
                push(path, remote(args.push_to) + "/" + path.name)
                state.pop("pending")
                save(state_path, state)

        if not args.dry_run:
            upload()
        version = source.latest()
        if version is None:
            return "Skipped, no published EMA sidecars"
        if last is not None and version - last < args.min_delta:
            return f"Skipped v{version}, last v{last}, minimum delta {args.min_delta}"
        if args.dry_run:
            return f"Dry run v{version} eligible, anchor + fresh, k={args.k}, no evaluation or writes"
        anchor = read(safe(args.anchor))
        if not isinstance(anchor, list) or not anchor:
            raise ValueError("Empty anchor")
        identity = dict(anchor_sha256=digest(anchor), k=args.k, runner_sha256=archive._digest(safe(args.runner)),
                        rules=RULES, mix=gap.VERSION, gap_sha256=archive._digest(PPO / "schema14_gap.py"))
        if state and identity != state["identity"]:
            raise ValueError("Panel or protocol changed. Use a separate state directory")
        cache_path = root / f"solver-{identity['runner_sha256']}.json"
        cache = {}
        if cache_path.exists():
            saved = read(cache_path)
            cache = saved["results"]
            if digest(cache) != saved["sha256"]:
                raise ValueError("Invalid cache checksum")
        with tempfile.TemporaryDirectory(dir=root) as work:
            weights = Path(work) / f"v{version}.pt"
            side = weights.with_suffix(".json")
            panel = Path(work) / "fresh.json"
            source.fetch("ema-archive/" + side.name, side)
            meta = archive._metadata(weights)
            source.fetch(f"openings/v{version}-greedy.json", panel)
            fresh = read(panel)
            if (fresh["checkpoint"] != weights.stem or fresh["ema_sha256"] != meta["sha256"]
                    or fresh["policy"] != "greedy" or not isinstance(fresh["openings"], list)):
                raise ValueError("Wrong fresh panel")
            source.fetch("ema-archive/" + weights.name, weights)
            archive._verify(weights, meta)
            model = dict(ema=str(weights), ema_sha256=meta["sha256"])

            def evaluate(rows, track):
                return measure(rows, track, model, run, cache, cache_path,
                               lambda: args.ignore_ac or power(), args.k)

            a = summarize(evaluate(anchor, "anchor"), state.get("anchor"))
            b = summarize(evaluate(fresh["openings"], "fresh"))
            report = dict(review_only=True, version=version, previous_version=last, **identity,
                          ema_sha256=meta["sha256"], fresh_sha256=digest(fresh), cache_sha256=digest(cache),
                          script_sha256=archive._digest(Path(__file__)), current=CURRENT,
                          proposed=propose(a, b), anchor=a, fresh=b,
                          skipped_wins=len(fresh["openings"]) - sum(r["n"] for r in b.values()))
        path = root / f"recommendation-v{version}.json"
        save(path, report)
        state = dict(version=version, identity=identity, anchor=a)
        if args.push_to:
            state["pending"] = archive._digest(path)
        save(state_path, state)
        print(summary(report), flush=True)
        upload()
        return str(path)


@contextmanager
def lock(root, dry):
    if dry or sys.platform != "linux":
        yield
        return
    import fcntl
    with (root / "loop.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def units():
    return f"""# omarchy-curriculum.service
[Unit]
Description=Measure staged EMA combat openings
ConditionACPower=true

[Service]
Type=oneshot
Nice=15
UMask=0077
ExecStart="{sys.executable}" "{Path(__file__).resolve()}" @%h/.config/omarchy-curriculum.args

# omarchy-curriculum.timer
[Unit]
Description=Check EMA cadence every four hours

[Timer]
OnCalendar=*-*-* 00/4:00:00
Persistent=true

[Install]
WantedBy=timers.target"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--source", help="Local staging root or SSH alias:path")
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--state", type=Path, default=Path.home() / ".local/state/omarchy-curriculum")
    parser.add_argument("--push-to", help="SSH alias:review-directory")
    parser.add_argument("--min-delta", type=int, default=2000)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--ignore-ac", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-systemd", action="store_true")
    args = parser.parse_args()
    if args.print_systemd:
        print(units())
        return
    if not args.source or (not args.dry_run and not (args.runner and args.anchor)):
        parser.error("Provide --source and, for evaluation, --runner and --anchor")
    if min(args.k, args.min_delta) < 1:
        parser.error("Require positive k and min-delta")
    try:
        print(cycle(args, Source(args.source), lambda req: runner(str(safe(args.runner)), req)))
    except InterruptedError as exc:
        print(f"Paused: {exc}")


if __name__ == "__main__":
    main()
