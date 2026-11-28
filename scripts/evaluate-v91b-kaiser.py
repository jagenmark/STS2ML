"""Replay all 22 verified Kaiser openings with the pinned native witness."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, median, quantiles
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, thread_time_ns

from sts2rl.combat_search_v2 import draw_pimc
from sts2rl.deployed_controller import DeployedController
from sts2rl.native import NativeSession, canonical_json

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "v91b-enemies-clean-20261128"
HOST = ARTIFACTS / "a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
POLICY = ARTIFACTS / "v85-csv43dev-20261127/bundles/v85_pass_guard/policy.json"
MIRRORS = ("v83-kaiser-mirror-20261127", "v83b-kaiser-mirror-20261127")
ARMS = {
    "v85": {},
    "v91b_enemies": {"encounters_complete_v91": True, "combat_bugs_v91b": True},
}



def load_mirror(probe):
    # The archived v83 probe contains the native fixture and matching logic.
    # Keep its helper imports on this checkout's policy package.
    paths = (*sys.path, str(probe.resolve()), str(ROOT / "docs/combat-search-v2/probes"))
    sys.path[:] = paths
    import v83_kaiser_human_mirror

    # Its helper imports add the archived checkout to sys.path. Spawned replay
    # workers inherit sys.path, so restore the active policy's import priority.
    sys.path[:] = paths
    v83_kaiser_human_mirror.ROOT = ROOT
    return v83_kaiser_human_mirror


class TimedController:
    def __init__(self, options):
        self.deployed = DeployedController.from_bundle(POLICY)
        mode = self.deployed.combat_v2
        if mode.config.pimc_samples != 6 or draw_pimc._MINI_CHILDREN != 40:
            raise ValueError("The mirror requires the frozen PIMC budget")
        mode.config = replace(mode.config, **options)
        self.commands = sha256()
        self.wall_ns = []
        self.cpu_ns = []

    def choose(self, state, game):
        wall, cpu = perf_counter_ns(), thread_time_ns()
        action = self.deployed.choose(state, game)
        self.cpu_ns.append(thread_time_ns() - cpu)
        self.wall_ns.append(perf_counter_ns() - wall)
        self.commands.update(canonical_json(action.command()) + b"\n")
        return action

    def observe(self, before, action, after):
        self.deployed.observe(before, action, after)


def replay(probe, raw, run, receipt, witness_assembly, arms_config=ARMS, *, controller_factory=None):
    mirror = load_mirror(probe)
    events = mirror.json_lines(raw / f"{run}.jsonl.gz")
    config = mirror.fixture_config(events, receipt["start"])
    _, opening, moves = mirror.combat_chunks(events, receipt["start"])
    with TemporaryDirectory(prefix=f"v91b-kaiser-{run}-") as tmp:
        folder = Path(tmp)
        fixture = folder / "fixture.json"
        mirror.write_json(fixture, config)

        @contextmanager
        def session(arm):
            witness = folder / f"{arm}-witness.jsonl"
            with mirror.native_instrumentation(witness_assembly, fixture, witness):
                game = NativeSession(ROOT, folder / arm, host_path=HOST, act_list="seeded")
            try:
                yield game, witness
            finally:
                game.close()

        with session("human") as (game, witness):
            initial = game.reset(events[0]["seed"])
            mirror.opening_match(initial, events, receipt["start"], opening, full=True)
            root = mirror.setup_witness(witness, config, initial, events, receipt["start"], opening)
            mirror.expect(sha256(json.dumps(root, sort_keys=True).encode()).hexdigest(),
                          receipt["opening_hidden_digest"], "opening_hidden_digest")
            fork = game.fork()
            mirror.expect(fork.expected_digest, receipt["opening_digest"], "opening_public_digest")
            human = mirror.fight(game, witness, initial, moves=moves)
            for key in ("won", "exit_hp", "gross_hp_lost", "kills"):
                mirror.expect(human[key], receipt["human"][key], f"verified_human_{key}")

        arms = {}
        # Rotate arm order across fights to distribute timer warm-up effects.
        names = tuple(arms_config)
        rotation = int(run[-2:], 16) % len(names)
        for arm in names[rotation:] + names[:rotation]:
            with session(arm) as (game, witness):
                state = game.restore(fork)
                mirror.expect(mirror.setup_witness(witness, config, state, events, receipt["start"], opening),
                              root, "fork_native_witness")
                controller = (controller_factory(run, arm, arms_config) if controller_factory is not None
                              else TimedController(arms_config[arm]))
                fight = mirror.fight(game, witness, state, controller=controller)
                arms[arm] = {"won": fight["won"], "exit_hp": fight["exit_hp"],
                             "commands_sha256": controller.commands.hexdigest(),
                             "wall_ns": controller.wall_ns, "cpu_ns": controller.cpu_ns}
                if controller_factory is not None:
                    arms[arm].update(controller.details())
        return {"run": run, "source": receipt["source"], "opening_digest": fork.expected_digest,
                "opening_hidden_digest": receipt["opening_hidden_digest"], "arms": arms,
                "human": {k: human[k] for k in ("won", "exit_hp", "gross_hp_lost")}}


def summarize(rows, arms=ARMS):
    result = {"fights": len(rows), "arms": {}}
    archive = ARTIFACTS / "v86-draw-engine-diag-20261127/kaiser_fights.jsonl"
    with archive.open(encoding="utf-8") as stream:
        archived_v85 = {r["run"]: r["arms"]["v85"] for r in map(json.loads, stream)}
    result["v85_archive_differences"] = [
        {"run": row["run"], "field": field} for row in rows for field in ("won", "exit_hp", "commands_sha256")
        if row["arms"]["v85"][field] != archived_v85[row["run"]][field]
    ]
    for arm in arms:
        mutual = [(r["arms"][arm]["exit_hp"], r["arms"]["v85"]["exit_hp"]) for r in rows
                  if r["arms"][arm]["won"] and r["arms"]["v85"]["won"]]
        wall = [ns / 1e6 for r in rows for ns in r["arms"][arm]["wall_ns"]]
        cpu = [ns / 1e6 for r in rows for ns in r["arms"][arm]["cpu_ns"]]
        result["arms"][arm] = {
            "clears": sum(r["arms"][arm]["won"] for r in rows), "mutual_clears": len(mutual),
            "mutual_exit_hp": mean(a for a, _ in mutual) if mutual else None,
            "mutual_v85_exit_hp": mean(b for _, b in mutual) if mutual else None,
            "decisions": len(wall), "median_ms": median(wall), "p95_ms": quantiles(wall, n=20)[-1],
            "median_cpu_ms": median(cpu), "p95_cpu_ms": quantiles(cpu, n=20)[-1],
            "lost_v85_clears": [r["run"] for r in rows if r["arms"]["v85"]["won"] and not r["arms"][arm]["won"]],
            "gained_clears": [r["run"] for r in rows if not r["arms"]["v85"]["won"] and r["arms"][arm]["won"]],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run", action="append")
    parser.add_argument("--enemies-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    mirror = load_mirror(args.probe_dir)
    receipts = {r["run"]: {**r, "source": source} for source in MIRRORS
                for r in mirror.json_lines(ARTIFACTS / source / "fights.jsonl") if r["human_verified"]}
    mirror.expect((len(receipts), sum(r["human"]["won"] for r in receipts.values())), (22, 20), "verified_mirror_panel")
    mirror.expect(sha256(HOST.read_bytes()).hexdigest(), "7408d040c28416331279a84e299b52ff35086d80b4cb9711aefd0f91168d8f20",
                  "native_host_digest")
    mirror.expect(sha256(POLICY.read_bytes()).hexdigest(), "f370ff54e4db474532425d43424d5f04b8d75696b4564c41b9a6f74bd2236aa7",
                  "v85_policy_digest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / ("kaiser-pilot.jsonl" if args.run else "kaiser-fights.jsonl")
    rows = {r["run"]: r for r in mirror.json_lines(path)} if path.exists() else {}
    with TemporaryDirectory(prefix="v91b-kaiser-witness-") as tmp:
        witness = mirror.build_witness(Path(tmp))
        with ProcessPoolExecutor(args.workers) as pool, path.open("a", encoding="utf-8") as stream:
            jobs = [pool.submit(replay, args.probe_dir, args.raw, run, receipts[run], witness, ARMS)
                    for run in sorted(args.run or receipts) if run not in rows]
            for job in as_completed(jobs):
                row = job.result()
                rows[row["run"]] = row
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                stream.flush()
                print(f"Kaiser {len(rows)} · {row['run']}", flush=True)
    summary = summarize(list(rows.values()), ARMS)
    if not args.run:
        (OUTPUT / "kaiser-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
