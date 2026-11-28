"""Evaluate the v91b ablations on the fixed 512-lobby CSV41DEV cohort."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, quantiles
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from sts2rl.dev_evaluation import DevBaselineCache, _PrefixSession  # noqa: E402
from sts2rl.run_bundle import load_bundle  # noqa: E402
from sts2rl.run_policy import RunWeights  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
V91A = ARTIFACTS / "v91a-unmodeled-monsters-20261128"
OUTPUT = ARTIFACTS / "v91b-enemies-clean-20261128"
HOST = ARTIFACTS / "a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
POLICY = ARTIFACTS / "v85-csv43dev-20261127/bundles/v85_pass_guard/policy.json"
V85_ARCHIVE = ARTIFACTS / "v90-draft-shop-dev-20261128/receipts/v85"
COHORT = tuple((index, f"CSV41DEV_{mode.upper()}_{index:04d}", mode)
               for index in range(256) for mode in ("default", "seeded"))
ARMS = {
    "v85": {},
    "v91b_enemies": {"encounters_complete_v91": True, "combat_bugs_v91b": True},
}
ABLATION = "v91b_enemies_no_segment_adjustment"
PARITY = {"parity_v85": {}, "parity_v91a": {"encounters_complete_v91": True}}
TARGETS = {
    "Decimillipede": {"DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE", "DECIMILLIPEDE_SEGMENT_BACK"},
    "Entomancer": {"ENTOMANCER"},
    "Infested Prism": {"INFESTED_PRISM"},
    "Spiny Toad": {"SPINY_TOAD"},
    "Bowlbug + Slumbering Beetle": {"SLUMBERING_BEETLE"},
    "Ovicopter": {"OVICOPTER"},
    "Test Subject": {"TEST_SUBJECT"},
    "Kaiser": {"CRUSHER", "ROCKET"},
}
STATUSES = ("match", "mismatch", "unresolved")
RECEIPT_METADATA = {"seconds", "shared_native_steps", "target_fights", "target_audit", "parity_origin"}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


class Fights:
    def __init__(self):
        self.current = None
        self.rows = []

    def observe(self, public):
        view = public.get("combat_state", public)
        if public.get("in_combat") and public.get("decision") != "game_over":
            if self.current is None and view.get("enemies"):
                ctx = view["context"]
                names = {e["id"].split(".")[-1] for e in view["enemies"] if e["hp"] > 0}
                self.current = {"act": ctx["act"], "floor": ctx["floor"], "room": ctx["room_type"],
                                "entry_hp": view["player"]["hp"],
                                "encounters": [name for name, monsters in TARGETS.items() if names & monsters]}
        elif self.current is not None and "hp" in public.get("player", {}):
            died = public["decision"] == "game_over" and not public.get("victory")
            if self.current["encounters"]:
                self.rows.append({**self.current, "died": died, "exit_hp": 0 if died else public["player"]["hp"]})
            self.current = None


def init_worker(which, refresh, output):
    global cache, role, options, weights, arm, force_refresh, OUTPUT
    OUTPUT = output
    arm = which
    force_refresh = refresh
    if arm == ABLATION:
        from sts2rl.combat_search_v2 import value

        # Keep the native combat transitions and omit only the segment ceiling.
        value._segment_knockout_continuations = lambda state: ()
    frozen = read(V91A / "cache-identity.json")
    cache = DevBaselineCache(V91A / "baseline-cache", root=ROOT, host=HOST,
                             panel_kind="development", audit_protocol=frozen["audit_protocol"])
    for field in ("format", "host_sha256", "host_files_sha256", "game_files_sha256", "runtime"):
        if cache.execution[field] != frozen[field]:
            raise ValueError(f"Frozen baseline environment differs in {field}")
    if frozen["git_commit"] != "5312afd3aaf7ee35e8f49347386db60870634797":
        raise ValueError("Unexpected frozen v85 revision")
    # Reconstruct the old key. challenger() still checks the captured native
    # receipt, then restores the exact command prefix on a changed action.
    cache.execution = frozen
    role, settings = load_bundle(POLICY)
    weights = asdict(RunWeights.load(settings["weights"]))
    options = {**settings, "human_ml_draft_model": ROOT / "docs/combat-search-v2/models/human_ml_draft_v1.npz",
               "compact_combat_summary": True, "audit_compact": True}


def baseline_task(key, folder):
    index, seed, mode = key
    return (ROOT, HOST, folder, seed, index, role, weights, None,
            {**options, "seeded_acts": mode == "seeded"})


def cached_baseline(task):
    entry = cache._load(cache._key(task))
    if entry is None:
        raise FileNotFoundError(f"Missing cached v85 prefix for {task[3]}")
    return entry


def run_lobby(key):
    _, seed, _ = key
    path = OUTPUT / arm / f"{seed}.json"
    if not force_refresh and path.is_file() and read(path)["status"] == "complete":
        return "complete"
    if arm == "parity_v91a" and (verified := equivalent_v85(seed)) is not None:
        write(path, {**verified, "parity_origin": "v85_no_v91a_profile"})
        return "complete"
    fights = Fights()
    with TemporaryDirectory(dir=OUTPUT, prefix="episode-") as tmp:
        baseline = baseline_task(key, Path(tmp) / "baseline")
        if arm == "v85":
            entry = cached_baseline(baseline)
            row = entry["receipt"]
            archive = json.loads(gzip.decompress((V85_ARCHIVE / f"{seed}.json.gz").read_bytes()))
            for field in ("commands_sha256", "steps", "act", "floor", "a1_clear", "a2_clear",
                          "boss_fights", "late_fights", "win", "native"):
                if row[field] != archive[field]:
                    raise ValueError(f"Frozen v85 cache disagrees with archived {seed} on {field}")
            for frame in entry["frames"]:
                fights.observe(frame)
            row["seconds"] = archive["seconds"]
        else:
            step = _PrefixSession.step

            def collect(session, action):
                frame = step(session, action)
                fights.observe(frame)
                return frame

            task = (*baseline[:2], Path(tmp) / "candidate", *baseline[3:-1],
                    {**baseline[-1], "combat_search_v2_config": OUTPUT / f"{arm}.json"})
            with patch.object(_PrefixSession, "step", collect):
                row = cache.challenger(baseline, task)
    row["target_fights"] = fights.rows
    write(path, row)
    return row["status"]


def run_arm(arm, workers, cohort, *, refresh=()):
    _, options = load_bundle(POLICY)
    flags = ARMS["v91b_enemies"] if arm == ABLATION else (ARMS | PARITY)[arm]
    write(OUTPUT / f"{arm}.json", {**read(options["combat_search_v2_config"]), **flags})
    (OUTPUT / arm).mkdir(exist_ok=True)
    started = monotonic()
    failed = []
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(arm, bool(refresh), OUTPUT)) as pool:
        for i, (key, status) in enumerate(zip(cohort, pool.map(run_lobby, cohort), strict=True), 1):
            if status != "complete":
                failed.append(key[1])
                print(arm, key[1], status, flush=True)
            if i % 16 == 0 or i == len(cohort):
                print(f"{arm} {i}/{len(cohort)} in {monotonic() - started:.1f} s", flush=True)
    meta = {"workers": workers, "lobbies": len(cohort), "wall_seconds": monotonic() - started, "failures": failed}
    if refresh:
        meta["encounters"] = refresh
    write(OUTPUT / f"{arm}-{'refresh' if refresh else 'run'}.json", meta)
    return meta


def global_floor(row):
    return 17 * (row["act"] - 1) + row["floor"]


def milestones(rows):
    act3 = [[f for f in row["late_fights"] if f[0] == 3 and f[2] == "Boss"] for row in rows]
    return {"mean_floor": mean(map(global_floor, rows)), "a1": sum(r["a1_clear"] for r in rows),
            "a2b": sum(r["a2_clear"] for r in rows), "a3b1": sum(f[0][-1] for f in act3 if f),
            "a3b2": sum(f[1][-1] for f in act3 if len(f) >= 2), "wins": sum(r["win"] for r in rows)}


def paired(rows, arm, reference):
    import numpy as np

    differences = [global_floor(r[arm]) - global_floor(r[reference]) for r in rows]
    rng = np.random.default_rng(91)
    bootstrap = np.zeros(20_000)
    for mode in dict.fromkeys(r["act_list"] for r in rows):
        strata = [delta for r, delta in zip(rows, differences, strict=True) if r["act_list"] == mode]
        for i in range(0, len(bootstrap), 500):
            bootstrap[i:i+500] += rng.choice(strata, (500, len(strata))).sum(axis=1)
    return {"delta": mean(differences), "ci95": np.quantile(bootstrap / len(rows), [.025, .975]).tolist(),
            "wlt": [sum(d > 0 for d in differences), sum(d < 0 for d in differences), sum(d == 0 for d in differences)]}


def encounter_metrics(rows, name):
    fights = [f for row in rows for f in row["target_fights"] if name in f["encounters"]]
    return {"entries": len(fights), "deaths": sum(f["died"] for f in fights),
            "mean_hp_loss": mean(f["entry_hp"] - f["exit_hp"] for f in fights) if fights else None}


def behavioral(row):
    return {**{k: v for k, v in row.items() if k not in RECEIPT_METADATA},
            "mismatches": [{k: v for k, v in record.items() if k not in ("ns", "leaf_ns")}
                           for record in row["mismatches"]]}


def equivalent_v85(seed):
    replay = OUTPUT / "parity_v85" / f"{seed}.json"
    if not replay.is_file():
        return None
    base = read(V91A / "baseline" / replay.name)
    reference = read(V91A / "surprise-fix" / replay.name)
    if base["target_fights"] or reference["target_fights"]:
        return None
    # Projection enables v91a state only in its profile encounters. A replay
    # that never enters any of them can share the verified v85 command path.
    verified = read(replay)
    return verified if behavioral(verified) == behavioral(base) == behavioral(reference) else None


def clean_diagnostics(summary, rows):
    summary["panel_mismatches"] = {
        arm: [{"seed": r["seed"], "act": mismatch["act"], "formation": mismatch["formation"],
               "oracle": mismatch["oracle"], "floor": mismatch.get("difference", {}).get("floor"),
               "round": mismatch.get("difference", {}).get("round")}
              for r in rows for mismatch in r[arm]["mismatches"]]
        for arm in (*ARMS, "v91a")
    }
    summary["additional_panel_mismatches_vs_v85"] = [
        case for case in summary["panel_mismatches"]["v91b_enemies"] if case not in summary["panel_mismatches"]["v85"]
    ]
    if row := next((r["v91b_enemies"] for r in rows if r["seed"] == "CSV41DEV_DEFAULT_0022"), None):
        summary["frost_orb_0022"] = {"seed": row["seed"], "native": row["native"],
                                     "cached_steps": row["shared_native_steps"], "steps": row["steps"]}
    if (kaiser := summary.get("kaiser-summary")) and (path := OUTPUT / "kaiser-fights.jsonl").is_file():
        with path.open(encoding="utf-8") as stream:
            kaiser["commands_equal_to_v85"] = sum(
                r["arms"]["v85"]["commands_sha256"] == r["arms"]["v91b_enemies"]["commands_sha256"]
                for r in map(json.loads, stream)
            )
    if (path := OUTPUT / "native-transitions.jsonl").is_file():
        coverage = {}
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if "next_intents" not in row:
                    continue
                counts = coverage.setdefault(row["encounter"], Counter())
                counts[row["after"][0]] += 1
                for enemy in row["next_intents"]["predicted"]:
                    counts[enemy["enemy"]] += 1
        summary["native_intent_coverage"] = coverage
    if (path := OUTPUT / "leaf-board-scores.json").is_file():
        data = read(path)
        summary["leaf_board_scores"] = {k: v for k, v in data.items() if k != "samples"}
        summary["leaf_board_scores"]["largest_decrease_examples"] = {
            group: min(samples, key=lambda r: r["adjusted"] - r["raw"]) for group, samples in data["samples"].items()
        }
    if (meta := summary["executions"].get(ABLATION)) and len(rows) == len(COHORT):
        cohort = []
        for row in rows:
            path = OUTPUT / ABLATION / f"{row['seed']}.json"
            if path.is_file():
                ablated = read(path)
                if ablated["status"] == "complete":
                    cohort.append({**row, ABLATION: ablated})
        if len(cohort) != meta["lobbies"]:
            raise ValueError("Decimillipede ablation receipt count differs from its execution metadata")
        name = "Decimillipede"
        encounter_arms = ("v85", "v91b_enemies", ABLATION)
        shared = [r for r in cohort if all(any(name in f["encounters"] for f in r[arm]["target_fights"])
                                          for arm in encounter_arms)]
        summary["decimillipede_ablation"] = {
            "selection": "Lobbies where cached v85 entered Decimillipede",
            "lobbies": len(cohort), "shared_lobbies": len(shared),
            "encounters": {arm: encounter_metrics([r[arm] for r in cohort], name) for arm in encounter_arms},
            "shared_encounters": {arm: encounter_metrics([r[arm] for r in shared], name) for arm in encounter_arms},
            "floor_vs_adjustment": paired(cohort, ABLATION, "v91b_enemies"),
        }


def summarize(arms=ARMS):
    rows = []
    for index, seed, mode in COHORT:
        paths = {arm: OUTPUT / arm / f"{seed}.json" for arm in arms}
        paths["v91a"] = V91A / "surprise-fix" / f"{seed}.json"
        if not all(p.is_file() for p in paths.values()):
            continue
        receipts = {arm: read(path) for arm, path in paths.items()}
        if not all(r["status"] == "complete" for r in receipts.values()):
            continue
        if any((r["index"], r["seed"], r["act_list"]) != (index, seed, mode) for r in receipts.values()):
            raise ValueError(f"Cohort mismatch at {seed}")
        rows.append({"index": index, "seed": seed, "act_list": mode, **receipts})
    paired_path = OUTPUT / "paired_runs.jsonl"
    paired_pending = paired_path.with_suffix(f".{os.getpid()}.tmp")
    with paired_pending.open("w", encoding="utf-8") as stream:
        for r in rows:
            stream.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    paired_pending.replace(paired_path)
    source = ROOT / "src/sts2rl/combat_search_v2"
    frozen = read(V91A / "cache-identity.json")
    summary = {
        "panel": "CSV41DEV", "planned": len(COHORT), "complete_pairs": len(rows), "arms": {}, "parity": {},
        "design": {
            "v91a_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "v85_cache_commit": frozen["git_commit"], "host_sha256": frozen["host_sha256"],
            "game_sha256": frozen["game_sha256"], "policy_sha256": hashlib.sha256(POLICY.read_bytes()).hexdigest(),
            "active_combat_source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in sorted(source.glob("*.py"))},
            "arms": arms, "pimc_samples": 6, "mini_children": 40,
            "reference_v85_cache_capture": read(V91A / "baseline-run.json"),
            "reference_v91a": read(V91A / "surprise-fix-run.json"),
        },
    }
    summary["executions"] = {arm: read(path) for arm in (*arms, *PARITY, ABLATION)
                             if (path := OUTPUT / f"{arm}-run.json").is_file()}
    summary["refreshes"] = {arm: read(path) for arm in arms
                            if (path := OUTPUT / f"{arm}-refresh.json").is_file()}
    for name in ("native-summary", "kaiser-summary", "leaf-calibration", "verification",
                 "bowlbug-0022-audit"):
        if (path := OUTPUT / f"{name}.json").is_file():
            data = read(path)
            summary[name] = data
    if rows:
        for arm in (*arms, "v91a"):
            result = summary["arms"][arm] = {}
            for mode in ("overall", "default", "seeded"):
                pairs = [r for r in rows if mode == "overall" or r["act_list"] == mode]
                if not pairs:
                    continue
                sample = [p[arm] for p in pairs]
                native = Counter()
                for r in sample:
                    native.update(r["native"])
                result[mode] = {"lobbies": len(pairs), **milestones(sample),
                                "p95_episode_seconds": quantiles([r["seconds"] for r in sample], n=20)[-1]
                                if len(sample) >= 2 else sample[0]["seconds"],
                                "native": {s: native[s] for s in STATUSES},
                                "shared_native_steps": sum(r.get("shared_native_steps", 0) for r in sample),
                                "complete_cached_prefixes": sum(r.get("shared_native_steps") == r["steps"] for r in sample),
                                **{f"vs_{ref}": paired(pairs, arm, ref) for ref in ("v85", "v91a")}}
            if arm in arms:
                result["encounters"] = {name: encounter_metrics([r[arm] for r in rows], name) for name in TARGETS}
    for arm, reference in (("parity_v85", "v85"), ("parity_v91a", "v91a")):
        count = reused = 0
        differences = []
        for _, seed, _ in COHORT:
            path = OUTPUT / arm / f"{seed}.json"
            if not path.is_file() or read(path)["status"] != "complete":
                continue
            count += 1
            ref = V91A / ("baseline" if reference == "v85" else "surprise-fix") / f"{seed}.json"
            actual_row = read(path)
            reused += actual_row.get("parity_origin") == "v85_no_v91a_profile"
            actual, expected = behavioral(actual_row), behavioral(read(ref))
            fields = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
            if fields:
                differences.append({"seed": seed, "fields": fields})
        summary["parity"][reference] = {"checked": count, "replayed": count - reused, "reused": reused,
                                        "differences": differences}
    if arms == ARMS:
        clean_diagnostics(summary, rows)
    write(OUTPUT / "summary.json", summary)
    write_report(summary)


def write_report(summary):
    def comparison(result):
        a, b = result["ci95"]
        return f"{result['delta']:+.4f} [{a:+.4f}, {b:+.4f}] · {'/'.join(map(str, result['wlt']))}"

    lines = ["# v91b enemies cleanup", "", f"Paired CSV41DEV coverage is **{summary['complete_pairs']}/512** lobbies."]
    lines += ["", "`v91b_enemies` enables `encounters_complete_v91` and `combat_bugs_v91b`. "
              "CSV41DEV uses the fixed 256 default and 256 seeded lobbies."]
    lines += ["", "## CSV41DEV", "",
             "Global floor is the local floor plus 17 for each prior act. Paired floor intervals use 20,000 bootstrap resamples within default and seeded lobbies. W/L/T counts compare each arm to the named reference. v85 uses archived episode times and cached native prefixes. Its wall time measures cache loading and verification. The v91a reference uses the archived Surprise-adjusted policy. Native counts include qualified oracle comparisons.", "",
             "| Arm | Lobbies | Mean floor | Δ vs v85 [95% CI] · W/L/T | Δ vs v91a [95% CI] · W/L/T | A1 | A2B | A3B1 | A3B2 | Wins | Wall s | p95 episode s | Audit M/X/U |",
             "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm, groups in summary["arms"].items():
        for mode in ("overall", "default", "seeded"):
            if (r := groups.get(mode)) is None:
                continue
            execution = summary["executions"].get(arm, {})
            elapsed = (summary["design"]["reference_v91a"]["elapsed_seconds"] if arm == "v91a" else execution.get("wall_seconds"))
            wall = f"{elapsed:.1f}" if mode == "overall" and elapsed is not None else "—"
            audit = "/".join(str(r["native"][s]) for s in STATUSES)
            lines.append(f"| {arm} · {mode} | {r['lobbies']} | {r['mean_floor']:.3f} | {comparison(r['vs_v85'])} | "
                         f"{comparison(r['vs_v91a'])} | {r['a1']} | {r['a2b']} | {r['a3b1']} | {r['a3b2']} | "
                         f"{r['wins']} | {wall} | {r['p95_episode_seconds']:.2f} | {audit} |")
    encounter_arms = summary["design"]["arms"]
    lines += ["", "## Encounters", "", "Cells report entries / deaths / mean net HP loss. Deaths use zero exit HP.", "",
              f"| Encounter | {' | '.join(encounter_arms)} |", "|" + " --- |" * (1 + len(encounter_arms))]
    for name in TARGETS:
        cells = []
        for arm in encounter_arms:
            r = summary["arms"].get(arm, {}).get("encounters", {}).get(name)
            hp = f"{r['mean_hp_loss']:.2f}" if r and r["mean_hp_loss"] is not None else "—"
            cells.append(f"{r['entries']} / {r['deaths']} / {hp}" if r else "—")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines += ["", "## Panel oracle mismatches", ""]
    for arm, cases in summary["panel_mismatches"].items():
        reasons = Counter(r["oracle"][2] for r in cases)
        breakdown = ", ".join(f"{reason} ({n})" for reason, n in sorted(reasons.items()))
        lines.append(f"- `{arm}` had {len(cases)} mismatches" + (f" ({breakdown})." if reasons else "."))
    if additional := summary["additional_panel_mismatches_vs_v85"]:
        counts = Counter((case["seed"], ", ".join(case["formation"]), case["oracle"][2]) for case in additional)
        lines += [""]
        for (seed, formation, reason), count in sorted(counts.items()):
            lines.append(f"- `{seed}` recorded {count} additional `{reason}` mismatches against {formation} "
                         "compared with cached v85.")
    if orb := summary.get("frost_orb_0022"):
        lines += ["", f"`{orb['seed']}` had {orb['native'].get('mismatch', 0)} mismatches and reused "
                  f"{orb['cached_steps']}/{orb['steps']} native steps. The Frost-orb decision remains outside "
                  "strict oracle comparison because the model omits the passive block."]
    if kaiser := summary.get("kaiser-summary"):
        lines += ["", "## Kaiser mirrors", "", f"{kaiser['fights']} verified native openings came from the 18 original mirrors and four v83b additions. Exit HP comes from the native combat exit before aftermath relics. Wall-clock decisions ran under shared machine load. CPU time is per decision.", "",
                  "| Arm | Clears | Mutual clears vs v85 | Mean exit HP on mutual clears (arm / v85) | Median / p95 wall ms | Median / p95 CPU ms |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for arm, r in kaiser["arms"].items():
            lines.append(f"| {arm} | {r['clears']} | {r['mutual_clears']} | {r['mutual_exit_hp']:.2f} / "
                         f"{r['mutual_v85_exit_hp']:.2f} | {r['median_ms']:.2f} / {r['p95_ms']:.2f} | "
                         f"{r['median_cpu_ms']:.2f} / {r['p95_cpu_ms']:.2f} |")
        if "commands_equal_to_v85" in kaiser:
            lines += ["", f"The challenger selected identical actions to v85 in {kaiser['commands_equal_to_v85']}/"
                      f"{kaiser['fights']} mirrors. The live v85 baseline matched the archived command digests, "
                      "outcomes and exit HP."]
    if native := summary.get("native-summary"):
        lines += ["", "## Live native fixtures", "", "| Encounter | Before M/X/U | After M/X/U |", "| --- | --- | --- |"]
        for name, counters in native.items():
            verdicts = ["/".join(str(counters[arm].get(s, 0)) for s in STATUSES) for arm in ("before", "after")]
            lines.append(f"| {name} | {' | '.join(verdicts)} |")
        verdicts = ["/".join(str(sum(r[arm].get(s, 0) for r in native.values())) for s in STATUSES)
                    for arm in ("before", "after")]
        lines.append(f"| Total | {' | '.join(verdicts)} |")
        lines.extend(["", "Ovicopter's next egg and hatchling HP are sampled by the engine. Search uses the upper end of "
                      "the native range for planning and verifies the revealed roll against the allowed range. Decimillipede's "
                      "first move after reattachment is random. The oracle checks all three native possibilities."])
        if coverage := summary.get("native_intent_coverage"):
            parent = sum(c["OVICOPTER"] for c in coverage.values())
            eggs = sum(c["TOUGH_EGG"] for c in coverage.values())
            lines += ["", f"Completed-turn comparisons checked {parent} Ovicopter intents and {eggs} egg or hatchling "
                      "intents, including order-independent matching and the bounded HP of new bodies."]
        if residual := summary.get("bowlbug-0022-audit"):
            lines.extend(["", f"The full-arm panel also encountered a separate Frost-orb discrepancy in `{residual['seed']}` "
                          "at Act 2, floor 8, round 5. Both flag settings predicted death. The native Frost passive gave "
                          "2 additional block and left the player alive at 2 HP. The targeted audit above uses fixtures "
                          "for the v91b mechanics."])
    if calibration := summary.get("leaf-calibration"):
        lines += ["", "## Matched leaf checks", ""]
        for name, r in calibration["summary"].items():
            lines.append(f"- {name} ({r['pairs']} pairs). Raw stalls {r['raw_stalls']}. "
                         f"Adjusted stalls {r['adjusted_stalls']}. Minimum adjusted finish advantage {r['min_adjusted_delta']:.4f}.")
    if scores := summary.get("leaf_board_scores"):
        lines += ["", "## Completed leaf scores", "", f"{scores['source']}. Decimillipede bands use the lowest "
                  "living segment HP on boards with at least two live segments. The adjustment is the score with the "
                  "segment cap minus the raw score on the same projected board.", "",
                  "| Board sample | Boards | Adjusted boards | Mean adjustment | Largest decrease | Raw → adjusted on that board |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, data in sorted(scores["summary"].items()):
            example = scores["largest_decrease_examples"][label]
            lines.append(f"| {label} | {data['boards']} | {data['adjusted_boards']} | "
                         f"{data['mean_adjustment']:.3f} | {data['minimum_adjustment']:.3f} | "
                         f"{example['raw']:.3f} → {example['adjusted']:.3f} |")
        lines += ["", "The Test Subject revival and Nemesis rules stay active. The leaf evaluator uses its raw score "
                  "through phases 1 and 2."]
    if ablation := summary.get("decimillipede_ablation"):
        execution = summary["executions"][ABLATION]
        lines += ["", "## Decimillipede ablation", "", f"The {ablation['lobbies']} lobbies were selected using cached "
                  f"v85 Decimillipede entries. {ablation['shared_lobbies']} entered the fight under all three arms. "
                  "In the ablation, the reattachment transition was active and the segment leaf adjustment was disabled. "
                  f"The replay took {execution['wall_seconds']:.1f} seconds using {execution['workers']} workers.", "",
                  "| Arm | Entries | Deaths | Mean net HP loss | Deaths on shared lobbies |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for arm, data in ablation["encounters"].items():
            lines.append(f"| `{arm}` | {data['entries']} | {data['deaths']} | {data['mean_hp_loss']:.2f} | "
                         f"{ablation['shared_encounters'][arm]['deaths']} |")
        lines += ["", "Mean floor without the adjustment vs with the adjustment "
                  f"{comparison(ablation['floor_vs_adjustment'])}. The two challenger arms isolate the effect of the "
                  "leaf adjustment. Comparisons with v85 also include other encounter changes and differences in entry boards."]
    if (verification := summary.get("verification")):
        lines += ["", "## Verification", "", "Rebuilt both Cython kernels for CPython 3.14. Ruff passed on the "
                  f"{verification['ruff_files']} files changed by this cleanup. The pytest runs included the pinned native "
                  "host and its observer.", "",
                  "| Kernel backend | Focused tests passed | Full tests passed | Full tests skipped |",
                  "| --- | ---: | ---: | ---: |"]
        for backend, result in verification["pytest"].items():
            lines.append(f"| {backend} | {result['focused_passed']} | {result['full_passed']} | {result['full_skipped']} |")
        if recovery := verification.get("report_recovery"):
            lines += ["", recovery]
    for arm, r in summary["refreshes"].items():
        lines.append(f"- {arm} replayed {r['lobbies']} lobbies reaching {' or '.join(r['encounters'])} after the final native checks. "
                     f"The refresh took {r['wall_seconds']:.1f} s with {r['workers']} workers.")
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("panel", "parity", "report", "enemies-clean", "enemies-report", ABLATION,
                                        *ARMS, *PARITY))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--refresh-encounter", choices=TARGETS, action="append", default=[])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.mode in ("report", "enemies-report"):
        summarize(ARMS)
        return
    arms = (ARMS if args.mode in ("panel", "enemies-clean") else PARITY if args.mode == "parity" else (args.mode,))
    for arm in arms:
        cohort = COHORT[:args.limit]
        if arm == ABLATION:
            cohort = [key for key in cohort if any(
                "Decimillipede" in fight["encounters"]
                for fight in read(OUTPUT / "v85" / f"{key[1]}.json")["target_fights"])]
        if args.refresh_encounter:
            if len(arms) != 1 or arm == "v85" or arm not in ARMS:
                parser.error("Refresh requires a single challenger arm")
            cohort = [key for key in cohort if any(
                set(f["encounters"]).intersection(args.refresh_encounter)
                for f in read(OUTPUT / arm / f"{key[1]}.json")["target_fights"])]
        if run_arm(arm, args.workers, cohort, refresh=args.refresh_encounter)["failures"]:
            raise SystemExit(f"Incomplete {arm} lobbies")
    summarize(ARMS)


if __name__ == "__main__":
    main()
