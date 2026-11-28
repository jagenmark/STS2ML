"""Paired CSV41DEV development evaluation with exact native prefix receipts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import gzip
from itertools import repeat
import json
import os
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
from time import monotonic

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from sts2rl.dev_evaluation import DevBaselineCache, _PrefixSession  # noqa: E402
from sts2rl.run_bundle import load_bundle  # noqa: E402
from sts2rl.run_policy import RunWeights  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "v91a-unmodeled-monsters-20261128"
HOST = ARTIFACTS / "a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
POLICY = ARTIFACTS / "v85-csv43dev-20261127/bundles/v85_pass_guard/policy.json"
IDENTITY = OUTPUT / "cache-identity.json"
PROTOCOL = "csv41dev-v91a-v1"
TARGETS = set("""
BYGONE_EFFIGY TERROR_EEL SKULKING_COLONY SOUL_NEXUS PHANTASMAL_GARDENER
FOSSIL_STALKER GREMLIN_MERC FAT_GREMLIN SNEAKY_GREMLIN LIVING_FOG GAS_BOMB
BATTLE_FRIEND_V1 BATTLE_FRIEND_V2 BATTLE_FRIEND_V3 MYSTERIOUS_KNIGHT FAKE_MERCHANT_MONSTER
""".split())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class Fights:
    def __init__(self):
        self.current = None
        self.rows = []

    def observe(self, public):
        view = public.get("combat_state", public)
        ctx = view.get("context") or {}
        if public.get("in_combat") and view.get("enemies"):
            if self.current is None:
                self.current = {"act": ctx["act"], "floor": ctx["floor"], "room": ctx["room_type"],
                                "hp": view["player"]["hp"], "monsters": {}}
            for e in view["enemies"]:
                if e["hp"] > 0:
                    self.current["monsters"].setdefault(e["id"].split(".")[-1], view["player"]["hp"])
        elif self.current is not None and "hp" in public.get("player", {}):
            died = public["decision"] == "game_over" and not public.get("victory")
            self.current.update(died=died, exit_hp=0 if died else public["player"]["hp"])
            if self.current["monsters"].keys() & TARGETS:
                self.rows.append(self.current)
            self.current = None


def init_worker(phase):
    global cache, role, options, weights, arm
    arm = phase
    cache = DevBaselineCache(OUTPUT / "baseline-cache", root=ROOT, host=HOST,
                             panel_kind="development", audit_protocol=PROTOCOL)
    if cache.execution["game_sha256"] != "14b57dbaee1b58cb919625a662831054fd714b3b75b13b7449eac0e95b98a3e4":
        raise ValueError("Unexpected game assembly")
    frozen = json.loads(IDENTITY.read_bytes())
    if phase == "baseline" and cache.execution != frozen:
        raise ValueError("Baseline worker differs from the frozen cache identity")
    for field in ("format", "git_commit", "host_sha256", "host_files_sha256", "game_files_sha256", "runtime"):
        if cache.execution[field] != frozen[field]:
            raise ValueError(f"Cache replay environment differs in {field}")
    # A challenger uses the baseline's execution fingerprint to locate the
    # immutable receipt. DevBaselineCache still validates the native prefix.
    cache.execution = frozen
    role, settings = load_bundle(POLICY)
    weights = asdict(RunWeights.load(settings["weights"]))
    options = {**settings, "human_ml_draft_model": ROOT / "docs/combat-search-v2/models/human_ml_draft_v1.npz",
               "compact_combat_summary": True, "audit_compact": True}


def run_lobby(key, refresh=False):
    index, seed, act_list = key
    result_file = OUTPUT / arm / (seed + ".json")
    if not refresh and result_file.is_file() and json.loads(result_file.read_bytes())["status"] == "complete":
        return "complete"
    fights = Fights()
    target_audit = defaultdict(Counter)
    with TemporaryDirectory(dir=OUTPUT, prefix="episode-") as folder:
        baseline = (ROOT, HOST, Path(folder) / "base", seed, index, role, weights, None,
                    {**options, "seeded_acts": act_list == "seeded"})
        if arm == "baseline":
            row = cache.baseline(baseline)
            if row["status"] == "complete":
                for frame in cache._load(cache._key(baseline))["frames"]:
                    fights.observe(frame)
        else:
            from unittest.mock import patch

            from sts2rl.combat_search_v2.episode_summary import EpisodeSummary

            step = _PrefixSession.step
            audit = EpisodeSummary.audit

            def record(session, action):
                after = step(session, action)
                fights.observe(after)
                return after

            def record_audit(summary, record, second_audit=None):
                audit(summary, record, second_audit)
                for name in set(record["formation"]) & TARGETS:
                    oracle = record.get("oracle")
                    target_audit[name][oracle[1] if oracle else "unqualified"] += 1

            task = (*baseline[:2], Path(folder) / "candidate", *baseline[3:-1], {
                **baseline[-1], "combat_search_v2_config": OUTPUT / "combat-search-v91a.json",
            })
            with (patch.object(_PrefixSession, "step", record), patch.object(EpisodeSummary, "audit", record_audit)):
                row = cache.challenger(baseline, task)
    row["target_fights"] = fights.rows
    if arm != "baseline":
        row["target_audit"] = target_audit
    write_json(result_file, row)
    return row["status"]


def floor(row):
    return 17 * (row["act"] - 1) + row["floor"]


def milestones(rows):
    act3 = [[f for f in row["late_fights"] if f[0] == 3 and f[2] == "Boss"] for row in rows]
    return {
        "mean_floor": mean(map(floor, rows)), "a1_clears": sum(r["a1_clear"] for r in rows),
        "a2_boss_clears": sum(r["a2_clear"] for r in rows),
        "a3_boss_1_clears": sum(f[0][-1] for f in act3 if f),
        "a3_boss_2_clears": sum(f[1][-1] for f in act3 if len(f) > 1),
        "wins": sum(r["win"] for r in rows),
    }


def paired(pairs, labels=("v85", "v91a")):
    import numpy as np

    differences = [floor(candidate) - floor(base) for base, candidate in pairs]
    by_mode = defaultdict(list)
    for (base, _), delta in zip(pairs, differences):
        by_mode[base["act_list"]].append(delta)
    rng = np.random.default_rng(91)
    samples = np.zeros(20_000)
    for values in by_mode.values():
        for start in range(0, len(samples), 500):
            samples[start:start + 500] += rng.choice(values, (500, len(values))).sum(axis=1)
    return {"lobbies": len(pairs), "delta": mean(differences),
            "ci95": np.quantile(samples / len(pairs), (0.025, 0.975)).tolist(),
            "wins": sum(d > 0 for d in differences), "losses": sum(d < 0 for d in differences),
            "ties": sum(d == 0 for d in differences),
            **{name: milestones([pair[i] for pair in pairs]) for i, name in enumerate(labels)}}


def encounter_metrics(rows, monster):
    entries = [f for row in rows for f in row["target_fights"] if monster in f["monsters"]]
    return {
        "entries": len(entries), "deaths": sum(f["died"] for f in entries),
        "mean_hp_loss": mean(f["monsters"][monster] - f["exit_hp"] for f in entries) if entries else None,
    }


def behavioral_receipt(row, ignored):
    return {**{k: v for k, v in row.items() if k not in ignored},
            "mismatches": [{k: v for k, v in item.items() if k not in {"ns", "leaf_ns"}}
                           for item in row["mismatches"]]}


def calibrate_surprise():
    import hashlib
    import struct
    import subprocess
    from types import ModuleType

    from sts2rl.combat_search_v2.artifact import CombatValueModel
    from sts2rl.combat_search_v2.state import project
    from sts2rl.combat_search_v2.transitions import _damage
    from sts2rl.combat_search_v2.value import _surprise_continuation, leaf_value

    init_worker("surprise-fix")
    model_path = options["combat_value_v2"]
    model = CombatValueModel.load(model_path)
    source = subprocess.check_output(["git", "show", "5312afd:src/sts2rl/combat_search_v2/value.py"], cwd=ROOT)
    frozen = ModuleType("frozen_v85_value")
    frozen.__package__ = "sts2rl.combat_search_v2"
    exec(compile(source, "5312afd:value.py", "exec"), frozen.__dict__)
    score_options = {"power_leaf_v62": True, "value_v68": True}
    comparisons = []
    flag_off_checks = 0
    for path in sorted((OUTPUT / "baseline").glob("*.json")):
        receipt = json.loads(path.read_bytes())
        if not any("GREMLIN_MERC" in fight["monsters"] for fight in receipt["target_fights"]):
            continue
        task = (ROOT, HOST, None, receipt["seed"], receipt["index"], role, weights, None,
                {**options, "seeded_acts": receipt["act_list"] == "seeded"})
        entry = cache._load(cache._key(task))
        rounds = set()
        for frame in entry["frames"]:
            if (frame.get("decision") != "combat_play" or frame["round"] in rounds
                    or [e["id"] for e in frame["enemies"]] != ["MONSTER.GREMLIN_MERC"]):
                continue
            rounds.add(frame["round"])
            state = project(frame, resilient_v72=True, silent_cards_v67=True, encounters_complete_v91=True).state
            state = replace(state, outcome="completed", hand=(),
                            discard=tuple(sorted((*state.discard, *(c.variant for c in state.hand)))))
            for hp in (1, 5, 10, 20, 30):
                merc = replace(state.enemies[0], hp=hp)
                alive = replace(state, enemies=(merc,))
                fresh = _damage(alive, merc.slot, hp + merc.block)
                continuation, remaining = _surprise_continuation(alive)
                row = {"seed": receipt["seed"], "round": state.round, "merc_hp": hp,
                       "player_hp": state.hp, "damage_remaining": remaining}
                for name, evaluator in (("neural", model), ("heuristic", None)):
                    def score(board):
                        return leaf_value(board, 7, evaluator, 15, **score_options)[1]

                    flag_off = replace(alive, encounters_complete_v91=False)
                    actual = leaf_value(flag_off, 7, evaluator, 15, **score_options)
                    expected = frozen.leaf_value(flag_off, 7, evaluator, 15, **score_options)
                    if struct.pack("!id", *actual) != struct.pack("!id", *expected):
                        raise ValueError(f"Flag-off leaf changed for {receipt['seed']} round {state.round} HP {hp}")
                    flag_off_checks += 1
                    raw = actual[1]
                    row[name] = {"raw_live_minus_fresh": raw - score(fresh),
                                 "raw_live_minus_continuation": raw - score(continuation),
                                 "fixed_continuation_minus_live": score(continuation) - score(alive)}
                comparisons.append(row)
    sample = [r for r in comparisons if r["merc_hp"] == 1]
    summary = {"snapshots": len(sample), "lobbies": len({r["seed"] for r in sample}), "evaluator": "v5e_bal",
               "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(), "flag_off_checks": flag_off_checks,
               "hp_per_remaining_damage": 0.35, "by_merc_hp": {}}
    for hp in (1, 5, 10, 20, 30):
        summary["by_merc_hp"][hp] = tiers = {}
        sample = [r for r in comparisons if r["merc_hp"] == hp]
        for name in ("neural", "heuristic"):
            values = [r[name]["raw_live_minus_fresh"] for r in sample]
            tiers[name] = {"raw_median_live_minus_fresh": median(values),
                           "raw_p95_live_minus_fresh": quantiles(values, n=20)[-1],
                           "raw_max_live_minus_fresh": max(values),
                           "raw_live_preferred_count": sum(v > 0 for v in values),
                           "fixed_min_kill_advantage_when_damage_remains": min(
                               r[name]["fixed_continuation_minus_live"] for r in sample if r["damage_remaining"]
                           )}
    write_json(OUTPUT / "surprise_calibration.json", {"summary": summary, "comparisons": comparisons})


def summarize(challenger="candidate"):
    surprise_fix = challenger == "surprise-fix"
    modes = ("default", "seeded")
    pairs = []
    for i in range(256):
        for mode in modes:
            seed = f"CSV41DEV_{mode.upper()}_{i:04d}"
            paths = [OUTPUT / arm / (seed + ".json") for arm in ("baseline", challenger)]
            if not all(path.is_file() for path in paths):
                continue
            pair = tuple(json.loads(path.read_bytes()) for path in paths)
            if all(row["status"] == "complete" for row in pair):
                pairs.append(pair)
    if not pairs:
        raise ValueError("No completed episode pairs")
    if surprise_fix and len(pairs) != 512:
        raise ValueError("The Surprise report requires all 512 complete pairs")
    native = json.loads((OUTPUT / "native-summary.json").read_bytes())
    ignored = {"seconds", "shared_native_steps", "target_audit"}
    parity, archive_differences = [], []
    no_target = 0
    archive = ARTIFACTS / "v90-draft-shop-dev-20261128/receipts/v85"
    for base, candidate in pairs:
        reference = json.loads(gzip.decompress((archive / (base["seed"] + ".json.gz")).read_bytes()))
        differences = [key for key in ("commands_sha256", "steps", "act", "floor", "a1_clear",
                                      "a2_clear", "boss_fights", "late_fights", "win", "native")
                       if base.get(key) != reference.get(key)]
        if differences:
            archive_differences.append({"seed": base["seed"], "fields": differences})
        if base["target_fights"] or candidate["target_fights"]:
            continue
        no_target += 1
        a, b = behavioral_receipt(base, ignored), behavioral_receipt(candidate, ignored)
        differences = sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))
        if differences:
            parity.append({"seed": base["seed"], "fields": differences})
    encounter = {}
    for monster in sorted(TARGETS):
        encounter[monster] = dict(native_fixtures=native["monsters"][monster])
        for i, name in enumerate(("v85", "v91a")):
            encounter[monster][name] = encounter_metrics([pair[i] for pair in pairs], monster)
        panel_audit = Counter()
        for _, row in pairs:
            panel_audit.update(row.get("target_audit", {}).get(monster, {}))
        encounter[monster]["v91a_panel_oracle"] = panel_audit
    fixture_counts = {arm: {status: counts.get(status, 0) for status in ("match", "mismatch", "unresolved")}
                      for arm, counts in native["total"].items()}
    execution = json.loads(IDENTITY.read_bytes())
    panel_mismatches = [
        {"seed": row["seed"], "formation": record["formation"], "oracle": record["oracle"],
         "floor": record["difference"]["floor"], "round": record["difference"]["round"]}
        for _, row in pairs for record in row["mismatches"] if set(record["formation"]) & TARGETS
    ]
    summary = {
        "panel": "CSV41DEV", "planned_lobbies": 512, "base_commit": execution["git_commit"],
        "native_host_sha256": execution["host_sha256"], "game_sha256": execution["game_sha256"],
        "overall": paired(pairs),
        "strata": {mode: paired([p for p in pairs if p[0]["act_list"] == mode]) for mode in modes
                   if any(p[0]["act_list"] == mode for p in pairs)},
        "zero_target_lobbies": {"count": no_target, "parity_differences": parity},
        "frozen_v85_archive_differences": archive_differences,
        "shared_native_steps": sum(c["shared_native_steps"] for _, c in pairs),
        "complete_native_prefixes": sum(c["shared_native_steps"] == c["steps"] for _, c in pairs),
        "native_fixtures": fixture_counts, "monsters": encounter,
        "panel_target_mismatches": panel_mismatches,
    }
    for phase, directory in (("baseline", "baseline"), ("candidate", challenger)):
        meta = OUTPUT / f"{directory}-run.json"
        if meta.is_file():
            summary[f"{phase}_execution"] = json.loads(meta.read_bytes())
    if (meta := OUTPUT / f"{challenger}-refresh.json").is_file():
        refresh = json.loads(meta.read_bytes())
        summary["candidate_refresh"] = refresh if isinstance(refresh, list) else [refresh]
    if (meta := OUTPUT / "verification.json").is_file():
        summary["verification"] = json.loads(meta.read_bytes())
    if surprise_fix:
        original_pairs = [(json.loads((OUTPUT / "candidate" / (row["seed"] + ".json")).read_bytes()), row)
                          for _, row in pairs]
        count = 0
        differences = []
        for original, updated in original_pairs:
            if any("GREMLIN_MERC" in fight["monsters"] for fight in original["target_fights"]):
                continue
            count += 1
            a, b = behavioral_receipt(original, ignored), behavioral_receipt(updated, ignored)
            if a != b:
                differences.append(updated["seed"])
        summary.update(candidate_policy="v91a_surprise_fix",
                       versus_original_v91a=paired(original_pairs, ("original_v91a", "v91a")),
                       no_original_merc={"count": count, "parity_differences": differences},
                       baseline_reused=True)
        for monster, row in encounter.items():
            row["original_v91a"] = encounter_metrics([pair[0] for pair in original_pairs], monster)
        cases = [f"CSV41DEV_SEEDED_{i:04d}" for i in (233, 75, 220, 147)]
        summary["merc_examples"] = {
            base["seed"]: {
                arm: [fight for fight in row["target_fights"] if "GREMLIN_MERC" in fight["monsters"]]
                for arm, row in zip(("v85", "original_v91a", "v91a"), (base, original, updated))
            }
            for (base, _), (original, updated) in zip(pairs, original_pairs, strict=True)
            if base["seed"] in cases
        }
        if (meta := OUTPUT / "surprise_calibration.json").is_file():
            summary["surprise_calibration"] = json.loads(meta.read_bytes())["summary"]
        if (meta := OUTPUT / "surprise_verification.json").is_file():
            summary["surprise_verification"] = json.loads(meta.read_bytes())
        if (trace_path := OUTPUT / "surprise_traces.json").is_file():
            traces = json.loads(trace_path.read_bytes())
            by_seed = {updated["seed"]: (original, updated) for original, updated in original_pairs}
            summary["merc_end_turns_at_1_to_3_hp"] = {
                seed: {
                    arm: sum(a["action"] == "end_turn" and 1 <= a["merc_hp"] <= 3 for a in trace["actions"])
                    for arm, trace in arms.items()
                }
                for seed, arms in traces.items()
                if all(arm["commands_sha256"] == row["commands_sha256"]
                       for arm, row in zip(arms.values(), by_seed[seed], strict=True))
            }
    suffix = "_surprise_fix" if surprise_fix else ""
    write_json(OUTPUT / f"summary{suffix}.json", summary)
    report(summary, suffix)


def report(summary, suffix=""):
    def trio(row):
        return "/".join(str(row.get(key, 0)) for key in ("match", "mismatch", "unresolved"))

    overall = summary["overall"]
    low, high = overall["ci95"]
    first, second = (summary["native_fixtures"][arm] for arm in ("before", "after"))
    no_target = summary["zero_target_lobbies"]
    candidate_label = "Surprise fix" if suffix else "v91a"
    lines = [
        "# v91a Surprise phase adjustment on CSV41DEV" if suffix else "# v91a encounter modeling on CSV41DEV", "",
        f"Completed **{overall['lobbies']} of 512** paired Silent A10 lobbies against frozen v85 at `5312afd`.",
        f"The overall paired change was **{overall['delta']:+.3f} floors** "
        f"(95% stratified paired bootstrap CI {low:+.3f} to {high:+.3f}).",
        f"The arms shared {summary['shared_native_steps']:,} verified native prefix steps.",
        "",
        f"| Stratum | Pairs | v85 mean floor | {candidate_label} mean floor | Paired Δ [95% CI] | W/L/T |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in (("Overall", overall), *summary["strata"].items()):
        low, high = stats["ci95"]
        lines.append(f"| {name} | {stats['lobbies']} | {stats['v85']['mean_floor']:.3f} | "
                     f"{stats['v91a']['mean_floor']:.3f} | {stats['delta']:+.3f} [{low:+.3f}, {high:+.3f}] | "
                     f"{stats['wins']}/{stats['losses']}/{stats['ties']} |")
    lines += ["", "| Stratum | Arm | A1 clears | A2 boss clears | A3B1 clears | A3B2 clears | Full wins |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, stats in (("Overall", overall), *summary["strata"].items()):
        for arm in ("v85", "v91a"):
            m = stats[arm]
            lines.append(f"| {name} | {candidate_label if arm == 'v91a' else arm} | "
                         f"{m['a1_clears']} | {m['a2_boss_clears']} | "
                         f"{m['a3_boss_1_clears']} | {m['a3_boss_2_clears']} | {m['wins']} |")
    lines += ["", "## Native steps and encounter results", "",
              f"The same live fixture actions recorded **{trio(first)}** match/mismatch/unresolved with v85 "
              f"and **{trio(second)}** with v91a.",
              "An entry is one fight in which the monster appeared. HP loss is net player HP from first "
              "appearance to combat exit, with zero exit HP on a run death. Each native fixture step counts "
              "once for each target in its before or after formation. The panel oracle qualifies decisions "
              "against the existing card, relic, and potion admission rules.",
              "",
              "| Monster | v85 entries / deaths / HP loss | "
              + ("Original v91a entries / deaths / HP loss | " if suffix else "")
              + f"{candidate_label} entries / deaths / HP loss | "
              f"v85 native M/X/U | v91a native M/X/U | {candidate_label} panel M/X/U | Panel unqualified |",
              "| --- |" + " ---: |" * (7 if suffix else 6)]
    for monster, row in summary["monsters"].items():
        def encounter_cell(arm):
            metrics = row[arm]
            loss = metrics["mean_hp_loss"]
            return f"{metrics['entries']} / {metrics['deaths']} / " + (f"{loss:.2f}" if loss is not None else "—")

        a, b = (trio(row["native_fixtures"][s]) for s in ("before", "after"))
        panel = row["v91a_panel_oracle"]
        original = f"{encounter_cell('original_v91a')} | " if suffix else ""
        lines.append(f"| `{monster}` | {encounter_cell('v85')} | {original}{encounter_cell('v91a')} | "
                     f"{a} | {b} | {trio(panel)} | {panel.get('unqualified', 0)} |")
    if suffix:
        stats = summary["versus_original_v91a"]
        low, high = stats["ci95"]
        merc = summary["monsters"]["GREMLIN_MERC"]
        lines += ["", "## Surprise phase", "",
                  f"Against the original v91a, the paired change was {stats['delta']:+.3f} floors "
                  f"(95% CI {low:+.3f} to {high:+.3f}, W/L/T {stats['wins']}/{stats['losses']}/{stats['ties']}).",
                  f"Mean Merc fight HP loss was {merc['v85']['mean_hp_loss']:.2f} in v85, "
                  f"{merc['original_v91a']['mean_hp_loss']:.2f} in original v91a, "
                  f"and {merc['v91a']['mean_hp_loss']:.2f} after the adjustment.",
                  "Each completed leaf with a living Merc and Surprise uses the same player and piles "
                  "to score the spawned formation. The score is capped at that continuation value less "
                  "0.35 points per remaining Merc HP after the next poison ticks.",
                  "The decompiled death hooks and modeled transitions show that Living Fog summons through "
                  "Bloat and its existing bombs disappear on death. The Eel's Shriek fires on damage. "
                  "Soul Nexus and Bygone Effigy have no combat phase on death."]
        if calibration := summary.get("surprise_calibration"):
            sample = calibration["by_merc_hp"]["1"]["neural"]
            lines += [f"With the deployed v5e_bal weights, {sample['raw_live_preferred_count']} of "
                      f"{calibration['snapshots']} matched 1-HP leaves across {calibration['lobbies']} fights "
                      f"favored the live Merc over fresh summons. The median advantage was "
                      f"{sample['raw_median_live_minus_fresh']:.2f} points. The 95th percentile was "
                      f"{sample['raw_p95_live_minus_fresh']:.2f} points and the maximum was "
                      f"{sample['raw_max_live_minus_fresh']:.2f} points.",
                      f"With the flag off, all {calibration['flag_off_checks']:,} scorer comparisons "
                      "matched `5312afd` bit for bit."]
        lines += ["", "| Seed | v85 entry → exit HP | original v91a | Surprise fix |",
                  "| --- | ---: | ---: | ---: |"]
        for seed, arms in summary["merc_examples"].items():
            cells = [", ".join(f"{f['monsters']['GREMLIN_MERC']} → {f['exit_hp']}" for f in fights) or "—"
                     for fights in arms.values()]
            lines.append(f"| {seed} | {' | '.join(cells)} |")
        if example := summary.get("merc_end_turns_at_1_to_3_hp", {}).get("CSV41DEV_SEEDED_0075"):
            lines += ["", f"In CSV41DEV_SEEDED_0075, the original policy passed "
                      f"{example['original_v91a']} times with the Merc at 1–3 HP. "
                      f"The adjusted policy passed {example['surprise_fix']} times at that HP."]
    for mismatch in summary["panel_target_mismatches"]:
        names = ", ".join(sorted(set(mismatch["formation"])))
        action, _, reason = mismatch["oracle"]
        lines.append(f"- Panel mismatch in {mismatch['seed']}, floor {mismatch['floor']}, "
                     f"round {mismatch['round']}, {names}, {action}, `{reason}`.")
    lines += ["", "## Parity", "",
              f"{no_target['count']} lobbies had no target monster in either arm. "
              f"{len(no_target['parity_differences'])} of those differed in command digest or behavioral receipts.",
              f"The v85 arm differed from the archived CSV41DEV receipt on "
              f"{len(summary['frozen_v85_archive_differences'])} compared lobbies.",
              "Enemy AI branches retain their native choices and weights across the next-turn reveal. "
              "The search prices unrevealed Gremlin HP at the top of the native range. "
              "The native audit checks the actual roll against that range. "
              "Distilled Chaos can hide the Effigy's Slow count until the next turn. "
              "The frozen host's Neutralize patch skips the AttackCommand hook used by Skittish.", ""]
    if suffix:
        parity = summary["no_original_merc"]
        lines += [f"All v85 receipts and the native prefix cache were reused. "
                  f"Among {parity['count']} original v91a lobbies that never reached Gremlin Merc, "
                  f"{len(parity['parity_differences'])} had a behavioral difference.",
                  "Echoing Slash can retarget both Gremlins during the knockout action. "
                  "That repeat stops at the existing unrevealed summon HP boundary.", ""]
    for arm in ("baseline", "candidate"):
        if run := summary.get(f"{arm}_execution"):
            if arm == "baseline" and suffix:
                lines.append(f"The cached baseline contains {run['lobbies']} v85 receipts.")
            else:
                lines.append(f"The {arm} phase used {run['workers']} workers and took {run['elapsed_seconds']:.1f} s.")
    for refresh in summary.get("candidate_refresh", []):
        monsters = ", ".join(refresh["monsters"])
        lines.append(f"Final validation replayed all {refresh['lobbies']} candidate lobbies "
                     f"that reached {monsters} with {refresh['workers']} workers.")
    if (tests := summary.get("verification")) and not suffix:
        lines += ["", "## Verification", "",
                  f"The observer-enabled full pytest run passed {tests['full_pytest_passed']} tests. "
                  f"The final {tests['v91a_pytest_passed']} v91a tests passed with each kernel backend.",
                  f"Ruff passed on the source, tests, and new scripts. The repository scan reported "
                  f"{tests['existing_repo_ruff_findings']} existing findings outside those files."]
    if tests := summary.get("surprise_verification"):
        lines += ["", "## Verification", "",
                  f"Pytest passed {tests['cython_passed']} tests with compiled kernels and "
                  f"{tests['python_passed']} with Python kernels. Both checks compare flag-off leaf scores "
                  "bit for bit against the scorer at `5312afd`.",
                  "Kernel state and feature schemas are unchanged. Ruff passed on all changed files."]
    (OUTPUT / f"report{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("baseline", "candidate", "report", "surprise-fix",
                                          "report-surprise-fix", "calibrate-surprise"))
    parser.add_argument("--workers", default=16, type=int, choices=range(16, 21))
    parser.add_argument("--limit", default=512, type=int, choices=range(1, 513))
    parser.add_argument("--refresh-monster", choices=sorted(TARGETS), action="append")
    args = parser.parse_args()
    if args.phase == "calibrate-surprise":
        calibrate_surprise()
        return
    if args.phase in ("report", "report-surprise-fix"):
        summarize("surprise-fix" if args.phase == "report-surprise-fix" else "candidate")
        return
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / args.phase).mkdir(exist_ok=True)
    if args.phase == "baseline":
        cache = DevBaselineCache(OUTPUT / "baseline-cache", root=ROOT, host=HOST,
                                 panel_kind="development", audit_protocol=PROTOCOL)
        if cache.execution["git_commit"] != "5312afd3aaf7ee35e8f49347386db60870634797":
            raise ValueError("Wrong frozen v85 commit")
        write_json(IDENTITY, cache.execution)
    else:
        _, settings = load_bundle(POLICY)
        config = json.loads(settings["combat_search_v2_config"].read_bytes())
        write_json(OUTPUT / "combat-search-v91a.json", {**config, "encounters_complete_v91": True})
    cohort = [(i, f"CSV41DEV_{mode.upper()}_{i:04d}", mode)
              for i in range(256) for mode in ("default", "seeded")][:args.limit]
    if args.refresh_monster:
        if args.phase not in ("candidate", "surprise-fix") or not (OUTPUT / f"{args.phase}-run.json").is_file():
            parser.error("--refresh-monster requires a completed candidate panel")
        targets = set(args.refresh_monster)
        cohort = [key for key in cohort if any(
            targets.intersection(fight["monsters"])
            for fight in json.loads((OUTPUT / args.phase / (key[1] + ".json")).read_bytes())["target_fights"]
        )]
    started = monotonic()
    errors = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.phase,)) as pool:
        for n, (key, result) in enumerate(zip(cohort, pool.map(run_lobby, cohort, repeat(bool(args.refresh_monster)))), 1):
            if result != "complete":
                errors.append(key)
                print(key, result, flush=True)
            if n % 16 == 0 or n == len(cohort):
                print(f"{args.phase} {n}/{len(cohort)} at {monotonic() - started:.1f}s", flush=True)
    metadata = {"lobbies": len(cohort), "workers": args.workers, "errors": errors,
                "elapsed_seconds": monotonic() - started}
    if args.refresh_monster:
        path = OUTPUT / f"{args.phase}-refresh.json"
        previous = json.loads(path.read_bytes()) if path.is_file() else []
        if not isinstance(previous, list):
            previous = [previous]
        write_json(path, [*previous, {**metadata, "monsters": args.refresh_monster}])
    else:
        write_json(OUTPUT / f"{args.phase}-run.json", metadata)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
