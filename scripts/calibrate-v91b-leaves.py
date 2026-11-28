"""Measure v91b leaf scores on matched fixture and cached native boards."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from runpy import run_path
from statistics import mean

from sts2rl.combat_search_v2.artifact import CombatValueModel
from sts2rl.combat_search_v2.end_turn import resolve
from sts2rl.combat_search_v2.encounters_v91b import SEGMENTS, SUBJECT
from sts2rl.combat_search_v2.integration import CombatSearchV2
from sts2rl.combat_search_v2.state import Unsupported, entry, power, project
from sts2rl.combat_search_v2.transitions import _damage
from sts2rl.combat_search_v2.value import leaf_value
from sts2rl.run_bundle import load_bundle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/v91b-combat-panel-20261128"
MODEL = ROOT / "docs/combat-search-v2/models/combat_value_v5e_bal.npz"


def one_hp():
    model = CombatValueModel.load(MODEL)
    rows = defaultdict(list)
    with (OUTPUT / "native-transitions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            receipt = json.loads(line)
            if receipt["action"]["action"] != "end_turn":
                continue
            name = receipt["encounter"]
            if name == "DECIMILLIPEDE_ELITE" and receipt["round"] <= 6:
                group, act, room = "Decimillipede", 2, "Elite"
            elif name == "TEST_SUBJECT_BOSS" and receipt["round"] <= 8:
                group, act, room = "Test Subject", 3, "Boss"
            else:
                continue
            state = project(receipt["root"], late_prompts=True, silent_cards_v67=True, resilient_v72=True,
                            encounters_complete_v91=True, combat_bugs_v91b=True).state
            state = replace(state, act=act, room=room, late=True, hp=62, max_hp=72)
            for e in state.enemies:
                if e.hp <= 0:
                    continue
                near = replace(state, enemies=(*state.enemies[:e.slot], replace(e, hp=1), *state.enemies[e.slot+1:]))
                delay = resolve(near)
                finish = resolve(_damage(near, e.slot, 1 + e.block))
                if delay.outcome != "completed" or finish.outcome != "completed":
                    continue
                for same_hp in (True, False):
                    matched = replace(finish, hp=delay.hp) if same_hp else finish

                    def score(board, enabled, evaluator):
                        return leaf_value(replace(board, combat_bugs_v91b=enabled), 7, evaluator, 15, boss_safe=True,
                                          power_leaf_v62=True, value_v68=True)[1]

                    for label, evaluator in (("v5e_bal", model), ("heuristic", None)):
                        rows[f"{group} · {label}"].append({
                            "seed": receipt["seed"], "round": receipt["round"], "enemy": e.name,
                            "phase_hp": e.max_hp, "matched_player_hp": same_hp,
                            "delay_hp": delay.hp, "finish_hp": matched.hp,
                            "raw_delta": score(matched, False, evaluator) - score(delay, False, evaluator),
                            "adjusted_delta": score(matched, True, evaluator) - score(delay, True, evaluator),
                        })
    summary = {group: {"pairs": len(values), "raw_stalls": sum(r["raw_delta"] <= 0 for r in values),
                       "adjusted_stalls": sum(r["adjusted_delta"] <= 0 for r in values),
                       "min_adjusted_delta": min(r["adjusted_delta"] for r in values)}
               for group, values in rows.items()}
    result = {"model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "summary": summary, "samples": rows}
    (OUTPUT / "leaf-calibration.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def native_boards():
    panel = run_path(str(ROOT / "scripts/evaluate-v91b.py"))
    output = panel["CLEAN_OUTPUT"]
    panel["init_worker"]("v85", False, output)
    _, options = load_bundle(panel["POLICY"])
    controller = CombatSearchV2.from_options(options)
    config, model = controller.config, controller.model
    target_groups = {"Decimillipede", "Test Subject"}
    rows = defaultdict(list)
    excluded = Counter()
    for key in panel["COHORT"]:
        seed = key[1]
        receipt = panel["read"](output / "v85" / f"{seed}.json")
        if not any(target_groups.intersection(f["encounters"]) for f in receipt["target_fights"]):
            continue
        task = panel["baseline_task"](key, output)
        baseline = panel["cached_baseline"](task)
        for frame, action in zip(baseline["frames"][:-1], baseline["actions"], strict=True):
            if action["command"]["action"] != "end_turn" or frame["decision"] != "combat_play":
                continue
            names = {entry(e["id"]) for e in frame["enemies"]}
            if not names.intersection((*SEGMENTS, SUBJECT)):
                continue
            try:
                state = project(frame, late_prompts=True, silent_cards_v67=True, resilient_v72=True,
                                encounters_complete_v91=True, combat_bugs_v91b=True).state
            except Unsupported as error:
                excluded[str(error)] += 1
                continue
            completed = resolve(state)
            if completed.outcome != "completed":
                excluded[completed.boundary.reason if completed.boundary else completed.outcome] += 1
                continue
            living = [e for e in completed.enemies if e.hp > 0]
            if SUBJECT in names:
                if not any(power(e.powers, "ADAPTABLE") for e in living):
                    continue
                group = "Test Subject · phases 1–2"
            else:
                if len(living) < 2:
                    continue
                lowest = min(e.hp for e in living)
                group = "Decimillipede · " + (
                    "1–9 HP" if lowest < 10 else "10–24 HP" if lowest < 25 else "25+ HP")
            args = dict(boss_safe=True, power_leaf_v62=config.power_leaf_v62, value_v68=config.value_v68)
            for label, evaluator in (("neural", model), ("heuristic", None)):
                raw = leaf_value(replace(completed, combat_bugs_v91b=False), config.potion_reserve,
                                 evaluator, config.value_win_weight, **args)[1]
                adjusted = leaf_value(completed, config.potion_reserve, evaluator, config.value_win_weight, **args)[1]
                rows[f"{group} · {label}"].append({
                    "seed": seed, "round": state.round, "player_hp": completed.hp,
                    "enemy_hp": [e.hp for e in completed.enemies], "raw": raw, "adjusted": adjusted,
                })
    summary = {}
    for group, samples in rows.items():
        deltas = [r["adjusted"] - r["raw"] for r in samples]
        summary[group] = {"boards": len(samples), "adjusted_boards": sum(d != 0 for d in deltas),
                          "mean_adjustment": mean(deltas), "minimum_adjustment": min(deltas),
                          "maximum_adjustment": max(deltas),
                          "lowest_raw": min(r["raw"] for r in samples),
                          "lowest_adjusted": min(r["adjusted"] for r in samples)}
    result = {"source": "Completed end turns projected from the checked v85 public cache",
              "model_sha256": controller.model_sha256, "summary": summary, "excluded": excluded, "samples": rows}
    panel["write"](output / "leaf-board-scores.json", result)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enemies-clean", action="store_true")
    if parser.parse_args().enemies_clean:
        native_boards()
    else:
        one_hp()


if __name__ == "__main__":
    main()
