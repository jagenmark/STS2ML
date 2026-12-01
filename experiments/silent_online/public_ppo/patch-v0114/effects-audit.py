"""Compare schema 10 effect predictions with live v0.114.0 transitions."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seeds", type=int, default=24)
    args = parser.parse_args()
    os.environ.update(PUBLIC_MODEL_SCHEMA="10", PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ppo_actor import distribution
    from rollout import Rollout, native
    from numeric import candidate_fields, infer_np, public_board
    from root_signals import root_signals
    from schema10_effects import Effects, entry, powers
    from schema10_model import ema_warm_start
    from verify_schema10 import live_gamble_and_outmaneuver, live_sly_and_potion
    import numpy as np

    args.output.mkdir()
    with np.load(args.checkpoint, allow_pickle=False) as archive:
        weights = ema_warm_start(archive, 128, 4, 3, seed=31129)
    totals = Counter()
    faults, differences = [], []
    counts_by_action, checks_by_field = Counter(), Counter()
    rng = np.random.default_rng(41140)

    for i in range(args.seeds):
        seed = f"SCHEMA10_PATCH114_AUDIT_{i:04d}"
        game = Rollout(args.output / f"lane-{i:02d}")
        try:
            game.reset(seed)
            for step in range(1200):
                if game.phase == "game_over":
                    totals["terminal_episodes"] += 1
                    break
                ticket, row = game.features()
                indices = game._pending[1]
                logits = infer_np(weights, [row])[0, :len(indices)]
                index = int(rng.choice(len(indices), p=distribution(logits)))
                action = indices[index]
                before = public_board(game._state)
                tested = before["decision"] == "combat_play" and action.kind in (
                    "play_card", "end_turn", "use_potion",
                )
                if tested:
                    bound = candidate_fields(before, action)
                    predicted = Effects(dict(before, root_signals=root_signals(before))).action(action.kind, bound)
                    counts_by_action[action.kind] += 1
                game.step(ticket, index)
                totals["live_decisions"] += 1
                if not tested:
                    continue
                after = public_board(game._state)
                after = after.get("combat_state") or after
                if ("energy" not in after or action.kind == "end_turn" and
                        (after["decision"] != "combat_play" or after["round"] <= before["round"])):
                    totals["noncomparable_transition"] += 1
                    continue
                uncertain = bool(predicted.get("uncertain"))
                actual = dict(energy_after=after["energy"], player_hp_after=after["player"]["hp"],
                              player_block_after=after["player"]["block"])
                if target := bound.get("target"):
                    before_match = [e for e in before["enemies"] if e["id"] == target["id"]]
                    after_match = [e for e in after["enemies"] if e["id"] == target["id"]]
                    if len(before_match) == len(after_match) == 1:
                        survivor = after_match[0]
                        actual.update(enemy_hp_after=survivor["hp"], enemy_block_after=survivor["block"],
                                      net_damage=target["hp"] - survivor["hp"], poison_applied=(
                                          powers(survivor.get("powers")).get("POISON", 0)
                                          - powers(target.get("powers")).get("POISON", 0)))
                if action.kind == "end_turn":
                    actual.update(enemy_hp_after=sum(e["hp"] for e in after["enemies"]),
                                  enemy_block_after=sum(e["block"] for e in after["enemies"]))
                compared = actual.keys() & predicted.keys()
                totals["uncertain" if uncertain else "certain"] += bool(compared)
                label = "uncertain" if uncertain else "certain"
                checks_by_field.update(f"{label}/{field}" for field in compared)
                diff = {k: [predicted[k], actual[k]] for k in sorted(compared) if actual[k] != predicted[k]}
                if diff:
                    totals[f"{label}_mismatches"] += 1
                    if not uncertain:
                        differences.append(dict(seed=seed, step=step, kind=action.kind,
                            card=entry(bound.get("card", {})), potion=entry(bound.get("potion", {})),
                            diff=diff, before=before, after=after))
        except (native.NativeError, TimeoutError) as error:
            faults.append(dict(seed=seed, message=str(error)))
        finally:
            game.close()

    fixtures = {**live_sly_and_potion(args.output / "sly"),
                **live_gamble_and_outmaneuver(args.output / "fixtures")}
    report = dict(totals=totals, counts_by_action=counts_by_action, checks_by_field=checks_by_field,
                  certain_differences=differences, host_faults=faults, fixtures=fixtures)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "certain_differences": len(differences)}, indent=2))
    if not totals["certain"] or differences or faults:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
