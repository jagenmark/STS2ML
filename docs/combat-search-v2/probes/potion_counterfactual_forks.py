"""Stage 1: Counterfactual Same-State Potion Shadow-Price Experiment on live v72_res_smith runs.

For every combat opening where the bot holds usable potions, uses NativeSession.fork()/restore()
to compare exact same-state, same-seed rollouts:
  - Arm A (USE_P): drink potion P immediately on Turn 1, then play rest of fight with NO other potions
  - Arm B (SAVE) : play exact same fight with NO potions at all

Measures empirical Δwin_prob, ΔHP_saved (conditioned on both surviving), and Δutility per
(potion_name, room_type) across Act 1/2/3 Hallways, Elites, and Bosses, AND logs exact
public `vars` and `target_type` for every STS2 potion encountered.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

WT = Path(r"C:\Users\gosee\.t3\worktrees\STS2ML\codex-a10-v68-human-ml--fe7a6f56de75ee4e")
for p in (str(WT / "src"), str(WT / "docs" / "combat-search-v2" / "probes")):
    if p not in sys.path:
        sys.path.insert(0, p)

from sts2rl.deployed_controller import DeployedController  # noqa: E402
from sts2rl.host_pool import lease_native_session  # noqa: E402
from sts2rl.native import legal_actions  # noqa: E402
from v72_resilient_csv32 import build_v72_bundle  # noqa: E402


def _choose_no_potion(ctrl: DeployedController, st: dict, game) -> object:
    """Play one combat step with potion actions forbidden."""
    act = ctrl.choose(st, game)
    if act.kind != "use_potion":
        return act
    # Strip potions from a temporary copy of state so search picks best pure-card move
    st_np = dict(st)
    pl = dict(st.get("player") or {})
    pl["potions"] = []
    st_np["player"] = pl
    if "combat_state" in st_np and isinstance(st_np["combat_state"], dict):
        cs = dict(st_np["combat_state"])
        cpl = dict(cs.get("player") or {})
        cpl["potions"] = []
        cs["player"] = cpl
        st_np["combat_state"] = cs
    try:
        alt = ctrl.choose(st_np, game)
        if alt.kind != "use_potion":
            # Re-bind snapshot to original `st` action object
            acts = legal_actions(st)
            matched = next((a for a in acts if a.kind == alt.kind and a.args == alt.args), None)
            if matched is not None:
                return matched
    except Exception:
        pass
    acts = [a for a in legal_actions(st) if a.kind != "use_potion"]
    return acts[0] if acts else act


def _play_single_fight_no_potions(game, start_state: dict, ctrl: DeployedController, *, force_potion_slot: int | None = None):
    st = start_state
    did_force = False
    rounds = 1
    for _ in range(300):
        if st.get("decision") == "game_over":
            return False, 0, rounds
        if not st.get("in_combat"):
            return True, int((st.get("player") or {}).get("hp", 0)), rounds
        rounds = max(rounds, int(st.get("round", 1)))
        if force_potion_slot is not None and not did_force and st.get("decision") == "combat_play":
            did_force = True
            acts = [a for a in legal_actions(st) if a.kind == "use_potion" and a.args.get("potion_index") == force_potion_slot]
            if not acts:
                return None
            if len(acts) == 1:
                act = acts[0]
            else:
                # Target highest-HP living enemy (or lowest-HP if lethal? Highest-HP is best for debuffs/poison/damage in multi-enemy!)
                en_by_idx = {e["index"]: e for e in (st.get("enemies") or ()) if e.get("hp", 0) > 0}
                act = max(acts, key=lambda a: (en_by_idx.get(a.args.get("target_index"), {}).get("hp", 0), -a.args.get("target_index", 0)))
        else:
            act = _choose_no_potion(ctrl, st, game)
        nxt = game.step(act)
        ctrl.observe(st, act, nxt)
        st = nxt
    return False, 0, rounds


def _worker_run(args):
    bundle, seed, mode, run_idx = args
    ctrl = DeployedController.from_bundle(bundle, macro_seed=7103)
    records = []
    potion_catalog = {}
    tested_fights = 0

    with TemporaryDirectory() as tmp:
        with lease_native_session(
            WT, Path(tmp) / "g", ascension=10, host_path=os.environ["CSV2DEV_HOST"], act_list=mode, reuse_host=False
        ) as game:
            st = game.reset(seed)
            seen_fights = set()
            for _ in range(2500):
                if st.get("decision") == "game_over":
                    break
                if st.get("in_combat") and st.get("decision") == "combat_play":
                    ctx = st.get("context") or {}
                    act_num = int(ctx.get("act", 1))
                    fl = int(ctx.get("floor", 1))
                    room = ctx.get("room_type") or "Monster"
                    fkey = (act_num, fl)
                    pots = (st.get("player") or {}).get("potions") or ()
                    for p in pots:
                        pid = p["id"].split(".")[-1]
                        if pid not in potion_catalog:
                            potion_catalog[pid] = {
                                "target_type": p.get("target_type"),
                                "vars": p.get("vars") or {},
                            }
                    usable = [p for p in pots if p.get("can_use")]
                    if fkey not in seen_fights and usable and int(st.get("round", 1)) == 1:
                        seen_fights.add(fkey)
                        # Sample 100% of Elites/Bosses & Act 2/3, 35% of Act 1 Hallways
                        do_fork = (room in ("Elite", "Boss") or act_num >= 2 or (run_idx + fl) % 3 == 0)
                        if do_fork and tested_fights < 8:
                            tested_fights += 1
                            try:
                                fork = game.fork()
                                start_hp = int((st.get("player") or {}).get("hp", 0))
                                max_hp = int((st.get("player") or {}).get("max_hp", 70))
                                form = "+".join(sorted(e["id"].split(".")[-1] for e in st.get("enemies", ())))
                                # Arm B: SAVE (no potions)
                                ctrl_b = DeployedController.from_bundle(bundle, macro_seed=7103)
                                res_b = _play_single_fight_no_potions(game, st, ctrl_b, force_potion_slot=None)
                                if res_b is not None:
                                    win_b, hp_b, rnd_b = res_b
                                    # Deduplicate identical potion IDs in belt
                                    tried_ids = set()
                                    for p in usable:
                                        pid = p["id"].split(".")[-1]
                                        if pid in tried_ids:
                                            continue
                                        tried_ids.add(pid)
                                        st_a = game.restore(fork)
                                        ctrl_a = DeployedController.from_bundle(bundle, macro_seed=7103)
                                        res_a = _play_single_fight_no_potions(
                                            game, st_a, ctrl_a, force_potion_slot=p["index"]
                                        )
                                        if res_a is not None:
                                            win_a, hp_a, rnd_a = res_a
                                            records.append({
                                                "seed": seed,
                                                "act": act_num,
                                                "floor": fl,
                                                "room": room,
                                                "form": form,
                                                "potion": pid,
                                                "start_hp": start_hp,
                                                "max_hp": max_hp,
                                                "win_use": bool(win_a),
                                                "hp_use": int(hp_a),
                                                "win_save": bool(win_b),
                                                "hp_save": int(hp_b),
                                            })
                                st = game.restore(fork)
                            except Exception:
                                break

                act_obj = ctrl.choose(st, game)
                nxt = game.step(act_obj)
                ctrl.observe(st, act_obj, nxt)
                st = nxt

    return records, potion_catalog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=140)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = WT / "artifacts" / "v72-potion-counterfactual-20261126"
    out_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as tmp:
        bundle = build_v72_bundle(Path(tmp), "v72_res_smith", resilient=True, use_smith=True, use_remove_strike=True)
        tasks = [
            (bundle, f"POTCF_{'DEFAULT' if i % 2 == 0 else 'SEEDED'}_{i:04d}", "default" if i % 2 == 0 else "seeded", i)
            for i in range(args.runs)
        ]
        all_recs = []
        catalog = {}
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_worker_run, t) for t in tasks]):
                done += 1
                recs, cat = fut.result()
                all_recs.extend(recs)
                for k, v in cat.items():
                    if k not in catalog:
                        catalog[k] = v
                if done % 20 == 0 or done == len(tasks):
                    print(f"  [{done:3d}/{len(tasks)}] paired_forks={len(all_recs)} unique_potions={len(catalog)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Aggregate by room and by potion
    by_room = defaultdict(list)
    by_pot = defaultdict(list)
    by_pot_room = defaultdict(list)
    for r in all_recs:
        by_room[r["room"]].append(r)
        by_pot[r["potion"]].append(r)
        by_pot_room[(r["potion"], r["room"])].append(r)

    def summarize(arr):
        n = len(arr)
        both_win = [r for r in arr if r["win_use"] and r["win_save"]]
        d_win = sum(int(r["win_use"]) - int(r["win_save"]) for r in arr) / max(1, n)
        d_hp_bw = sum(r["hp_use"] - r["hp_save"] for r in both_win) / max(1, len(both_win)) if both_win else 0.0
        d_util = sum(
            ((r["hp_use"] + 35.0 * int(r["win_use"])) - (r["hp_save"] + 35.0 * int(r["win_save"])))
            for r in arr
        ) / max(1, n)
        return {
            "n": n,
            "n_both_win": len(both_win),
            "d_win_pct": round(100.0 * d_win, 2),
            "d_hp_both_win": round(d_hp_bw, 2),
            "d_util": round(d_util, 2),
            "win_save_pct": round(100.0 * sum(r["win_save"] for r in arr) / max(1, n), 1),
            "win_use_pct": round(100.0 * sum(r["win_use"] for r in arr) / max(1, n), 1),
        }

    print(f"\n=== COUNTERFACTUAL POTION FORKS SUMMARY (N={len(all_recs)} paired forks, {time.perf_counter()-t0:.1f}s) ===")
    print("\n--- BY ROOM TYPE ---")
    room_sum = {}
    for rm in ("Monster", "Elite", "Boss"):
        if by_room[rm]:
            s = summarize(by_room[rm])
            room_sum[rm] = s
            print(f"  {rm:8s}: n={s['n']:4d} | WR: {s['win_save_pct']:5.1f}% -> {s['win_use_pct']:5.1f}% (dWR={s['d_win_pct']:+5.2f}%) | dHP(both_win)={s['d_hp_both_win']:+5.2f} | dUtil={s['d_util']:+5.2f}")

    print("\n--- BY POTION (sorted by dUtil, n >= 5) ---")
    pot_sum = {}
    for pid, arr in sorted(by_pot.items(), key=lambda kv: -summarize(kv[1])["d_util"]):
        s = summarize(arr)
        pot_sum[pid] = s
        if s["n"] >= 5:
            boss_s = summarize(by_pot_room[(pid, "Boss")]) if by_pot_room[(pid, "Boss")] else None
            hall_s = summarize(by_pot_room[(pid, "Monster")]) if by_pot_room[(pid, "Monster")] else None
            b_str = f"Boss(n={boss_s['n']}, dHP={boss_s['d_hp_both_win']:+.1f}, dWR={boss_s['d_win_pct']:+.0f}%)" if boss_s else "Boss(-)"
            h_str = f"Hall(n={hall_s['n']}, dHP={hall_s['d_hp_both_win']:+.1f})" if hall_s else "Hall(-)"
            print(f"  {pid:24s}: n={s['n']:3d} | dHP={s['d_hp_both_win']:+5.2f} | dWR={s['d_win_pct']:+5.1f}% | dUtil={s['d_util']:+6.2f} | {h_str} | {b_str}")

    out_json = {
        "total_forks": len(all_recs),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "by_room": room_sum,
        "by_potion": pot_sum,
        "by_potion_room": {f"{p}:{rm}": summarize(arr) for (p, rm), arr in by_pot_room.items()},
        "catalog": catalog,
    }
    (out_dir / "summary.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
