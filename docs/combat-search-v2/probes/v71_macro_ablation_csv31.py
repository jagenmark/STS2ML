"""CSV31DEV (N = 512 paired lobbies): Human-ML Macro Ablation on top of v70_v5e_bal_pure.

Isolates and combines our newly trained Human-ML macro components on blind seeds:
  1. base      : v70_v5e_bal_pure (current champion)
  2. camp_rem  : base + Human-ML Campfire (smith_bias=-0.35) + Human-ML Smith Target + Strike-before-Defend Remove/Transform
  3. route_hml : base + Human-ML DAG Router (elite_caution=0.5, act23_elite_caution=0.8)
  4. macro_all : base + route_hml + camp_rem combined

Run:
  python docs/combat-search-v2/probes/v71_macro_ablation_csv31.py --workers 12 --per-mode 256
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

from act3_overnight_v70 import build_v70_bundle
from overnight_v68 import make_cohort, run_paired_panel
from report_v64 import paired
from sts2rl.human_ml_macro import DEFAULT_MACRO_MODEL_PATH
from sts2rl.run_bundle import freeze_bundle, load_bundle
from v64 import ROOT

V5E_BAL_PATH = ROOT / "docs" / "combat-search-v2" / "models" / "combat_value_v5e_bal.npz"


def build_v71_macro_bundle(
    out: Path,
    name: str,
    *,
    use_route: bool = False,
    elite_caution: float = 0.5,
    act23_elite_caution: float = 0.8,
    use_camp: bool = False,
    camp_smith_bias: float = -0.35,
    use_smith: bool = False,
    use_remove_strike: bool = False,
) -> Path:
    base_policy = build_v70_bundle(
        out,
        f"{name}_v70base",
        model_path=V5E_BAL_PATH,
        use_pimc=True,
        value_v68=True,
        kaiser_pure_neural_v69=True,
    )
    if not (use_route or use_camp or use_smith or use_remove_strike):
        return base_policy

    role, opts = load_bundle(base_policy)
    if use_route or use_camp or use_smith:
        opts["human_ml_macro_model"] = DEFAULT_MACRO_MODEL_PATH

    if use_route:
        for rk in ("room_model", "late_room_model"):
            if rk in opts:
                rdata = json.loads(Path(opts[rk]).read_bytes())
                rdata["human_ml_route_v71"] = True
                rdata["human_ml_elite_caution"] = float(elite_caution)
                rdata["human_ml_act23_elite_caution"] = float(act23_elite_caution)
                rp = out / f"{name}_{rk}.json"
                rp.write_text(json.dumps(rdata, indent=2) + "\n", encoding="utf-8", newline="\n")
                opts[rk] = rp

    if use_camp or use_smith or use_remove_strike:
        ddata = json.loads(Path(opts["deck_model"]).read_bytes())
        if use_camp:
            ddata["human_ml_camp_v71"] = True
            ddata["human_ml_camp_smith_bias"] = float(camp_smith_bias)
        if use_smith:
            ddata["human_ml_smith_v71"] = True
        if use_remove_strike:
            ddata["remove_strike_priority_v71"] = True
        dp = out / f"{name}_deck.json"
        dp.write_text(json.dumps(ddata, indent=2) + "\n", encoding="utf-8", newline="\n")
        opts["deck_model"] = dp

    return freeze_bundle({"args": {**opts, "roles": [role]}}, out / name)


def summarize_arm(arm_dir: Path, cohort: list[tuple[int, str, str]]) -> dict:
    floors = []
    a1 = a2 = a3_boss = a3_boss2 = wins = 0
    a2_boss_ent = a2_boss_clr = 0
    a2_elites = a3_elites = 0
    n_a2 = n_a3 = 0
    mm = 0
    boss_rec = Counter()
    for _, seed, _ in cohort:
        p = arm_dir / f"{seed}.json.gz"
        r = json.loads(gzip.decompress(p.read_bytes()))
        gf = 17 * (r["act"] - 1) + r["floor"]
        floors.append(gf)
        if r.get("a1_clear"):
            a1 += 1
            n_a2 += 1
        if r.get("a2_clear"):
            a2 += 1
            n_a3 += 1
        if r.get("win"):
            wins += 1
        mm += len(r.get("mismatches") or ())
        lfs = r.get("late_fights") or []
        a2_elites += sum(1 for lf in lfs if lf[0] == 2 and lf[2] == "Elite")
        a3_elites += sum(1 for lf in lfs if lf[0] == 3 and lf[2] == "Elite")
        for lf in lfs:
            if lf[0] == 2 and lf[2] == "Boss":
                a2_boss_ent += 1
                if lf[5]:
                    a2_boss_clr += 1
                boss_rec[f"A2:{lf[3]}:ent"] += 1
                if lf[5]:
                    boss_rec[f"A2:{lf[3]}:win"] += 1
            elif lf[0] == 3 and lf[2] == "Boss":
                boss_rec[f"A3:{lf[3]}:ent"] += 1
                if lf[5]:
                    boss_rec[f"A3:{lf[3]}:win"] += 1
        b3 = [b for b in (r.get("boss_fights") or []) if b[0] == 3]
        if b3:
            a3_boss += 1
        if len(b3) >= 2:
            a3_boss2 += 1

    return {
        "n": len(floors),
        "mean": sum(floors) / max(1, len(floors)),
        "floors": floors,
        "a1": a1,
        "a2": a2,
        "a2_boss_ent": a2_boss_ent,
        "a2_boss_clr": a2_boss_clr,
        "a3_boss": a3_boss,
        "a3_boss2": a3_boss2,
        "wins": wins,
        "mismatches": mm,
        "a2_elites_per_a2": a2_elites / max(1, n_a2),
        "a3_elites_per_a3": a3_elites / max(1, n_a3),
        "boss_rec": dict(boss_rec),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per-mode", type=int, default=256)
    ap.add_argument("--tag", type=str, default="CSV31DEV")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = ROOT / "artifacts" / f"v71-macro-{args.tag.lower()}-20261126"
    out_dir.mkdir(parents=True, exist_ok=True)
    bdir = out_dir / "bundles"
    bdir.mkdir(exist_ok=True)

    bundles = {
        "base": build_v71_macro_bundle(bdir, "base"),
        "camp_rem": build_v71_macro_bundle(
            bdir,
            "camp_rem",
            use_camp=True,
            camp_smith_bias=-0.35,
            use_smith=True,
            use_remove_strike=True,
        ),
        "route_hml": build_v71_macro_bundle(
            bdir,
            "route_hml",
            use_route=True,
            elite_caution=0.5,
            act23_elite_caution=0.8,
        ),
        "macro_all": build_v71_macro_bundle(
            bdir,
            "macro_all",
            use_route=True,
            elite_caution=0.5,
            act23_elite_caution=0.8,
            use_camp=True,
            camp_smith_bias=-0.35,
            use_smith=True,
            use_remove_strike=True,
        ),
    }

    cohort = make_cohort(args.tag, args.per_mode)
    print(f"=== Running {args.tag} ({len(cohort)} paired lobbies x {len(bundles)} arms, workers={args.workers}) ===", flush=True)
    panel = run_paired_panel(out_dir, bundles, cohort, args.workers)

    stats = {name: summarize_arm(out_dir / name, cohort) for name in bundles}

    print(f"\n=== {args.tag} RESULTS (elapsed {(time.perf_counter()-t0)/60:.1f} min) ===")
    print(
        f"{'ARM':12s} | {'Mean':>7s} | {'dFloor':>7s} | {'CI95':>17s} | {'W/L/T':>11s} | {'p':>8s} | "
        f"{'A1':>4s} | {'A2Boss':>8s} | {'A3B1':>4s} | {'A3B2':>4s} | {'Win':>3s} | {'A2El':>4s} | {'A3El':>4s} | {'mm':>3s}"
    )
    summary_out = {}
    for name in bundles:
        s = stats[name]
        if name == "base":
            d_str, ci_str, wlt_str, p_str = "   —   ", "        —        ", "     —     ", "    —   "
            p_res = None
        else:
            p_res = panel["paired"][name]
            d_str = f"{p_res['difference']:+7.3f}"
            ci_str = f"[{p_res['ci95'][0]:+6.3f}, {p_res['ci95'][1]:+6.3f}]"
            wlt_str = f"{p_res['wins']}/{p_res['losses']}/{p_res['ties']}"
            p_str = f"{p_res['sign_p']:8.5f}"
        print(
            f"{name:12s} | {s['mean']:7.3f} | {d_str} | {ci_str:>17s} | {wlt_str:>11s} | {p_str} | "
            f"{s['a1']:4d} | {s['a2_boss_clr']:3d}/{s['a2_boss_ent']:<4d} | {s['a3_boss']:4d} | "
            f"{s['a3_boss2']:4d} | {s['wins']:3d} | {s['a2_elites_per_a2']:4.2f} | {s['a3_elites_per_a3']:4.2f} | {s['mismatches']:3d}"
        )
        summary_out[name] = {k: v for k, v in s.items() if k != "floors"}
        if p_res is not None:
            summary_out[name]["paired_vs_base"] = p_res

    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved summary -> {sum_path}")


if __name__ == "__main__":
    main()
