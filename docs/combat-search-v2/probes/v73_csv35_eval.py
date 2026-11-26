"""Blind paired CSV35DEV (N = 512 lobbies = 256 default + 256 seeded):
Compare champion v72_v5e against clean retrained v5f_bal and v5f_pair + FOUL_POTION/shop_potions_v73.

Arms:
  1. v72_v5e      : v72.2 calibrated potions + combat_value_v5e_bal.npz (current champion)
  2. v73_v5f_bal  : v72.2 + shop_potions_v73 + combat_value_v5f_bal.npz (607k leaves, balanced weights)
  3. v73_v5f_pair : v72.2 + shop_potions_v73 + combat_value_v5f_pair.npz (607k leaves + 1,265 gentle pairs)
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil
import time

from overnight_v68 import make_cohort, run_paired_panel
from report_v64 import paired
from sts2rl.run_bundle import freeze_bundle, load_bundle
from v72_resilient_csv32 import build_v72_bundle, summarize_arm

WT = Path(r"C:\Users\gosee\.t3\worktrees\STS2ML\codex-a10-v68-human-ml--fe7a6f56de75ee4e")
MODELS = WT / "docs" / "combat-search-v2" / "models"


def build_arm_bundle(
    out: Path,
    name: str,
    *,
    model_path: Path,
    shop_potions_v73: bool = False,
) -> Path:
    base = build_v72_bundle(
        out,
        f"{name}_b",
        resilient=True,
        use_smith=True,
        use_remove_strike=True,
    )
    role, opts = load_bundle(base)
    opts["combat_value_v2"] = model_path
    if shop_potions_v73:
        ddata = json.loads(Path(opts["deck_model"]).read_bytes())
        merch = dict(ddata.get("merchant") or {"reserve": 1.0, "permanent": 1.0})
        merch["shop_potions_v73"] = True
        ddata["merchant"] = merch
        dp = out / f"{name}_deck.json"
        dp.write_text(json.dumps(ddata, indent=2) + "\n", encoding="utf-8", newline="\n")
        opts["deck_model"] = dp
    frozen = freeze_bundle({"args": {**opts, "roles": [role]}}, out / name)
    _, loaded = load_bundle(frozen)
    assert Path(loaded["combat_value_v2"]).read_bytes() == model_path.read_bytes(), (
        f"Bundle {name} did not embed expected value model {model_path}"
    )
    return frozen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per-mode", type=int, default=256)
    ap.add_argument("--tag", type=str, default="CSV35DEV")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = WT / "artifacts" / f"v73-{args.tag.lower()}-20261126"
    out_dir.mkdir(parents=True, exist_ok=True)
    bdir = out_dir / "bundles"
    bdir.mkdir(exist_ok=True)

    bundles = {
        "v72_v5e": build_arm_bundle(
            bdir, "v72_v5e", model_path=MODELS / "combat_value_v5e_bal.npz", shop_potions_v73=False
        ),
        "v73_v5f_bal": build_arm_bundle(
            bdir, "v73_v5f_bal", model_path=MODELS / "combat_value_v5f_bal.npz", shop_potions_v73=True
        ),
        "v73_v5f_pair": build_arm_bundle(
            bdir, "v73_v5f_pair", model_path=MODELS / "combat_value_v5f_pair.npz", shop_potions_v73=True
        ),
    }

    cohort = make_cohort(args.tag, args.per_mode)
    print(
        f"=== Running {args.tag} ({len(cohort)} paired lobbies x {len(bundles)} arms, workers={args.workers}) ===",
        flush=True,
    )
    panel = run_paired_panel(out_dir, bundles, cohort, args.workers)
    stats = {name: summarize_arm(out_dir / name, cohort) for name in bundles}

    # Direct paired comparison between v73_v5f_pair vs v73_v5f_bal
    recs_bal = [json.loads(gzip.decompress((out_dir / "v73_v5f_bal" / f"{seed}.json.gz").read_bytes())) for _, seed, _ in cohort]
    recs_pair = [json.loads(gzip.decompress((out_dir / "v73_v5f_pair" / f"{seed}.json.gz").read_bytes())) for _, seed, _ in cohort]
    p_pair_vs_bal = paired(recs_bal, recs_pair)

    print(f"\n=== {args.tag} RESULTS (elapsed {(time.perf_counter()-t0)/60:.1f} min) ===")
    print(
        f"{'ARM':14s} | {'Mean':>7s} | {'dFloor':>7s} | {'CI95':>17s} | {'W/L/T':>11s} | {'p':>8s} | "
        f"{'A1':>4s} | {'A2Boss':>8s} | {'A3B1':>4s} | {'A3B2':>4s} | {'Win':>3s} | {'mm':>3s}"
    )
    summary_out = {}
    for name in bundles:
        s = stats[name]
        if name == "v72_v5e":
            d_str, ci_str, wlt_str, p_str = "   —   ", "        —        ", "     —     ", "    —   "
            p_res = None
        else:
            p_res = panel["paired"][name]
            d_str = f"{p_res['delta']:+7.3f}"
            ci_str = f"[{p_res['ci95'][0]:+6.3f}, {p_res['ci95'][1]:+6.3f}]"
            wlt_str = f"{p_res['w']}/{p_res['l']}/{p_res['t']}"
            p_str = f"{p_res['sign_p']:8.5f}"
        print(
            f"{name:14s} | {s['mean']:7.3f} | {d_str} | {ci_str:>17s} | {wlt_str:>11s} | {p_str} | "
            f"{s['a1']:4d} | {s['a2_boss_clr']:3d}/{s['a2_boss_ent']:<4d} | {s['a3_boss']:4d} | "
            f"{s['a3_boss2']:4d} | {s['wins']:3d} | {s['mismatches']:3d}"
        )
        summary_out[name] = dict(s)
        if p_res is not None:
            summary_out[name]["paired_vs_v72_v5e"] = p_res
    print(
        f"  Direct v73_v5f_pair vs v73_v5f_bal: delta={p_pair_vs_bal['delta']:+.3f} "
        f"CI95={p_pair_vs_bal['ci95']} W/L/T={p_pair_vs_bal['w']}/{p_pair_vs_bal['l']}/{p_pair_vs_bal['t']} "
        f"p={p_pair_vs_bal['sign_p']:.5f}"
    )
    summary_out["paired_pair_vs_bal"] = p_pair_vs_bal
    (out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")

    # Disk hygiene: remove raw .json.gz folders once summary.json is written
    for name in bundles:
        shutil.rmtree(out_dir / name, ignore_errors=True)
    print(f"Saved summary -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
