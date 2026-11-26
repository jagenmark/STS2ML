"""Run BOTH paired human-replay micro benchmarks comparing v70 vs v72.3 on clean reload-free Strong-Human A10 runs:

Part 1 — Paired Encounters (`human_macro_bot_combat`):
  On all clean reload-free winning runs from the >40% WR cohort (~41 runs):
    - Strong Human (ground-truth HP loss per room bucket)
    - Human Macro + v70 Combat (baseline)
    - Human Macro + v72.3 Combat (new combat micro)
    - Autonomous v72.3 (Bot Macro + v72.3 Combat)

Part 2 — Exact Turn-by-Turn Mirror (`human_micro_mirror`):
  On all 55 clean reload-free runs from `human_micro_mirror.cohort()`,
  run `v72.3` and compare directly against saved `v70` results in `artifacts/human-micro-mirror-final.jsonl`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

from act3_overnight_v70 import build_v70_bundle
import human_macro_bot_combat as hmbc
import human_micro_mirror as hmm
from v72_resilient_csv32 import build_v72_bundle

WT = Path(r"C:\Users\gosee\.t3\worktrees\STS2ML\codex-a10-v68-human-ml--fe7a6f56de75ee4e")
V5E_BAL = WT / "docs" / "combat-search-v2" / "models" / "combat_value_v5e_bal.npz"


def _run_macro_pair_job(args):
    b_v70, b_v72, rh, fp = args
    _, seed, hf, hm70, _, _ = hmbc._run_seed_pair((b_v70, rh, fp, 0))
    _, _, _, hm72, _, bm72 = hmbc._run_seed_pair((b_v72, rh, fp, 0))
    return rh, seed, hf, hm70, hm72, bm72


def _summarize_mirror(records: list[dict]) -> dict:
    total_turns = 0
    diff_turns = 0
    hum_better = 0
    bot_better = 0
    same_hp = 0
    hp_delta_sum = 0.0
    cats = Counter()
    cats_hum_better = Counter()
    cats_bot_better = Counter()
    fallbacks = Counter()
    for rec in records:
        for t in rec.get("turns") or ():
            total_turns += 1
            if not t.get("diverge"):
                continue
            diff_turns += 1
            hhp = t.get("human_hp")
            bhp = t.get("bot_hp")
            d = (bhp - hhp) if (hhp is not None and bhp is not None) else 0
            hp_delta_sum += d
            if hhp is not None and bhp is not None:
                if hhp > bhp:
                    hum_better += 1
                elif bhp > hhp:
                    bot_better += 1
                else:
                    same_hp += 1
            # Categorize divergence reason
            fb = t.get("bot_fallback") or ""
            if fb:
                cat = "fallback"
                fallbacks[fb] += 1
            elif t.get("human_boundary"):
                cat = "human_boundary"
            elif t.get("human_witnessed"):
                cat = "human_lower_score" if (t.get("score_tie") is False) else "tie_or_other"
            else:
                cat = "not_witnessed"
            cats[cat] += 1
            if hhp is not None and bhp is not None:
                if hhp > bhp:
                    cats_hum_better[cat] += 1
                elif bhp > hhp:
                    cats_bot_better[cat] += 1
    return {
        "runs": len(records),
        "runs_with_turns": sum(1 for r in records if r.get("turns")),
        "total_turns": total_turns,
        "diff_turns": diff_turns,
        "human_more_hp": hum_better,
        "bot_more_hp": bot_better,
        "equal_hp": same_hp,
        "net_bot_minus_human_hp": round(hp_delta_sum, 1),
        "cats": dict(cats),
        "cats_human_more_hp": dict(cats_hum_better),
        "cats_bot_more_hp": dict(cats_bot_better),
        "top_fallbacks": fallbacks.most_common(10),
    }


def _hp_bucket_summary(fights_list: list[tuple]) -> dict:
    by_bkt = defaultdict(list)
    for f in fights_list:
        if len(f) == 4:
            a, bkt, hp, t = f
            by_bkt[(a, bkt)].append((hp, t, 1))
        else:
            a, bkt, _form, hp, t, won = f
            by_bkt[(a, bkt)].append((hp, t, won))
    out = {}
    for a in (1, 2, 3):
        for bkt in ("Weak", "Normal", "Elite", "Boss"):
            rows = by_bkt.get((a, bkt), [])
            if not rows:
                continue
            wins = [r for r in rows if r[2] == 1]
            out[f"A{a}_{bkt}"] = {
                "n": len(rows),
                "wins": len(wins),
                "wr": round(100.0 * len(wins) / len(rows), 1),
                "win_hp_loss": round(sum(r[0] for r in wins) / len(wins), 2) if wins else None,
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = WT / "artifacts" / "v723-human-benchmarks-20261126"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = hmm.cohort()
    win_rows = [r for r in rows if r[3]]
    print(
        f"Clean reload-free >40% WR cohort: {len(rows)} total runs ({len(win_rows)} wins)",
        flush=True,
    )

    with TemporaryDirectory() as tmp:
        tdp = Path(tmp)
        b_v70 = build_v70_bundle(
            tdp,
            "v70",
            model_path=V5E_BAL,
            use_pimc=True,
            value_v68=True,
            kaiser_pure_neural_v69=True,
        )
        b_v72 = build_v72_bundle(
            tdp,
            "v723",
            resilient=True,
            use_smith=True,
            use_remove_strike=True,
        )

        # ---------------- PART 1: Paired Encounters (Human Macro + v70 vs v72.3 vs Bot) ----------------
        print(
            f"\n=== PART 1: Paired Encounters on {len(win_rows)} reload-free Strong-Human wins (workers={args.workers}) ===",
            flush=True,
        )
        jobs1 = [
            (b_v70, b_v72, key, hmbc.RAW_DIR / f"{key}.jsonl.gz")
            for key, _, _, _ in win_rows
            if (hmbc.RAW_DIR / f"{key}.jsonl.gz").exists()
        ]
        hf_all, hm70_all, hm72_all, bm72_all = [], [], [], []
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_run_macro_pair_job, j) for j in jobs1]):
                done += 1
                rh, seed, hf, hm70, hm72, bm72 = fut.result()
                hf_all.extend(hf)
                hm70_all.append(hm70)
                hm72_all.append(hm72)
                bm72_all.append(bm72)
                if done % 10 == 0 or done == len(jobs1):
                    print(
                        f"  [P1 {done:2d}/{len(jobs1)}] {rh[:8]}: HM+v70={hm70['global_floor']:2d}(w={int(hm70['win'])}) "
                        f"| HM+v72.3={hm72['global_floor']:2d}(w={int(hm72['win'])}) "
                        f"| Bot72.3={bm72['global_floor']:2d}(w={int(bm72['win'])}) ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )

        def summ_arm(name, recs):
            n = len(recs)
            mf = statistics.mean(r["global_floor"] for r in recs)
            a1 = sum(r["a1_clear"] for r in recs)
            a2 = sum(r["a2_clear"] for r in recs)
            a3b1 = sum(any(b[0] == 3 for b in r["boss_fights"]) for r in recs)
            a3b2 = sum(sum(b[0] == 3 for b in r["boss_fights"]) >= 2 for r in recs)
            w = sum(r["win"] for r in recs)
            fid = sum(r["matched"] for r in recs) / max(1, sum(r["matched"] + r["fallbacks"] for r in recs))
            print(
                f"  {name:26s} | Mean={mf:5.2f} | A1={a1:2d}/{n} | A2={a2:2d}/{n} | "
                f"A3B1={a3b1:2d}/{n} | A3B2={a3b2:2d}/{n} | FULL WIN={w:2d}/{n} ({100*w/n:4.1f}%) | match={100*fid:4.1f}%"
            )
            return {
                "n": n,
                "mean_floor": round(mf, 3),
                "a1": a1,
                "a2": a2,
                "a3b1": a3b1,
                "a3b2": a3b2,
                "wins": w,
                "win_pct": round(100.0 * w / n, 1),
                "macro_match_pct": round(100.0 * fid, 1),
            }

        print("\n================ PART 1 SUMMARY (PAIRED ENCOUNTERS) ================")
        p1_summary = {
            "hm_v70": summ_arm("Human Macro + v70 Combat", hm70_all),
            "hm_v723": summ_arm("Human Macro + v72.3 Combat", hm72_all),
            "bot_v723": summ_arm("Bot Macro + v72.3 Combat", bm72_all),
            "hp_human": _hp_bucket_summary(hf_all),
            "hp_hm_v70": _hp_bucket_summary([f for r in hm70_all for f in r["fights"]]),
            "hp_hm_v723": _hp_bucket_summary([f for r in hm72_all for f in r["fights"]]),
            "hp_bot_v723": _hp_bucket_summary([f for r in bm72_all for f in r["fights"]]),
        }
        hmbc._print_hp_table("STRONG HUMAN (FACIT)", hf_all)
        hmbc._print_hp_table("HUMAN MACRO + v70 COMBAT", [f for r in hm70_all for f in r["fights"]])
        hmbc._print_hp_table("HUMAN MACRO + v72.3 COMBAT", [f for r in hm72_all for f in r["fights"]])
        hmbc._print_hp_table("BOT MACRO + v72.3 COMBAT", [f for r in bm72_all for f in r["fights"]])

        # ---------------- PART 2: Exact Turn-by-Turn Mirror (55 reload-free runs) ----------------
        t1 = time.perf_counter()
        print(
            f"\n=== PART 2: Exact Turn-by-Turn Mirror on {len(rows)} reload-free runs with v72.3 (workers={args.workers}) ===",
            flush=True,
        )
        mirror_out = out_dir / "human-micro-mirror-v723.jsonl"
        v723_records = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex, mirror_out.open("w", encoding="utf-8") as f:
            for idx, record in enumerate(ex.map(hmm.run, [(b_v72, row) for row in rows]), 1):
                v723_records.append(record)
                f.write(json.dumps(record) + "\n")
                f.flush()
                if idx % 15 == 0 or idx == len(rows):
                    print(f"  [P2 {idx:2d}/{len(rows)}] ({time.perf_counter()-t1:.0f}s)", flush=True)

        v723_mirror = _summarize_mirror(v723_records)
        v70_mirror_path = WT / "artifacts" / "human-micro-mirror-final.jsonl"
        v70_mirror = None
        if v70_mirror_path.exists():
            v70_recs = [json.loads(ln) for ln in v70_mirror_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            v70_mirror = _summarize_mirror(v70_recs)

        print("\n================ PART 2 SUMMARY (TURN-BY-TURN MIRROR) ================")
        if v70_mirror:
            print("  v70  :", json.dumps(v70_mirror))
        print("  v72.3:", json.dumps(v723_mirror))

        full_report = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "part1_paired_encounters": p1_summary,
            "part2_turn_mirror_v70": v70_mirror,
            "part2_turn_mirror_v723": v723_mirror,
        }
        (out_dir / "summary.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full benchmark report -> {out_dir / 'summary.json'} (total {(time.perf_counter()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
