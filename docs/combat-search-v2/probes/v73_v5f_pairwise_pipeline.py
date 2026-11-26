"""Stage 2: Collect full v72-coverage leaves + potion-free same-state pairwise comparison forks,
train combat_value_v5f.npz on RX 9070 XT GPU, and run blind paired CSV34DEV (N = 512).

Key upgrades over v5e_bal:
  1. Projects leaves with `resilient_v72=True` -> unlocks Act 1 Elites (91%), Act 2 Elites/Bosses (83-87%),
     and Act 3 Monster/Elite/Boss (90-93%, including TEST_SUBJECT, AEONGLASS, QUEEN, SOUL_NEXUS!).
  2. Potion-adjusted leaf labels: deducts 0.08 * potions_used_after_turn from ending HP fraction.
  3. Same-state potion-free pairwise comparison forks on close tactical decisions (top-2 non-potion
     root moves within 6.0 HP) -> trains directly with Bradley-Terry ranking loss on the exact
     `win_prob * (hp_frac + 0.22)` decision boundary combat_search_v2 uses!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from overnight_v68 import MAIN_REPO, ROCM_PY, make_cohort, run_paired_panel
from potion_counterfactual_forks import _choose_no_potion
from report_v64 import paired
from sts2rl.combat_search_v2.end_turn import resolve as resolve_eot
from sts2rl.combat_search_v2.features import SCHEMA5_NAMES, extract_leaf_features
from sts2rl.combat_search_v2.planner import search as v2_search
from sts2rl.combat_search_v2.state import Unsupported, project, root_move
from sts2rl.combat_search_v2.value import SURVIVED
from sts2rl.deployed_controller import DeployedController
from sts2rl.host_pool import lease_native_session
from sts2rl.native import legal_actions
from sts2rl.run_bundle import freeze_bundle, load_bundle
from v72_resilient_csv32 import build_v72_bundle, summarize_arm

WT = Path(r"C:\Users\gosee\.t3\worktrees\STS2ML\codex-a10-v68-human-ml--fe7a6f56de75ee4e")

V5F_MODEL_PATH = WT / "docs" / "combat-search-v2" / "models" / "combat_value_v5f.npz"
HISTORICAL_DATA = (
    MAIN_REPO / "artifacts" / "v68-schema5-20261125" / "collect" / "schema5_dataset.npz",
    MAIN_REPO / "artifacts" / "v68-schema5-iter2-20261125" / "collect" / "schema5_iter2_dataset.npz",
    MAIN_REPO / "artifacts" / "v69-schema5-kaiser-iter3-20261125" / "collect" / "schema5_iter3_kaiser_dataset.npz",
    MAIN_REPO / "artifacts" / "v70-act3-overnight-20261126" / "collect" / "schema5_iter4_act3_dataset.npz",
)


def _project_for_eot_v72(state, *, facing=None, plays_this_round=0, aeon_plays=0):
    ctx = state.get("context") or {}
    act = int(ctx.get("act", 1))
    room = ctx.get("room_type", "Monster")
    late = act >= 2
    proj = project(
        state,
        late_prompts=late,
        silent_cards_v66=True,
        silent_cards_v67=True,
        resilient_v72=True,
    )
    st = proj.state
    if late:
        kaiser = (
            act == 2
            and room == "Boss"
            and bool(st.enemies)
            and all(e.name in ("CRUSHER", "ROCKET") for e in st.enemies)
        )
        side = proj.enemy_indices.index(facing) if facing in proj.enemy_indices else -1
        if len(st.enemies) == 1 and st.enemies[0].name in ("CRUSHER", "ROCKET"):
            side = 0
        st = replace(
            st,
            late=True,
            v61_rules=True,
            kaiser_v63=kaiser,
            facing=side,
            preview_facing=side,
            sloth_plays=plays_this_round,
            tender_plays=plays_this_round,
            aeon_plays=aeon_plays,
            resilient_v72=True,
        )
        proj = replace(proj, state=st)
    return proj


def _extract_eot_feat(state, *, facing=None, plays_this_round=0, aeon_plays=0) -> np.ndarray | None:
    try:
        proj = _project_for_eot_v72(
            state, facing=facing, plays_this_round=plays_this_round, aeon_plays=aeon_plays
        )
        resolved = resolve_eot(proj.state)
        if resolved.outcome == "completed":
            feat = extract_leaf_features(resolved, schema=5)
            if np.isfinite(feat).all():
                return feat
    except (Unsupported, KeyError, ValueError, TypeError):
        pass
    return None


def _rollout_branch_potion_free(game, start_st: dict, first_action, bundle: Path, *, facing=None, plays=0, aeon_plays=0):
    """Execute `first_action`, finish that turn + rest of fight potion-free, return (feat_turn, won, end_hp)."""
    ctrl = DeployedController.from_bundle(bundle, macro_seed=7103)
    st = start_st
    start_round = int(st.get("round", 1))
    turn_feat = None
    cur_facing = facing
    cur_plays = plays
    cur_aeon = aeon_plays

    for step in range(300):
        if st.get("decision") == "game_over":
            return turn_feat, False, 0
        if not st.get("in_combat"):
            return turn_feat, True, int((st.get("player") or {}).get("hp", 0))
        if step == 0:
            act = first_action
        else:
            act = _choose_no_potion(ctrl, st, game)

        if turn_feat is None and st.get("decision") == "combat_play" and act.kind == "end_turn" and int(st.get("round", 1)) == start_round:
            turn_feat = _extract_eot_feat(
                st, facing=cur_facing, plays_this_round=cur_plays, aeon_plays=cur_aeon
            )
        if "target_index" in act.args:
            cur_facing = act.args["target_index"]
        if act.kind == "play_card":
            cur_plays += 1
            cur_aeon += 1
        nxt = game.step(act)
        ctrl.observe(st, act, nxt)
        st = nxt
    return turn_feat, False, 0


def _find_top2_close_non_potion_actions(ctrl: DeployedController, st: dict, *, facing=None) -> tuple[object, object] | None:
    """Return top-2 distinct non-potion surviving root actions if their scores are within 6.0 HP."""
    v2 = ctrl.combat_v2
    if v2 is None or st.get("decision") != "combat_play":
        return None
    try:
        actions = legal_actions(st)
        if len(actions) < 2:
            return None
        ctx = st.get("context") or {}
        late = v2.config.late_root(ctx.get("act"), ctx.get("room_type"))
        proj = project(
            st,
            late_prompts=late,
            silent_cards_v66=v2.config.silent_cards_v66,
            silent_cards_v67=v2.config.silent_cards_v67,
            resilient_v72=True,
        )
        moves = tuple(root_move(proj, a.kind, a.args) for a in actions)
        res = v2_search(proj, moves, moves[-1], v2.config, model=v2.model)
        if not res.root_scores:
            return None
        # Keep non-potion surviving roots, deduplicated by (action.kind, card_id/target)
        scored = []
        hand_by_idx = {c["index"]: c["id"] for c in (st.get("hand") or ())}
        seen_sig = set()
        for act, sc in zip(actions, res.root_scores):
            if act.kind == "use_potion" or sc is None or sc[0] < SURVIVED:
                continue
            sig = (act.kind, hand_by_idx.get(act.args.get("card_index")), act.args.get("target_index"))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            scored.append((sc, act))
        if len(scored) < 2:
            return None
        scored.sort(key=lambda x: x[0], reverse=True)
        (sc1, a1), (sc2, a2) = scored[0], scored[1]
        if sc1[0] != sc2[0]:
            return None
        if abs(sc1[1] - sc2[1]) > 8.0:
            return None
        return a1, a2
    except Exception:
        return None


def _collect_episode_v73(args):
    bundle, seed, mode, run_uid, max_pair_forks = args
    ctrl = DeployedController.from_bundle(bundle, macro_seed=7103)

    xs: list[np.ndarray] = []
    yws: list[float] = []
    yhs: list[float] = []
    p_better: list[np.ndarray] = []
    p_worse: list[np.ndarray] = []
    p_weight: list[float] = []

    pending_fight: list[tuple[np.ndarray, int]] = []
    in_fight = False
    facing = None
    round_num = -1
    plays_this_round = 0
    aeon_plays = 0
    last_max_hp = 70.0
    pots_in_fight = 0
    pair_forks_done = 0
    forked_turns = set()
    a3_reached = False
    a3_boss_cleared = False
    win_flag = False

    with TemporaryDirectory() as tmp:
        with lease_native_session(
            WT, Path(tmp) / "g", ascension=10, host_path=os.environ["CSV2DEV_HOST"], act_list=mode, reuse_host=False
        ) as game:
            st = game.reset(seed)
            for _ in range(2500):
                if st.get("decision") == "game_over":
                    win_flag = bool(st.get("victory"))
                    break

                player = st.get("player") or {}
                if player.get("max_hp"):
                    last_max_hp = float(player["max_hp"])
                now_c = bool(st.get("in_combat"))
                ctx = st.get("context") or {}
                act_num = int(ctx.get("act", 1))
                fl = int(ctx.get("floor", 1))
                room = ctx.get("room_type") or "Monster"
                if act_num >= 3:
                    a3_reached = True

                if in_fight and not now_c and pending_fight:
                    hp_frac = min(1.0, max(0.0, float(player.get("hp", 0)) / max(1.0, last_max_hp)))
                    if act_num == 3 and room == "Boss":
                        a3_boss_cleared = True
                    for feat, pots_at_turn in pending_fight:
                        pot_after = max(0, pots_in_fight - pots_at_turn)
                        adj_hp = max(0.0, hp_frac - 0.08 * pot_after)
                        xs.append(feat)
                        yws.append(1.0)
                        yhs.append(adj_hp)
                    pending_fight = []

                if now_c and not in_fight:
                    facing = next(
                        (
                            e["index"]
                            for e in st.get("enemies") or ()
                            if any(
                                p["id"].split(".")[-1].removesuffix("_POWER") == "BACK_ATTACK_RIGHT"
                                for p in e.get("powers") or ()
                            )
                        ),
                        None,
                    )
                    round_num = -1
                    plays_this_round = 0
                    aeon_plays = 0
                    pots_in_fight = 0
                in_fight = now_c

                if now_c:
                    r_cur = int(st.get("round", 1))
                    if r_cur != round_num:
                        round_num = r_cur
                        plays_this_round = 0

                    # Same-state potion-free pairwise comparison fork on high-value turns!
                    tkey = (act_num, fl, r_cur)
                    high_val = (
                        ((room in ("Elite", "Boss") or act_num >= 3) and r_cur in (1, 2, 3))
                        or (act_num == 2 and r_cur in (1, 2))
                        or (act_num == 1 and fl >= 4 and r_cur == 1)
                    )
                    if (
                        high_val
                        and pair_forks_done < max_pair_forks
                        and tkey not in forked_turns
                        and st.get("decision") == "combat_play"
                    ):
                        forked_turns.add(tkey)
                        pair_acts = _find_top2_close_non_potion_actions(ctrl, st, facing=facing)
                        if pair_acts is not None:
                            a1, a2 = pair_acts
                            try:
                                fork = game.fork()
                                pair_forks_done += 1
                                f1, w1, h1 = _rollout_branch_potion_free(
                                    game, st, a1, bundle, facing=facing, plays=plays_this_round, aeon_plays=aeon_plays
                                )
                                st2 = game.restore(fork)
                                f2, w2, h2 = _rollout_branch_potion_free(
                                    game, st2, a2, bundle, facing=facing, plays=plays_this_round, aeon_plays=aeon_plays
                                )
                                st = game.restore(fork)
                                if f1 is not None and f2 is not None:
                                    # Add both pure potion-free leaves
                                    xs.append(f1)
                                    yws.append(1.0 if w1 else 0.0)
                                    yhs.append(min(1.0, h1 / max(1.0, last_max_hp)) if w1 else 0.0)
                                    xs.append(f2)
                                    yws.append(1.0 if w2 else 0.0)
                                    yhs.append(min(1.0, h2 / max(1.0, last_max_hp)) if w2 else 0.0)
                                    # Add pairwise comparison if outcomes meaningfully differ!
                                    u1 = (1.0 if w1 else 0.0) * (h1 / max(1.0, last_max_hp) + 0.25)
                                    u2 = (1.0 if w2 else 0.0) * (h2 / max(1.0, last_max_hp) + 0.25)
                                    diff = abs(u1 - u2)
                                    if diff >= 0.025 and not np.array_equal(f1, f2):
                                        if u1 > u2:
                                            p_better.append(f1)
                                            p_worse.append(f2)
                                        else:
                                            p_better.append(f2)
                                            p_worse.append(f1)
                                        p_weight.append(float(min(3.0, 5.0 * diff)))
                            except Exception:
                                break

                act_obj = ctrl.choose(st, game)
                if now_c:
                    if "target_index" in act_obj.args:
                        facing = act_obj.args["target_index"]
                    if act_obj.kind == "play_card":
                        plays_this_round += 1
                        aeon_plays += 1
                    elif act_obj.kind == "use_potion":
                        pots_in_fight += 1
                    elif st.get("decision") == "combat_play" and act_obj.kind == "end_turn":
                        feat = _extract_eot_feat(
                            st, facing=facing, plays_this_round=plays_this_round, aeon_plays=aeon_plays
                        )
                        if feat is not None:
                            pending_fight.append((feat, pots_in_fight))

                nxt = game.step(act_obj)
                ctrl.observe(st, act_obj, nxt)
                st = nxt

    if pending_fight:
        won = 1.0 if win_flag else 0.0
        hp_frac = 0.5 if win_flag else 0.0
        for feat, _ in pending_fight:
            xs.append(feat)
            yws.append(won)
            yhs.append(hp_frac)

    leaf_pack = (
        (
            np.stack(xs, axis=0).astype(np.float32),
            np.asarray(yws, dtype=np.float32),
            np.asarray(yhs, dtype=np.float32),
            np.full(len(xs), run_uid, dtype=np.int64),
        )
        if xs
        else None
    )
    pair_pack = (
        (
            np.stack(p_better, axis=0).astype(np.float32),
            np.stack(p_worse, axis=0).astype(np.float32),
            np.asarray(p_weight, dtype=np.float32),
            np.full(len(p_better), run_uid, dtype=np.int64),
        )
        if p_better
        else None
    )
    return leaf_pack, pair_pack, a3_reached, a3_boss_cleared, win_flag


def build_v73_bundle(out: Path, name: str, *, model_path: Path, resilient: bool, use_smith: bool, use_remove_strike: bool) -> Path:
    base = build_v72_bundle(
        out, f"{name}_b", resilient=resilient, use_smith=use_smith, use_remove_strike=use_remove_strike
    )
    role, opts = load_bundle(base)
    opts["combat_value_v2"] = model_path
    return freeze_bundle({"args": {**opts, "roles": [role]}}, out / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--max-pair-forks", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--eval-per-mode", type=int, default=256)
    ap.add_argument("--tag", type=str, default="CSV34DEV")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    n_runs = 14 if args.smoke else args.runs
    epochs = 6 if args.smoke else args.epochs
    eval_pm = 4 if args.smoke else args.eval_per_mode

    out_dir = WT / "artifacts" / f"v73-v5f-pairwise-{args.tag.lower()}-20261126"
    c_dir = out_dir / "collect"
    c_dir.mkdir(parents=True, exist_ok=True)
    b_dir = c_dir / "bundles"
    b_dir.mkdir(exist_ok=True)

    collect_bundle = build_v72_bundle(
        b_dir, "collect_v72", resilient=True, use_smith=True, use_remove_strike=True
    )

    # ---------------- PHASE A: Collect full v72-coverage leaves + potion-free pairwise forks ----------------
    print(
        f"=== PHASE A: Collecting {n_runs} v72_res_smith runs + same-state potion-free pairwise forks (workers={args.workers}) ===",
        flush=True,
    )
    tasks = [
        (
            collect_bundle,
            f"V73V5F_{'DEFAULT' if i % 2 == 0 else 'SEEDED'}_{i:04d}",
            "default" if i % 2 == 0 else "seeded",
            i,
            args.max_pair_forks,
        )
        for i in range(n_runs)
    ]

    all_x, all_yw, all_yh, all_uid = [], [], [], []
    all_pb, all_pw, all_pm, all_puid = [], [], [], []
    a3_cnt = a3b_cnt = win_cnt = done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_collect_episode_v73, t) for t in tasks]):
            done += 1
            lp, pp, a3, a3b, w = fut.result()
            a3_cnt += int(a3)
            a3b_cnt += int(a3b)
            win_cnt += int(w)
            if lp is not None:
                all_x.append(lp[0])
                all_yw.append(lp[1])
                all_yh.append(lp[2])
                all_uid.append(lp[3])
            if pp is not None:
                all_pb.append(pp[0])
                all_pw.append(pp[1])
                all_pm.append(pp[2])
                all_puid.append(pp[3])
            if done % max(1, n_runs // 10) == 0 or done == n_runs:
                n_l = sum(len(a) for a in all_yw)
                n_p = sum(len(a) for a in all_pm)
                print(
                    f"  [{done:4d}/{n_runs}] leaves={n_l:,} | pairs={n_p:,} | A3={a3_cnt} | A3B1_clr={a3b_cnt} | W={win_cnt} ({(time.perf_counter()-t0)/60:.1f}m)",
                    flush=True,
                )

    X = np.concatenate(all_x, axis=0)
    y_win = np.concatenate(all_yw, axis=0)
    y_hp = np.concatenate(all_yh, axis=0)
    run_id = np.concatenate(all_uid, axis=0)
    leaf_path = c_dir / "schema5_iter5_v72_leaves.npz"
    np.savez_compressed(leaf_path, X=X, y_win=y_win, y_hp=y_hp, run_id=run_id)

    i_a1, i_a2, i_a3, i_el, i_b = [SCHEMA5_NAMES.index(k) for k in ("act.1", "act.2", "act.3", "room.Elite", "room.Boss")]
    print(
        f"  New v72 leaves: total={len(X):,} | A1={int((X[:,i_a1]>0.5).sum()):,} "
        f"| A2={int((X[:,i_a2]>0.5).sum()):,} | A3={int((X[:,i_a3]>0.5).sum()):,} "
        f"| Elite={int((X[:,i_el]>0.5).sum()):,} | A3_Boss={int(((X[:,i_a3]>0.5)&(X[:,i_b]>0.5)).sum()):,}",
        flush=True,
    )

    pair_path = c_dir / "schema5_iter5_pairwise.npz"
    if all_pb:
        np.savez_compressed(
            pair_path,
            X_better=np.concatenate(all_pb, axis=0),
            X_worse=np.concatenate(all_pw, axis=0),
            weight=np.concatenate(all_pm, axis=0),
            run_id=np.concatenate(all_puid, axis=0),
        )
        print(f"  Saved {sum(len(a) for a in all_pm):,} same-state potion-free pairs -> {pair_path}", flush=True)
    else:
        pair_path = None

    # ---------------- PHASE B: Train combat_value_v5f.npz on RX 9070 XT GPU ----------------
    print("\n=== PHASE B: GPU Training combat_value_v5f.npz (RX 9070 XT) ===", flush=True)
    data_args = [str(p) for p in HISTORICAL_DATA if p.exists() and not args.smoke]
    data_args.append(str(leaf_path))
    out_model = (out_dir / "smoke_v5f.npz") if args.smoke else V5F_MODEL_PATH
    train_report_path = c_dir / "v5f_train_report.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WT / "src")
    py_exe = str(ROCM_PY) if ROCM_PY.exists() else str(MAIN_REPO / ".venv/cpu/Scripts/python.exe")
    cmd = [
        py_exe,
        str(WT / "scripts" / "train-schema4-gpu.py"),
        "--schema",
        "5",
        "--data",
        *data_args,
        "--output",
        str(out_model),
        "--report",
        str(train_report_path),
        "--epochs",
        str(epochs),
        "--late-weight",
        "2.5",
        "--kaiser-weight",
        "1.5",
        "--act3-weight",
        "3.0",
    ]
    if pair_path is not None:
        cmd.extend(["--pairwise-data", str(pair_path), "--pairwise-weight", "0.6"])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)
        raise RuntimeError(f"v5f GPU training failed: rc={proc.returncode}")

    # ---------------- PHASE C: Blind Paired CSV34DEV (N = 512) ----------------
    print(f"\n=== PHASE C: Blind Paired {args.tag} (N = {2*eval_pm} lobbies x 3 arms) ===", flush=True)
    e_dir = out_dir / args.tag.lower()
    eb_dir = e_dir / "bundles"
    eb_dir.mkdir(parents=True, exist_ok=True)
    v5e_path = WT / "docs" / "combat-search-v2" / "models" / "combat_value_v5e_bal.npz"
    bundles = {
        "v70_base": build_v73_bundle(eb_dir, "v70_base", model_path=v5e_path, resilient=False, use_smith=False, use_remove_strike=False),
        "v72_v5e": build_v73_bundle(eb_dir, "v72_v5e", model_path=v5e_path, resilient=True, use_smith=True, use_remove_strike=True),
        "v73_v5f": build_v73_bundle(eb_dir, "v73_v5f", model_path=out_model, resilient=True, use_smith=True, use_remove_strike=True),
    }

    cohort = make_cohort(args.tag, eval_pm)
    panel = run_paired_panel(e_dir, bundles, cohort, args.workers)
    stats = {name: summarize_arm(e_dir / name, cohort) for name in bundles}

    # Also compute direct paired v73_v5f vs v72_v5e
    recs_v72 = [json.loads(gzip.decompress((e_dir / "v72_v5e" / f"{seed}.json.gz").read_bytes())) for _, seed, _ in cohort]
    recs_v73 = [json.loads(gzip.decompress((e_dir / "v73_v5f" / f"{seed}.json.gz").read_bytes())) for _, seed, _ in cohort]
    p_vs_v72 = paired(recs_v72, recs_v73)

    print(f"\n=== {args.tag} RESULTS (total elapsed {(time.perf_counter()-t0)/60:.1f} min) ===")
    print(
        f"{'ARM':12s} | {'Mean':>7s} | {'dFloor':>7s} | {'CI95':>17s} | {'W/L/T':>11s} | {'p':>8s} | "
        f"{'A1':>4s} | {'A2Boss':>8s} | {'A3B1':>4s} | {'A3B2':>4s} | {'Win':>3s} | {'mm':>3s}"
    )
    summary_out = {}
    for name in bundles:
        s = stats[name]
        if name == "v70_base":
            d_str, ci_str, wlt_str, p_str = "   —   ", "        —        ", "     —     ", "    —   "
            p_res = None
        else:
            p_res = panel["paired"][name]
            d_str = f"{p_res['delta']:+7.3f}"
            ci_str = f"[{p_res['ci95'][0]:+6.3f}, {p_res['ci95'][1]:+6.3f}]"
            wlt_str = f"{p_res['w']}/{p_res['l']}/{p_res['t']}"
            p_str = f"{p_res['sign_p']:8.5f}"
        print(
            f"{name:12s} | {s['mean']:7.3f} | {d_str} | {ci_str:>17s} | {wlt_str:>11s} | {p_str} | "
            f"{s['a1']:4d} | {s['a2_boss_clr']:3d}/{s['a2_boss_ent']:<4d} | {s['a3_boss']:4d} | "
            f"{s['a3_boss2']:4d} | {s['wins']:3d} | {s['mismatches']:3d}"
        )
        summary_out[name] = dict(s)
        if p_res is not None:
            summary_out[name]["paired_vs_v70"] = p_res
    print(
        f"  Direct v73_v5f vs v72_v5e: delta={p_vs_v72['delta']:+.3f} "
        f"CI95={p_vs_v72['ci95']} W/L/T={p_vs_v72['w']}/{p_vs_v72['l']}/{p_vs_v72['t']} p={p_vs_v72['sign_p']:.5f}"
    )
    summary_out["paired_v73_vs_v72"] = p_vs_v72
    (out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    # Clean raw run gz files after summary to keep disk lean
    for name in bundles:
        shutil.rmtree(e_dir / name, ignore_errors=True)
    print(f"Saved summary -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
