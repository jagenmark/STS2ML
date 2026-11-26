"""Causal Decomposition Benchmark: Human Macro + Bot Combat Micro on Exact Strong-Human A10 Winning Seeds.

Because STS2 uses separate RNG streams for macro (map/rewards/shops/events) vs combat
(shuffles/monster AI), we can deterministically replay a Strong Human A10 winning seed
in `Sts2Headless.dll`, feeding the Human's EXACT macro choices (map, elites, card rewards,
shops, removes, transforms, campfires, upgrades, events) while letting our Bot
(`v70_v5e_bal_pure`) play 100% of combat micro!

Comparing on the exact same N Strong-Human winning seeds:
  1. Strong Human (facit: 100% Win, exact HP loss per room bucket)
  2. Human Macro + Bot Combat (`v70_v5e_bal_pure` playing Human's deck/relics/route)
  3. Bot Macro + Bot Combat (`v70_v5e_bal_pure` full autonomous run on the exact same seeds)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import glob
import gzip
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
MAIN_REPO = Path(r"C:\Users\gosee\Documents\codex\2026-10-26\new-chat\STS2ML")
RAW_DIR = MAIN_REPO / "data" / "replays" / "silent-a10" / "raw"

for p in (str(ROOT / "src"), str(ROOT / "docs" / "combat-search-v2" / "probes")):
    if p not in sys.path:
        sys.path.insert(0, p)

from sts2rl.native import legal_actions, selected_cards
from sts2rl.run_bundle import load_bundle
from sts2rl.run_evaluation import play_episode
from sts2rl.run_policy import RunWeights


def _entity(v):
    if not isinstance(v, str) or not v:
        return ""
    return v.rsplit(".", 1)[-1].upper()


def _load_events(fp: Path):
    raw = fp.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]


def _act_floor_map(events: list[dict]) -> dict[int, tuple[int, int]]:
    """Map global replay floor -> (act, act_local_floor) matching Sts2Headless context."""
    act_start_floor = {1: 0}
    cur_act = 1
    for ev in events:
        if ev.get("t") == "act":
            a = int(ev.get("act") or 1)
            fl = int(ev.get("floor") or 0)
            act_start_floor[a] = fl
            cur_act = a
    mapping = {}
    for ev in events:
        a = int(ev.get("act") or 0)
        fl = ev.get("floor")
        if a in (1, 2, 3) and isinstance(fl, int):
            base = act_start_floor.get(a, 0)
            local = fl - base
            if local <= 0 and fl > 0:
                local = fl
            mapping[(a, fl)] = local
    return mapping


def parse_human_macro_plan(events: list[dict]) -> dict:
    """Extract ordered per-(act, act_floor) human macro choices + ground-truth human combat HP loss."""
    fl_map = _act_floor_map(events)

    def loc_key(ev):
        a = int(ev.get("act") or 1)
        fl = int(ev.get("floor") or 1)
        return (a, fl_map.get((a, fl), fl))

    map_choices: dict[tuple[int, int], deque] = defaultdict(deque)
    event_choices: dict[tuple[int, int], deque] = defaultdict(deque)
    card_reward_choices: dict[tuple[int, int], deque] = defaultdict(deque)
    rest_choices: dict[tuple[int, int], deque] = defaultdict(deque)
    card_select_choices: dict[tuple[int, int], deque] = defaultdict(deque)
    shop_actions: dict[tuple[int, int], deque] = defaultdict(deque)

    # Pre-index reward acquisitions & picks by decision_id
    acq_by_dec: dict[int, str] = {}
    picks_by_dec: dict[int, list[str]] = {}
    outcomes_by_dec: dict[int, dict] = {}
    for ev in events:
        t = ev.get("t")
        did = ev.get("decision_id")
        if t == "acquire" and did is not None and ev.get("source") == "reward":
            acq_by_dec[did] = _entity(ev.get("id"))
        elif t == "pick" and did is not None:
            cids = [_entity(c.get("id")) for c in (ev.get("cards") or []) if _entity(c.get("id"))]
            if cids:
                picks_by_dec[did] = cids
        elif t == "outcome" and did is not None:
            outcomes_by_dec[did] = ev

    in_shop_key = None
    in_combat = False
    combat_starts = {}
    human_fights = []  # (act, bkt, hp_lost, turns)

    for i, ev in enumerate(events):
        t = ev.get("t")
        k = loc_key(ev)
        if t == "combat_start":
            in_combat = True
            cid = ev.get("combat_id")
            enc = str(ev.get("encounter") or "").upper()
            act = int(ev.get("act") or 1)
            bkt = (
                "Boss"
                if "BOSS" in enc
                else "Elite"
                if "ELITE" in enc
                else "Weak"
                if "WEAK" in enc
                else "Normal"
            )
            if cid:
                combat_starts[cid] = (act, bkt)
        elif t == "combat_end":
            in_combat = False
            cid = ev.get("combat_id")
            if cid in combat_starts and str(ev.get("result") or "").lower() == "victory":
                a, bkt = combat_starts[cid]
                if ev.get("hp_lost_total") is not None:
                    human_fights.append(
                        (a, bkt, max(0, int(ev["hp_lost_total"])), int(ev.get("rounds") or ev.get("turns") or 1))
                    )
        elif t == "room" and ev.get("room_type") == "shop":
            in_shop_key = k
        elif t == "room_exit" and ev.get("kind") == "merchant":
            in_shop_key = None
        elif t == "buy":
            sk = in_shop_key or k
            kind = ev.get("kind")
            eid = _entity(ev.get("id"))
            if kind == "card" and eid:
                shop_actions[sk].append(("buy_card", eid))
            elif kind == "relic" and eid:
                shop_actions[sk].append(("buy_relic", eid))
            elif kind == "potion" and eid:
                shop_actions[sk].append(("buy_potion", eid))
        elif t == "rest":
            opt = (ev.get("option") or "").upper()
            if opt == "REST":
                opt = "HEAL"
            if opt:
                rest_choices[k].append(opt)
        elif t == "pick" and ev.get("decision_id") is None and not in_combat:
            cids = [_entity(c.get("id")) for c in (ev.get("cards") or []) if _entity(c.get("id"))]
            if cids:
                card_select_choices[k].append(cids)
        elif t == "decision":
            dt = ev.get("decision_type")
            did = ev.get("decision_id")
            if dt == "map_node":
                out = outcomes_by_dec.get(did)
                coord = (out or {}).get("option_id")
                if not coord:
                    for j in range(i + 1, min(len(events), i + 12)):
                        if events[j].get("t") == "room" and events[j].get("coord"):
                            coord = events[j]["coord"]
                            break
                if coord and "," in coord:
                    c_s, r_s = coord.split(",", 1)
                    map_choices[k].append((int(r_s), int(c_s)))
            elif dt == "event":
                out = outcomes_by_dec.get(did)
                if out and out.get("option_id"):
                    event_choices[k].append(str(out["option_id"]))
            elif dt == "card_reward":
                chosen = acq_by_dec.get(did)
                if chosen is None and did in picks_by_dec:
                    chosen = picks_by_dec[did][0]
                card_reward_choices[k].append(chosen)  # None means skip
            elif dt and dt.startswith("deck_select_"):
                if dt == "deck_select_remove" and in_shop_key == k:
                    shop_actions[k].append(("remove_card", None))
                cids = picks_by_dec.get(did)
                if cids:
                    card_select_choices[k].append(cids)

    act1_name = next((x.get("name") for x in events if x.get("t") == "act" and x.get("act") == 1), "")
    return {
        "seed": events[0]["seed"],
        "act1_name": act1_name,
        "map_choices": map_choices,
        "event_choices": event_choices,
        "card_reward_choices": card_reward_choices,
        "rest_choices": rest_choices,
        "card_select_choices": card_select_choices,
        "shop_actions": shop_actions,
        "human_fights": human_fights,
    }


def select_strong_human_wins(limit: int = 30) -> list[tuple[str, Path]]:
    listings = {}
    for fp in sorted(glob.glob(str(RAW_DIR / "listings" / "pass-*-page-*.json"))):
        for row in json.loads(Path(fp).read_text(encoding="utf-8")).get("runs", []):
            if rh := row.get("run_hash"):
                listings[rh] = row

    clean = []
    p_runs, p_wins = Counter(), Counter()
    for fp in sorted(RAW_DIR.glob("*.jsonl.gz")):
        rh = fp.name.removesuffix(".jsonl.gz")
        meta = listings.get(rh, {})
        try:
            ev = _load_events(fp)
        except Exception:
            continue
        if not ev or ev[0].get("t") != "header":
            continue
        h = ev[0]
        if h.get("build_id") != "v0.111.0" or _entity(h.get("character")) != "SILENT" or h.get("ascension") != 10:
            continue
        if h.get("player_count") != 1 or h.get("game_mode") != "standard" or h.get("modifiers"):
            continue
        mods = h.get("mods", [])
        if not isinstance(mods, list) or any(
            not isinstance(m, dict) or m.get("affects_gameplay") is not False for m in mods
        ):
            continue
        if h.get("full_console") is True or any(x.get("t") == "console" for x in ev):
            continue
        if not h.get("seed"):
            continue
        win = None
        for x in reversed(ev):
            if x.get("t") == "end":
                tr = x.get("terminal_reason")
                if tr == "victory":
                    win = 1
                elif tr in ("death", "abandoned"):
                    win = 0
                break
        if win is None and "win" in meta:
            win = int(bool(meta["win"]))
        win = 0 if win is None else win
        pid = meta.get("player_token") or meta.get("username") or f"anon:{rh}"
        p_runs[pid] += 1
        p_wins[pid] += win
        clean.append((rh, fp, ev, pid, win))

    strong_pids = {pid for pid, n in p_runs.items() if n >= 5 and (p_wins[pid] / n) >= 0.40}
    chosen = []
    for rh, fp, ev, pid, win in clean:
        if pid not in strong_pids or not win:
            continue
        if not any(x.get("t") == "map" for x in ev) or not any(x.get("t") == "combat_start" for x in ev):
            continue
        chosen.append((rh, fp))
        if len(chosen) >= limit:
            break
    return chosen


def _run_seed_pair(args):
    bundle, rh, fp, emergency_heal_hp = args
    events = _load_events(fp)
    plan = parse_human_macro_plan(events)
    seed = plan["seed"]
    role, opts = load_bundle(bundle)
    ep_opts = {**opts, "seeded_acts": True}

    def run_mode(follow_human_macro: bool, em_heal: int = 0):
        # Fresh copy of queues
        mq = {k: deque(v) for k, v in plan["map_choices"].items()}
        eq = {k: deque(v) for k, v in plan["event_choices"].items()}
        cq = {k: deque(v) for k, v in plan["card_reward_choices"].items()}
        rq = {k: deque(v) for k, v in plan["rest_choices"].items()}
        sq = {k: deque(v) for k, v in plan["card_select_choices"].items()}
        shq = {k: deque(v) for k, v in plan["shop_actions"].items()}

        matched = 0
        fallbacks = 0
        fights = []
        in_fight = False
        f_act = 1
        f_bkt = "Normal"
        f_form = ""
        f_start_hp = 66
        f_max_round = 0
        normal_seen = {1: 0, 2: 0, 3: 0}

        def pop_near(qdict, act, fl):
            for df in (0, -1, 1):
                k = (act, fl + df)
                if qdict.get(k):
                    return qdict[k].popleft()
            return "__MISS__"

        def peek_near(qdict, act, fl):
            for df in (0, -1, 1):
                k = (act, fl + df)
                if qdict.get(k):
                    return k, qdict[k][0]
            return None, "__MISS__"

        def hook(state, action):
            nonlocal matched, fallbacks, in_fight, f_act, f_bkt, f_form, f_start_hp, f_max_round
            now_c = bool(state.get("in_combat"))
            player = state.get("player") or {}
            ctx = state.get("context") or {}
            act = int(ctx.get("act", 1))
            fl = int(ctx.get("floor", 1))
            cur_hp = int(player.get("hp", 0))

            if in_fight and not now_c:
                fights.append((f_act, f_bkt, f_form, max(0, f_start_hp - cur_hp), max(1, f_max_round), 1))
                in_fight = False

            if now_c and not in_fight:
                in_fight = True
                f_act = act
                rt = ctx.get("room_type") or "Monster"
                if rt == "Boss":
                    f_bkt = "Boss"
                elif rt == "Elite":
                    f_bkt = "Elite"
                else:
                    wlim = 2 if act >= 2 else 3
                    f_bkt = "Weak" if normal_seen.get(act, 0) < wlim else "Normal"
                    normal_seen[act] = normal_seen.get(act, 0) + 1
                enemies = state.get("enemies") or []
                f_form = "+".join(sorted(_entity(e.get("id")) for e in enemies if e.get("id")))
                f_start_hp = cur_hp
                f_max_round = int(state.get("round", 1))

            if now_c:
                f_max_round = max(f_max_round, int(state.get("round", 1)))
                return action

            if not follow_human_macro:
                return action

            dec = state.get("decision")
            acts = legal_actions(state)
            if len(acts) <= 1:
                return action

            override = None
            if dec == "map_select":
                tgt = pop_near(mq, act, fl)
                if tgt != "__MISS__":
                    override = next(
                        (a for a in acts if (a.args.get("row"), a.args.get("col")) == tgt), None
                    )
            elif dec == "event_choice":
                tgt = pop_near(eq, act, fl)
                if tgt != "__MISS__":
                    opts_by_i = {o["index"]: o.get("text_key") for o in (state.get("options") or ())}
                    override = next(
                        (a for a in acts if opts_by_i.get(a.args.get("option_index")) == tgt), None
                    )
            elif dec == "card_reward":
                tgt = pop_near(cq, act, fl)
                if tgt != "__MISS__":
                    if tgt is None:
                        override = next((a for a in acts if a.kind == "skip_card_reward"), None)
                    else:
                        c_by_i = {c["index"]: _entity(c.get("id")) for c in (state.get("cards") or ())}
                        override = next(
                            (
                                a
                                for a in acts
                                if a.kind == "select_card_reward"
                                and c_by_i.get(a.args.get("card_index")) == tgt
                            ),
                            None,
                        )
            elif dec == "rest_site":
                tgt = pop_near(rq, act, fl)
                if tgt != "__MISS__":
                    if em_heal > 0 and cur_hp <= em_heal and tgt == "SMITH":
                        tgt = "HEAL"
                    o_by_i = {o["index"]: o.get("option_id") for o in (state.get("options") or ())}
                    override = next(
                        (a for a in acts if o_by_i.get(a.args.get("option_index")) == tgt), None
                    )
            elif dec == "card_select":
                tgt = pop_near(sq, act, fl)
                if tgt != "__MISS__" and isinstance(tgt, list):
                    # Match target card IDs in state["cards"]
                    avail = list(state.get("cards") or ())
                    chosen_idxs = []
                    used = set()
                    for want in tgt:
                        m = next(
                            (
                                c["index"]
                                for c in avail
                                if c["index"] not in used and _entity(c.get("id")) == want
                            ),
                            None,
                        )
                        if m is not None:
                            chosen_idxs.append(m)
                            used.add(m)
                    lo = int(state.get("min_select", 0))
                    hi = int(state.get("max_select", len(avail)))
                    if lo <= len(chosen_idxs) <= hi and chosen_idxs:
                        override = selected_cards(state, chosen_idxs)
            elif dec == "shop":
                key_found, nxt = peek_near(shq, act, fl)
                if nxt == "__MISS__":
                    override = next((a for a in acts if a.kind == "leave_room"), None)
                else:
                    shq[key_found].popleft()
                    kind, eid = nxt
                    if kind == "remove_card":
                        override = next((a for a in acts if a.kind == "remove_card"), None)
                    elif kind == "buy_card":
                        c_by_i = {c["index"]: _entity(c.get("id")) for c in (state.get("cards") or ())}
                        override = next(
                            (
                                a
                                for a in acts
                                if a.kind == "buy_card" and c_by_i.get(a.args.get("card_index")) == eid
                            ),
                            None,
                        )
                    elif kind == "buy_relic":
                        r_by_i = {r["index"]: _entity(r.get("id") or r.get("name")) for r in (state.get("relics") or ())}
                        override = next(
                            (
                                a
                                for a in acts
                                if a.kind == "buy_relic" and r_by_i.get(a.args.get("relic_index")) == eid
                            ),
                            None,
                        )
                    elif kind == "buy_potion":
                        p_by_i = {p["index"]: _entity(p.get("id") or p.get("name")) for p in (state.get("potions") or ())}
                        override = next(
                            (
                                a
                                for a in acts
                                if a.kind == "buy_potion" and p_by_i.get(a.args.get("potion_index")) == eid
                            ),
                            None,
                        )
                    if override is None:
                        # Couldn't afford or item missing: leave if no more actions
                        override = next((a for a in acts if a.kind == "leave_room"), None)

            if override is not None:
                matched += 1
                return override
            fallbacks += 1
            return action

        with TemporaryDirectory() as tmp:
            res = play_episode(
                (
                    ROOT,
                    os.environ["CSV2DEV_HOST"],
                    Path(tmp) / "ep",
                    seed,
                    0,
                    role,
                    asdict(RunWeights.load(opts["weights"])),
                    None,
                    ep_opts,
                ),
                decision_hook=hook,
            )
        if in_fight and not res.get("win"):
            fights.append((f_act, f_bkt, f_form, f_start_hp, max(1, f_max_round), 0))
        gf = 17 * (res["act"] - 1) + res["floor"]
        return {
            "seed": seed,
            "rh": rh,
            "act": res["act"],
            "floor": res["floor"],
            "global_floor": gf,
            "a1_clear": bool(res.get("a1_clear")),
            "a2_clear": bool(res.get("a2_clear")),
            "win": bool(res.get("win")),
            "boss_fights": res.get("boss_fights") or [],
            "last_enemies": res.get("last_enemies") or [],
            "matched": matched,
            "fallbacks": fallbacks,
            "fights": fights,
        }

    hm = run_mode(follow_human_macro=True, em_heal=0)
    hm_safe = run_mode(follow_human_macro=True, em_heal=emergency_heal_hp) if emergency_heal_hp > 0 else None
    bm = run_mode(follow_human_macro=False, em_heal=0)
    return rh, seed, plan["human_fights"], hm, hm_safe, bm


def _print_hp_table(label: str, fights_list: list[tuple]):
    by_bkt = defaultdict(list)
    for f in fights_list:
        if len(f) == 4:
            a, bkt, hp, t = f
            by_bkt[(a, bkt)].append((hp, t, 1))
        else:
            a, bkt, _form, hp, t, won = f
            by_bkt[(a, bkt)].append((hp, t, won))
    print(f"\n--- {label} ---")
    for a in (1, 2, 3):
        parts = []
        for bkt in ("Weak", "Normal", "Elite", "Boss"):
            rows = by_bkt.get((a, bkt), [])
            wins = [r for r in rows if r[2] == 1]
            if not rows:
                parts.append(f"{bkt}=  -  ")
            elif wins:
                hp = sum(r[0] for r in wins) / len(wins)
                wr = 100.0 * len(wins) / len(rows)
                parts.append(f"{bkt}={hp:4.1f}HP({wr:3.0f}%/{len(rows)})")
            else:
                parts.append(f"{bkt}=0%({len(rows)})")
        print(f"  Act {a}: " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--emergency-heal-hp", type=int, default=0)
    args = ap.parse_args()

    from act3_overnight_v70 import build_v70_bundle

    runs = select_strong_human_wins(limit=args.limit)
    print(f"Selected {len(runs)} clean Strong-Human A10 winning seeds.", flush=True)

    with TemporaryDirectory() as tmp:
        bundle = build_v70_bundle(
            Path(tmp),
            "v70_v5e_bal_pure",
            model_path=ROOT / "docs" / "combat-search-v2" / "models" / "combat_value_v5e_bal.npz",
            use_pimc=True,
            value_v68=True,
            kaiser_pure_neural_v69=True,
        )
        human_f_all, hm_all, hm_safe_all, bm_all = [], [], [], []
        jobs = [(bundle, rh, fp, args.emergency_heal_hp) for rh, fp in runs]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_run_seed_pair, j) for j in jobs]):
                rh, seed, hf, hm, hm_safe, bm = fut.result()
                human_f_all.extend(hf)
                hm_all.append(hm)
                if hm_safe is not None:
                    hm_safe_all.append(hm_safe)
                bm_all.append(bm)
                fid = 100.0 * hm["matched"] / max(1, hm["matched"] + hm["fallbacks"])
                s_extra = f" | HM+Heal={hm_safe['global_floor']:2d}(w={int(hm_safe['win'])})" if hm_safe else ""
                print(
                    f"  {rh[:8]} ({seed}): HM+Bot={hm['global_floor']:2d}(w={int(hm['win'])},m={fid:3.0f}%)"
                    f"{s_extra} | Bot={bm['global_floor']:2d}(w={int(bm['win'])})",
                    flush=True,
                )

    def summ(name, recs):
        n = len(recs)
        mf = statistics.mean(r["global_floor"] for r in recs)
        a1 = sum(r["a1_clear"] for r in recs)
        a2 = sum(r["a2_clear"] for r in recs)
        a3b1 = sum(any(b[0] == 3 for b in r["boss_fights"]) for r in recs)
        a3b2 = sum(sum(b[0] == 3 for b in r["boss_fights"]) >= 2 for r in recs)
        w = sum(r["win"] for r in recs)
        fid = sum(r["matched"] for r in recs) / max(1, sum(r["matched"] + r["fallbacks"] for r in recs))
        print(
            f"  {name:28s} | Mean={mf:5.2f} | A1={a1:2d}/{n} | A2={a2:2d}/{n} | "
            f"A3B1={a3b1:2d}/{n} | A3B2={a3b2:2d}/{n} | FULL WIN={w:2d}/{n} ({100*w/n:4.1f}%) | match={100*fid:4.1f}%"
        )

    print("\n================ CAUSAL SPLIT SUMMARY (SAME STRONG-HUMAN WINNING SEEDS) ================")
    summ("Human Macro + Bot Combat", hm_all)
    if hm_safe_all:
        summ(f"Human Macro(Heal<={args.emergency_heal_hp})+Bot", hm_safe_all)
    summ("Bot Macro + Bot Combat", bm_all)
    _print_hp_table("STRONG HUMAN (FACIT)", human_f_all)
    _print_hp_table("HUMAN MACRO + BOT COMBAT", [f for r in hm_all for f in r["fights"]])
    if hm_safe_all:
        _print_hp_table(f"HUMAN MACRO (HEAL<={args.emergency_heal_hp}) + BOT COMBAT", [f for r in hm_safe_all for f in r["fights"]])
    _print_hp_table("BOT MACRO + BOT COMBAT", [f for r in bm_all for f in r["fights"]])


if __name__ == "__main__":
    main()
