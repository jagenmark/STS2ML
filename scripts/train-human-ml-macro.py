"""Train pure-NumPy Human-ML Macro Models (DAG Router, Campfire Rest/Smith, Smith Target).

Extracts all clean v0.111.0 Silent A10 decisions from `data/replays/silent-a10/raw/`,
splits strictly by `run_hash` (85% train / 15% val), upweights Strong Players
(n >= 5, WR >= 40%) and victories, and exports `docs/combat-search-v2/models/human_ml_macro_v1.npz`.
"""

from __future__ import annotations

from collections import Counter
import glob
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"C:\Users\gosee\Documents\codex\2026-10-26\new-chat\STS2ML")
RAW_DIR = MAIN_REPO / "data" / "replays" / "silent-a10" / "raw"
OUT_PATH = ROOT / "docs" / "combat-search-v2" / "models" / "human_ml_macro_v1.npz"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sts2rl.human_ml_macro import (
    CAMP_FEAT_DIM,
    ROUTE_FEAT_DIM,
    SCHEMA_VERSION,
    SMITH_CTX_DIM,
    build_map_from_replay,
    compute_dag_lookahead,
    deck_proportion_stats,
    extract_camp_features,
    extract_route_node_features,
    extract_smith_card_features,
)


def _entity(v):
    return v.rsplit(".", 1)[-1].upper() if isinstance(v, str) and v else ""


def _load_events(fp: Path):
    raw = fp.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]


def _load_card_catalog() -> dict[str, tuple[str, float]]:
    """Map card_id -> (card_type, base_cost) from pinned catalog if available."""
    catalog: dict[str, tuple[str, float]] = {}
    for cand in (
        MAIN_REPO / "data" / "catalog" / "cards.json",
        ROOT / "data" / "catalog" / "cards.json",
    ):
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            items = data.values() if isinstance(data, dict) else data
            for item in items:
                if not isinstance(item, dict):
                    continue
                cid = _entity(item.get("id") or item.get("name"))
                if cid:
                    ctype = str(item.get("type") or "")
                    cost = item.get("cost", 1)
                    if not isinstance(cost, (int, float)) or cost < 0:
                        cost = 1.0
                    catalog[cid] = (ctype, float(cost))
            break
    return catalog


def extract_datasets():
    t0 = time.perf_counter()
    catalog = _load_card_catalog()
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
        clean.append((rh, ev, pid, win))

    strong_pids = {pid for pid, n in p_runs.items() if n >= 5 and (p_wins[pid] / n) >= 0.40}
    print(f"Loaded {len(clean)} clean runs ({len(strong_pids)} strong players) in {time.perf_counter()-t0:.1f}s")

    route_groups = []  # (run_hash, is_strong, weight, X_cand (K, D), target_idx)
    camp_rows = []     # (run_hash, is_strong, weight, x (D,), y_smith)
    smith_groups = []  # (run_hash, is_strong, weight, act, cids [K], X_cand (K, D), target_idx)

    for rh, ev, pid, win in clean:
        is_strong = pid in strong_pids
        # Upweight strong players & winning runs cleanly
        weight = (3.0 if is_strong else 1.0) * (1.5 if win else 0.75)

        # Pre-index picks for deck_select_upgrade
        up_picks = {}
        for x in ev:
            if x.get("t") == "pick" and x.get("decision_type") == "deck_select_upgrade":
                up_picks[x.get("decision_id")] = [
                    _entity(c.get("id")) for c in (x.get("cards") or []) if _entity(c.get("id"))
                ]

        # Walk event timeline tracking live player state + active map
        cur_hp = 66.0
        cur_max_hp = 66.0
        cur_gold = 99.0
        cur_potions = 0
        cur_relics: set[str] = {"RING_OF_THE_SNAKE"}
        cur_deck: list[dict] = []
        cur_graph = None
        cur_dp = None
        last_hp_ev = None

        # Pre-find next room coord after each map_node decision index
        n_ev = len(ev)
        for idx, x in enumerate(ev):
            t = x.get("t")
            if t == "map":
                cur_graph = build_map_from_replay(x)
                cur_dp = compute_dag_lookahead(cur_graph)
            elif t == "deck" and isinstance(x.get("cards"), list):
                cur_deck = x["cards"]
            elif t == "max_hp" and x.get("dst", "player") == "player":
                if "max" in x:
                    cur_max_hp = float(x["max"])
                elif "max_hp" in x:
                    cur_max_hp = float(x["max_hp"])
                elif "d" in x:
                    cur_max_hp += float(x["d"])
            elif t == "hp" and x.get("dst", "player") == "player":
                if "hp" in x:
                    cur_hp = float(x["hp"])
                elif "cur" in x:
                    cur_hp = float(x["cur"])
                last_hp_ev = x
            elif t == "hit" and x.get("dst") == "player" and "hp" in x:
                cur_hp = float(x["hp"])
            elif t == "gold":
                if "gold" in x:
                    cur_gold = float(x["gold"])
                elif "total" in x:
                    cur_gold = float(x["total"])
                elif "d" in x:
                    cur_gold = max(0.0, cur_gold + float(x["d"]))
            elif t == "relic":
                rid = _entity(x.get("id"))
                if rid:
                    cur_relics.add(rid)
            elif t == "relic_lost":
                rid = _entity(x.get("id"))
                cur_relics.discard(rid)
            elif t == "potion_got":
                cur_potions = min(4, cur_potions + 1)
            elif t in ("potion_used", "potion_dropped"):
                cur_potions = max(0, cur_potions - 1)
            elif t == "resume":
                if "hp" in x:
                    cur_hp = float(x["hp"])
                if "gold" in x:
                    cur_gold = float(x["gold"])
                if isinstance(x.get("relics"), list):
                    cur_relics = {_entity(r.get("id") if isinstance(r, dict) else r) for r in x["relics"]}
                    cur_relics.discard("")
            elif t == "rest":
                opt = (x.get("option") or "").lower()
                if opt in ("smith", "heal", "rest"):
                    pre_hp = cur_hp
                    if (
                        opt in ("heal", "rest")
                        and last_hp_ev is not None
                        and last_hp_ev.get("floor") == x.get("floor")
                        and last_hp_ev.get("src") == "heal"
                        and isinstance(last_hp_ev.get("d"), (int, float))
                        and last_hp_ev["d"] > 0
                    ):
                        pre_hp = max(1.0, cur_hp - float(last_hp_ev["d"]))
                    dstats = deck_proportion_stats(cur_deck)
                    act = int(x.get("act") or 1)
                    # Convert global floor to act floor (1..17)
                    raw_fl = int(x.get("floor") or 1)
                    act_fl = raw_fl if act == 1 else max(1, raw_fl - 16 * (act - 1))
                    cf = extract_camp_features(
                        act=act,
                        floor=min(17, act_fl),
                        hp=pre_hp,
                        max_hp=cur_max_hp,
                        potions=cur_potions,
                        relics=len(cur_relics),
                        deck_stats=dstats,
                    )
                    camp_rows.append((rh, is_strong, weight, cf, 1 if opt == "smith" else 0))
            elif t == "decision" and x.get("decision_type") == "map_node":
                if cur_graph is None or cur_dp is None or (x.get("n_selectable") or 0) < 2:
                    continue
                opts = [
                    o for o in (x.get("options") or [])
                    if o.get("selectable", True) and isinstance(o.get("option_id"), str) and "," in o["option_id"]
                ]
                if len(opts) < 2:
                    continue
                # Find the next room entered after this decision
                chosen_coord = None
                for j in range(idx + 1, min(n_ev, idx + 15)):
                    if ev[j].get("t") == "room" and ev[j].get("coord"):
                        chosen_coord = ev[j]["coord"]
                        break
                    if ev[j].get("t") == "decision" and ev[j].get("decision_type") == "map_node":
                        break
                if chosen_coord is None:
                    continue
                cand_coords = [o["option_id"] for o in opts]
                if chosen_coord not in cand_coords:
                    continue
                tgt_i = cand_coords.index(chosen_coord)
                act = int(x.get("act") or 1)
                raw_fl = int(x.get("floor") or 1)
                act_fl = raw_fl if act == 1 else max(1, raw_fl - 16 * (act - 1))
                dstats = deck_proportion_stats(cur_deck)
                cand_feats = []
                for cs in cand_coords:
                    c_s, r_s = cs.split(",", 1)
                    rc = (int(r_s), int(c_s))
                    cand_feats.append(
                        extract_route_node_features(
                            cur_graph,
                            cur_dp,
                            rc,
                            act=act,
                            floor=min(17, act_fl),
                            hp=cur_hp,
                            max_hp=cur_max_hp,
                            gold=cur_gold,
                            potions=cur_potions,
                            relics=len(cur_relics),
                            deck_stats=dstats,
                        )
                    )
                route_groups.append((rh, is_strong, weight, np.stack(cand_feats, axis=0), tgt_i))
            elif t == "decision" and x.get("decision_type") == "deck_select_upgrade":
                if (x.get("max_select") or 1) != 1:
                    continue
                did = x.get("decision_id")
                picked = up_picks.get(did)
                if not picked or len(picked) != 1:
                    continue
                p_cid = picked[0]
                # Deduplicate candidate card IDs in pool
                seen = []
                seen_set = set()
                for o in x.get("options") or ():
                    if not o.get("selectable", True):
                        continue
                    cid = _entity(o.get("option_id"))
                    if cid and cid not in seen_set:
                        seen_set.add(cid)
                        seen.append(cid)
                if len(seen) < 2 or p_cid not in seen_set:
                    continue
                tgt_i = seen.index(p_cid)
                act = int(x.get("act") or 1)
                raw_fl = int(x.get("floor") or 1)
                act_fl = raw_fl if act == 1 else max(1, raw_fl - 16 * (act - 1))
                dstats = deck_proportion_stats(cur_deck)
                deck_copies = Counter(_entity(c.get("id")) for c in cur_deck)
                deck_up_copies = Counter(
                    _entity(c.get("id")) for c in cur_deck if (c.get("up") or 0) > 0
                )
                c_feats = []
                for cid in seen:
                    c_feats.append(
                        extract_smith_card_features(
                            cid,
                            act=act,
                            floor=min(17, act_fl),
                            deck_stats=dstats,
                            copies_in_deck=max(1, deck_copies[cid]),
                            already_upgraded_copies=deck_up_copies[cid],
                        )
                    )
                smith_groups.append((rh, is_strong, weight, act, seen, np.stack(c_feats, axis=0), tgt_i))

    print(
        f"Extracted: route={len(route_groups)} choices, camp={len(camp_rows)} choices, "
        f"smith={len(smith_groups)} choices"
    )
    return route_groups, camp_rows, smith_groups


def _split_runs(run_hashes: set[str], val_frac: float = 0.15) -> set[str]:
    ordered = sorted(run_hashes)
    rng = np.random.default_rng(20261126)
    perm = rng.permutation(len(ordered))
    n_val = max(1, int(len(ordered) * val_frac))
    return {ordered[i] for i in perm[:n_val]}


def train_route_model(route_groups, val_runs: set[str]):
    torch.manual_seed(42)
    train_g = [g for g in route_groups if g[0] not in val_runs]
    val_g = [g for g in route_groups if g[0] in val_runs]

    all_x = np.concatenate([g[3] for g in train_g], axis=0)
    mean = all_x.mean(axis=0).astype(np.float32)
    std = np.maximum(all_x.std(axis=0), 1e-3).astype(np.float32)

    H = 48
    w1 = nn.Parameter(torch.randn(ROUTE_FEAT_DIM, H) * 0.1)
    b1 = nn.Parameter(torch.zeros(H))
    w2 = nn.Parameter(torch.randn(H, 1) * 0.1)
    b2 = nn.Parameter(torch.zeros(1))
    skip = nn.Parameter(torch.zeros(ROUTE_FEAT_DIM, 1))
    opt = torch.optim.AdamW([w1, b1, w2, b2, skip], lr=4e-3, weight_decay=2e-2)

    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std)

    def prepare(groups):
        # Pack into padded tensor (N, max_K, D) + mask for fast vectorized epochs
        max_k = max(g[3].shape[0] for g in groups)
        N = len(groups)
        X = np.zeros((N, max_k, ROUTE_FEAT_DIM), dtype=np.float32)
        mask = np.zeros((N, max_k), dtype=np.bool_)
        y = np.zeros(N, dtype=np.int64)
        w = np.zeros(N, dtype=np.float32)
        strong = np.zeros(N, dtype=np.bool_)
        for i, (_, is_str, wt, arr, tgt) in enumerate(groups):
            k = arr.shape[0]
            X[i, :k] = arr
            mask[i, :k] = True
            y[i] = tgt
            w[i] = wt
            strong[i] = is_str
        return (
            torch.from_numpy(X),
            torch.from_numpy(mask),
            torch.from_numpy(y),
            torch.from_numpy(w),
            strong,
        )

    tr_X, tr_m, tr_y, tr_w, _ = prepare(train_g)
    va_X, va_m, va_y, va_w, va_str = prepare(val_g)

    def forward(X, mask):
        xn = (X - mean_t) / std_t
        h = F.relu(xn @ w1 + b1)
        logits = (h @ w2 + b2).squeeze(-1) + (xn @ skip).squeeze(-1)
        return logits.masked_fill(~mask, -1e9)

    best_loss = 1e9
    best_state = None
    for ep in range(240):
        opt.zero_grad()
        logits = forward(tr_X, tr_m)
        per_ex = F.cross_entropy(logits, tr_y, reduction="none")
        loss = (per_ex * tr_w).sum() / tr_w.sum()
        loss.backward()
        opt.step()
        if (ep + 1) % 10 == 0:
            with torch.no_grad():
                v_log = forward(va_X, va_m)
                v_loss = float(((F.cross_entropy(v_log, va_y, reduction="none") * va_w).sum() / va_w.sum()).item())
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = [p.detach().cpu().numpy().copy() for p in (w1, b1, w2, b2, skip)]

    w1_np, b1_np, w2_np, b2_np, skip_np = best_state
    with torch.no_grad():
        for p, arr in zip((w1, b1, w2, b2, skip), best_state):
            p.copy_(torch.from_numpy(arr))
        v_log = forward(va_X, va_m)
        preds = v_log.argmax(dim=-1).numpy()
        acc_all = float((preds == va_y.numpy()).mean())
        acc_str = float((preds[va_str] == va_y.numpy()[va_str]).mean()) if va_str.any() else 0.0
    print(
        f"[Route Model] train={len(train_g)}, val={len(val_g)} (strong={int(va_str.sum())}) | "
        f"val_loss={best_loss:.4f} | val_acc_all={acc_all*100:.1f}% | val_acc_strong={acc_str*100:.1f}%"
    )
    return {
        "route_w1": w1_np,
        "route_b1": b1_np,
        "route_w2": w2_np,
        "route_b2": b2_np,
        "route_skip": skip_np,
        "route_mean": mean,
        "route_std": std,
    }


def train_camp_model(camp_rows, val_runs: set[str]):
    torch.manual_seed(43)
    tr = [r for r in camp_rows if r[0] not in val_runs]
    va = [r for r in camp_rows if r[0] in val_runs]

    tr_X_np = np.stack([r[3] for r in tr], axis=0)
    mean = tr_X_np.mean(axis=0).astype(np.float32)
    std = np.maximum(tr_X_np.std(axis=0), 1e-3).astype(np.float32)

    tr_X = torch.from_numpy(tr_X_np)
    tr_y = torch.tensor([r[4] for r in tr], dtype=torch.float32)
    tr_w = torch.tensor([r[2] for r in tr], dtype=torch.float32)

    va_X = torch.from_numpy(np.stack([r[3] for r in va], axis=0))
    va_y = torch.tensor([r[4] for r in va], dtype=torch.float32)
    va_w = torch.tensor([r[2] for r in va], dtype=torch.float32)
    va_str = np.array([r[1] for r in va], dtype=np.bool_)

    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std)

    H = 24
    w1 = nn.Parameter(torch.randn(CAMP_FEAT_DIM, H) * 0.1)
    b1 = nn.Parameter(torch.zeros(H))
    w2 = nn.Parameter(torch.randn(H, 1) * 0.1)
    b2 = nn.Parameter(torch.zeros(1))
    skip = nn.Parameter(torch.zeros(CAMP_FEAT_DIM, 1))
    opt = torch.optim.AdamW([w1, b1, w2, b2, skip], lr=5e-3, weight_decay=3e-2)

    def forward(X):
        xn = (X - mean_t) / std_t
        h = F.relu(xn @ w1 + b1)
        return (h @ w2 + b2).squeeze(-1) + (xn @ skip).squeeze(-1)

    best_loss = 1e9
    best_state = None
    for ep in range(250):
        opt.zero_grad()
        logits = forward(tr_X)
        per_ex = F.binary_cross_entropy_with_logits(logits, tr_y, reduction="none")
        loss = (per_ex * tr_w).sum() / tr_w.sum()
        loss.backward()
        opt.step()
        if (ep + 1) % 10 == 0:
            with torch.no_grad():
                vl = forward(va_X)
                v_loss = float(((F.binary_cross_entropy_with_logits(vl, va_y, reduction="none") * va_w).sum() / va_w.sum()).item())
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = [p.detach().cpu().numpy().copy() for p in (w1, b1, w2, b2, skip)]

    w1_np, b1_np, w2_np, b2_np, skip_np = best_state
    with torch.no_grad():
        for p, arr in zip((w1, b1, w2, b2, skip), best_state):
            p.copy_(torch.from_numpy(arr))
        vl = forward(va_X)
        preds = (vl >= 0.0).float().numpy()
        y_np = va_y.numpy()
        acc_all = float((preds == y_np).mean())
        acc_str = float((preds[va_str] == y_np[va_str]).mean()) if va_str.any() else 0.0
    print(
        f"[Campfire Model] train={len(tr)}, val={len(va)} (strong={int(va_str.sum())}) | "
        f"val_bce={best_loss:.4f} | val_acc_all={acc_all*100:.1f}% | val_acc_strong={acc_str*100:.1f}%"
    )
    return {
        "camp_w1": w1_np,
        "camp_b1": b1_np,
        "camp_w2": w2_np,
        "camp_b2": b2_np,
        "camp_skip": skip_np,
        "camp_mean": mean,
        "camp_std": std,
    }


def train_smith_model(smith_groups, val_runs: set[str]):
    torch.manual_seed(44)
    tr = [g for g in smith_groups if g[0] not in val_runs]
    va = [g for g in smith_groups if g[0] in val_runs]

    # Build vocab of all cards appearing >= 3 times in training pools
    cnt = Counter()
    for g in tr:
        for cid in g[4]:
            cnt[cid] += 1
    vocab = sorted(cid for cid, c in cnt.items() if c >= 3)
    id2idx = {cid: i for i, cid in enumerate(vocab)}
    V = len(vocab)

    all_x = np.concatenate([g[5] for g in tr], axis=0)
    mean = all_x.mean(axis=0).astype(np.float32)
    std = np.maximum(all_x.std(axis=0), 1e-3).astype(np.float32)

    def prepare(groups):
        max_k = max(g[5].shape[0] for g in groups)
        N = len(groups)
        X = np.zeros((N, max_k, SMITH_CTX_DIM), dtype=np.float32)
        cidx = np.full((N, max_k), V, dtype=np.int64)  # V = OOV slot (zeroed)
        act_slot = np.zeros(N, dtype=np.int64)
        mask = np.zeros((N, max_k), dtype=np.bool_)
        y = np.zeros(N, dtype=np.int64)
        w = np.zeros(N, dtype=np.float32)
        strong = np.zeros(N, dtype=np.bool_)
        for i, (_, is_str, wt, act, cids, arr, tgt) in enumerate(groups):
            k = arr.shape[0]
            X[i, :k] = arr
            for j, cid in enumerate(cids):
                cidx[i, j] = id2idx.get(cid, V)
            act_slot[i] = min(2, max(0, act - 1))
            mask[i, :k] = True
            y[i] = tgt
            w[i] = wt
            strong[i] = is_str
        return (
            torch.from_numpy(X),
            torch.from_numpy(cidx),
            torch.from_numpy(act_slot),
            torch.from_numpy(mask),
            torch.from_numpy(y),
            torch.from_numpy(w),
            strong,
        )

    tr_X, tr_ci, tr_act, tr_m, tr_y, tr_w, _ = prepare(tr)
    va_X, va_ci, va_act, va_m, va_y, va_w, va_str = prepare(va)

    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std)

    H = 32
    card_bias = nn.Parameter(torch.zeros(V))
    card_act = nn.Parameter(torch.zeros(V, 3))
    w1 = nn.Parameter(torch.randn(SMITH_CTX_DIM, H) * 0.1)
    b1 = nn.Parameter(torch.zeros(H))
    w2 = nn.Parameter(torch.randn(H, 1) * 0.1)
    b2 = nn.Parameter(torch.zeros(1))
    skip = nn.Parameter(torch.zeros(SMITH_CTX_DIM, 1))
    opt = torch.optim.AdamW([card_bias, card_act, w1, b1, w2, b2, skip], lr=1e-2, weight_decay=5e-2)

    def forward(X, ci, act_s, mask):
        xn = (X - mean_t) / std_t
        h = F.relu(xn @ w1 + b1)
        ctx_log = (h @ w2 + b2).squeeze(-1) + (xn @ skip).squeeze(-1)
        cb_pad = torch.cat([card_bias, torch.zeros(1)], dim=0)
        ca_pad = torch.cat([card_act, torch.zeros(1, 3)], dim=0)
        b_term = cb_pad[ci]
        a_term = ca_pad[ci, act_s.unsqueeze(-1).expand_as(ci)]
        logits = ctx_log + b_term + a_term
        return logits.masked_fill(~mask, -1e9)

    best_loss = 1e9
    best_state = None
    for ep in range(300):
        opt.zero_grad()
        logits = forward(tr_X, tr_ci, tr_act, tr_m)
        per_ex = F.cross_entropy(logits, tr_y, reduction="none")
        # Extra shrinkage on act-specific card offsets so rare cards share base bias cleanly
        reg = 0.015 * (card_act ** 2).mean()
        loss = (per_ex * tr_w).sum() / tr_w.sum() + reg
        loss.backward()
        opt.step()
        if (ep + 1) % 10 == 0:
            with torch.no_grad():
                vl = forward(va_X, va_ci, va_act, va_m)
                v_loss = float(((F.cross_entropy(vl, va_y, reduction="none") * va_w).sum() / va_w.sum()).item())
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = [
                        p.detach().cpu().numpy().copy()
                        for p in (card_bias, card_act, w1, b1, w2, b2, skip)
                    ]

    cb_np, ca_np, w1_np, b1_np, w2_np, b2_np, skip_np = best_state
    with torch.no_grad():
        for p, arr in zip((card_bias, card_act, w1, b1, w2, b2, skip), best_state):
            p.copy_(torch.from_numpy(arr))
        vl = forward(va_X, va_ci, va_act, va_m)
        top1 = vl.argmax(dim=-1).numpy()
        top3 = vl.topk(min(3, vl.shape[-1]), dim=-1).indices.numpy()
        y_np = va_y.numpy()
        acc1_all = float((top1 == y_np).mean())
        acc1_str = float((top1[va_str] == y_np[va_str]).mean()) if va_str.any() else 0.0
        acc3_str = float(np.mean([y_np[i] in top3[i] for i in range(len(y_np)) if va_str[i]])) if va_str.any() else 0.0

    # Print top 15 learned card priorities (for sanity check!)
    top_cards = sorted(
        [(float(cb_np[i]), vocab[i]) for i in range(V)],
        reverse=True,
    )
    print(
        f"[Smith Model] vocab={V}, train={len(tr)}, val={len(va)} (strong={int(va_str.sum())}) | "
        f"val_ce={best_loss:.4f} | top1_all={acc1_all*100:.1f}% | top1_strong={acc1_str*100:.1f}% | top3_strong={acc3_str*100:.1f}%"
    )
    print("  Top 15 learned Smith card biases:", [(c, round(v, 2)) for v, c in top_cards[:15]])
    print("  Bottom 8 learned Smith card biases:", [(c, round(v, 2)) for v, c in top_cards[-8:]])

    return {
        "smith_vocab": np.array(vocab, dtype="<U48"),
        "smith_card_bias": cb_np,
        "smith_card_act": ca_np,
        "smith_w1": w1_np,
        "smith_b1": b1_np,
        "smith_w2": w2_np,
        "smith_b2": b2_np,
        "smith_skip": skip_np,
        "smith_mean": mean,
        "smith_std": std,
    }


def main():
    route_g, camp_r, smith_g = extract_datasets()
    all_runs = {g[0] for g in route_g} | {r[0] for r in camp_r} | {g[0] for g in smith_g}
    val_runs = _split_runs(all_runs, val_frac=0.15)
    print(f"Run-level split: total={len(all_runs)}, val={len(val_runs)}")

    out = {"schema_version": np.array([SCHEMA_VERSION], dtype=np.int32)}
    out.update(train_route_model(route_g, val_runs))
    out.update(train_camp_model(camp_r, val_runs))
    out.update(train_smith_model(smith_g, val_runs))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **out)
    print(f"Saved frozen Human-ML Macro bundle -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
