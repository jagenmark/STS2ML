"""Pure-NumPy Human-ML macro policies (DAG Routing, Campfire Rest/Smith, Smith Target).

Trained on clean v0.111.0 Silent A10 human replays (`data/replays/silent-a10/raw`)
with strong-player & victory weighting. All features derive strictly from public
runtime state and use deck-proportion (% of deck) normalization.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .native import legal_actions, selected_cards
from .run_policy import _card_id

SCHEMA_VERSION = 1
ROUTE_FEAT_DIM = 42
CAMP_FEAT_DIM = 18
SMITH_CTX_DIM = 18

DEFAULT_MACRO_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "combat-search-v2"
    / "models"
    / "human_ml_macro_v1.npz"
)

ROOM_TYPES = ("monster", "elite", "restsite", "shop", "unknown", "treasure")
ROOM_INDEX = {k: i for i, k in enumerate(ROOM_TYPES)}

POISON_IDS = frozenset(
    "DEADLY_POISON POISONED_STAB SNAKEBITE BOUNCING_FLASK NOXIOUS_FUMES ENVENOM "
    "ACCELERANT BUBBLE_BUBBLE HAZE OUTBREAK CORROSIVE_WAVE CATALYST CRIPPLING_CLOUD".split()
)
SHIV_IDS = frozenset(
    "BLADE_DANCE CLOAK_AND_DAGGER INFINITE_BLADES ACCURACY PHANTOM_BLADES "
    "HIDDEN_DAGGERS LEADING_STRIKE BLADE_OF_INK UP_MY_SLEEVE STORM_OF_STEEL "
    "KNIFE_TRAP FINISHER".split()
)
DISCARD_IDS = frozenset(
    "ACROBATICS PREPARED CALCULATED_GAMBLE DAGGER_THROW REFLEX TACTICIAN "
    "CONCENTRATE TOOLS_OF_THE_TRADE SURVIVOR ALL_OUT_ATTACK EVISCERATE SNEAKY_STRIKE".split()
)
DRAW_IDS = frozenset(
    "ACROBATICS BACKFLIP PREPARED CALCULATED_GAMBLE ADRENALINE ESCAPE_PLAN "
    "EXPERTISE DAGGER_THROW TOOLS_OF_THE_TRADE MASTER_OF_STRATEGY".split()
)
POWER_IDS = frozenset(
    "FOOTWORK AFTERIMAGE WELL_LAID_PLANS NOXIOUS_FUMES ACCURACY ENVENOM "
    "INFINITE_BLADES ACCELERANT WRAITH_FORM TOOLS_OF_THE_TRADE PHANTOM_BLADES "
    "A_THOUSAND_CUTS CALTROPS SERPENT_FORM MASTER_PLANNER FAN_OF_KNIVES "
    "ECHO_FORM SPEEDSTER TRACKING PANACHE SADISTIC_NATURE MAGNETISM".split()
)


def _norm_room_kind(raw: str | None) -> str:
    s = (raw or "").strip().lower()
    if s in ("rest", "rest_site", "restsite", "campfire"):
        return "restsite"
    if s in ("merchant", "shop"):
        return "shop"
    if s in ("event", "unknown", "?"):
        return "unknown"
    if s in ("monster", "elite", "treasure", "boss", "ancient"):
        return s
    return "unknown"


def _entity_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw:
        return ""
    return raw.rsplit(".", 1)[-1].upper()


def deck_proportion_stats(deck: list[dict[str, Any]]) -> dict[str, float]:
    """Compute deck-proportion (% of deck) statistics identically on human & live decks."""
    n = max(1, len(deck))
    strikes = defends = upgraded = powers = poison = shiv = discard = draw = 0
    for c in deck:
        cid = _entity_id(c.get("id"))
        if cid == "STRIKE_SILENT":
            strikes += 1
        elif cid == "DEFEND_SILENT":
            defends += 1
        if (c.get("up") or c.get("upgrades") or 0) > 0 or c.get("upgraded"):
            upgraded += 1
        if cid in POWER_IDS:
            powers += 1
        if cid in POISON_IDS:
            poison += 1
        if cid in SHIV_IDS:
            shiv += 1
        if cid in DISCARD_IDS:
            discard += 1
        if cid in DRAW_IDS:
            draw += 1
    return {
        "n": float(len(deck)),
        "size_norm": min(2.0, len(deck) / 30.0),
        "upgraded_frac": upgraded / n,
        "strike_frac": strikes / n,
        "defend_frac": defends / n,
        "power_frac": powers / n,
        "poison_frac": poison / n,
        "shiv_frac": shiv / n,
        "discard_frac": discard / n,
        "draw_frac": draw / n,
    }


def build_map_from_live_rows(rows: list[list[dict[str, Any]]]) -> dict[tuple[int, int], dict[str, Any]]:
    """Convert live `game.public_map()` rows into canonical {(row, col): {'kind': str, 'children': [(r,c)]}}."""
    graph: dict[tuple[int, int], dict[str, Any]] = {}
    for level in rows:
        for node in level:
            rc = (int(node["row"]), int(node["col"]))
            children = [
                (int(ch["row"]), int(ch["col"]))
                for ch in (node.get("children") or ())
                if int(ch["row"]) > rc[0]
            ]
            graph[rc] = {"kind": _norm_room_kind(node.get("type")), "children": children}
    return graph


def build_map_from_replay(map_event: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    """Convert a human replay `t=='map'` event into the exact same canonical graph."""
    graph: dict[tuple[int, int], dict[str, Any]] = {}
    for node in map_event.get("nodes") or ():
        coord = node.get("coord")
        if not coord or "," not in coord:
            continue
        col_s, row_s = coord.split(",", 1)
        rc = (int(row_s), int(col_s))
        children = []
        for ch in node.get("children") or ():
            if isinstance(ch, str) and "," in ch:
                cc, cr = ch.split(",", 1)
                ch_rc = (int(cr), int(cc))
                if ch_rc[0] > rc[0]:
                    children.append(ch_rc)
        graph[rc] = {"kind": _norm_room_kind(node.get("kind")), "children": children}
    return graph


def compute_dag_lookahead(
    graph: dict[tuple[int, int], dict[str, Any]],
) -> dict[tuple[int, int], dict[str, float]]:
    """Bottom-up DP on the act map DAG computing per-node lookahead statistics to the boss."""
    order = sorted(graph.keys(), key=lambda rc: rc[0], reverse=True)
    dp: dict[tuple[int, int], dict[str, float]] = {}
    INF = 99.0

    for rc in order:
        node = graph[rc]
        kind = node["kind"]
        valid_ch = [ch for ch in node["children"] if ch in dp]

        is_e = 1.0 if kind == "elite" else 0.0
        is_r = 1.0 if kind == "restsite" else 0.0
        is_s = 1.0 if kind == "shop" else 0.0
        is_u = 1.0 if kind == "unknown" else 0.0
        is_m = 1.0 if kind == "monster" else 0.0
        is_t = 1.0 if kind == "treasure" else 0.0

        if not valid_ch:
            dp[rc] = {
                "max_e": is_e,
                "min_e": is_e,
                "max_r": is_r,
                "min_r": is_r,
                "max_s": is_s,
                "max_u": is_u,
                "max_m": is_m,
                "max_t": is_t,
                "dist_e": 0.0 if is_e else INF,
                "dist_r": 0.0 if is_r else INF,
                "dist_s": 0.0 if is_s else INF,
                "rest_before_e": 0.0,
                "rest_after_e": 0.0,
                "paths": 1.0,
                "out_deg": 0.0,
            }
            continue

        ch_vals = [dp[ch] for ch in valid_ch]
        max_e = is_e + max(v["max_e"] for v in ch_vals)
        min_e = is_e + min(v["min_e"] for v in ch_vals)
        max_r = is_r + max(v["max_r"] for v in ch_vals)
        min_r = is_r + min(v["min_r"] for v in ch_vals)
        max_s = is_s + max(v["max_s"] for v in ch_vals)
        max_u = is_u + max(v["max_u"] for v in ch_vals)
        max_m = is_m + max(v["max_m"] for v in ch_vals)
        max_t = is_t + max(v["max_t"] for v in ch_vals)

        dist_e = 0.0 if is_e else min(v["dist_e"] + 1.0 for v in ch_vals)
        dist_r = 0.0 if is_r else min(v["dist_r"] + 1.0 for v in ch_vals)
        dist_s = 0.0 if is_s else min(v["dist_s"] + 1.0 for v in ch_vals)

        # Can we hit a rest site within 1-2 floors BEFORE an elite on this subtree?
        rest_before_e = 1.0 if (is_r and any(v["dist_e"] <= 2.0 for v in ch_vals)) else max(
            v["rest_before_e"] for v in ch_vals
        )
        # If this node is an elite, is there a rest site within 1-2 steps right after it?
        rest_after_e = 1.0 if (is_e and any(v["dist_r"] <= 1.0 for v in ch_vals)) else max(
            v["rest_after_e"] for v in ch_vals
        )
        paths = min(64.0, sum(v["paths"] for v in ch_vals))

        dp[rc] = {
            "max_e": max_e,
            "min_e": min_e,
            "max_r": max_r,
            "min_r": min_r,
            "max_s": max_s,
            "max_u": max_u,
            "max_m": max_m,
            "max_t": max_t,
            "dist_e": dist_e,
            "dist_r": dist_r,
            "dist_s": dist_s,
            "rest_before_e": rest_before_e,
            "rest_after_e": rest_after_e,
            "paths": paths,
            "out_deg": float(len(valid_ch)),
        }
    return dp


def extract_route_node_features(
    graph: dict[tuple[int, int], dict[str, Any]],
    dp: dict[tuple[int, int], dict[str, float]],
    rc: tuple[int, int],
    *,
    act: int,
    floor: int,
    hp: float,
    max_hp: float,
    gold: float,
    potions: int,
    relics: int,
    deck_stats: dict[str, float],
) -> np.ndarray:
    """Build the 42-dim feature vector for one candidate map node."""
    node = graph.get(rc) or {"kind": "unknown", "children": []}
    kind = node["kind"]
    info = dp.get(rc) or {
        "max_e": 0.0,
        "min_e": 0.0,
        "max_r": 0.0,
        "min_r": 0.0,
        "max_s": 0.0,
        "max_u": 0.0,
        "max_m": 0.0,
        "max_t": 0.0,
        "dist_e": 99.0,
        "dist_r": 99.0,
        "dist_s": 99.0,
        "rest_before_e": 0.0,
        "rest_after_e": 0.0,
        "paths": 1.0,
        "out_deg": 0.0,
    }
    onehot = [1.0 if kind == rt else 0.0 for rt in ROOM_TYPES]
    is_m, is_e, is_r, is_s, is_u, is_t = onehot

    hp_frac = min(1.0, max(0.0, float(hp) / max(1.0, float(max_hp))))
    hp_low = max(0.0, 0.55 - hp_frac) / 0.55
    gold_norm = min(2.0, max(0.0, float(gold)) / 200.0)
    rich = 1.0 if gold >= 160.0 else 0.0
    poor = 1.0 if gold < 80.0 else 0.0
    pot_norm = min(1.5, float(potions) / 2.0)
    rel_norm = min(2.0, float(relics) / 12.0)
    act1 = 1.0 if act == 1 else 0.0
    act2 = 1.0 if act == 2 else 0.0
    act3 = 1.0 if act >= 3 else 0.0
    fl_norm = min(1.0, max(0.0, float(floor)) / 16.0)
    early_fl = 1.0 if floor <= 4 else 0.0

    prox_e = 0.0 if info["dist_e"] >= 50.0 else 1.0 / (1.0 + info["dist_e"])
    prox_r = 0.0 if info["dist_r"] >= 50.0 else 1.0 / (1.0 + info["dist_r"])
    prox_s = 0.0 if info["dist_s"] >= 50.0 else 1.0 / (1.0 + info["dist_s"])
    opt_e = (info["max_e"] - info["min_e"]) / 3.0
    paths_log = float(np.log1p(info["paths"])) / 4.2

    feats = np.array(
        [
            # 6 immediate room type
            is_m,
            is_e,
            is_r,
            is_s,
            is_u,
            is_t,
            # 12 DAG lookahead structure
            info["max_e"] / 4.0,
            info["min_e"] / 4.0,
            opt_e,
            info["max_r"] / 4.0,
            info["min_r"] / 4.0,
            info["max_s"] / 3.0,
            info["max_u"] / 6.0,
            info["max_m"] / 6.0,
            prox_e,
            prox_r,
            prox_s,
            paths_log,
            # 3 tactical map patterns
            info["rest_before_e"],
            info["rest_after_e"],
            min(1.0, info["out_deg"] / 3.0),
            # 21 state × candidate interactions
            hp_frac * is_e,
            hp_low * is_e,
            hp_frac * (info["max_e"] / 4.0),
            hp_low * (info["min_e"] / 4.0),
            hp_low * is_r,
            hp_low * prox_r,
            gold_norm * is_s,
            rich * is_s,
            poor * is_s,
            gold_norm * prox_s,
            pot_norm * is_e,
            rel_norm * is_e,
            act1 * is_e,
            act2 * is_e,
            act3 * is_e,
            act1 * is_u,
            act2 * is_u,
            act3 * is_u,
            early_fl * is_m,
            fl_norm * is_r,
            deck_stats["upgraded_frac"] * is_r,
        ],
        dtype=np.float32,
    )
    assert feats.shape == (ROUTE_FEAT_DIM,)
    return feats


def extract_camp_features(
    *,
    act: int,
    floor: int,
    hp: float,
    max_hp: float,
    potions: int,
    relics: int,
    deck_stats: dict[str, float],
) -> np.ndarray:
    """Build the 18-dim feature vector for Campfire Smith vs Rest."""
    hp_frac = min(1.0, max(0.0, float(hp) / max(1.0, float(max_hp))))
    missing = 1.0 - hp_frac
    heal_eff = min(0.30, missing) / 0.30
    feats = np.array(
        [
            hp_frac,
            hp_frac * hp_frac,
            missing,
            1.0 if hp_frac < 0.35 else 0.0,
            1.0 if hp_frac < 0.50 else 0.0,
            1.0 if hp_frac < 0.65 else 0.0,
            heal_eff,
            1.0 if act == 1 else 0.0,
            1.0 if act == 2 else 0.0,
            1.0 if act >= 3 else 0.0,
            min(1.0, max(0.0, float(floor)) / 16.0),
            1.0 if floor >= 14 else 0.0,
            min(1.5, float(potions) / 2.0),
            1.0 if potions == 0 else 0.0,
            min(2.0, float(relics) / 12.0),
            deck_stats["size_norm"],
            deck_stats["upgraded_frac"],
            hp_frac * (1.0 if floor >= 14 else 0.0),
        ],
        dtype=np.float32,
    )
    assert feats.shape == (CAMP_FEAT_DIM,)
    return feats


def extract_smith_card_features(
    cid: str,
    *,
    act: int,
    floor: int,
    deck_stats: dict[str, float],
    copies_in_deck: int,
    already_upgraded_copies: int,
) -> np.ndarray:
    """Build the 18-dim context/property vector purely from cid + deck proportions (zero train/runtime skew)."""
    is_power = 1.0 if cid in POWER_IDS else 0.0
    is_strike = 1.0 if cid == "STRIKE_SILENT" else 0.0
    is_defend = 1.0 if cid == "DEFEND_SILENT" else 0.0
    is_neutralize = 1.0 if cid == "NEUTRALIZE" else 0.0
    is_survivor = 1.0 if cid == "SURVIVOR" else 0.0
    is_poison = 1.0 if cid in POISON_IDS else 0.0
    is_shiv = 1.0 if cid in SHIV_IDS else 0.0
    is_discard = 1.0 if cid in DISCARD_IDS else 0.0
    is_draw = 1.0 if cid in DRAW_IDS else 0.0

    act1 = 1.0 if act == 1 else 0.0
    act2 = 1.0 if act == 2 else 0.0
    act3 = 1.0 if act >= 3 else 0.0
    fl_norm = min(1.0, max(0.0, float(floor)) / 16.0)
    deck_n = max(1.0, deck_stats["n"])
    copy_frac = float(copies_in_deck) / deck_n

    feats = np.array(
        [
            is_power,
            is_strike,
            is_defend,
            is_neutralize,
            is_survivor,
            is_poison,
            is_shiv,
            is_discard,
            is_draw,
            copy_frac * 5.0,
            1.0 if already_upgraded_copies > 0 else 0.0,
            act1 * is_power,
            act2 * is_power,
            act3 * is_power,
            fl_norm * is_power,
            is_poison * deck_stats["poison_frac"] * 3.0,
            is_shiv * deck_stats["shiv_frac"] * 3.0,
            is_discard * deck_stats["discard_frac"] * 3.0,
        ],
        dtype=np.float32,
    )
    assert feats.shape == (SMITH_CTX_DIM,)
    return feats


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, float(x))))))


class HumanMLMacroModel:
    """Loaded pure-NumPy bundle of Human-ML Router, Campfire, and Smith models."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        ver = int(arrays["schema_version"][0])
        if ver != SCHEMA_VERSION:
            raise ValueError(f"Unsupported human_ml_macro schema_version={ver}")
        # Route MLP + linear residual
        self.route_w1 = arrays["route_w1"].astype(np.float32)
        self.route_b1 = arrays["route_b1"].astype(np.float32)
        self.route_w2 = arrays["route_w2"].astype(np.float32)
        self.route_b2 = arrays["route_b2"].astype(np.float32)
        self.route_skip = arrays["route_skip"].astype(np.float32)
        self.route_mean = arrays["route_mean"].astype(np.float32)
        self.route_std = arrays["route_std"].astype(np.float32)

        # Campfire MLP + linear residual
        self.camp_w1 = arrays["camp_w1"].astype(np.float32)
        self.camp_b1 = arrays["camp_b1"].astype(np.float32)
        self.camp_w2 = arrays["camp_w2"].astype(np.float32)
        self.camp_b2 = arrays["camp_b2"].astype(np.float32)
        self.camp_skip = arrays["camp_skip"].astype(np.float32)
        self.camp_mean = arrays["camp_mean"].astype(np.float32)
        self.camp_std = arrays["camp_std"].astype(np.float32)

        # Smith card priority model: per-card bias + context interaction MLP
        self.smith_vocab = [str(x) for x in arrays["smith_vocab"].tolist()]
        self.smith_id_to_idx = {cid: i for i, cid in enumerate(self.smith_vocab)}
        self.smith_card_bias = arrays["smith_card_bias"].astype(np.float32)
        self.smith_card_act = arrays["smith_card_act"].astype(np.float32)  # (V, 3)
        priors = self.smith_card_bias[:, None] + self.smith_card_act
        self.smith_median_prior = np.median(priors, axis=0) if priors.size else np.zeros(3)
        self.smith_w1 = arrays["smith_w1"].astype(np.float32)
        self.smith_b1 = arrays["smith_b1"].astype(np.float32)
        self.smith_w2 = arrays["smith_w2"].astype(np.float32)
        self.smith_b2 = arrays["smith_b2"].astype(np.float32)
        self.smith_skip = arrays["smith_skip"].astype(np.float32)
        self.smith_mean = arrays["smith_mean"].astype(np.float32)
        self.smith_std = arrays["smith_std"].astype(np.float32)

    @classmethod
    @lru_cache(maxsize=8)
    def load(cls, path: str | Path) -> HumanMLMacroModel:
        p = Path(path).resolve()
        with np.load(p, allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    def score_route_nodes(self, X: np.ndarray) -> np.ndarray:
        xn = np.clip((X - self.route_mean) / self.route_std, -8.0, 8.0)
        h = _relu(xn @ self.route_w1 + self.route_b1)
        out = (h @ self.route_w2 + self.route_b2).reshape(-1) + (xn @ self.route_skip).reshape(-1)
        return out

    def choose_route(
        self,
        state: dict[str, Any],
        rows: list[list[dict[str, Any]]],
        *,
        elite_caution: float = 0.0,
        act23_elite_caution: float | None = None,
    ):
        """Select the best legal map node using Human-ML DAG lookahead + optional low-HP elite guard."""
        options = legal_actions(state)
        if len(options) == 1:
            return options[0]
        graph = build_map_from_live_rows(rows)
        dp = compute_dag_lookahead(graph)
        player = state["player"]
        ctx = state["context"]
        act = int(ctx.get("act", 1))
        floor = int(ctx.get("floor", 0))
        hp = float(player.get("hp", 70))
        max_hp = float(player.get("max_hp", 70))
        hp_frac = hp / max(1.0, max_hp)
        gold = float(player.get("gold", 0))
        potions = len(player.get("potions") or ())
        relics = len(player.get("relics") or ())
        dstats = deck_proportion_stats(player.get("deck") or ())

        feats = np.stack(
            [
                extract_route_node_features(
                    graph,
                    dp,
                    (int(a.args["row"]), int(a.args["col"])),
                    act=act,
                    floor=floor,
                    hp=hp,
                    max_hp=max_hp,
                    gold=gold,
                    potions=potions,
                    relics=relics,
                    deck_stats=dstats,
                )
                for a in options
            ],
            axis=0,
        )
        logits = self.score_route_nodes(feats)

        caution = (
            float(act23_elite_caution)
            if (act23_elite_caution is not None and act >= 2)
            else float(elite_caution)
        )
        if caution > 0.0:
            for i, a in enumerate(options):
                rc = (int(a.args["row"]), int(a.args["col"]))
                kind = (graph.get(rc) or {}).get("kind")
                if kind == "elite":
                    # Smooth safety guard when entering an elite low on HP or potions
                    hp_thresh = 0.58 if act >= 2 else 0.45
                    if hp_frac < hp_thresh:
                        deficit = (hp_thresh - hp_frac) / hp_thresh
                        pot_mult = 1.35 if potions == 0 else 1.0
                        logits[i] -= caution * deficit * pot_mult * 4.5
                elif kind == "restsite" and hp_frac < 0.45:
                    logits[i] += caution * (0.45 - hp_frac) * 3.0

        best_idx = int(np.argmax(logits))
        return options[best_idx]

    def smith_probability(self, state: dict[str, Any], *, smith_bias: float = 0.0) -> float:
        player = state["player"]
        ctx = state["context"]
        dstats = deck_proportion_stats(player.get("deck") or ())
        x = extract_camp_features(
            act=int(ctx.get("act", 1)),
            floor=int(ctx.get("floor", 0)),
            hp=float(player.get("hp", 70)),
            max_hp=float(player.get("max_hp", 70)),
            potions=len(player.get("potions") or ()),
            relics=len(player.get("relics") or ()),
            deck_stats=dstats,
        )
        xn = (x - self.camp_mean) / self.camp_std
        h = _relu(xn @ self.camp_w1 + self.camp_b1)
        logit = float((h @ self.camp_w2 + self.camp_b2).item() + (xn @ self.camp_skip).item())
        return _sigmoid(logit + float(smith_bias))

    def choose_campfire(self, state: dict[str, Any], *, smith_bias: float = 0.0):
        """Choose between SMITH and HEAL at a rest site using the Human-ML Campfire model."""
        actions = legal_actions(state)
        if len(actions) == 1:
            return actions[0]
        opts = {o["index"]: o.get("option_id") for o in state.get("options") or ()}
        has_smith = any(opts.get(a.args.get("option_index")) == "SMITH" for a in actions)
        has_heal = any(opts.get(a.args.get("option_index")) == "HEAL" for a in actions)
        if not (has_smith and has_heal):
            return actions[0]
        p_smith = self.smith_probability(state, smith_bias=smith_bias)
        target = "SMITH" if p_smith >= 0.5 else "HEAL"
        return next(
            (a for a in actions if opts.get(a.args.get("option_index")) == target),
            actions[0],
        )

    def score_smith_card(
        self,
        card: dict[str, Any],
        *,
        act: int,
        floor: int,
        deck: list[dict[str, Any]],
        deck_stats: dict[str, float],
        fallback_gain: float = 0.0,
        macro_smith_oov_v92: bool = False,
    ) -> float:
        cid = _entity_id(card.get("id"))
        copies = sum(_entity_id(c.get("id")) == cid for c in deck)
        up_copies = sum(
            _entity_id(c.get("id")) == cid and bool(c.get("upgrades") or c.get("upgraded"))
            for c in deck
        )
        x = extract_smith_card_features(
            cid,
            act=act,
            floor=floor,
            deck_stats=deck_stats,
            copies_in_deck=copies,
            already_upgraded_copies=up_copies,
        )
        xn = np.clip((x - self.smith_mean) / self.smith_std, -8.0, 8.0)
        h = _relu(xn @ self.smith_w1 + self.smith_b1)
        ctx_logit = float((h @ self.smith_w2 + self.smith_b2).item() + (xn @ self.smith_skip).item())
        idx = self.smith_id_to_idx.get(cid)
        act_slot = min(2, max(0, int(act) - 1))
        if idx is not None:
            card_prior = float(self.smith_card_bias[idx] + self.smith_card_act[idx, act_slot])
            # Mild tie-break from live DeckPolicy upgrade gain for unseen edge cases
            return card_prior + ctx_logit + 0.06 * float(fallback_gain)
        # Unseen card: rely on context MLP + live upgrade gain
        if macro_smith_oov_v92:
            ctx_logit += float(self.smith_median_prior[act_slot])
        return ctx_logit + 0.25 * float(fallback_gain)

    def choose_smith_cards(self, state: dict[str, Any], *, fallback_benefit=None,
                           macro_smith_oov_v92=False):
        """Select card(s) to upgrade at a non-combat upgrade card_select prompt."""
        cards = state.get("cards") or ()
        player = state.get("player") or {}
        deck = player.get("deck") or ()
        ctx = state.get("context") or {}
        act = int(ctx.get("act", 1))
        floor = int(ctx.get("floor", 0))
        dstats = deck_proportion_stats(deck)

        def score(c):
            up = c.get("after_upgrade") or {}
            if not up and c.get("upgraded"):
                return -100.0
            fb = float(fallback_benefit(c)) if fallback_benefit is not None else 0.0
            return self.score_smith_card(
                c, act=act, floor=floor, deck=deck, deck_stats=dstats, fallback_gain=fb,
                macro_smith_oov_v92=macro_smith_oov_v92,
            )

        ranks = sorted(cards, key=score, reverse=True)
        n = min(len(ranks), max(int(state.get("min_select", 1)), int(state.get("max_select", 1))))
        return selected_cards(state, [c["index"] for c in ranks[:n]])


def remove_priority_v71(
    card: dict[str, Any],
    deck: list[dict[str, Any]],
    grade,
    *,
    act: int = 1,
    keep_quests: bool = True,
) -> float:
    """Explicit Silent A10 remove/transform priority: Curses > Strikes > Defends > Bad cards.

    Fixes the legacy bug where Strike (6 dmg) out-graded Defend (5 block), causing the bot
    to remove and transform Defends before Strikes (58% Defend vs 86% Strike in strong human wins).
    """
    cid = _card_id(card)
    if cid == "ASCENDERS_BANE" or card.get("removable") is False or "Eternal" in (card.get("keywords") or ()):
        return -100.0
    ctype = card.get("type")
    if keep_quests and ctype == "Quest":
        return -90.0
    if ctype in ("Curse", "Status") or (not keep_quests and ctype == "Quest"):
        return 100.0 + max(0.0, -float(grade(card))) * 0.25

    upgraded = bool(card.get("upgrades", 0) or card.get("upgraded"))
    if cid == "STRIKE_SILENT":
        # Protect minimum Act 1 offense only if deck has zero added attacks and <=2 Strikes left
        non_basic_attacks = sum(
            c.get("type") == "Attack" and _card_id(c) not in ("STRIKE_SILENT", "NEUTRALIZE")
            for c in deck
        )
        strikes = sum(_card_id(c) == "STRIKE_SILENT" for c in deck)
        if act == 1 and non_basic_attacks == 0 and strikes <= 2:
            return 12.0 - (3.0 if upgraded else 0.0)
        return 42.0 - (4.0 if upgraded else 0.0)

    if cid == "DEFEND_SILENT":
        defends = sum(_card_id(c) == "DEFEND_SILENT" for c in deck)
        low_def_pen = -8.0 if defends <= 2 else 0.0
        return 20.0 + low_def_pen - (4.0 if upgraded else 0.0)

    # Non-basic cards: only remove if actively harmful (very negative grade)
    g = float(grade(card))
    return max(-50.0, min(10.0, -g - 4.0)) - (5.0 if upgraded else 0.0)
