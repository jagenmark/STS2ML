"""Paired 192-seed greedy CPU evaluation for Schema 15 milestones (raw + EMA).

Evaluates on S15_BLOCK1 (192 paired seeds) with full strategic telemetry:
- Win rate, Act 2 & Act 3 reach and conversion rates
- Act 2 & Act 3 entry HP, HP%, upgrades, relics, deck size
- Card-reward skip rate, map elite selections, and rest site decisions (SMITH vs HEAL)
"""

import argparse
from pathlib import Path


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--workers", type=int, default=6)
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()


# Import the evaluation stack only after CLI validation, or directly in workers.
# ruff: noqa: E402
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import math
import random
import statistics
import sys
from time import perf_counter

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments" / "silent_online" / "public_ppo"))

from schema15 import distill_shards as ds
from schema15.distill_collect import NAME, Teacher, Worker
from schema15.export import export_actor
from schema15.manifest import CATALOG
from schema15.model import Actor, SHAPES
from schema15.native_actor import NativeActor
from schema15.projection import resolve
from schema15.trace import guard
from schema15.distill_eval import predict_student


def extract_actor_blob(ckpt_path: Path, key: str) -> bytes:
    # S15 publishes torch.save zip archives. Page in only the selected actor,
    # leaving optimizer, critic and other policy storages on disk.
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    state = {k[len("actor.") :]: v for k, v in ck[key].items() if k.startswith("actor.")}
    actor = Actor(SHAPES[1]).eval()
    missing, unexpected = actor.load_state_dict(state, strict=True)
    assert not missing and not unexpected
    return export_actor(actor, bf16=True)


RARITY_FIELDS = ("common", "uncommon", "rare", "rare_upgraded")


def entry_rarities(st):
    """Count copies in the permanent deck. Omit incomplete snapshots, including legacy cards."""
    player = st.get("player") or {}
    deck = st.get("deck") or player.get("deck")
    if deck is None or len(deck) != player.get("deck_size", len(deck)):
        return {}
    counts = dict.fromkeys(RARITY_FIELDS, 0)
    for card in deck:
        if not isinstance(card, dict):
            return {}
        identity = card.get("id")
        if isinstance(identity, str) and identity not in CATALOG:
            try:
                identity = resolve(identity, "CARD")
            except ValueError:
                identity = None
        model = CATALOG.get(identity, {}) if isinstance(identity, str) else {}
        rarity = model.get("rarity") or card.get("rarity")
        if not isinstance(rarity, str):
            return {}
        key = rarity.rsplit(".", 1)[-1].lower()
        if key in ("common", "uncommon", "rare"):
            counts[key] += 1
            if key == "rare":
                level = card.get("upgrades", card.get("upgrade_level", card.get("upgraded")))
                counts["rare_upgraded"] += bool(level)
        elif key not in ("basic", "ancient", "event", "special", "status", "curse", "token", "quest"):
            return {}
    return counts


def deck_summary(st: dict) -> dict:
    p = st.get("player") or {}
    deck = st.get("deck") or p.get("deck") or []
    relics = st.get("relics") or p.get("relics") or []
    potions = st.get("potions") or p.get("potions") or []
    hp = int(p.get("hp") or st.get("hp") or 0)
    max_hp = int(p.get("max_hp") or st.get("max_hp") or 1)
    gold = int(p.get("gold") or st.get("gold") or 0)
    upgraded = sum(
        1 for c in deck if isinstance(c, dict) and (c.get("upgraded") or c.get("upgrades") or 0)
    )
    return dict(
        hp=hp,
        max_hp=max_hp,
        hp_pct=hp / max(1, max_hp),
        gold=gold,
        deck_size=len(deck),
        upgraded=upgraded,
        relics=len(relics),
        potions=sum(1 for x in potions if x),
    )


def classify_choice(st: dict, bindings, chosen_idx: int, counts: Counter):
    dec = str(st.get("decision") or "").lower()
    if "rest" in dec or "campfire" in dec or dec == "rest_site":
        opts = st.get("options") or []
        smith_idx = heal_idx = None
        for idx, b in enumerate(bindings):
            oi = b.args.get("option_index") if hasattr(b, "args") and isinstance(b.args, dict) else None
            txt = json.dumps(opts[oi]).lower() if (oi is not None and 0 <= oi < len(opts)) else str(b).lower()
            if "smith" in txt or "upgrade" in txt:
                smith_idx = idx
            elif "heal" in txt or "rest" in txt:
                heal_idx = idx
        if smith_idx is None and heal_idx is None and len(bindings) >= 2:
            for idx, b in enumerate(bindings):
                oi = b.args.get("option_index") if hasattr(b, "args") and isinstance(b.args, dict) else None
                if oi == 0:
                    heal_idx = idx
                elif oi == 1:
                    smith_idx = idx
        counts["rest_total"] += 1
        if chosen_idx == smith_idx:
            counts["rest_smith"] += 1
        elif chosen_idx == heal_idx:
            counts["rest_heal"] += 1
    elif "map" in dec or "route" in dec:
        choices = st.get("choices") or []
        counts["map_total"] += 1
        txt = json.dumps(choices[chosen_idx]).lower() if chosen_idx < len(choices) else str(bindings[chosen_idx]).lower()
        if "elite" in txt:
            counts["map_elite"] += 1
    elif "card" in dec or "reward" in dec:
        has_skip = any("skip" in str(b).lower() for b in bindings)
        if has_skip and len(bindings) >= 2:
            counts["card_reward_total"] += 1
            if "skip" in str(bindings[chosen_idx]).lower():
                counts["card_reward_skip"] += 1
            else:
                counts["card_reward_take"] += 1


def run_game(dual, student, seed, idx, *, selector=None):
    frame = dual.start(seed, idx, evaluate=True)
    max_floor = 0
    max_act = 0
    act2_entry = None
    act3_entry = None
    counts = Counter()

    while not frame.done:
        st = frame.state or {}
        fl = int(st.get("floor") or 0)
        ac = int(st.get("act") or 0)
        if ac > max_act or (ac == max_act and fl > max_floor):
            max_act, max_floor = ac, fl
        if ac >= 2 and act2_entry is None:
            act2_entry = deck_summary(st) | entry_rarities(st)
        if ac >= 3 and act3_entry is None:
            act3_entry = deck_summary(st) | entry_rarities(st)

        if frame.steps % 128 == 0:
            guard()
        _, _, d = dual.observe(frame)
        result = predict_student(dual, student, d)
        if not result.legal.all():
            raise ValueError("Native mask drift")
        logits = result.logits[0]
        if logits.shape != (len(d.menu),) or not np.isfinite(logits).all():
            raise ValueError("Invalid greedy logits")
        act0 = int(np.argmax(logits))
        if selector is not None:
            act0 = selector(st, d, logits, act0)
            if type(act0) is not int or not 0 <= act0 < len(d.menu):
                raise ValueError("Invalid selected binding")
        if d.macro and len(d.menu) >= 2:
            classify_choice(st, d.bindings, act0, counts)
        frame = dual.step(d.bindings[act0])

    st = frame.state or {}
    if not frame.step_limit and st.get("decision") != "game_over":
        raise ValueError("Incomplete paired game")
    ac = int(st.get("act") or 0)
    fl = int(st.get("floor") or 0)
    if ac > max_act or (ac == max_act and fl > max_floor):
        max_act, max_floor = ac, fl
    return dict(
        won=False if frame.step_limit else bool(frame.won),
        capped=bool(frame.step_limit),
        act=max_act,
        floor=max_floor,
        steps=int(frame.steps),
        act2_entry=act2_entry,
        act3_entry=act3_entry,
        end=deck_summary(st),
        map_total=counts["map_total"],
        map_elite=counts["map_elite"],
        rest_total=counts["rest_total"],
        rest_smith=counts["rest_smith"],
        rest_heal=counts["rest_heal"],
        card_reward_total=counts["card_reward_total"],
        card_reward_skip=counts["card_reward_skip"],
        card_reward_take=counts["card_reward_take"],
    )


def _init_worker(root_str, teachers, blob_raw, blob_ema):
    global _worker, _raw, _ema
    torch.set_num_threads(1)
    _worker = Worker(Path(root_str), teachers)
    _raw = NativeActor(blob_raw)
    _ema = NativeActor(blob_ema)


def _eval_seed(task):
    i, seed = task
    raw_res, _ = _worker.run(run_game, _raw, seed, 2 * i)
    ema_res, _ = _worker.run(run_game, _ema, seed, 2 * i + 1)
    return i, seed, raw_res, ema_res


_BLOCK1_SHAPE = (20000, 192)
# SHA-256 of the row-major bytes from Random(17664).randrange(192).
_BLOCK1_SHA256 = "6438557d6dc6d0e7cced2d23f8ffed8195530b4165cdc1c10190bef44c97642c"


def _block1_mt_draws(rng):
    # Copy the Python state without advancing rng, so fallback starts at draw 0.
    try:
        version, state, _ = rng.getstate()
        if version != 3 or len(state) != 625 or not 0 <= state[-1] <= 624:
            return None
        mt = np.random.MT19937(0)
        mt.state = {"bit_generator": "MT19937", "state": {"key": state[:-1], "pos": state[-1]}}
    except (AttributeError, TypeError, ValueError, OverflowError, NotImplementedError):
        return None

    # CPython randrange(192) takes the high byte of each word and rejects
    # values >= 192. The pinned stream finishes in 20 bounded chunks.
    draws = np.empty(_BLOCK1_SHAPE, dtype=np.uint8)
    flat = draws.ravel()
    offset = 0
    for _ in range(20):
        candidates = (mt.random_raw(1 << 18) >> 24).astype(np.uint8)
        accepted = candidates[candidates < 192][:flat.size - offset]
        flat[offset:offset + accepted.size] = accepted
        offset += accepted.size
        if offset == flat.size:
            return draws if hashlib.sha256(draws).hexdigest() == _BLOCK1_SHA256 else None
    return None


@lru_cache(maxsize=1)
def _block1_draws():
    rng = random.Random(17664)
    draws = _block1_mt_draws(rng)
    if draws is None:
        count = math.prod(_BLOCK1_SHAPE)
        draws = np.fromiter((rng.randrange(192) for _ in range(count)), dtype=np.uint8,
                            count=count).reshape(_BLOCK1_SHAPE)
    draws.flags.writeable = False
    return draws


def _paired_interval(diffs):
    n = len(diffs)
    if n == 192:
        # Integer sums fit in int16. Partition at the original order statistics.
        sums = np.asarray(diffs, dtype=np.int8)[_block1_draws()].sum(axis=1, dtype=np.int16)
        sums.partition((500, 19500))
        return [100.0 * int(sums[i]) / n for i in (500, 19500)]
    rng = random.Random(17664)
    boots = sorted(100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(20000))
    return [boots[500], boots[19500]]


def paired_stats(wins_a, wins_b):
    n = len(wins_a)
    wa, wb = sum(wins_a), sum(wins_b)
    ao = sum(a and not b for a, b in zip(wins_a, wins_b))
    bo = sum(b and not a for a, b in zip(wins_a, wins_b))
    disc = ao + bo
    pval = (
        1.0
        if disc == 0
        else min(1.0, 2.0 * sum(math.comb(disc, j) for j in range(min(ao, bo) + 1)) / (2**disc))
    )
    diffs = [int(a) - int(b) for a, b in zip(wins_a, wins_b)]
    return dict(
        wins_a=wa,
        wins_b=wb,
        n=n,
        delta_pp=100.0 * (wa - wb) / n,
        ci95=_paired_interval(diffs),
        a_only=ao,
        b_only=bo,
        p_value=pval,
    )


def summarize(items):
    n = len(items)
    wins = sum(1 for x in items if x["won"])
    a2e = [x["act2_entry"] for x in items if x["act2_entry"]]
    a3e = [x["act3_entry"] for x in items if x["act3_entry"]]
    smiths = sum(x["rest_smith"] for x in items)
    heals = sum(x["rest_heal"] for x in items)
    skips = sum(x["card_reward_skip"] for x in items)
    cr_tot = sum(x["card_reward_total"] for x in items)

    def entry_stats(es):
        if not es:
            return None
        return dict(
            n=len(es),
            reach_pct=100.0 * len(es) / n,
            hp=statistics.mean(e["hp"] for e in es),
            hp_pct=100.0 * statistics.mean(e["hp_pct"] for e in es),
            upgrades=statistics.mean(e["upgraded"] for e in es),
            relics=statistics.mean(e["relics"] for e in es),
            deck_size=statistics.mean(e["deck_size"] for e in es),
            **{k: statistics.mean(e[k] for e in es) for k in RARITY_FIELDS if all(k in e for e in es)},
        )

    return dict(
        wins=wins,
        n=n,
        win_rate_pct=100.0 * wins / n,
        act2_entry=entry_stats(a2e),
        act3_entry=entry_stats(a3e),
        conv_win_given_act3_pct=100.0 * wins / max(1, len(a3e)),
        elites_per_run=statistics.mean(x["map_elite"] for x in items),
        rest_smith=smiths,
        rest_heal=heals,
        rest_smith_pct=100.0 * smiths / max(1, smiths + heals),
        card_skip=skips,
        card_reward_total=cr_tot,
        card_skip_pct=100.0 * skips / max(1, cr_tot),
    )


def main():
    _evaluate(_parse_args())


def _evaluate(args):
    torch.set_num_threads(1)
    guard()
    phase3 = (REPO / "artifacts" / "s15-phase3").resolve()
    seeds = ds.read(phase3 / "seeds.json")["panels"]["block1"]
    assert len(seeds) == 192
    screen_dir = phase3 / "student-4x256x768-v2" / "screen"
    v0_wins = [bool(ds.read(screen_dir / f"pair-{i:03d}.json")["student"]) for i in range(192)]

    blob_raw = extract_actor_blob(args.ckpt, "raw")
    blob_ema = extract_actor_blob(args.ckpt, "ema")
    teachers = Teacher(phase3 / "teacher" / NAME).teachers

    t0 = perf_counter()
    raw_results, ema_results = [None] * 192, [None] * 192
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(phase3), teachers, blob_raw, blob_ema),
    ) as pool:
        futs = [pool.submit(_eval_seed, (i, s)) for i, s in enumerate(seeds)]
        done = 0
        for fut in as_completed(futs):
            i, seed, r_res, e_res = fut.result()
            raw_results[i] = dict(seed=seed, **r_res)
            ema_results[i] = dict(seed=seed, **e_res)
            done += 1
            if done % 64 == 0 or done == 192:
                rw = sum(1 for x in raw_results if x and x["won"])
                ew = sum(1 for x in ema_results if x and x["won"])
                print(
                    f"  [{args.label}] {done:3d}/192 ({perf_counter()-t0:5.1f}s) | "
                    f"raw={rw}/{done} ({100*rw/done:.1f}%) ema={ew}/{done} ({100*ew/done:.1f}%)",
                    flush=True,
                )

    raw_sum = summarize(raw_results)
    ema_sum = summarize(ema_results)
    raw_vs_v0 = paired_stats([x["won"] for x in raw_results], v0_wins)
    ema_vs_v0 = paired_stats([x["won"] for x in ema_results], v0_wins)

    payload = dict(
        label=args.label,
        ckpt=str(args.ckpt.resolve()),
        elapsed_s=perf_counter() - t0,
        seeds=seeds,
        v0_wins=v0_wins,
        summary_raw=raw_sum,
        summary_ema=ema_sum,
        paired_raw_vs_v0=raw_vs_v0,
        paired_ema_vs_v0=ema_vs_v0,
        raw=raw_results,
        ema=ema_results,
    )
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== {args.label} COMPLETE ({perf_counter()-t0:.1f}s) ===\n"
        f"  RAW: {raw_sum['wins']}/192 ({raw_sum['win_rate_pct']:.2f}%) | vs v0: {raw_vs_v0['delta_pp']:+.2f} pp (p={raw_vs_v0['p_value']:.4f}) | "
        f"elites={raw_sum['elites_per_run']:.2f}/run | SMITH={raw_sum['rest_smith_pct']:.1f}% | skip={raw_sum['card_skip_pct']:.1f}%\n"
        f"  EMA: {ema_sum['wins']}/192 ({ema_sum['win_rate_pct']:.2f}%) | vs v0: {ema_vs_v0['delta_pp']:+.2f} pp (p={ema_vs_v0['p_value']:.4f}) | "
        f"elites={ema_sum['elites_per_run']:.2f}/run | SMITH={ema_sum['rest_smith_pct']:.1f}% | skip={ema_sum['card_skip_pct']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    _evaluate(args)
