"""Evaluate frozen schema 10 EMA on the TIME1129 panel and record draft choices."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import repeat
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CODE = REPO / "experiments/silent_online/public_ppo"
N = 192
SEEDS = [f"TIME1129_EVAL_{i:07d}" for i in range(N)]
CARD_MIN_OFFERS = 15
sys.path.insert(0, str(CODE))


def write(path, data):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False,
                                mode="w", encoding="utf-8", newline="\n") as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def card_name(card):
    return card.get("name") or card["id"].split(".")[-1].replace("_", " ").title()


def evaluate_actor(index, work, checkpoint, cap):
    import ppo_actor
    from ppo_timed import TimedActor
    from rollout import Rollout

    class TracedActor(TimedActor):
        def finish(self, lane, status):
            state = self.games[lane]._state
            receipt = super().finish(lane, status)
            if status == "terminal":
                receipt["deck_size"] = state["player"]["deck_size"]
            return receipt

    ppo_actor.MAX_EPISODE = cap
    actor = TracedActor(index, work / str(index), work)
    actor.panel = []
    original_features, original_dispatch = Rollout.features, Rollout.dispatch
    original_infer = ppo_actor.infer_np
    reward_rows, rewards, smith = {}, [], []

    def features(game, **options):
        ticket, row = original_features(game, **options)
        if game.phase == "card_reward":
            reward_rows[id(row)] = game, len(game._pending[1])
        return ticket, row

    def infer(weights, rows):
        logits = original_infer(weights, rows)
        for offset, row in enumerate(rows):
            captured = reward_rows.pop(id(row), None)
            if captured is not None:
                game, count = captured
                game.eval_reward_confidence = float(ppo_actor.distribution(logits[offset, :count]).max())
        return logits

    def dispatch(game, action):
        phase = game.phase
        state = game._state
        if phase == "card_reward":
            assert action.kind in ("select_card_reward", "skip_card_reward")
            episode = actor.episodes[actor.games.index(game)]
            chosen = action.args.get("card_index")
            cards = [dict(id=card["id"], name=card_name(card), picked=card["index"] == chosen)
                     for card in state["cards"]]
            assert sum(card["picked"] for card in cards) == (chosen is not None)
            reward = dict(seed=episode.seed, act=episode.act, cards=cards, skip=chosen is None,
                          max_probability=game.eval_reward_confidence)
            result = original_dispatch(game, action)
            rewards.append(reward)
            return result
        if phase == "rest_site" and action.kind == "choose_option":
            option = next(option for option in state["options"] if option["index"] == action.args["option_index"])
            result = original_dispatch(game, action)
            game.eval_smith_pending = option["option_id"].upper() == "SMITH" and game.phase == "card_select"
            return result
        if phase == "card_select" and getattr(game, "eval_smith_pending", False):
            episode = actor.episodes[actor.games.index(game)]
            args = action.args.get("indices", "")
            selected = {int(value) for value in args.split(",") if value}
            cards = [card for card in state["cards"] if card["index"] in selected]
            assert len(cards) == len(selected)
            result = original_dispatch(game, action)
            smith.extend(dict(seed=episode.seed, id=card["id"], name=card_name(card)) for card in cards)
            game.eval_smith_pending = False
            return result
        return original_dispatch(game, action)

    Rollout.features, Rollout.dispatch = features, dispatch
    ppo_actor.infer_np = infer
    try:
        return actor.evaluate(ppo_actor.evaluation_weights(checkpoint, "ema")), rewards, smith
    finally:
        Rollout.features, Rollout.dispatch = original_features, original_dispatch
        ppo_actor.infer_np = original_infer
        actor.close()


def run_panel(checkpoint, workers):
    rows = {}
    affected = set(SEEDS)
    with TemporaryDirectory() as work:
        for cap in (3000, 30_000, 100_000, 300_000):
            slots = sorted({int(seed.rsplit("_", 1)[1]) % 24 // 2 for seed in affected})
            if not slots:
                break
            print(f"Starting {len(affected)} seeds at cap {cap} with up to {workers} workers", flush=True)
            with ProcessPoolExecutor(max_workers=min(len(slots), workers)) as pool:
                results = pool.map(evaluate_actor, slots, repeat(Path(work)), repeat(checkpoint), repeat(cap))
                for index, (receipts, rewards, smith) in zip(slots, results, strict=True):
                    for receipt in receipts:
                        seed = receipt["seed"]
                        if seed in affected and (seed not in rows or receipt["status"] == "terminal"
                                                 or receipt["steps"] >= rows[seed][0]["steps"]):
                            rows[seed] = (receipt, [r for r in rewards if r["seed"] == seed],
                                          [r for r in smith if r["seed"] == seed])
                    print(f"Actor {index}: {Counter(r['status'] for r in receipts)}", flush=True)
            assert set(rows) == set(SEEDS)
            affected = {seed for seed, (receipt, _, _) in rows.items() if receipt["status"] != "terminal"}
    return [rows[seed] for seed in SEEDS]


def percentage(count, total):
    return round(100 * count / total, 5) if total else None


def rate(rows):
    skips = sum(row["skip"] for row in rows)
    return dict(decisions=len(rows), skips=skips, skip_rate_pct=percentage(skips, len(rows)))


def deck_size(rows, act=1):
    sizes = [row["deck_size"] for row in rows if row["act"] >= act]
    return dict(runs=len(sizes), mean=round(mean(sizes), 4) if sizes else None)


def summarize(results):
    receipts = [row for row, _, _ in results]
    terminal = [row for row in receipts if row["status"] == "terminal"]
    rewards = [choice for row, choices, _ in results if row["status"] == "terminal" for choice in choices]
    smith = [choice for row, _, choices in results if row["status"] == "terminal" for choice in choices]
    floors = [row["floor"] for row in terminal]
    counts = dict(
        act1_boss=sum(row["reached_a1_boss"] or row["floor"] >= 17 for row in terminal),
        act1_clear=sum(row["a1"] for row in terminal),
        act2_boss=sum(row["floor"] >= 33 for row in terminal),
        act2_clear=sum(row["a2"] for row in terminal),
        act3_boss=sum(row["floor"] >= 50 for row in terminal),
        wins=sum(row["win"] for row in terminal),
    )
    offered = Counter(card["id"] for reward in rewards for card in reward["cards"])
    picked = Counter(card["id"] for reward in rewards for card in reward["cards"] if card["picked"])
    names = {card["id"]: card["name"] for reward in rewards for card in reward["cards"]}
    choices = [dict(id=key, name=names[key], picked=picked[key], offered=total,
                    pick_rate_pct=percentage(picked[key], total)) for key, total in offered.items()]
    smith_names = {card["id"]: card["name"] for card in smith}
    smith_counts = Counter(card["id"] for card in smith)
    probability = median(row["max_probability"] for row in rewards) if rewards else None
    return dict(
        terminal_runs=len(terminal), host_errors=sum(row["status"] == "host_error" for row in receipts),
        step_limits=sum(row["status"] == "step_limit" for row in receipts),
        strength=dict(mean_floor=round(mean(floors), 4) if floors else None,
                      median_floor=median(floors) if floors else None, max_floor=max(floors, default=None),
                      **{key: dict(count=count, total=N, percent=percentage(count, N))
                         for key, count in counts.items()}),
        card_reward=dict(
            **rate(rewards), median_max_probability_pct=round(100 * probability, 5) if probability is not None else None,
            by_act={str(act): rate([row for row in rewards if row["act"] == act]) for act in (1, 2, 3)},
            all_cards=sorted(choices, key=lambda row: row["id"]),
            rejected_min_offers=CARD_MIN_OFFERS,
            top_picked=sorted((row for row in choices if row["picked"]),
                              key=lambda row: (-row["picked"], -row["pick_rate_pct"], row["id"]))[:12],
            top_rejected=sorted((row for row in choices if row["offered"] >= CARD_MIN_OFFERS),
                                key=lambda row: (row["pick_rate_pct"], -row["offered"], row["id"]))[:10],
        ),
        smith_upgrades=[dict(id=key, name=smith_names[key], count=smith_counts[key])
                        for key in sorted(smith_counts, key=lambda key: (-smith_counts[key], key))],
        deck_size=dict(overall=deck_size(terminal), act2=deck_size(terminal, 2), act3=deck_size(terminal, 3)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    runtime = args.runtime.resolve(strict=True)
    os.environ.update(PUBLIC_PATCH_RUNTIME=str(runtime), PUBLIC_MODEL_SCHEMA="10", PUBLIC_EVAL_SEEDS=str(N),
                      PUBLIC_SCHEMA10_INFERENCE="native", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("SILENT_REPLICA", "SILENT_NIGHT_TARGET"):
        os.environ.pop(key, None)
    from settings import CODE as configured_code
    import numpy as np

    assert configured_code == CODE
    with np.load(checkpoint) as weights:
        assert int(weights["schema"]) == 10
        os.environ.update(PUBLIC_MODEL_WIDTH=str(int(weights["width"])),
                          PUBLIC_MODEL_HEADS=str(int(weights["heads"])))
    started = monotonic()
    results = run_panel(checkpoint, args.workers)
    summary = dict(checkpoint=checkpoint.stem, weights="ema", seeds=N, panel="TIME1129_EVAL",
                   evaluated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   seconds=round(monotonic() - started, 2), runtime=runtime.name, **summarize(results))
    output = HERE / checkpoint.stem
    output.mkdir(exist_ok=True)
    write(output / "receipts.json", [row for row, _, _ in results])
    write(output / "choices.json", {row["seed"]: dict(card_reward=rewards, smith=smith)
                                    for row, rewards, smith in results})
    write(HERE.parent / f"ema-eval-{checkpoint.stem}.json", summary)
    write(HERE.parent / "ema-eval-latest.json", summary)
    print(f"Published {checkpoint.stem}: {summary['terminal_runs']}/{N} terminal runs", flush=True)


if __name__ == "__main__":
    main()
