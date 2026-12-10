"""Single-worker paired card reward pilot. Run with the native actor's Python."""
import argparse
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from pimc_eval import ARTIFACTS, lower_priority, write_result

RUN = ARTIFACTS / "card-branches-v10941"
CHECKPOINT = ARTIFACTS / "public-ppo-schema13-v114-main/train/v10941.npz"
REPEATS = 2
SPLIT = 12


def policy(game, weights):
    from numeric import infer_np
    from ppo_actor import distribution
    ticket, row = game.features(include_teacher=False)
    logits = infer_np(weights, [row], borrow=True)
    return ticket, distribution(logits[0, :len(row[1])])


def execute(game, weights, index):
    import numpy as np
    from ppo_actor import Episode
    from rollout import restore_game, snapshot_game
    seed = f"CARDPILOT10941_{index:06d}"
    rng = np.random.default_rng([10941, index, 0])
    game.reset(seed)
    count = 0
    for step in range(3000):
        act, floor, *_ = game.progress()
        if game.phase == "game_over" or act != 1:
            return dict(index=index, seed=seed, status="no_root")
        ticket, probs = policy(game, weights)
        if game.phase == "card_reward" and len(probs) > 1:
            count += 1
            if count == 1 + index % 3:
                break
        game.step(ticket, int(rng.choice(len(probs), p=probs)))
    else:
        raise RuntimeError("root step limit")
    bindings = [(a.kind, a.args) for a in game._pending[1]]
    state = game._state
    player = state["player"]
    cards = {c["index"]: c["id"] for c in state["cards"]}
    labels = [cards[a["card_index"]] if "card_index" in a else a.get("option_id", k) for k, a in bindings]
    root = snapshot_game(game)
    digest = game._game._observation_digest()
    result = dict(index=index, seed=seed, status="complete", floor=floor, reward=count,
                  hp=player["hp"], deck=player["deck"], relics=player["relics"],
                  actions=labels, probability=probs.tolist(), digest=digest, outcomes=[])
    def play(action, repeat):
        restore_game(game, deepcopy(root))
        ticket, restored = policy(game, weights)
        if (game._game._observation_digest() != digest or bindings != [(a.kind, a.args) for a in game._pending[1]]
                or not np.array_equal(probs, restored)):
            raise ValueError("root restoration mismatch")
        ep = Episode(seed, np.random.default_rng([10941, index, 1, repeat]))
        ep.observe(game)
        game.step(ticket, action)
        boss_hp = None
        for n in range(step + 1, 3001):
            ep.observe(game)
            if boss_hp is None and (1, ep.floors[0]) in ep.bosses:
                boss_hp = game._state["player"]["hp"]
            if game.phase == "game_over":
                return dict(a1=ep.act >= 2, win=bool(ep.won), floor=sum(ep.floors), boss_hp=boss_hp, steps=n)
            ticket, p = policy(game, weights)
            game.step(ticket, int(ep.rng.choice(len(p), p=p)))
        raise RuntimeError("continuation step limit")
    for action in range(len(probs)):
        result["outcomes"].append([play(action, rep) for rep in range(REPEATS)])
    if index == 0 and result["outcomes"][0][0] != play(0, 0):
        raise ValueError("duplicate branch failed")
    return result



def outcome(root, action, field):
    values = [r[field] for r in root["outcomes"][action]]
    return mean((v or 0) for v in values)


def ranking(root):
    return sorted(range(len(root["actions"])), key=root["probability"].__getitem__, reverse=True)


def report():
    import numpy as np
    # Fit one public decision rule on discovery roots. Baseline is always eligible.
    # Rule candidates choose rank 2 for low-confidence offers or on every offer.
    roots = [json.loads((RUN / f"seed-{i:03d}.json").read_text()) for i in range(2 * SPLIT)]
    roots = [r for r in roots if r["status"] == "complete"]
    discovery = [r for r in roots if r["index"] < SPLIT]
    heldout = [r for r in roots if r["index"] >= SPLIT]
    def pick(r, threshold):
        top, second, *_ = ranking(r)
        return second if r["probability"][top] <= threshold else top
    def totals(rows, threshold):
        return {key: mean(outcome(r, pick(r, threshold), key) for r in rows)
                for key in ("a1", "floor", "win", "boss_hp")}
    candidates = [0, 0.90, 0.99, 1]
    fits = [totals(discovery, t) for t in candidates]
    best = max(range(len(fits)), key=lambda i: (fits[i]["a1"], fits[i]["floor"]))
    threshold = candidates[best]
    comparisons = {}
    for name, rows in (("discovery", discovery), ("holdout", heldout)):
        # Integrate over the frozen policy's categorical draw at the root.
        sampled = {key: mean(sum(p * outcome(r, a, key) for a, p in enumerate(r["probability"]))
                             for r in rows) for key in ("a1", "floor", "win", "boss_hp")}
        comparisons[name] = dict(n=len(rows), sampled_policy=sampled, baseline=totals(rows, 0),
                                 rule=totals(rows, threshold),
                                 changed=sum(pick(r, threshold) != ranking(r)[0] for r in rows))
    delta = [outcome(r, pick(r, threshold), "a1") - outcome(r, ranking(r)[0], "a1") for r in heldout]
    boot = np.random.default_rng(77).choice(delta, size=(10000, len(delta))).mean(axis=1)
    summary = dict(split=SPLIT, repeats=REPEATS, thresholds=candidates, fits=fits,
                   selected_threshold=threshold, comparisons=comparisons,
                   paired_a1_bootstrap95=np.quantile(boot, [.025, .975]).tolist(),
                   favorite_offered=sum(bool({"CARD.NOXIOUS_FUMES", "CARD.FOOTWORK"}.intersection(r["actions"])) for r in roots),
                   completed_seeds=len(roots), branches=sum(len(r["outcomes"])*REPEATS for r in roots))
    # A hindsight pick on repeat 0 is diagnostic only. Both repeats retain
    # the same game seed, including hidden future draws and offers.
    ranked = []
    for r in roots:
        top = ranking(r)[0]
        def score(a):
            first = r["outcomes"][a][0]
            return first["a1"], first["floor"]
        alternative = max(ranking(r), key=score)
        base, selected = r["outcomes"][top][1], r["outcomes"][alternative][1]
        ranked.append(dict(changed=alternative != top, a1=int(selected["a1"])-int(base["a1"]),
                           floor=selected["floor"]-base["floor"], win=int(selected["win"])-int(base["win"])))
    summary["same_seed_repeat_check"] = {k: sum(row[k] for row in ranked) for k in ranked[0]}
    write_result(RUN / "report.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", type=int, default=2 * SPLIT)
    args = parser.parse_args()
    if not 1 <= args.stop <= 2 * SPLIT:
        parser.error(f"--stop must be between 1 and {2 * SPLIT}")
    lower_priority()
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_SCHEMA13_INFERENCE="native",
        PUBLIC_SCHEMA13_DLL=str(ARTIFACTS / "public-ppo-schema13-fp32/schema13_actor.dll"),
        PUBLIC_PATCH_RUNTIME=str(ARTIFACTS / "public-ppo-schema11-v114-parity4-staging"),
        PUBLIC_MODEL_WIDTH="256", PUBLIC_MODEL_LAYERS="4", PUBLIC_MODEL_HEADS="8",
        DOTNET_TieredCompilation="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from ppo_actor import evaluation_weights
    from rollout import Rollout
    weights = evaluation_weights(CHECKPOINT, "ema")
    RUN.mkdir(exist_ok=True)
    identity = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    with TemporaryDirectory() as work, closing(Rollout(Path(work) / "host", act_list="seeded")) as game:
        for index in range(args.stop):
            path = RUN / f"seed-{index:03d}.json"
            if path.exists():
                if json.loads(path.read_text())["checkpoint_sha256"] != identity:
                    raise RuntimeError("checkpoint changed")
                continue
            started = perf_counter()
            result = execute(game, weights, index)
            result.update(checkpoint_sha256=identity, elapsed=perf_counter() - started)
            write_result(path, result)
            print(index, result["status"], round(result["elapsed"], 1), flush=True)

    if args.stop == 2 * SPLIT:
        report()

if __name__ == "__main__":
    main()
