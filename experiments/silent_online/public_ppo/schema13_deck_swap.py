"""Paired, reproducible deck-swap assay on archived parity4 card rewards (Python 3.14)."""

import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

import settings
import numpy as np

import numeric
from rollout import legal_actions
from schema13_features import CommandHistory
import schema12_model as m12
import schema12_native as n12
import schema13_model as m13
import schema13_native as n13


def pairs(samples):
    decks = [s["state"]["player"]["deck"] for s in samples]
    donors = []
    for i, sample in enumerate(samples):
        others = [j for j, deck in enumerate(decks) if samples[j]["act"] == sample["act"] and deck != decks[i]]
        distance = min(abs(len(decks[i]) - len(decks[j])) for j in others)
        donors.append([j for j in others if abs(len(decks[i]) - len(decks[j])) == distance])
    rng = np.random.default_rng(411)
    for _ in range(5):
        for i, choices in enumerate(donors):
            yield i, int(rng.choice(choices))


def compare(source, checkpoint, samples_path, *, perturb=False):
    samples = [s for s in json.loads(samples_path.read_text(encoding="utf-8")) if s["phase"] == "card_reward"]
    states = [dict(s["state"], observed_history=CommandHistory(s["state"]["observed_history"])) for s in samples]
    actions = [legal_actions(s, "deck-swap") for s in states]

    @lru_cache(maxsize=256)
    def encode(i, donor):
        player = states[donor]["player"]
        state = dict(states[i], player=dict(states[i]["player"], deck=player["deck"], deck_size=player["deck_size"]))
        return numeric.encode_fields(state, actions[i], schema=13, canonical=True)[:3]

    with np.load(source) as archive:
        baseline = m12.load_weights(archive, ema=True)
    with np.load(checkpoint) as archive:
        weights = m13.load_weights(archive, ema=True)
    if perturb:
        weights["deck_out"] = np.random.default_rng(411).normal(0, 0.3, m13.RANK).astype(np.float32)
    ablated = dict(weights, deck_out=np.zeros_like(weights["deck_out"]))
    engines = ((n12, baseline), (n13, weights), (n13, ablated))
    # Keep three independent hot workspaces, including a separate S13 ablation.
    forwards = []
    for module, w in engines:
        workspace = module.NativeForward(module.library(), (256, 8, 4), module.actor_shapes(256, 4))
        workspace.bind(w, module.actor_shapes(256, 4))
        forwards.append(partial(workspace, with_value=False, all_values=False, borrow=True))

    def probabilities(logits):
        masses = np.exp(logits.astype(np.float64) - logits.max())
        return masses / masses.sum()

    results = []
    max_ablation = max_source = 0.0
    for i, j in pairs(samples):
        original, swapped = encode(i, i), encode(i, j)
        assert original[1] == swapped[1] and np.array_equal(original[2], swapped[2])
        predictions = [np.stack([probabilities(row) for row in infer([original, swapped])])
                       for infer in forwards]
        max_source = max(max_source, float(np.max(np.abs(predictions[0] - predictions[1]))))
        max_ablation = max(max_ablation, float(np.max(np.abs(predictions[1] - predictions[2]))))
        results.append([(0.5 * np.abs(p[0] - p[1]).sum(), int(p[0].argmax() != p[1].argmax()))
                        for p in predictions])
    measures = np.array(results)
    return dict(pairs=len(results), max_probability_difference=max_source, max_deck_ablation=max_ablation,
                median_tv=np.median(measures[:, :, 0], axis=0).tolist(),
                flips=measures[:, :, 1].sum(0).astype(int).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--perturb", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.checkpoint, args.samples, perturb=args.perturb)))
