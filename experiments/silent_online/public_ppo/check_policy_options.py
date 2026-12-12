"""Reproduce the Schema 13 policy experiments on frozen local CPU fixtures."""

import argparse
from collections import Counter
import hashlib
import json
import pickle

import numpy as np

import rollout  # Select the pinned public deck features before loading the fixture.
import audit_schema13 as audit
from map_context import augment, summarize
from policy_options import ACTIVE
import schema13_features as features
import schema13_model as model


def weights(version):
    with np.load(audit.MAIN / f"train/v{version}.npz") as archive:
        return model.load_weights(archive, ema=True)


def offers():
    if "potion_choices" in ACTIVE:
        raise ValueError("Keep the archived action space for the offer order test")
    changes = []
    for version in (16265, 16421, 16698, 16916):
        w = weights(version)
        for sample in json.loads((audit.MAIN / f"ema-eval/v{version}/macro-states.json").read_bytes()):
            state = sample["state"]
            if state["decision"] == "card_reward" and len(state["cards"]) > 1:
                state["observed_history"] = features.CommandHistory(state["observed_history"])
                changes.append(next(audit.reward_order(state, w)))
    return dict(menus=len(changes), flips=sum(c for c, _ in changes), max_tv=max(v for _, v in changes))


def frozen():
    with (audit.ROOT / "pimc-tuning-v16916/inputs.pkl").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != audit.CACHE_SHA:
            raise ValueError("Unexpected trajectory cache")
        stream.seek(0)
        while stream.peek():
            (state, actions), _ = pickle.load(stream)
            yield state, actions


def layout(state):
    return dict(rows=state["map_rows"], boss=state.get("map_boss"))


def routes():
    counts = Counter()
    def observe(state):
        counts["menus"] += 1
        for records in summarize(state, layout(state), joint=True).values():
            counts["roots"] += 1
            if len(records) <= 2:
                continue
            counts["multiple_options"] += 1
            low, high, *choices = records
            if high["room_Shop"] and high["room_RestSite"]:
                counts["both_individually_possible"] += 1
                both = [r for r in choices if r["room_Shop"] and r["room_RestSite"]]
                if not both:
                    counts["exclusive"] += 1
                elif both[0]["room_Monster"] > low["room_Monster"]:
                    counts["both_require_more_monsters"] += 1
    for version in (16265, 16421, 16698, 16916):
        for sample in json.loads((audit.MAIN / f"ema-eval/v{version}/macro-states.json").read_bytes()):
            state = sample["state"]
            if state["decision"] == "map_select" and state.get("map_rows"):
                observe(state)
    return counts


def parity():
    from itertools import islice
    from test_schema13 import load_net, inputs, numpy_outputs, Net13, synthetic
    from schema13_native import infer_native, library

    w = weights(16916)
    net = load_net(Net13, w)
    dll = library()
    if dll is None:
        raise ValueError("Native DLL required")
    counts = Counter()
    def rows():
        for state, actions in frozen():
            row = audit.encode(state, actions)
            counts[state["decision"]] += 1
            if "map_context" in ACTIVE and state["decision"] == "map_select":
                row = augment(row, state, actions, layout(state))
            yield row
        for phase in ("event_choice", "bundle_select"):
            yield synthetic(phase)
    maxima = {}
    source = rows()
    while batch := list(islice(source, 4)):
        ref = model.infer_numpy(w, batch, all_values=True)
        for name, result in (("torch", numpy_outputs(net, inputs(features, batch))[:3]),
                             ("native", infer_native(dll, w, batch, all_values=True))):
            np.testing.assert_array_equal(result[0].argmax(1), ref[0].argmax(1))
            for x, y in zip(result, ref, strict=True):
                np.testing.assert_allclose(x, y, atol=2e-4, rtol=0)
                maxima[name] = max(maxima.get(name, 0), float(np.max(np.abs(x - y))))
    return dict(frozen=counts, synthetic=2, max_absolute_error=maxima)


if __name__ == "__main__":
    checks = dict(offers=offers, routes=routes, parity=parity)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=checks)
    check = parser.parse_args().check
    if rollout.numeric.SCHEMA != 13:
        parser.error("Set PUBLIC_MODEL_SCHEMA=13")
    print(json.dumps(dict(options=ACTIVE, **{check: checks[check]()}), indent=2))
