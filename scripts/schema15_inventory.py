"""Bounded public inventory contrasts for Schema 15 detailed CPU exports."""
from base64 import b64decode, b64encode
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import blake2b
import json
import math
import zlib

from schema14_env import Action
from schema14_valuation import intervene, stats


def observe(trace, seed, frame, value):
    # Card rewards have an observed, inventory-independent offer menu. Avoid
    # map memory, purchases and any effects of actually consuming the item.
    state = frame.state
    act = state["context"]["act"]
    rank = blake2b(f"{seed}/{frame.steps}".encode(), digest_size=8).hexdigest()
    old = trace.samples.get(act)
    if old and old["rank"] <= rank:
        return
    trace.samples[act] = dict(
        rank=rank, act=act, seed=seed, state=deepcopy(state), base=value,
        actions=[[a.kind, a.args] for a in frame.actions],
    )


def unpack(trace):
    data = getattr(trace, "inventory_probe", None)
    if not data:
        return [], []
    return json.loads(zlib.decompress(b64decode(data)))


class Inventory:
    """Reduce in seed order, independent of parallel completion and restarts."""

    def __init__(self):
        self.items = {}
        self.samples = []
        self.counts = Counter()

    def extend(self, samples, items):
        for sample in samples:
            self.samples.append(sample)
            self.counts[sample["act"]] += 1
        for kind, source, item in items:
            self.items[item["id"]] = (kind, source, item)

    def save(self, trace):
        samples = [s for a, s in trace.samples.items() if self.counts[a] < 16]
        items = []
        for kind, preferred in (("relic", "equipped"), ("potion", "belt")):
            for ident, (source, item) in getattr(trace, kind + "s").items():
                prior = self.items.get(ident)
                if not prior or (prior[1] != preferred and source == preferred):
                    items.append((kind, source, item))
        self.extend(samples, items)
        if not samples and not items:
            return None
        raw = json.dumps([samples, items], allow_nan=False, separators=(",", ":")).encode()
        return b64encode(zlib.compress(raw)).decode("ascii")


def score(inventory, infer, check, item_name):
    groups = defaultdict(list)
    for sample in inventory.samples:
        check()
        state = sample["state"]
        actions = tuple(Action(kind, args) for kind, args in sample["actions"])
        base = infer(state, actions)
        if not math.isfinite(base) or abs(base - sample["base"]) > 1e-5:
            raise ValueError("Inventory baseline differs from captured critic")
        for j, (ident, (kind, _, item)) in enumerate(sorted(inventory.items.items())):
            if j and j % 32 == 0:
                check()
            if kind == "potion" and -1 not in state["player"].get("potion_slots", []):
                continue
            altered = intervene(state, kind, item)
            if altered is None:
                continue
            delta = infer(altered, actions) - base
            if not math.isfinite(delta):
                raise ValueError("Nonfinite inventory contrast")
            groups[ident].append((sample["act"], delta))
    result = dict(relic_values=[], potion_values=[], macro_sample=dict(
        method="s15-public-fp32-reward-v1", count=len(inventory.samples),
        runs=len({s["seed"] for s in inventory.samples}),
        by_act={str(a): {"card_reward": n} for a, n in inventory.counts.items()},
    ))
    for ident, (kind, source, item) in sorted(inventory.items.items()):
        entries = groups[ident]
        by_act = defaultdict(list)
        for act, delta in entries:
            by_act[str(act)].append(delta)
        result[kind + "_values"].append(dict(
            id=ident, name=item_name(item), payload_source=source,
            by_act={a: stats(ds) for a, ds in by_act.items()},
            **stats([delta for _, delta in entries]),
        ))
    return result
