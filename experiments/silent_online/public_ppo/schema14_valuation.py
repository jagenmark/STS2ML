"""Public-only EMA inventory contrasts on observed Schema 14 macro states."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from math import isfinite
from statistics import mean, stdev


def archive(root, version, n):
    old = {}
    for mode in ("sampled", "greedy"):
        name = f"v{version}" + ("-greedy" if mode == "greedy" else "")
        path = root / f"ema-eval-{name}.json"
        summary = json.loads(path.read_bytes())
        receipts = json.loads((root / "ema-eval" / name / "receipts.json").read_bytes())
        if (summary["schema"], summary["checkpoint"], summary["policy"], summary["weights"],
                summary["seeds"], len(receipts)) != (14, f"v{version}", mode, "ema", n, n):
            raise ValueError("Archived panel mismatch")
        if "macro_sample" in summary and summary["macro_sample"].get("method") != "s14-public-ema-v1":
            raise ValueError("Refusing to overwrite an unrelated valuation")
        # Spread over the fixed panel and include later acts whenever available.
        indices = set(range(0, n, 12))
        indices.update([i for i, r in enumerate(receipts) if r["act"] == 3][:3])
        old[mode] = dict(path=path, summary=summary, receipts=receipts, indices=indices)
    return old


def capture(trace, frame, value, memory=None):
    state = frame.state
    rank = trace.t.sample_rank(trace.seed, state["context"]["act"], frame.steps, state)
    if rank is None:
        return
    key, priority = rank
    # Keep one representative per phase and act in each sampled game.
    key = key[:2]
    if key in trace.t.samples and trace.t.samples[key]["priority"] <= priority:
        return
    trace.t.samples[key] = dict(seed=trace.seed, act=key[0], phase=key[1], priority=priority,
                                state=deepcopy(state), actions=frame.actions, base_macro_value=value)
    if memory is not None:
        trace.t.samples[key]["map_memory"] = deepcopy(vars(memory))


def intervene(state, kind, item):
    player = state["player"]
    if kind == "card":
        deck = [*player["deck"], item]
        player = dict(player, deck=deck, deck_size=len(deck))
    elif kind == "relic":
        relics = player.get("relics") or []
        if any(r["id"] == item["id"] for r in relics):
            return None
        player = dict(player, relics=[*relics, item])
    elif kind == "potion":
        slots = list(player["potion_slots"])
        potions = player.get("potions") or []
        index = max((p["index"] for p in potions), default=-1) + 1
        slots[slots.index(-1)] = index
        potion = {k: item[k] for k in ("id", "name", "target_type", "vars", "description") if k in item}
        player = dict(player, potion_slots=slots, potions=[*potions, dict(potion, index=index)])
    else:
        raise ValueError(kind)
    return dict(state, player=player)


def stats(values):
    n = len(values)
    return dict(delta_v=mean(values) if n else None, base_n=n,
                stderr=stdev(values) / n**0.5 if n > 1 else None)


def inventory(traces, legacy):
    cards = legacy.observed_cards(traces)
    for entry in legacy.card_valuation_items(cards):
        if entry[1] != "base_copy":
            yield entry
    # Some games only contain the upgraded card. Never invent its base.
    from observations import deck_card
    for (ident, level), (_, source, item) in cards.items():
        if level == 1 and (ident, 0) not in cards:
            yield "card", source, deck_card(item, level)
    for kind, field, preferred in (("relic", "relics", "equipped"), ("potion", "potions", "belt")):
        items = {}
        for trace in traces:
            for ident, (source, item) in getattr(trace, field).items():
                if ident not in items or source == preferred:
                    items[ident] = source, item
        for source, item in items.values():
            yield kind, source, item


def macro_scores(critic, context, macro):
    # Match the one-row FP32 kernel used to record the live macro value.
    # Wider batches can change rounding enough to fail the replay check.
    if len(context) != len(macro):
        raise ValueError("Macro context and mask lengths differ")
    return [critic.public_values(context[i:i+1], macro[i:i+1])[0].item()
            for i in range(len(context))]


def inventory_public(sample, state, *, curses):
    """Replay the checkpoint's public features for reward, map and shop probes."""
    from schema14_public import encode_public
    public = encode_public(state)
    public["mode"] = 1
    if "map_memory" in sample:
        from schema14_macro import MapMemory
        memory = MapMemory()
        vars(memory).update(sample["map_memory"])
        memory.project(state, public, sample["probe_menu"])
    if curses:
        from schema14_curses import enrich
        enrich(state, public, sample["probe_menu"])
    return public


def valuation(traces, actor, encoder, critic, budget, *, curses):
    import numpy as np
    import torch
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    from schema14_report import legacy

    samples = legacy.sample_states(traces)[:48]
    if not samples:
        raise ValueError("Missing public EMA macro states")

    # The native ABI needs a candidate. Its output never enters the public
    # context. Reuse an observed verb without targets for both sides because
    # changing belt capacity also changes which discard commands are legal.
    for sample in samples:
        state = sample["state"]
        original = encode_actions(state, sample["actions"], encode_public(state))
        sample["probe_menu"] = dict(records=original["records"][:1], refs=[(-1, -1)],
                                    bindings=original["bindings"][:1])

    @torch.no_grad()
    def infer(rows):
        contexts = []
        for sample, state in rows:
            public = inventory_public(sample, state, curses=curses)
            if not public["macro"]:
                raise ValueError("Expected macro state")
            menu = sample["probe_menu"]
            contexts.append(actor.forward(encoder(public, menu))["context"])
        if not contexts:
            return []
        ctx = torch.from_numpy(np.concatenate(contexts))
        return macro_scores(critic, ctx, torch.ones(len(ctx), dtype=torch.bool))

    return contrasts(samples, inventory(traces, legacy), legacy.item_name, infer, budget)


def contrasts(samples, items, item_name, infer, budget):
    baseline = infer((s, s["state"]) for s in samples)
    error = max(abs(v-s["base_macro_value"]) for v, s in zip(baseline, samples, strict=True))
    if (not all(isfinite(s["base_macro_value"]) for s in samples)
            or not all(map(isfinite, baseline)) or error > 1e-5):
        raise ValueError(f"EMA baseline mismatch {error}")
    belts = []
    expanded = 0
    for s in samples:
        state = s["state"]
        player = state["player"]
        if -1 not in player["potion_slots"]:
            expanded += 1
            state = dict(state, player=dict(player, potion_slots=[*player["potion_slots"], -1]))
        belts.append(dict(s, state=state))
    belt_values = infer((s, s["state"]) for s in belts)
    result = dict(macro_sample=dict(count=len(samples), runs=len({s["seed"] for s in samples}),
                  by_act={str(a): dict(Counter(s["phase"] for s in samples if s["act"] == a)) for a in (1, 2, 3)},
                  method="s14-public-ema-v1", max_baseline_error=error),
                  potion_valuation=dict(extra_slot_states=expanded))
    for j, (kind, source, item) in enumerate(items):
        if j % 4 == 0:
            budget()
        panel, bases = (belts, belt_values) if kind == "potion" else (samples, baseline)
        trials = [(s, altered, base) for s, base in zip(panel, bases, strict=True)
                  if (altered := intervene(s["state"], kind, item)) is not None]
        values = infer((s, altered) for s, altered, _ in trials)
        groups = defaultdict(list)
        deltas = []
        for v, (s, _, base) in zip(values, trials, strict=True):
            groups[s["act"]].append(v-base)
            deltas.append(v-base)
        if not all(map(isfinite, deltas)):
            raise ValueError("Nonfinite inventory contrast")
        row = dict(id=item["id"], name=item_name(item), payload_source=source,
                   by_act={str(k): stats(g) for k, g in groups.items()}, **stats(deltas))
        if kind == "card":
            row["upgrades"] = item["upgrades"]
            row["name"] = row["name"].rstrip("+") + ("+" if row["upgrades"] else "")
        result.setdefault(kind + "_values", []).append(row)
    for kind in ("card", "relic", "potion"):
        result.setdefault(kind + "_values", []).sort(key=lambda row: (
            row["delta_v"] is None, -(row["delta_v"] or 0), row["id"], row.get("upgrades", 0)))
    return result
