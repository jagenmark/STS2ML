"""Evaluate a frozen Schema 10–13 EMA checkpoint on TIME1129."""

import argparse
from collections import Counter, defaultdict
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

from observations import (
    EpisodeTrace, card_level_from_catalog, card_valuation_items, item_name, observed_cards,
    potion_valuation_items, sample_states, summarize_encounters, summarize_removals, summarize_shop,
    valuation_items, value_items,
)
from telemetry import hp_bins, percentage, summarize_telemetry, value_calibration
from pipeline_state import LANES, actor_lanes
from evaluation_protocol import describe
from eval_route import EvalRoute, attach_choices
from eval_macro_choices import MacroChoices


def write(path, data, *, compact=False):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False,
                                mode="w", encoding="utf-8", newline="\n") as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=None if compact else 2, allow_nan=False,
                      separators=(",", ":") if compact else None)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def evaluate_actor(assignment, work, checkpoint, cap, valuation):
    import ppo_actor
    from ppo_timed import TimedActor
    from rollout import Rollout
    index, seed_indices = assignment

    class TracedActor(TimedActor):
        def finish(self, lane, status):
            state = self.games[lane]._state
            episode = self.episodes[lane]
            receipt = super().finish(lane, status)
            if hasattr(traces[episode.seed], "macro_choices"):
                traces[episode.seed].macro_choices.finish()
                traces[episode.seed].macro_choices.lookup.clear()
            if status == "terminal":
                traces[episode.seed].observe(state)
                receipt["deck_size"] = state["player"]["deck_size"]
                receipt["reached_a2_boss"] = any(act == 2 for act, _ in episode.bosses)
                receipt["reached_a3_boss"] = any(act == 3 for act, _ in episode.bosses)
            return receipt

    ppo_actor.MAX_EPISODE = cap
    actor = TracedActor(index, work / str(index), work)
    actor.panel = []
    original_features, original_dispatch = Rollout.features, Rollout.dispatch
    original_step = Rollout.step
    original_infer = ppo_actor.infer_np
    pending = {}
    traces = defaultdict(EpisodeTrace)

    def features(game, **options):
        episode = actor.episodes[actor.games.index(game)]
        trace = traces[episode.seed]
        if not hasattr(trace, "route"):
            trace.route = EvalRoute()
            trace.macro_choices = MacroChoices()
        trace.route.observe_opening(game._state)
        trace.observe(game._state)
        rank = trace.sample_rank(episode.seed, episode.act, episode.steps, game._state) if valuation else None
        if rank is None:
            pair = original_features(game, **options)
        else:
            encode = game._encode

            def capture(view, actions, **kwargs):
                trace.capture(rank, episode.seed, view)
                return encode(view, actions, **kwargs)

            game._encode = capture
            try:
                pair = original_features(game, **options)
            finally:
                game._encode = encode
        pending[game] = pair[1], trace, rank
        return pair

    def infer(weights, rows):
        logits, _, values = original_infer(weights, rows, all_values=True)
        by_row = {id(row): (game, trace, rank) for game, (row, trace, rank) in pending.items()}
        pending.clear()
        for offset, row in enumerate(rows):
            game, trace, rank = by_row[id(row)]
            trace.decision_value(game._state, float(values[offset]), bool(row[0][0]))
            if rank is not None:
                trace.samples[rank[0]]["base_macro_value"] = float(values[offset])
            game.eval_choice = None
            if row[0][0] and game.phase != "card_reward":
                continue
            probabilities = ppo_actor.distribution(logits[offset, :len(row[1])])
            if game.phase == "card_reward":
                game.eval_reward_confidence = float(probabilities.max())
            if not row[0][0]:
                value = float(values[offset])
                trace.macro_choices.finish(value)
                game.eval_choice = trace, probabilities, value
                if game.phase == "map_select":
                    game.eval_map_options = game._pending[1], probabilities
        return logits

    def step(game, ticket, picked):
        if game.eval_choice is None:
            return original_step(game, ticket, picked)
        trace, probabilities, value = game.eval_choice
        state, actions, previous = game._public_input, game._pending[1], game.previous_choice
        act = state["context"]["act"]
        visit = trace.route.visit if act in trace.route.acts else trace.route.opening.get(act)
        result = original_step(game, ticket, picked)
        trace.macro_choices.record(visit or trace.route.visit, state, actions, probabilities, picked, value, previous)
        return result

    def dispatch(game, action):
        state = game._state
        trace = traces[actor.episodes[actor.games.index(game)].seed]
        previous_choice = game.previous_choice
        map_view = game._public_input if action.kind == "select_map_node" else None
        result = dispatch_choice(game, action, trace)
        if map_view is not None:
            trace.route.enter(map_view, *game.eval_map_options, action)
        trace.route.after(state, action, game._state)
        if state["decision"] == "card_select":
            trace.removal_action(state, action, previous_choice)
        trace.action(state, action, game._state)
        return result

    def dispatch_choice(game, action, trace):
        phase = game.phase
        state = game._state
        episode = actor.episodes[actor.games.index(game)]
        if phase == "shop":
            result = original_dispatch(game, action)
            trace.shop_action(state, action)
            return result
        if phase == "card_reward" and action.kind != "use_potion":
            assert action.kind in ("select_card_reward", "skip_card_reward", "choose_card_reward_alternative")
            chosen = action.args.get("card_index")
            cards = [dict(id=card["id"], name=item_name(card), picked=card["index"] == chosen)
                     for card in state["cards"]]
            assert sum(card["picked"] for card in cards) == (chosen is not None)
            reward = dict(seed=episode.seed, act=episode.act, cards=cards, skip=action.kind == "skip_card_reward",
                          max_probability=game.eval_reward_confidence)
            if action.kind == "choose_card_reward_alternative":
                reward["alternative"] = action.args["option_id"]
            result = original_dispatch(game, action)
            trace.rewards.append(reward)
            return result
        if phase == "rest_site" and action.kind != "use_potion":
            result = original_dispatch(game, action)
            trace.rest_site_action(state, action, game._state)
            return result
        if phase == "card_select" and trace.smith_pending is not None:
            result = original_dispatch(game, action)
            trace.smith_action(action)
            return result
        return original_dispatch(game, action)

    Rollout.features, Rollout.dispatch = features, dispatch
    Rollout.step = step
    ppo_actor.infer_np = infer
    try:
        return actor.evaluate(ppo_actor.evaluation_weights(checkpoint, "ema"), seed_indices=seed_indices), dict(traces)
    finally:
        Rollout.features, Rollout.dispatch = original_features, original_dispatch
        Rollout.step = original_step
        ppo_actor.infer_np = original_infer
        actor.close()


def panel_assignments(seeds, lanes):
    by_actor = defaultdict(list)
    for seed in sorted(seeds):
        i = int(seed.rsplit("_", 1)[1])
        by_actor[i % LANES // lanes].append(i)
    return sorted(by_actor.items())


def run_panel(checkpoint, workers, valuation, seeds=None, *, long_diagnostic=False):
    rows = {}
    requested = SEEDS if seeds is None else seeds
    affected = set(requested)
    lanes = actor_lanes(int(os.environ["PUBLIC_MODEL_SCHEMA"]))
    with TemporaryDirectory() as work:
        # Training and PIMC both count the decision limit as a loss. Retry
        # transport failures at the same cap without replacing capped outcomes.
        for cap in ((3000, 30_000, 100_000, 300_000) if long_diagnostic else (3000,) * 4):
            slots = panel_assignments(affected, lanes)
            if not slots:
                break
            print(f"Starting {len(affected)} seeds at cap {cap} with up to {workers} workers", flush=True)
            with ProcessPoolExecutor(max_workers=min(len(slots), workers)) as pool:
                results = pool.map(evaluate_actor, slots, repeat(Path(work) / str(cap)),
                                   repeat(checkpoint), repeat(cap), repeat(valuation))
                for (index, _), (receipts, traces) in zip(slots, results, strict=True):
                    for receipt in receipts:
                        seed = receipt["seed"]
                        if seed in affected and receipt["status"] != "terminal":
                            print(f"{seed}: {receipt}", flush=True)
                        if seed in affected and (seed not in rows or receipt["status"] == "terminal"
                                                 or (not long_diagnostic and receipt["status"] == "step_limit")
                                                 or receipt["steps"] >= rows[seed][0]["steps"]):
                            rows[seed] = receipt, traces.get(seed, EpisodeTrace())
                    print(f"Actor {index}: {Counter(r['status'] for r in receipts)}", flush=True)
            assert set(rows) == set(requested)
            affected = {seed for seed, (receipt, _) in rows.items()
                        if receipt["status"] == "host_error" or
                        (long_diagnostic and receipt["status"] == "step_limit")}
    return [rows[seed] for seed in requested]


def archived_long_panel(output):
    # Archives predating the protocol used escalating caps.
    path = output / "eval-protocol.json"
    return not path.exists() or json.loads(path.read_bytes())["long_diagnostic"]


def publish_routes(output, results):
    directory = output / "routes"
    directory.mkdir(exist_ok=True)
    for row, trace in results:
        if hasattr(trace, "route"):
            acts = trace.route.export(trace)
            attach_choices(acts, dict(events=list(trace.event_visits.values()), rest_site=trace.rest_site,
                                      card_reward=trace.rewards))
            write(directory / (row["seed"] + ".json"),
                  dict(seed=row["seed"], checkpoint=output.name, receipt=row, acts=acts,
                       menus=trace.macro_choices.menus), compact=True)


def backfill_routes(output, checkpoint, workers, seed_indices):
    receipts = {r["seed"]: r for r in json.loads((output / "receipts.json").read_bytes())}
    choices = json.loads((output / "choices.json").read_bytes())
    seeds = [SEEDS[i] for i in seed_indices] if seed_indices else list(receipts)
    results = run_panel(checkpoint, workers, False, seeds, long_diagnostic=archived_long_panel(output))
    verified = []
    for row, trace in results:
        seed = row["seed"]
        if row != receipts[seed]:
            print(f"{seed}: receipt mismatch, archive {receipts[seed]}, replay {row}", flush=True)
            continue
        for key, actual in (("encounters", trace.encounters), ("rest_site", trace.rest_site),
                            ("card_reward", trace.rewards), ("smith", trace.smith),
                            ("potions", trace.potion_actions), ("shop", list(trace.shop_visits.values()))):
            if key in ("potions", "shop") and key not in choices[seed]:
                continue
            expected = choices[seed][key]
            if len(actual) != len(expected) or any(
                new.get(k) != v for old, new in zip(expected, actual) for k, v in old.items()
                if k != "max_probability"
            ):
                print(f"{seed}: {key} mismatch ({len(expected)} archived, {len(actual)} replayed)", flush=True)
                break
        else:
            verified.append((row, trace))
    publish_routes(output, verified)
    print(f"Published {len(verified)}/{len(results)} verified seed routes for {output.name}", flush=True)
    if len(verified) != len(results):
        raise ValueError("Unverified seed routes were excluded")


def rate(rows):
    skips = sum(row["skip"] for row in rows)
    return dict(decisions=len(rows), skips=skips, skip_rate_pct=percentage(skips, len(rows)))


def deck_size(rows, act=1):
    sizes = [row["deck_size"] for row in rows if row["act"] >= act]
    return dict(runs=len(sizes), mean=round(mean(sizes), 4) if sizes else None)


def summarize_smith(choices):
    offered = Counter()
    picked = Counter()
    names = {}
    for choice in choices:
        if not any(card["picked"] for card in choice["cards"]):
            continue
        copies = Counter(card["id"] for card in choice["cards"])
        # Duplicate copies share one opportunity when Smith can upgrade only one card.
        for key, count in copies.items():
            offered[key] += min(count, choice["max_select"])
        for card in choice["cards"]:
            names[card["id"]] = card["name"]
            if card["picked"]:
                picked[card["id"]] += 1
    return [dict(id=key, name=names[key], count=picked[key], picked=picked[key], offered=offered[key],
                 pick_rate_pct=percentage(picked[key], offered[key]))
            for key in sorted(offered, key=lambda key: (-picked[key], key)) if offered[key]]


def summarize_rest_site(traces):
    visits = []
    smith_menus = 0
    skipped = 0
    for trace in traces:
        rooms = {}
        for choice in trace.rest_site:
            key = choice["act"], choice["floor"]
            visit = rooms.setdefault(key, dict(hp=choice.get("hp"), max_hp=choice.get("max_hp"),
                                               offered=set(), completed=set()))
            visit["offered"].update(choice["offered"])
            if choice["chosen"] != "SMITH" and choice["chosen"] in choice["offered"]:
                visit["completed"].add(choice["chosen"])
        for menu in trace.smith:
            smith_menus += 1
            if any(card["picked"] for card in menu["cards"]):
                rooms[menu["act"], menu["floor"]]["completed"].add("SMITH")
            elif menu["cards"] and all(card["picked"] is False for card in menu["cards"]):
                skipped += 1
        visits.extend(rooms.values())
    totals = Counter(kind for v in visits for kind in v["completed"])
    specials = {key.lower(): n for key, n in sorted(totals.items()) if key not in ("SMITH", "HEAL")}
    smith_offered = sum("SMITH" in v["offered"] for v in visits)
    return dict(unit="visit", decisions=len(visits), smith_offered=smith_offered, smith_chosen=totals["SMITH"],
                heal_chosen=totals["HEAL"], other_chosen=sum(specials.values()), special_chosen=specials,
                smith_menus=smith_menus, smith_cancelled=skipped,
                smith_rate_pct=percentage(totals["SMITH"], smith_offered), hp_bins=hp_bins(visits))


def act3_boss1_clear_count(terminal):
    count = 0
    for row in terminal:
        floors = row.get("floors") or ()
        act_floor = row.get("act_floor") or 0
        # Act 2 varies in length. The second Act 3 boss is on local floor 16.
        count += (bool(row.get("win")) or (row.get("act") == 3 and act_floor >= 16)
                  or (len(floors) >= 3 and (floors[2] or 0) >= 16))
    return count


def summarize(results):
    receipts = [row for row, _ in results]
    terminal = [row for row in receipts if row["status"] == "terminal"]
    traces = [trace for row, trace in results if row["status"] == "terminal"]
    rewards = [choice for trace in traces for choice in trace.rewards]
    floors = [row["floor"] for row in terminal]
    counts = dict(
        act1_boss=sum(row["reached_a1_boss"] or row["floor"] >= 17 for row in terminal),
        act1_clear=sum(row["a1"] for row in terminal),
        act2_boss=sum(row["reached_a2_boss"] for row in terminal),
        act2_clear=sum(row["a2"] for row in terminal),
        act3_boss=sum(row["reached_a3_boss"] for row in terminal),
        act3_boss1_clear=act3_boss1_clear_count(terminal),
        act3_clear=sum(row["win"] for row in terminal),
        wins=sum(row["win"] for row in terminal),
    )
    offered = Counter(card["id"] for reward in rewards for card in reward["cards"])
    picked = Counter(card["id"] for reward in rewards for card in reward["cards"] if card["picked"])
    names = {card["id"]: card["name"] for reward in rewards for card in reward["cards"]}
    choices = [dict(id=key, name=names[key], picked=picked[key], offered=total,
                    pick_rate_pct=percentage(picked[key], total)) for key, total in offered.items()]
    probability = median(row["max_probability"] for row in rewards) if rewards else None
    by_act1 = {}
    for name in sorted({row["act1_name"] for row in receipts if row.get("act1_name")}):
        act_runs = [row for row in receipts if row.get("act1_name") == name]
        completed = [row for row in act_runs if row["status"] == "terminal"]
        by_act1[name] = dict(seeds=len(act_runs), terminal_runs=len(completed),
                             mean_floor=round(mean(row["floor"] for row in completed), 4) if completed else None,
                             act1_clear=percentage(sum(row["a1"] for row in completed), len(act_runs)))
    return dict(
        terminal_runs=len(terminal), host_errors=sum(row["status"] == "host_error" for row in receipts),
        step_limits=sum(row["status"] == "step_limit" for row in receipts),
        by_act1=by_act1,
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
        smith_upgrades=summarize_smith(choice for trace in traces for choice in trace.smith),
        rest_site=summarize_rest_site(traces),
        encounters=summarize_encounters(trace for _, trace in results),
        deck_size=dict(overall=deck_size(terminal), act2=deck_size(terminal, 2), act3=deck_size(terminal, 3)),
    )


def complete_card_bases(cards, ids):
    lookup = sorted(ident for ident in ids if (ident, 0) not in cards or (ident, None) in cards)
    if not lookup:
        return
    from rollout import Rollout

    # Query the frozen card definitions in an isolated host, without playing a panel.
    with TemporaryDirectory() as work:
        game = Rollout(Path(work) / "card-catalog")
        try:
            game.reset("EMA_CARD_CATALOG")
            response = game._game._request(dict(cmd="set_player", deck=[ident.split(".", 1)[1] for ident in lookup]))
        finally:
            game.close()
    if response["type"] != "ok":
        raise ValueError(f"Could not recover base card payloads: {response}")
    trace = EpisodeTrace()
    trace.observe_cards(response["player"]["deck"], "deck")
    for ident in lookup:
        rank, _, base = trace.cards[ident, 0]
        unlabelled = cards.pop((ident, None), None)
        if unlabelled is not None:
            observed_rank, source, payload = unlabelled
            level = card_level_from_catalog(payload, base)
            if level is not None:
                key = ident, level
                known = cards.get(key)
                if known is None or observed_rank < known[0]:
                    cards[key] = observed_rank, source, dict(payload, max_upgrades=base["max_upgrades"])
        cards.setdefault((ident, 0), (rank, "catalog", base))


def revalue_cards(checkpoint, output, workers):
    report_path = HERE.parent / f"ema-eval-{checkpoint.stem}.json"
    latest_path = HERE.parent / "ema-eval-latest.json"
    report = json.loads(report_path.read_bytes())
    samples = json.loads((output / "macro-states.json").read_bytes())
    if report["checkpoint"] != checkpoint.stem or report["macro_sample"]["count"] != len(samples):
        raise ValueError("The archived EMA report and samples do not match")
    archive = output / "valuation-items.json"
    if archive.is_file():
        items = [entry for entry in json.loads(archive.read_bytes()) if entry[0] == "card"]
    else:
        trace = EpisodeTrace()
        for sample in samples:
            state = sample["state"]
            trace.observe_card_state(state, state.get("combat_state") or state)
            if state["decision"] == "shop":
                trace.observe_shop(state)
        cards = observed_cards([trace])
        complete_card_bases(cards, {row["id"] for row in report["card_values"]})
        items = list(card_valuation_items(cards))
    report["card_values"] = value_items(checkpoint, samples, items, workers)["card_values"]
    if not archive.is_file():
        write(archive, items)
    write(report_path, report)
    if json.loads(latest_path.read_bytes())["checkpoint"] == checkpoint.stem:
        write(latest_path, report)
    print(f"Updated {checkpoint.stem}: {len(report['card_values'])} card values", flush=True)


def backfill_telemetry(checkpoint, output, workers, schema, act_list, runtime, *, calibration_only=False):
    report_path = output.parent.parent / f"ema-eval-{output.name}.json"
    latest_path = report_path.with_name("ema-eval-latest.json")
    report = json.loads(report_path.read_bytes())
    samples = json.loads((output / "macro-states.json").read_bytes())
    receipts = json.loads((output / "receipts.json").read_bytes())
    choices = json.loads((output / "choices.json").read_bytes())
    if (report["checkpoint"] != checkpoint.stem or report["schema"] != schema or report["act_list"] != act_list
        or report["runtime"] != runtime.name or report["macro_sample"]["count"] != len(samples)
        or [row["seed"] for row in receipts] != SEEDS or set(choices) != set(SEEDS)):
        raise ValueError("The archived EMA report, runtime and traces do not match")
    print("Replaying the frozen panel on CPU to recover decisions omitted from its archive", flush=True)
    results = run_panel(checkpoint, workers, valuation=False, long_diagnostic=archived_long_panel(output))
    traces = [trace for _, trace in results]
    for (row, trace), saved in zip(results, receipts, strict=True):
        seed = row["seed"]
        if row != saved:
            raise ValueError(f"CPU replay diverged from the archived receipt for {seed}")
        for key, actual in (("smith", trace.smith), ("encounters", trace.encounters),
                            ("rest_site", trace.rest_site), ("card_reward", trace.rewards)):
            expected = choices[seed][key]
            if len(actual) != len(expected) or any(
                new[field] != value for new, old in zip(actual, expected, strict=True)
                for field, value in old.items() if field != "max_probability"
            ):
                raise ValueError(f"CPU replay diverged from archived {key} decisions for {seed}")
    if calibration_only:
        report["value_calibration"] = value_calibration(results)
    else:
        shop = summarize_shop(traces)
        if any(shop.get(key) != value for key, value in report["shop"].items()
               if key not in ("avg_first_shop_floor", "avg_entry_gold", "entry_gold_by_act",
                              "exit_with_150_gold", "card_removals")):
            raise ValueError("CPU replay diverged from archived shop statistics")
        if "potion_values" not in report:
            items = potion_valuation_items(traces)
            valued = value_items(checkpoint, samples, items, workers, numpy_only=True)
            report.update(potion_values=valued["potion_values"], potion_valuation=valued["potion_valuation"])
        report.update(summarize_telemetry(results))
        terminal = [trace for row, trace in results if row["status"] == "terminal"]
        report["rest_site"] = summarize_rest_site(terminal)
        report["smith_upgrades"] = summarize_smith(choice for trace in terminal for choice in trace.smith)
        report["shop"].update(shop)
        report["shop"]["card_removals"], report["curses"] = summarize_removals(traces)
    write(report_path, report)
    if latest_path.is_file():
        latest = json.loads(latest_path.read_bytes())
        if latest["checkpoint"] == checkpoint.stem and latest.get("act_list") == act_list:
            write(latest_path, report)
    print(f"Updated {output.name}: replay verified against {len(receipts)} archived runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--long-diagnostic", action="store_true",
                      help="Retry capped episodes up to 300000 decisions in a separate diagnostic directory")
    mode.add_argument("--backfill-routes", action="store_true")
    parser.add_argument("--route-seeds", type=int, nargs="+", choices=range(N), metavar="INDEX")
    mode.add_argument("--revalue-cards", action="store_true", help="Rescore cards from archived macro states")
    mode.add_argument("--backfill-telemetry", action="store_true", help="Verify a CPU replay and extend its archived report")
    mode.add_argument("--backfill-calibration", action="store_true", help="Update only value calibration from a verified CPU replay")
    parser.add_argument("--act-list", choices=("default", "seeded"))
    parser.add_argument("--output-dir", type=Path, default=HERE.parent)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    runtime = args.runtime.resolve(strict=True)
    os.environ.update(PUBLIC_PATCH_RUNTIME=str(runtime), PUBLIC_EVAL_SEEDS=str(N),
                      PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("SILENT_REPLICA", "SILENT_NIGHT_TARGET"):
        os.environ.pop(key, None)
    from settings import CODE as configured_code, act_list_mode
    import numpy as np

    assert configured_code == CODE
    with np.load(checkpoint) as weights:
        schema = int(weights["schema"])
        if schema not in (10, 11, 12, 13):
            parser.error("Expected a Schema 10–13 checkpoint")
        os.environ["PUBLIC_MODEL_SCHEMA"] = str(schema)
        os.environ[f"PUBLIC_SCHEMA{schema}_INFERENCE"] = "native"
        os.environ.update(PUBLIC_MODEL_WIDTH=str(int(weights["width"])),
                          PUBLIC_MODEL_HEADS=str(int(weights["heads"])))
        if schema >= 11:
            os.environ["PUBLIC_MODEL_LAYERS"] = str(int(weights["layers"]))
    if schema == 13:
        os.environ.setdefault("PUBLIC_ACT_LIST", "seeded")
    act_list = act_list_mode(args.act_list)
    os.environ["PUBLIC_ACT_LIST"] = act_list
    args.output_dir = args.output_dir.resolve()
    if schema >= 11 and args.output_dir == HERE.parent:
        parser.error(f"Specify --output-dir for a Schema {schema} evaluation")
    if args.long_diagnostic:
        args.output_dir /= "long-diagnostic"
    suffix = ("-overgrowth" if act_list == "default" else "") if schema >= 11 else (
        "-seeded" if act_list == "seeded" else "")
    evaluation_name = checkpoint.stem + suffix
    output = args.output_dir / "ema-eval" / evaluation_name
    if args.route_seeds and not args.backfill_routes:
        parser.error("--route-seeds requires --backfill-routes")
    if args.backfill_routes:
        backfill_routes(output, checkpoint, args.workers, args.route_seeds)
        return
    if args.revalue_cards:
        if schema != 10 or act_list != "default" or args.output_dir != HERE.parent:
            parser.error("--revalue-cards requires the archived default Schema 10 evaluation")
        revalue_cards(checkpoint, output, args.workers)
        return
    if args.backfill_telemetry or args.backfill_calibration:
        backfill_telemetry(checkpoint, output, args.workers, schema, act_list, runtime,
                           calibration_only=args.backfill_calibration)
        return
    started = monotonic()
    protocol = describe(checkpoint, schema, "ema", act_list, N, 300_000 if args.long_diagnostic else 3000,
                        runtime=runtime)
    protocol["long_diagnostic"] = args.long_diagnostic
    results = run_panel(checkpoint, args.workers, valuation=True, long_diagnostic=args.long_diagnostic)
    traces = [trace for _, trace in results]
    samples = sample_states(traces)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "eval-protocol.json", protocol)
    write(output / "receipts.json", [row for row, _ in results])
    publish_routes(output, results)
    write(output / "choices.json", {
        row["seed"]: dict(
            card_reward=trace.rewards, smith=trace.smith, rest_site=trace.rest_site, encounters=trace.encounters,
            potions=trace.potion_actions, shop=list(trace.shop_visits.values()), removals=trace.removal_choices,
            events=[dict(visit, offered=sorted(visit["offered"]), chosen=sorted(visit["chosen"]))
                    for visit in trace.event_visits.values()],
        )
        for row, trace in results
    })
    write(output / "macro-states.json", samples)
    cards = observed_cards(traces)
    complete_card_bases(cards, {ident for ident, _ in cards})
    items = valuation_items(traces, cards)
    write(output / "valuation-items.json", items)
    valuation = value_items(checkpoint, samples, items, args.workers)
    shop = summarize_shop(traces)
    shop["card_removals"], curses = summarize_removals(traces)
    summary = dict(checkpoint=checkpoint.stem, schema=schema, act_list=act_list,
                   weights="ema", seeds=N, panel="TIME1129_EVAL", evaluation_protocol=protocol,
                   evaluated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   seconds=round(monotonic() - started, 2), runtime=runtime.name,
                   **summarize(results), shop=shop, curses=curses, **valuation,
                   **summarize_telemetry(results))
    write(args.output_dir / f"ema-eval-{evaluation_name}.json", summary)
    if not args.long_diagnostic and ((schema == 10 and act_list == "default") or
                                     (schema >= 11 and act_list == "seeded")):
        write(args.output_dir / "ema-eval-latest.json", summary)
    print(f"Published {checkpoint.stem}: {summary['terminal_runs']}/{N} terminal runs", flush=True)


if __name__ == "__main__":
    main()
