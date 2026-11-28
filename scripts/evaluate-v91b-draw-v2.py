"""Run the v91b draw v2 Kaiser mirrors and paired CSV41DEV panel."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

from sts2rl.combat_search_v2 import draw_pimc, draw_pimc_v2, integration
from sts2rl.combat_search_v2.state import root_move
from sts2rl.combat_search_v2.transitions import advance
from sts2rl.native import NativeSession, canonical_json, legal_actions

panel = import_module("evaluate-v91b")
kaiser = import_module("evaluate-v91b-kaiser")
OUTPUT = panel.ROOT / "artifacts/v91b-draw-v2-final-20261128"
COMBAT_REFERENCE = panel.OUTPUT
A, CARD = "v91b_enemies", "v91b_cards"
NOSELECT, B, C = "v91b_draw_v2_40_noselect", "v91b_draw_v2_40", "v91b_draw_v2_40_nested"
CARD_FLAGS = {**panel.ARMS[A], "card_fidelity_v91b": True}
DRAW_FLAGS = {**CARD_FLAGS, "draw_select_v91b_v2": True, "draw_trial_advances_v91b_v2": 40,
              "draw_select_reach_v91b_v2": False, "draw_nested_adrenaline_v91b_v2": False}
ARMS = {
    A: panel.ARMS[A],
    CARD: CARD_FLAGS,
    NOSELECT: DRAW_FLAGS,
    B: {**DRAW_FLAGS, "draw_select_reach_v91b_v2": True},
    C: {**DRAW_FLAGS, "draw_select_reach_v91b_v2": True, "draw_nested_adrenaline_v91b_v2": True},
}
KAISER_ARMS = {name: ARMS[name] for name in (A, NOSELECT)}
PANEL_ARMS = ("v85", A, NOSELECT)
DIAGNOSTICS = {
    "959607ce2c609d4d": (1, "CAPTURE_SPIRIT"),
    "a264f5f70e6d02e8": (3, "ACROBATICS"),
    "c159d6b1f2a44f85": (1, "SURVIVOR"),
}


def describe(public, action):
    view = public.get("combat_state", public)
    if action.kind == "play_card":
        card = next(c for c in view["hand"] if c["index"] == action.args["card_index"])
        target = next((e["id"] for e in view["enemies"] if e["index"] == action.args.get("target_index")), None)
        return (action.kind, card["id"], card.get("upgrades", 0), target)
    if action.kind == "select_cards":
        cards = {c["index"]: c["id"] for c in public["cards"]}
        return (action.kind, *(cards[int(i)] for i in action.args["indices"].split(",")))
    return (action.kind, *action.args.values())


def proposal(mode, public, action, result, projected, moves, counters):
    if result is None:
        return {"action": describe(public, action), "fallback": mode.last_fallback}
    actions = {root_move(projected, m.kind, m.args): describe(public, m) for m in legal_actions(public)}
    return {"action": describe(public, action), "fallback": result.fallback,
            "uncertified_pass": result.uncertified_pass_reason, "advances": result.attempts,
            "draw_work": dict(result.draw_work) or dict(counters),
            "path": [[m.kind, m.slot, m.target, m.selection] for m in result.line.path] if result.line else [],
            "root_scores": [[actions.get(move), score] for move, score in zip(moves, result.root_scores)],
            "draw_estimates": [[actions.get(moves[i]), *rest] for i, *rest in result.draw_estimates]}


def probe(decision):
    counters = Counter()
    root_search = integration.search
    advance_mini = draw_pimc.advance
    leaf_mini = draw_pimc.leaf_value
    saved, reference = (), None

    def inner_advance(*args):
        counters["advances"] += 1
        return advance_mini(*args)

    def inner_leaf(state, *args, **kwargs):
        counters["leaf_evals"] += 1
        if state.outcome == "completed" and args[1] is not None:
            counters["model_calls"] += 1
        return leaf_mini(state, *args, **kwargs)

    def capture(board, roots, primary, config, **kwargs):
        nonlocal saved, reference
        kwargs["record_timing"] = True
        result = root_search(board, roots, primary, config, **kwargs)
        saved = result, board, roots, counters
        if config.draw_select_v91b_v2:
            reference = partial(root_search, board, roots, primary, replace(config, pimc_samples=16), **kwargs)
        return result

    with (patch.object(integration, "search", capture),
          patch.object(draw_pimc, "advance", inner_advance),
          patch.object(draw_pimc, "leaf_value", inner_leaf)):
        action = decision()
    return action, saved, reference


def board_fields(state):
    return {"block": state.block, "energy": state.energy, "hp": state.hp,
            "hand": [c.variant.name for c in state.hand], "draw": dict(Counter(c.name for c in state.draw)),
            "discard": dict(Counter(c.name for c in state.discard)),
            "enemies": [[e.name, e.hp, e.block] for e in state.enemies],
            "pending": [e.kind for e in state.queue],
            "boundary": state.boundary.reason if state.boundary is not None else None}


class MeasuredController(kaiser.TimedController):
    def __init__(self, run, arm, arms, *, diagnostics=False):
        super().__init__(arms[arm])
        self.arm = arm
        self.diagnostic = DIAGNOSTICS.get(run) if diagnostics else None
        self.matched = {name: kaiser.TimedController(flags) for name, flags in arms.items() if name != A} if arm == A else {}
        self.rows = []
        self.actions = []
        self.diagnostics = []
        self.pending = None

    def choose(self, public, game):
        view = public.get("combat_state", public)
        source = (public.get("selection_source") or {}).get("id", "")
        names = {c["id"] for c in view["hand"]}
        interesting = bool(self.matched and self.diagnostic and view["round"] == self.diagnostic[0] and (
            f"CARD.{self.diagnostic[1]}" in names or f"CARD.{self.diagnostic[1]}" == source
            or (self.diagnostic[1] == "ACROBATICS" and "CARD.FINESSE" in names)))
        reports = {}
        observed = {}
        for name, timed in ((self.arm, self), *self.matched.items()):
            mode = timed.deployed.combat_v2
            operation = partial(timed.deployed.choose, public, game)
            wall, cpu = perf_counter_ns(), thread_time_ns()
            if interesting:
                predicted, saved, reference = probe(operation)
            else:
                predicted = operation()
                saved, reference = (), None
            timed.cpu_ns.append(thread_time_ns() - cpu)
            timed.wall_ns.append(perf_counter_ns() - wall)
            if saved:
                result, projected, moves, counters = saved
                reports[name] = proposal(mode, public, predicted, result, projected, moves, counters)
                observed[name] = projected
                if reference is not None:
                    high = partial(draw_pimc_v2.DrawDecision, advance_budget=1536, trial_budget=80, exact_support=80)
                    with patch.object(draw_pimc_v2, "DrawDecision", high):
                        ref = reference()
                    ref_action = next(a for a in legal_actions(public)
                                      if root_move(projected, a.kind, a.args) == ref.choice)
                    reports[name]["higher_budget"] = proposal(mode, public, ref_action, ref, projected, moves, {})
            reports.setdefault(name, {})["chosen"] = describe(public, predicted)
            reports[name].update(cpu_ns=timed.cpu_ns[-1], wall_ns=timed.wall_ns[-1])
            if name == self.arm:
                actual = predicted
                self.commands.update(canonical_json(actual.command()) + b"\n")
        self.actions.append(describe(public, actual))
        if self.matched:
            self.rows.append({"round": view["round"], "digest": game._response_digest,
                              "arms": {n: [s["chosen"], s["cpu_ns"], s["wall_ns"]] for n, s in reports.items()}})
        if interesting:
            predicted_boards = {}
            for name, board in observed.items():
                move = root_move(board, actual.kind, actual.args)
                predicted_boards[name] = board_fields(advance(board.state, move))
            self.pending = {"round": view["round"], "digest": game._response_digest, "decisions": reports,
                            "before": public, "projected_after_actual": predicted_boards}
        return actual

    def observe(self, before, action, after):
        super().observe(before, action, after)
        for timed in self.matched.values():
            timed.observe(before, action, after)
        if self.pending:
            self.diagnostics.append({**self.pending, "after": after})
            self.pending = None

    def details(self):
        return {"actions": self.actions, "same_state": self.rows, "diagnostics": self.diagnostics}


def run_kaiser(args):
    mirror = kaiser.load_mirror(args.probe_dir)
    cases = {r["run"]: {**r, "source": tag} for tag in kaiser.MIRRORS
             for r in mirror.json_lines(kaiser.ARTIFACTS / tag / "fights.jsonl") if r["human_verified"]}
    assert len(cases) == 22
    path = OUTPUT / ("kaiser-pilot.jsonl" if args.run else "kaiser-fights.jsonl")
    rows = {r["run"] for r in mirror.json_lines(path)} if path.exists() else set()
    with TemporaryDirectory(prefix="v91b-draw-v2-witness-") as tmp:
        witness = mirror.build_witness(Path(tmp))
        with ProcessPoolExecutor(args.workers) as pool, path.open("a", encoding="utf-8") as stream:
            jobs = [pool.submit(kaiser.replay, args.probe_dir, args.raw, run, cases[run], witness, KAISER_ARMS,
                                controller_factory=MeasuredController)
                    for run in sorted(args.run or cases) if run not in rows]
            for job in as_completed(jobs):
                row = job.result()
                stream.write(canonical_json(row).decode() + "\n")
                stream.flush()
                rows.add(row["run"])
                print(f"Kaiser {len(rows)} · {row['run']}", flush=True)


def run_panel(args):
    panel.OUTPUT = OUTPUT
    panel.ARMS.update(ARMS)
    meta = panel.run_arm(args.arm, args.workers, panel.COHORT[:args.limit])
    if meta["failures"]:
        raise SystemExit(f"Incomplete {args.arm} lobbies")


def native_diagnostic(probe_dir, raw, run, receipt, assembly):
    mirror = kaiser.load_mirror(probe_dir)
    events = mirror.json_lines(raw / f"{run}.jsonl.gz")
    setup = mirror.fixture_config(events, receipt["start"])
    _, opening, _ = mirror.combat_chunks(events, receipt["start"])
    round_number, card_name = DIAGNOSTICS[run]
    with TemporaryDirectory(prefix="v91b-draw-v2-diagnostic-") as tmp:
        folder = Path(tmp)
        fixture = folder / "fixture.json"
        mirror.write_json(fixture, setup)

        @contextmanager
        def session(name):
            witness = folder / f"{name}.jsonl"
            with mirror.native_instrumentation(assembly, fixture, witness):
                game = NativeSession(kaiser.ROOT, folder / name, host_path=kaiser.HOST, act_list="seeded")
            with game:
                yield game, witness

        with session("baseline") as (game, witness):
            public = game.reset(events[0]["seed"])
            mirror.opening_match(public, events, receipt["start"], opening, full=True)
            root = mirror.setup_witness(witness, setup, public, events, receipt["start"], opening)
            mirror.expect(sha256(json.dumps(root, sort_keys=True).encode()).hexdigest(),
                          receipt["opening_hidden_digest"], "diagnostic_opening_hidden_digest")
            mirror.expect(game.fork().expected_digest, receipt["opening_digest"], "diagnostic_opening_digest")
            controller = MeasuredController(run, A, ARMS, diagnostics=True)
            acrobatics_prompt = acrobatics_decision = None
            while public.get("in_combat"):
                view = public.get("combat_state", public)
                if view["round"] > round_number:
                    break
                baseline = controller.choose(public, game)
                card_actions = [a for a in legal_actions(public) if a.kind == "play_card"]
                decisions = controller.pending["decisions"] if controller.pending else {}
                if view["round"] == round_number:
                    action = None
                    if card_name == "CAPTURE_SPIRIT" and B in decisions:
                        wanted = decisions[B]["chosen"]
                        action = next((a for a in card_actions if describe(public, a) == wanted
                                       and wanted[1] == "CARD.CAPTURE_SPIRIT"), None) if len(wanted) == 4 else None
                    elif card_name == "ACROBATICS":
                        source = (public.get("selection_source") or {}).get("id")
                        if source == "CARD.ACROBATICS":
                            acrobatics_prompt = public
                        if describe(public, baseline)[1:2] == ("CARD.ACROBATICS",):
                            acrobatics_decision = decisions
                        action = next((a for a in card_actions if describe(public, a)[1] == "CARD.FINESSE"
                                       and view["player"]["block"] == 7), None)
                    elif card_name == "SURVIVOR":
                        action = next((a for a in card_actions if describe(public, a)[1] == "CARD.SURVIVOR"), None)
                    if action:
                        fork = game.fork()
                        projected = controller.matched[B].deployed.combat_v2._decision[0]
                        move = root_move(projected, action.kind, action.args)
                        predicted = advance(projected.state, move)
                        with session("branch") as (branch, _):
                            branch.restore(fork)
                            after = branch.step(action)
                            prompt = None
                            if card_name == "SURVIVOR":
                                controller.observe(public, action, after)
                                controller.choose(after, branch)
                                prompt = controller.pending["decisions"]
                        return {"run": run, "digest": fork.expected_digest, "round": round_number,
                                "action": {"kind": action.kind, "args": action.args}, "before": public, "after": after,
                                "acrobatics_prompt": acrobatics_prompt, "acrobatics_decision": acrobatics_decision,
                                "projected": board_fields(predicted),
                                "draw_source": (predicted.boundary.draw_effect.source if predicted.boundary
                                                and predicted.boundary.draw_effect else None),
                                "decisions": decisions, "survivor_prompt": prompt}
                after = game.step(baseline)
                controller.observe(public, baseline, after)
                public = after
    raise ValueError(f"Missing R{round_number} {card_name} diagnostic in {run}")


def run_diagnostics(args):
    mirror = kaiser.load_mirror(args.probe_dir)
    receipts = {row["run"]: row for tag in kaiser.MIRRORS
                for row in mirror.json_lines(kaiser.ARTIFACTS / tag / "fights.jsonl") if row["human_verified"]}
    with TemporaryDirectory(prefix="v91b-draw-v2-witness-") as tmp:
        witness = mirror.build_witness(Path(tmp))
        for run in args.run or DIAGNOSTICS:
            row = native_diagnostic(args.probe_dir, args.raw, run, receipts[run], witness)
            panel.write(OUTPUT / f"diagnostic-{run}.json", row)
            print(run, row["digest"], row["projected"], flush=True)


def times(values):
    if not values:
        return None
    p95 = quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]
    return {"median_ms": median(values) / 1e6, "p95_ms": p95 / 1e6,
            "mean_ms": mean(values) / 1e6}


def kaiser_summary(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        return None
    matched = [r for row in rows for r in row["arms"][A]["same_state"]]
    archive = {r["run"]: r["arms"][A] for r in map(json.loads, (COMBAT_REFERENCE / "kaiser-fights.jsonl").read_text().splitlines())}
    result = {"mirrors": len(rows), "same_state_decisions": len(matched), "arms": {}, "diagnostics": {},
              "baseline_archive_differences": [r["run"] for r in rows if any(
                  r["arms"][A][k] != archive[r["run"]][k] for k in ("won", "exit_hp", "commands_sha256"))]}
    result["first_matched_divergence"] = {
        row["run"]: {name: next((case for case in row["arms"][A]["same_state"]
                                 if case["arms"][name][0] != case["arms"][A][0]), None)
                     for name in KAISER_ARMS if name != A}
        for row in rows
    }
    for name in KAISER_ARMS:
        cases = [(r["arms"][name], r["arms"][A]) for r in rows]
        mutual = [(a["exit_hp"], b["exit_hp"]) for a, b in cases if a["won"] and b["won"]]
        result["arms"][name] = {
            "clears": sum(a["won"] for a, _ in cases), "mutual_clears": len(mutual),
            "mutual_hp": [mean(hp) for hp in zip(*mutual)] if mutual else [],
            "lost_clears": [r["run"] for r, (a, b) in zip(rows, cases) if b["won"] and not a["won"]],
            "gained_clears": [r["run"] for r, (a, b) in zip(rows, cases) if a["won"] and not b["won"]],
            "mutual_hp_regressions": {r["run"]: a["exit_hp"] - b["exit_hp"] for r, (a, b) in zip(rows, cases)
                                      if a["won"] and b["won"] and a["exit_hp"] < b["exit_hp"]},
            "wall": times([v for a, _ in cases for v in a["wall_ns"]]),
            "cpu": times([v for a, _ in cases for v in a["cpu_ns"]]),
            "same_state_cpu": times([r["arms"][name][1] for r in matched]),
            "same_state_wall": times([r["arms"][name][2] for r in matched]),
            "same_state_cpu_delta": times([r["arms"][name][1] - r["arms"][A][1] for r in matched]),
            "same_state_changes": sum(r["arms"][name][0] != r["arms"][A][0] for r in matched),
        }
    for row in rows:
        if row["run"] not in DIAGNOSTICS:
            continue
        diagnostics = []
        for case in row["arms"][A]["diagnostics"]:
            before = case["before"].get("combat_state", case["before"])
            after = case["after"].get("combat_state", case["after"])
            diagnostics.append({"digest": case["digest"], "round": case["round"],
                                "decision": case["before"]["decision"], "source": case["before"].get("selection_source"),
                                "hand": [c["id"] for c in before["hand"]], "native_block": [before["player"]["block"], after.get("player", {}).get("block")],
                                "decisions": case["decisions"], "projected_after_actual": case["projected_after_actual"]})
        result["diagnostics"][row["run"]] = diagnostics
    result["frozen_hands"] = {}
    for run in DIAGNOSTICS:
        receipt = path.parent / f"diagnostic-{run}.json"
        if not receipt.exists():
            continue
        detail = panel.read(receipt)
        card_view = detail["before"].get("combat_state", detail["before"])
        native_after = detail["after"].get("combat_state", detail["after"])
        result["frozen_hands"][run] = {
            **{key: detail[key] for key in ("digest", "round", "action", "projected", "draw_source", "decisions", "survivor_prompt")},
            "acrobatics_decision": detail.get("acrobatics_decision"),
            "native": {"block": [card_view["player"]["block"], native_after["player"]["block"]],
                       "enemies": [[[e["id"], e["hp"], e.get("block", 0)] for e in view["enemies"]]
                                   for view in (card_view, native_after)],
                       "hand": [[c["id"] for c in view["hand"]] for view in (card_view, native_after)],
                       "draw": [dict(Counter(c["id"] for c in view["draw_pile"])) for view in (card_view, native_after)]},
        }
    return result


def panel_comparison(rows, arm, reference):
    from scipy.stats import binomtest, wilcoxon

    result = panel.paired(rows, arm, reference)
    ranked = sorted(((panel.global_floor(row[arm]) - panel.global_floor(row[reference]), row["seed"])
                     for row in rows), key=lambda item: (-item[0], item[1]))
    deltas = [delta for delta, _ in ranked]
    wins, losses, _ = result["wlt"]
    result["sign_p"] = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    result["wilcoxon_p"] = float(wilcoxon(deltas, zero_method="wilcox").pvalue) if wins + losses else 1.0
    result["net_floors"] = sum(deltas)
    result["cuts"] = {}
    for n in (3, 5, 10):
        removed = [(delta, seed) for delta, seed in ranked[:n] if delta > 0]
        net = result["net_floors"] - sum(delta for delta, _ in removed)
        result["cuts"][str(n)] = {
            "removed": [{"seed": seed, "delta": delta} for delta, seed in removed],
            "remaining_net": net, "remaining_lobbies": len(rows) - len(removed),
        }
    return result


def panel_summary():
    names = PANEL_ARMS
    paths = {name: (COMBAT_REFERENCE if name in ("v85", A) else OUTPUT) / name for name in names}
    all_rows = []
    for index, seed, mode in panel.COHORT:
        row = {"seed": seed, "act_list": mode}
        for name, folder in paths.items():
            path = folder / f"{seed}.json"
            if not path.is_file():
                continue
            receipt = panel.read(path)
            if (receipt["index"], receipt["seed"], receipt["act_list"]) != (index, seed, mode):
                raise ValueError(f"Receipt identity differs for {name} {seed}")
            if receipt["status"] == "complete":
                row[name] = receipt
        all_rows.append(row)
    counts = {name: sum(name in row for row in all_rows) for name in names}
    data = {"planned": len(panel.COHORT), "counts": counts,
            "pairs": sum(all(name in row for name in PANEL_ARMS) for row in all_rows),
            "arms": {}, "executions": {}, "mismatches": {}, "comparisons": {}}
    for name, path in paths.items():
        meta = path.parent / f"{name}-run.json"
        if meta.is_file():
            data["executions"][name] = panel.read(meta)
        groups = data["arms"][name] = {}
        data["mismatches"][name] = {}
        for mode in ("overall", "default", "seeded"):
            rows = [r for r in all_rows if name in r and (mode == "overall" or r["act_list"] == mode)]
            if not rows:
                continue
            receipts = [r[name] for r in rows]
            native = Counter()
            for receipt in receipts:
                native.update(receipt["native"])
                if len(receipt["mismatches"]) != receipt["native"].get("mismatch", 0):
                    raise ValueError(f"Missing mismatch records for {name} {receipt['seed']}")
                if mode == "overall" and receipt["mismatches"]:
                    data["mismatches"][name][receipt["seed"]] = receipt["mismatches"]
            eps = [r["seconds"] for r in receipts]
            groups[mode] = {"lobbies": len(rows), **panel.milestones(receipts),
                            "p95_episode_seconds": quantiles(eps, n=20, method="inclusive")[-1]
                            if len(eps) > 1 else eps[0],
                            "shared_native_steps": sum(r.get("shared_native_steps", 0) for r in receipts),
                            "native": {status: native[status] for status in panel.STATUSES}}
    comparisons = [(NOSELECT, "v85"), (NOSELECT, A)]
    for arm, ref in comparisons:
        paired = [r for r in all_rows if arm in r and ref in r]
        if not paired:
            continue
        groups = data["comparisons"][f"{arm} vs {ref}"] = {}
        for mode in ("overall", "default", "seeded"):
            cohort = [r for r in paired if mode == "overall" or r["act_list"] == mode]
            if cohort:
                groups[mode] = {"lobbies": len(cohort), **panel_comparison(cohort, arm, ref)}
    return data


def report():
    mirrors = OUTPUT / "kaiser-fights.jsonl"
    k = kaiser_summary(mirrors) if mirrors.exists() else None
    p = panel_summary()
    verification = panel.read(OUTPUT / "verification.json") if (OUTPUT / "verification.json").exists() else {}
    base = subprocess.check_output(["git", "rev-parse", "a6b2cca"], cwd=panel.ROOT, text=True).strip()
    commit = verification.get("commit")
    combat_source = panel.ROOT / "src/sts2rl/combat_search_v2"
    summary = {"commit": commit, "base_commit": "4f3037b5b41a868b993fad9db5fd003d6839e9bb", "card_fidelity_commit": base,
               "v85_commit": "5312afd3aaf7ee35e8f49347386db60870634797",
               "arms": {"v85": {}, **KAISER_ARMS},
               "draw_budget": {"scenarios": 6, "decision_advances": 240, "trial_advances": 40},
               "host_sha256": sha256(kaiser.HOST.read_bytes()).hexdigest(),
               "source_sha256": {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(combat_source.glob("*.py"))},
               "kaiser": k, "csv41dev": p, "verification": verification}
    panel.write(OUTPUT / "summary.json", summary)
    lines = ["# v91b draw v2 final verification", "",
             f"Commit `{commit}`." if commit else f"Candidate changes based on `{base}`.",
             "`v91b_draw_v2_40_noselect` uses six paired scenarios, a 40-advance trial cap and a shared "
             "240-advance decision cap. Selection reach and nested Adrenaline are disabled.", "",
             "Native regressions confirm 13 block after Footwork and Ultimate Defend, 27 block after two Ultimate "
             "Defends with Vambrace consumed, and the Hourglass knockout in `CSV41DEV_SEEDED_0012`. The R5 "
             "Decimillipede snapshot has middle 8 HP and back 10 HP."]
    if k:
        def timing(t):
            return f"{t['median_ms']:.2f} / {t['p95_ms']:.2f}"

        lines += ["", "## Kaiser mirrors", "",
                  f"{k['mirrors']}/22 verified fights and {k['same_state_decisions']} decisions on the enemies trajectory. "
                  f"Archived enemies command, outcome, or exit-HP differences appeared in {len(k['baseline_archive_differences'])} fights. "
                  "The live replays ran under shared machine load. Exit HP comes from the native combat exit witness.", "",
                  "| Arm | Clears | Mutual clears | Mutual exit HP (arm / enemies) | Lost / gained | Wall median / p95 ms | CPU median / p95 ms | Same-state mean CPU Δ ms |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, row in k["arms"].items():
            hp = " / ".join(f"{x:.2f}" for x in row["mutual_hp"]) or "—"
            lines.append(f"| {name} | {row['clears']} | {row['mutual_clears']} | {hp} | "
                         f"{len(row['lost_clears'])} / {len(row['gained_clears'])} | "
                         f"{timing(row['wall'])} | {timing(row['cpu'])} | {row['same_state_cpu_delta']['mean_ms']:+.2f} |")
        for name, row in k["arms"].items():
            if name == A:
                continue
            gains = ", ".join(f"`{run}`" for run in row["gained_clears"])
            losses = ", ".join(f"`{run}`" for run in row["lost_clears"])
            lines += ["", f"`{name}` gained {gains or 'zero clears'} and lost {losses or 'zero clears'}."]
    lines += ["", "## CSV41DEV", "",
              f"{p['pairs']}/512 lobbies have complete receipts for the draw arm and both archived baselines. "
              "The draw arm ran with 20 workers and verified v85 native prefixes from DevBaselineCache. "
              "Baseline timings come from the archived runs. The v85 wall time measures cache verification. "
              "Global floor adds 17 for each prior act. CSV44DEV stayed blind. Oracle counts list matches, "
              "mismatches, and unresolved transitions.", "",
              "| Arm and stratum | Lobbies | Mean floor | A1 / A2B / A3B1 / A3B2 / Wins | Wall s | p95 episode s | Native M/X/U |",
              "| --- | ---: | ---: | --- | ---: | ---: | --- |"]
    for name, groups in p["arms"].items():
        for mode, row in groups.items():
            execution = p["executions"].get(name, {})
            seconds = execution.get("wall_seconds") if mode == "overall" else None
            wall = f"{seconds:.1f}" if seconds is not None else "—"
            milestones = " / ".join(str(row[key]) for key in ("a1", "a2b", "a3b1", "a3b2", "wins"))
            oracle = "/".join(str(row["native"][key]) for key in panel.STATUSES)
            lines.append(f"| {name} · {mode} | {row['lobbies']} | {row['mean_floor']:.3f} | "
                         f"{milestones} | {wall} | {row['p95_episode_seconds']:.2f} | {oracle} |")
    lines += ["", "### Paired floor comparisons", "",
              "Intervals use 20,000 stratified paired bootstrap replicates. Sign and Wilcoxon tests "
              "are two-sided and omit zero differences.", "",
              "| Comparison and stratum | Pairs | Δ floor [95% CI] | W/L/T | Exact sign p | Wilcoxon p |",
              "| --- | ---: | --- | --- | ---: | ---: |"]
    for name, groups in p["comparisons"].items():
        for mode, row in groups.items():
            lo, hi = row["ci95"]
            wlt = "/".join(map(str, row["wlt"]))
            lines.append(f"| {name} · {mode} | {row['lobbies']} | {row['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                         f"{wlt} | {row['sign_p']:.4g} | {row['wilcoxon_p']:.4g} |")
    lines += ["", "### Native oracle mismatches", "",
              "Every mismatch is listed below. The summary retains the full native and projected board details.", ""]
    for name, lobbies in p["mismatches"].items():
        if not p["counts"][name]:
            continue
        if not lobbies:
            lines.append(f"- `{name}` had zero mismatches.")
        for seed, mismatches in sorted(lobbies.items()):
            for entry in mismatches:
                diff = entry.get("difference") or {}
                mechanic, _, reason = entry["oracle"]
                formation = ", ".join(entry["formation"])
                lines.append(f"- `{name}` · `{seed}` · Act {entry['act']} F{diff.get('floor', '?')} "
                             f"R{diff.get('round', '?')} · {formation} · `{mechanic}` · `{reason}`")
    if verification:
        lines += ["", "## Verification", "", *verification.get("report_bullets", [])]
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("kaiser", "diagnostics", "panel", "report"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--probe-dir", type=Path)
    parser.add_argument("--run", action="append")
    parser.add_argument("--arm", choices=tuple(ARMS), default=NOSELECT)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    if args.mode in ("kaiser", "diagnostics") and (not args.raw or not args.probe_dir):
        parser.error("Kaiser requires --raw and --probe-dir")
    if args.mode in ("kaiser", "diagnostics"):
        expected = {
            kaiser.HOST: "7408d040c28416331279a84e299b52ff35086d80b4cb9711aefd0f91168d8f20",
            kaiser.POLICY: "f370ff54e4db474532425d43424d5f04b8d75696b4564c41b9a6f74bd2236aa7",
        }
        for path, digest in expected.items():
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen input differs: {path}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    {"kaiser": run_kaiser, "diagnostics": run_diagnostics, "panel": run_panel, "report": lambda _: report()}[args.mode](args)


if __name__ == "__main__":
    main()
