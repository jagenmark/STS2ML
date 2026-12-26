"""Adapt public Schema 14 observations to the existing frozen-panel reports."""
from datetime import datetime, timezone
from pathlib import Path
import itertools
import sys
import numpy as np
import torch

from schema14_main import ROOT
from schema14_value import ValueBranch, value_spec
from eval_route import EvalRoute
from eval_macro_choices import MacroChoices
from numeric import candidate_fields

# The historical reporter imports batched for counterfactual valuation only.
if not hasattr(itertools, "batched"):
    def batched(iterable, n):
        if n < 1:
            raise ValueError(n)
        it = iter(iterable)
        while part := tuple(itertools.islice(it, n)):
            yield part
    itertools.batched = batched
sys.path.insert(0, str(ROOT / "artifacts/public-ppo-schema10-v114-main/ema-eval"))
import evaluate as legacy
from observations import summarize_card_modifications


def value_reader(contract, training):
    if "value_head" in training and training["value_head"] != value_spec():
        raise ValueError("Incompatible Schema 14 value head")
    net = ValueBranch(len(contract["private_vocab"])+1, contract["slots"], contract["shape"]["width"],
                      hl_gauss="value_head" in training)
    net.load_state_dict({k.removeprefix("critic."):v for k,v in training["ema"].items()
                         if k.startswith("critic.")})
    net.eval()
    return net


class Trace:
    def __init__(self, seed, *, episode_factory=legacy.EpisodeTrace):
        self.seed = seed
        self.t = t = episode_factory()
        t.route = EvalRoute()
        t.macro_choices = MacroChoices()
        self.previous = None
        self.bosses = set()

    def step(self, frame, picked, after, logits, value):
        t = self.t
        s, a = frame.state, frame.actions[picked]
        phase, ctx = s["decision"], s["context"]
        if phase == "combat_play" and ctx.get("room_type") == "Boss":
            self.bosses.add(ctx["act"])
        t.route.observe_opening(s)
        t.observe(s)
        t.decision_value(s, value, value is None)
        if value is not None:
            prob = np.exp(logits.astype(float)-logits.max())
            prob /= prob.sum()
            t.macro_choices.finish(value)
            visit = t.route.visit
            if phase == "map_select":
                t.route.enter(s, frame.actions, prob, a)
            t.macro_choices.record(visit or t.route.visit, s, frame.actions, prob, picked, value, self.previous)
            if phase == "shop":
                t.shop_action(s,a)
            if phase == "card_reward" and a.kind in ("select_card_reward","skip_card_reward","choose_card_reward_alternative"):
                cards = [dict(id=c["id"],name=legacy.item_name(c),picked=c["index"]==a.args.get("card_index"))
                         for c in s["cards"]]
                entry = dict(seed=self.seed,act=ctx["act"],cards=cards,skip=a.kind=="skip_card_reward",
                             max_probability=float(prob.max()))
                if a.kind == "choose_card_reward_alternative":
                    entry["alternative"] = a.args["option_id"]
                t.rewards.append(entry)
            if phase == "rest_site" and a.kind == "choose_option":
                t.rest_site_action(s,a,after)
            if phase == "card_select":
                if t.smith_pending is not None:
                    t.smith_action(a)
                t.removal_action(s,a,self.previous)
            # Keep the original issuer across intermediate subset decisions.
            if a.kind not in ("include_card", "omit_card") or s["subset_progress"]["cursor"] + 1 == len(s["cards"]):
                self.previous = (a.kind,a.args,candidate_fields(s,a))
        t.route.after(s,a,after)
        t.action(s,a,after)

    def finish(self,lane):
        self.t.macro_choices.finish()
        s = lane.frame.state
        if not lane.frame.step_limit:
            self.t.observe(s)
        receipt = dict(lane.terminal_report(),seed=self.seed,deck_size=s["player"]["deck_size"],
                       reached_a2_boss=2 in self.bosses,reached_a3_boss=3 in self.bosses)
        if lane.frame.step_limit:
            receipt["status"] = "step_limit"
        return receipt, self.t


def publish(report, panels, root, values=None):
    for mode, results in panels.items():
        legacy.N = len(results)
        traces = [t for r,t in results]
        shop = legacy.summarize_shop(traces)
        modifications = summarize_card_modifications(traces)
        removals = modifications["removals"]
        shop["card_removals"], curses = legacy.summarize_removals(traces, removals["total"])
        shop["shop_card_removals"] = removals["shop"]["cards"]
        summary = dict(schema=14, checkpoint=report["checkpoint"], act_list="seeded", policy=mode,
                       weights="ema",seeds=len(results),panel="S14_EVAL",runtime="schema14-combat-v2",
                       evaluated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       **legacy.summarize(results),shop=shop,curses=curses,
                       card_modifications=modifications, **legacy.summarize_telemetry(results))
        if values:
            summary.update(values[mode])
        name = report["checkpoint"] + ("-greedy" if mode == "greedy" else "")
        dest = root/"ema-eval"/name
        dest.mkdir(parents=True,exist_ok=True)
        legacy.publish_routes(dest,results)
        legacy.write(dest/"receipts.json",[r for r,t in results])
        legacy.write(root/f"ema-eval-{name}.json",summary)
