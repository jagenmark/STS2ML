"""AUDIT-06. Reserve the last potion vs greedy from verified Act 3 boss openings."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import time

import schema14_boss_report as br
from schema14_boss_report import experiment as s, require

OUT = s.ROOT / "artifacts/s14-boss-potions"
RULES = ("greedy", "reserve", "without_first", "without_second")
CONTROL = RULES[0]


def applies(rule, slot, belt):
    return ((slot == 1 and (rule == "without_first" or rule == "reserve" and belt == 1))
            or (slot == 2 and rule == "without_second"))


def fallback(kinds, logits):
    """The original menu order breaks ties, including targeted actions."""
    require(len(kinds) == len(logits) and all(math.isfinite(x) for x in logits), "Bad scores")
    choices = [i for i, k in enumerate(kinds) if k not in ("use_potion", "discard_potion")]
    return max(choices, key=lambda i: logits[i], default=None)


class Readout:
    """Tap the ordinary FP32 actor outputs without modifying menus, logits or bindings."""

    def __init__(self, native):
        from schema14_ema_archive import load_ema
        from schema14_report import value_reader

        saved = load_ema(s.ARCHIVE / f"v{s.VERSIONS['B']}.pt")
        self.critic = value_reader(saved["contract"], saved["training"])
        self.actor = native
        self.context = self.menu = self.logits = None

    def forward(self, batch):
        result = self.actor.forward(batch)
        self.context, self.menu, self.logits = result["context"], None, None
        return result

    def encode_and_score(self, encoder, public, menu):
        result = self.actor.encode_and_score(encoder, public, menu)
        self.context, self.menu, self.logits = None, menu["bindings"], result[1]
        return result

    def map_value(self):
        import torch
        require(self.context is not None, "Missing map encoding")
        value = self.critic.public_values(torch.from_numpy(self.context), torch.tensor([True]))[0].item()
        require(math.isfinite(value), "Nonfinite public value")
        return value

    def alternate(self, frame, chosen):
        require(self.menu is not None and len(self.menu) == len(frame.actions)
                and all(a is b for a, b in zip(self.menu, frame.actions))
                and chosen == int(self.logits.argmax()), "Changed combat binding or scores")
        return fallback([a.kind for a in self.menu], self.logits)


def decision(frame, tap, arm_group, slot, chosen):
    from schema14_env import _history

    groups = {chosen: list(arm_group)}
    if not slot or frame.actions[chosen].kind != "use_potion":
        return groups, None
    belt = len(frame.state["player"]["potions"])
    require(belt > 0, "Empty potion slot")
    restrict = [arm for arm in arm_group if applies(arm, slot, belt)]
    if not restrict:
        return groups, None
    other = tap.alternate(frame, chosen)
    if other is None:
        return groups, None
    keep = [arm for arm in arm_group if arm not in restrict]
    groups = {chosen: keep} if keep else {}
    groups[other] = restrict
    meta = dict(step=frame.steps, slot=slot, belt=belt, chosen=chosen, alternate=other,
                original=_history(frame.state, frame.actions[chosen]),
                replacement=_history(frame.state, frame.actions[other]))
    return groups, meta


def walk(lane, player, rules, check, rows, splits, fights, values, replaced):
    while not lane.frame.done:
        frame = lane.frame
        if frame.steps % 128 == 0:
            check()
        slot = s.role(frame.state)
        if slot and slot > len(fights):
            require(slot == len(fights) + 1 and len(values) == slot, "Unobserved pre-boss value")
            fights.append(s.mark_opening(lane, slot))
        chosen = player.pick(lane, False)
        groups, change = decision(frame, player.actor, rules, slot, chosen)
        if len(groups) == 1:
            if change:
                replaced.append(change)
            map_choice = (frame.state["decision"] == "map_select"
                          and frame.state["context"].get("act") == 3)
            s.step(lane, next(iter(groups)), fights, slot)
            if map_choice and not lane.frame.done and s.role(lane.frame.state):
                values.append(player.actor.map_value())
            continue

        snapshot, key = lane.snapshot(), s.proof(lane)
        splits.append(dict(before=list(rules), restricted=groups[change["alternate"]],
                           proof=key, step=frame.steps, slot=slot))
        for index, group in groups.items():
            if index != chosen:
                check()
                lane.restore(snapshot)
                require(key == s.proof(lane), "Changed potion prefix")
                repeated = player.pick(lane, False)
                require(repeated == chosen and decision(lane.frame, player.actor, rules, slot, repeated)
                        == (groups, change), "Changed legal replacement")
            branch = deepcopy(fights)
            s.step(lane, index, branch, slot)
            walk(lane, player, group, check, rows, splits, branch, list(values),
                 list(replaced) if index == chosen else replaced + [change])
        return
    outcome = s.terminal(lane, fights)
    require(len(fights) == len(values), "Value count mismatch")
    for rule in rules:
        require(rule not in rows, "Duplicate potion arm")
        rows[rule] = dict(outcome=outcome, values=values, changes=replaced)


def archived_delta(index, receipt):
    tag = f"v{s.VERSIONS['B']}-greedy"
    route = s.read(s.RUN / "ema-eval" / tag / "routes" / f"S14_EVAL_{index:07d}.json")
    prev, first, second = route["acts"]["3"]["visits"][-3:]
    before, between = prev["steps"][-1], first["steps"]
    require(route["receipt"] == receipt and route["checkpoint"] == tag
            and [prev["floor"], first["floor"], second["floor"]] == [14, 15, 16]
            and len(between) == 1 and all(route["menus"][m["menu"]]["phase"] == "map_select"
                                        for m in (before, between[0])), "Unexpected value interval")
    return before["delta"]


def verify(record, baseline):
    rows = record["rows"]
    ref = rows[CONTROL]
    require(set(rows) == set(RULES) and ref["outcome"] == baseline and not ref["changes"],
            "Unmatched BBB receipt")
    if len(baseline["fights"]) == 2:
        delta = archived_delta(record["index"], baseline["receipt"])
        require(abs(ref["values"][1] - ref["values"][0] - delta) <= 1e-5, "Changed public values")

    forks = {}
    groups = {frozenset(RULES): -1}
    for split in record["splits"]:
        group, blocked = frozenset(split["before"]), frozenset(split["restricted"])
        step = split["step"]
        require(group in groups and group > blocked and blocked and groups.pop(group) < step
                and len(split["proof"]) == 64, "Unverified potion split")
        groups[group - blocked] = groups[blocked] = step
        for arm in blocked:
            forks.setdefault(arm, step)
            require(any(c["step"] == step and c["slot"] == split["slot"] for c in rows[arm]["changes"]),
                    "Missing recorded decision")
    for group in groups:
        require(all(rows[arm] == rows[next(iter(group))] for arm in group), "Unexpected divergence")

    for arm, row in rows.items():
        end, values, changes = row["outcome"], row["values"], row["changes"]
        r, fights = end["receipt"], end["fights"]
        require(r["seed"] == baseline["receipt"]["seed"] and r["reached_a3_boss"]
                and 0 < r["steps"] <= 3000 and r["status"] == ("step_limit" if r["step_limit"] else "terminal")
                and (not r["step_limit"] or (r["steps"] == 3000 and not r["win"]))
                and r["win"] <= r["act3_boss1_clear"] and len(fights) == len(values) == 1 + r["act3_boss1_clear"]
                and all(math.isfinite(x) for x in values) and ref["values"][0] == values[0]
                and br.opening(fights[0]) == br.opening(baseline["fights"][0]), "Unverified game")
        if arm == "without_second":
            require(fights[0] == baseline["fights"][0] and values == ref["values"]
                    and (len(fights) == 1 or br.opening(fights[1]) == br.opening(baseline["fights"][1])),
                    "Changed fight before restriction")
        if not changes:
            require(row == ref and arm not in forks, "Unexplained action")
            continue
        require(forks[arm] == changes[0]["step"] and end["final"] != baseline["final"],
                "Unverified first intervention")
        last = -1
        for c in changes:
            fight = fights[c["slot"]-1]
            require(c["chosen"] != c["alternate"] and c["original"][0] == "use_potion"
                    and c["replacement"][0] not in ("use_potion", "discard_potion")
                    and applies(arm, c["slot"], c["belt"]) and c["step"] > last
                    and fight["start"] <= c["step"] < fight["start"] + fight["steps"],
                    "Illegal action change")
            last = c["step"]


def play(index, lane, players, reports, check, *, baseline):
    before = baseline[index]
    require(before["receipt"] == reports["B"]["greedy"][index], "Wrong reference")
    player = players["B"]
    if not isinstance(player.actor, Readout):
        player.actor = Readout(player.actor)
    lane.reset(before["receipt"]["seed"])
    record = dict(index=index, rows={}, splits=[])
    walk(lane, player, RULES, check, record["rows"], record["splits"], [], [], [])
    verify(record, before)
    return record


def auc(ranked):
    """Pairwise concordance, with half credit for equal scores."""
    yes = [x for x, win in ranked if win]
    no = [x for x, win in ranked if not win]
    if not yes or not no:
        return None
    return round(sum((a > b) + .5 * (a == b) for a in yes for b in no) / (len(yes) * len(no)), 5)


def readings(rows):
    winners = [v for v, won in rows if won]
    losers = [v for v, won in rows if not won]
    return dict(n=len(rows), wins=len(winners), auc=auc(rows),
                median_win=median(winners) if winners else None, median_loss=median(losers) if losers else None)


def forecasts(records):
    first, second, hp, potions, changes = [], [], [], [], []
    for record in records.values():
        row = record["rows"][CONTROL]
        yes = br.win(row["outcome"])
        first.append((row["values"][0], yes))
        if len(row["values"]) == 2:
            second.append((row["values"][1], yes))
            changes.append((row["values"][1] - row["values"][0], yes))
            entry = row["outcome"]["fights"][1]
            hp.append((entry["hp"], yes))
            potions.append((entry["belt"], yes))
    return dict(first_value=readings(first), second_value=readings(second),
                second_hp=readings(hp), second_belt=readings(potions), value_change=readings(changes))


def contrast(arm, baseline, records):
    delta, pairs, moves, affected, flipped, outcomes = [], [], [], [], [], []
    for i, before in enumerate(baseline):
        after, tr = before, None
        if i in records:
            tr = records[i]["rows"][arm]
            after = tr["outcome"]
        d = br.win(after) - br.win(before)
        delta.append(d)
        pairs.append((before, after))
        outcomes.append(br.result(after))
        if tr and tr["changes"]:
            moves.extend(tr["changes"])
            affected.append(i)
            if d and len(after["fights"]) == len(before["fights"]) == 2:
                old_value = records[i]["rows"][CONTROL]["values"][1]
                flipped.append(d * (tr["values"][1] - old_value))
    after = [b for a, b in pairs]
    uses = [sum(f["potions"] for r in after for f in r["fights"] if f["slot"] == j) for j in (1, 2)]
    changed = [pairs[i] for i in affected]
    return dict(panel=br.paired(delta), opened=br.paired([delta[i] for i in records]),
                tally=br.tally(after), outcomes="".join(outcomes), uses=uses, affected=affected,
                overrides=len(moves), replaced_with=Counter(m["replacement"][0] for m in moves),
                changes=br.changes(pairs), transitions=Counter(br.result(a)+br.result(b) for a, b in changed),
                shared=br.shared_resources(pairs), changed_shared=br.shared_resources(changed),
                value_flips=dict(n=len(flipped), correct=sum(x > 0 for x in flipped),
                                 tied=flipped.count(0), mean_winner_margin=mean(flipped) if flipped else None))


def inputs():
    games, key = br.load_grid(s.OUTPUT)
    baseline = [g["rows"]["BBB"] for g in games]
    indices = [i for i, b in enumerate(baseline) if b["fights"]]
    require(len(indices) == 160, "Unexpected number of boss entries")
    reports = {"B": s.read(s.PANELS / "v30208-192.json")}
    files = [Path(__file__), Path(s.__file__).with_name("schema14_value.py"),
             Path(s.__file__).with_name("schema14_report.py")]
    identity = dict(panel=key, baseline=s.digest(baseline), rules=list(RULES),
                    code={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    return identity, reports, baseline, indices


def analyze(folder, identity, baseline, indices):
    require(s.read(folder / "protocol.json") == identity, "Changed protocol")
    key = s.digest(identity)
    records = {i: s.read_game(folder / f"{i:03}.json", key, i) for i in indices}
    for i, row in records.items():
        verify(row, baseline[i])
    return dict(protocol=key, digest=s.digest(records), controls=len(records), readings=forecasts(records),
                rules={arm: contrast(arm, baseline, records) for arm in RULES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--until", type=datetime.fromisoformat, help="UTC cutoff before ordinary EMA")
    options.add_argument("--report", type=Path)
    args = parser.parse_args()
    identity, reports, baseline, indices = inputs()
    if args.until:
        import schema14_eval as ev
        require(args.until.tzinfo == timezone.utc and args.until.timestamp() <= time.time()+1500,
                "Use a bounded UTC slot")
        try:
            s.collect(args.folder, args.until.timestamp(), reports, identity, indices,
                      partial(play, baseline=baseline))
        except (ev.Headroom, ev.WindowTimeout) as exc:
            print(str(exc), flush=True)
            raise SystemExit(75)
    else:
        result = analyze(args.folder, identity, baseline, indices)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
