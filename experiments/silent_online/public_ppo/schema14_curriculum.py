"""Silent practice v2. Private map shells never enter observations or the actor."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import random

import schema14_bank as old
import schema14_gap as gap
from schema14_practice import combat, damage, enemies
from schema14_save import MapSave

VERSION = "silent-mix-v2"
LANES = old.LANES
ELITE = (.50, .729, .40)
ACTS = (1, 2, 3)


@lru_cache(maxsize=1)
def pools():
    return json.loads(Path(__file__).with_name("schema14_practice_pools.json").read_bytes())


def loadout(act, rng):
    if act not in ACTS:
        raise ValueError("Invalid practice act")
    i = act - 1
    pool = pools()
    basic = ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5
    for _ in range(rng.randrange(2+i)):
        basic.pop(rng.randrange(len(basic)))
    cards = basic + ["NEUTRALIZE", "SURVIVOR", "ASCENDERS_BANE"]
    for _ in range(rng.randrange(5+6*i, 10+7*i)):
        rarity = rng.choices(("Common", "Uncommon", "Rare"), (55, 35, 10))[0]
        cards.append(rng.choice(pool["Card"][rarity]))
    deck = []
    for name in cards:
        card = dict(id="CARD."+name, floor_added_to_deck=1)
        if name != "ASCENDERS_BANE" and rng.random() < .15 + .2*i:
            card["current_upgrade_level"] = 1
        deck.append(card)
    relics = set()
    for _ in range(rng.randrange(1+2*i, 4+3*i)):
        rarity = rng.choices(("Common", "Uncommon", "Rare", "Shop"), (45, 30, 15, 10))[0]
        relics.add(rng.choice(pool["Relic"][rarity]))
    all_potions = sum(pool["Potion"].values(), [])
    potions = [dict(id="POTION."+rng.choice(all_potions), slot_index=j) for j in range(rng.randrange(3))]
    return deck, ["RELIC.RING_OF_THE_SNAKE"] + ["RELIC."+r for r in sorted(relics)], potions, rng.uniform(.5, 1)


def generate(payload, nonce):
    entry, save = old.unpack(payload)
    act, room, number = entry["group"][:3]
    if save is None or number == 2:
        raise ValueError("Missing practice map or invalid synthetic second boss")
    data = json.loads(save.text)
    if data["current_act_index"] != act-1 or data["ascension"] != 10:
        raise ValueError("Invalid practice shell")
    player, = data["players"]
    deck, relics, potions, hp = loadout(act, random.Random(nonce))
    player.update(deck=deck, relics=[dict(id=r, floor_added_to_deck=1) for r in relics],
                  potions=potions, max_energy=3, max_potion_slot_count=2,
                  current_hp=max(1, round(hp*player["max_hp"])))
    save = replace(save, text=json.dumps(data, separators=(",",":")),
                   relics=tuple((r, "Normal") for r in relics))
    # Keep only an exact restart recipe and the original encounter metadata.
    entry.update(synthetic=nonce, history=[], prefix=[], digest=None, synthetic_save=save.request())
    return entry


def slot(rng):
    kind = rng.choices(("boss", "saved", "mix"), (52, 33, 15))[0]
    if kind == "boss":
        act = rng.choices(ACTS, (6, 12, 34))[0]
        return (act, "Boss", int(act == 3)), act < 3 and rng.random() < .25
    mix = kind == "mix"
    act = rng.choices(ACTS, (40,40,20) if mix else (8,15,10))[0]
    return (act, "Elite" if rng.random() < (.4 if mix else ELITE[act-1]) else "Monster", 0), mix


def valid_shell(save):
    # Replacing Winged Boots can make the recorded edge illegal.
    return save is not None and all(r[0] != "RELIC.WINGED_BOOTS" for r in save.relics)


class Bank(old.Bank):
    def __init__(self, state, generation):
        if state is not None and state.get("version") not in (old.VERSION, VERSION):
            raise ValueError("Incompatible curriculum version")
        super().__init__(dict(state, version=old.VERSION) if state else None, generation)
        self.shells = {tuple(g):p for g,p in state.get("shells", [])} if state else {}
        self.recent = list((state or {}).get("replayed", []))
        if state and "gap" in state and (not gap.enabled() or state["gap"] not in (gap.PREVIOUS, gap.VERSION)):
            raise ValueError("Restore requires the pinned solver curriculum")
        self.remember()

    def remember(self):
        # One durable map per stratum survives real ticket expiry. It only
        # supplies a map, never a new use of the original player's loadout.
        refreshed = set()
        for e in reversed(self.items.values()):
            group = tuple(e["group"][:3])
            if group[2] == 2 or group in refreshed:
                continue
            _, save = old.unpack(e["payload"])
            if valid_shell(save):
                self.shells[group] = e["payload"]
                refreshed.add(group)

    def checkpoint(self):
        extra = dict(gap=gap.VERSION, replayed=self.recent.copy()) if gap.enabled() else {}
        return dict(super().checkpoint(), version=VERSION, **extra,
                    shells=[[list(g), p] for g,p in self.shells.items()])

    def plan(self):
        available = defaultdict(list)
        estimates = {}
        for k,e in self.items.items():
            available[tuple(e["group"][:3])].append(k)
            estimates[k] = self.selection.estimate(e)
        remaining = {k:old.MAX_USES[e["kind"]]-e["uses"] for k,e in self.items.items()}
        weights = {k:(p[0]*(1-p[0]))**3*(1+p[1]) if p else 0 for k,p in estimates.items()}
        known = [x[0] for x in estimates.values() if x]
        average = sum(known)/max(1,len(known))
        plans = {i:[] for i in LANES}
        rng = random.Random(f"{VERSION}/{self.generation}")
        checked = {}
        groups = {i:{g:ks.copy() for g,ks in available.items()} for i in LANES}
        for j in range(128):
            for i in LANES:
                lane = (i+self.generation)%len(LANES)
                local = groups[lane]
                wanted, mix = slot(rng)
                g = wanted
                if g == (3,"Boss",1) and local.get((3,"Boss",2)) and rng.random() < .30:
                    g = (3,"Boss",2)
                if not mix and not local.get(g) and g[1] != "Boss":
                    other = "Monster" if g[1] == "Elite" else "Elite"
                    for alt in ((g[0],other,0),(2,g[1],0),(2,other,0)):
                        if local.get(alt):
                            g = alt
                            break
                kind = g[0] if g[1]=="Boss" else 0
                if mix or not local.get(g):
                    if g not in self.shells:
                        continue
                    key = f"mix/{self.generation}/{lane}/{j}"
                    # Use a recent reserved map if possible, otherwise the durable shell.
                    keys = available[g] if kind != 3 else []
                    payload = self.items[rng.choice(keys)]["payload"] if keys else self.shells[g]
                    if payload not in checked:
                        checked[payload] = valid_shell(old.unpack(payload)[1])
                    if not checked[payload]:
                        payload = self.shells[g]
                    plans[lane].append((key,kind,payload,"mix" if mix else "generated_fallback",
                                        None,average,0,int(not mix)))
                    continue
                choices = local[g]
                mode = "uniform"
                if rng.random() >= .25:
                    w = [weights[k] for k in choices]
                    mode = "weighted" if sum(w) else "fallback"
                k = rng.choices(choices,w)[0] if mode=="weighted" else rng.choice(choices)
                choices.remove(k)
                remaining[k] -= 1
                if not remaining[k]:
                    for slots in groups.values():
                        if k in slots.get(g, ()):
                            slots[g].remove(k)
                e = self.items[k]
                plans[lane].append((k,kind,e["payload"],mode,estimates[k][0] if estimates[k] else None,
                                    average,int(e["uses"]>0),int(g[:2]!=wanted[:2])))
        return gap.label(plans, self.items, self.recent, self.generation) if gap.enabled() else plans

    def finish(self, reports, plans):
        filtered, real = {}, {}
        if gap.enabled():
            plans = {i: gap.consumed(plans.get(i, []), r["used"]) for i, r in reports.items()}
            seeds = [t[9] for plan in plans.values() for t in plan if t[8] == "seed"]
            if len(set(seeds)) != len(seeds) or set(seeds).intersection(self.recent):
                raise ValueError("Repeated replay source")
            self.recent = (self.recent + seeds)[-512:]
        for lane, report in reports.items():
            used = report["used"]
            if used != [item[0] for item in plans.get(lane, [])[:len(used)]]:
                raise ValueError("Curriculum dispatch mismatch")
            filtered[lane] = dict(report, used=[k for k in used if not k.startswith("mix/")])
            real[lane] = [row for row in plans.get(lane, []) if not row[0].startswith("mix/")]
        super().finish(filtered, real)
        self.remember()


def from_run(run):
    state = run.queues.get("combat_bank")
    if not state or state["version"] not in (old.VERSION, VERSION) or len(run.streams)!=24 or any(
            s["practice"]["bank"] != state["version"] for s in run.streams.values()):
        raise ValueError("Expected complete matching practice bank")
    return Bank(state,run.version)

class Report(old.Report):
    def take(self, cache):
        if not self.plan or not self.plan[0][0].startswith("mix/"):
            entry = super().take(cache)
        else:
            key,kind,payload,mode,_,_,_,miss = self.plan.popleft()
            entry = generate(payload,key)
            self.used.append(key)
            self.metrics.update([mode,"draws", "act%d"%kind if kind else "other"])
            self.metrics["boss"] += int(bool(kind))
            self.metrics["quota_miss"] += miss
            self.metrics["synthetic"] += 1
        if entry:
            act,room,n = entry["group"][:3]
            if "synthetic" in entry:
                self.metrics[f"generated_a{act}_{room.lower()}"] += 1
            self.metrics[f"a{act}_{room.lower()}{n or ''}"] += 1
            if (act,room,n)==(3,"Boss",1):
                entry["chain"] = True
        return entry


def chain_reward(won, second, fraction):
    return 1.5 if won else -1. + .25*(int(second)+fraction)


def _retain_tags(entry):
    if "human_source" not in entry:
        return ()
    player, = json.loads(entry["synthetic_save"]["load"]["json"])["players"]
    return tuple(tag for tag, field, model in (
        ("pyramid", "relics", "RELIC.RUNIC_PYRAMID"),
        ("plans", "deck", "CARD.WELL_LAID_PLANS"),
    ) if any(item["id"] == model for item in player[field]))


def bank_practice():
    class Curriculum(old.bank_practice()):
        second = None
        retain_tags = ()

        def request(self, entry):
            if "synthetic" in entry:
                return entry["synthetic_save"]
            return super().request(entry)

        def start(self, entry, reply=None):
            self.second = None
            ok = super().start(entry, reply)
            self.retain_tags = _retain_tags(entry) if ok else ()
            return ok

        def bridge(self, frame):
            # Skip reward and take the sole boss edge without fabricating PPO
            # decisions. Re-run these host operations on checkpoint replay too.
            if not self.active.get("chain") or frame.done or combat(frame.state):
                return frame
            env = self.c.env
            if not env._progress.paid_first:
                raise ValueError("Missing first boss clear")
            for _ in range(5):
                phase = frame.state["decision"]
                # The host drains pending combat rewards before FinalBossResult.
                # After boss two only a verified terminal may close the chain.
                if self.second is not None:
                    ctx = frame.state["context"]
                    if (phase != "card_reward" or ctx["act"] != 3 or ctx["room_type"] != "Boss"
                            or frame.state.get("act3_boss1_cleared")):
                        raise ValueError(f"Unexpected final boss bridge {phase}")
                if phase == "card_reward":
                    kind = "skip_card_reward"
                elif phase == "map_select":
                    kind = "select_map_node"
                else:
                    raise ValueError(f"Unexpected boss bridge {phase}")
                action, = [a for a in frame.actions if a.kind == kind]
                state = env._decision(env._host.step(action.command()))
                frame = env._publish(state)
                if self.second is not None and frame.done:
                    if state["decision"] != "game_over" or not frame.won:
                        raise ValueError("Unverified final boss reward outcome")
                    return frame
                if phase == "map_select":
                    if not frame.done and (not combat(state) or state["context"]["room_type"] != "Boss"
                                           or state["context"]["act"] != 3):
                        raise ValueError("Invalid second boss opening")
                    self.second = enemies(state) if not frame.done else {}
                    return frame
            raise ValueError("Unresolved boss bridge")

        def transition(self, before, frame):
            entry = self.active
            if entry:
                act,room,n = entry["group"][:3]
                if self.second is not None:
                    n = 2
                if "human_source" in entry:
                    self.selection.metrics["human_rows"] += 1
                    for tag in self.retain_tags:
                        self.selection.metrics[f"human_{tag}_rows"] += 1
                        if before.steps == 0:
                            self.selection.metrics[f"human_{tag}_starts"] += 1
                    if entry.get("chain"):
                        self.selection.metrics[f"human_chain_rows_{n}"] += 1
                self.selection.metrics[f"rows_a{act}_{room.lower()}{n or ''}"] += 1
                if entry.get("chain"):
                    was_second = self.second is not None
                    frame = self.bridge(frame)
                    if not was_second and self.second is not None:
                        self.selection.metrics["chain_second"] += 1
                        if "human_source" in entry:
                            self.selection.metrics["human_chain_second"] += 1
                    if frame.done:
                        self.rows += 1
                        self.active = None
                        if frame.won and self.second is None:
                            raise ValueError("Chain victory without second boss")
                        frac = damage(self.second if was_second else entry["opening"],enemies(before.state))
                        if not was_second and self.second is not None:
                            frac = 0.
                        score = chain_reward(frame.won, self.second is not None, frac)
                        self.pending = None
                        return replace(frame,reward=-1. if frame.step_limit else score)
                    if not combat(frame.state):
                        raise ValueError("Chain lost combat")
            return super().transition(before,frame)

        def checkpoint(self):
            return dict(super().checkpoint(), bank=VERSION)

        def restore(self, data, snapshot):
            if data.get("bank") not in (old.VERSION,VERSION):
                raise ValueError("Invalid practice migration")
            return super().restore(dict(data,bank=old.VERSION),snapshot)

    return gap.practice(Curriculum) if gap.enabled() else Curriculum
