"""RL-05. A private, serial experiment on Rollout tickets. No training imports."""

import base64
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from time import perf_counter
import zlib


ARMS = ("HEAL", "SMITH")
AUDIT_STEPS = 4


def wire(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(wire(value).encode()).hexdigest()


class IntegrityError(ValueError):
    """Only fixed local messages are safe for receipts."""


def failure(error):
    return dict(error=type(error).__name__, reason=str(error) if isinstance(error, IntegrityError) else None)


def require(condition, reason):
    if not condition:
        raise IntegrityError(reason)


def pick(probabilities, *key):
    """Stateless inverse CDF. Domain and counter, never branch name or host RNG."""
    u = (int(digest(["RL-05-v1", *key])[:14], 16) >> 3) / 2**53
    total = 0.
    for i, p in enumerate(probabilities):
        total += p
        if u < total:
            return i
    return max(i for i, p in enumerate(probabilities) if p > 0)


@dataclass
class Menu:
    ticket: object
    actions: tuple
    row: tuple
    p: list

    def bindings(self):
        return [[a.kind, a.args] for a in self.actions]

    def features(self):
        board, docs, prior, _ = self.row
        return dict(board=base64.b64encode(board).decode(),
                    candidates=[base64.b64encode(doc).decode() for doc in docs],
                    prior=list(map(float, prior)))

    def options(self, state):
        result = {}
        for i, a in enumerate(self.actions):
            if a.kind != "choose_option":
                continue
            require("deck_index" not in a.args, "Expanded rest menu")
            option, = (o for o in state["options"] if o["index"] == a.args["option_index"])
            name = option["option_id"]
            require(name not in result, "Duplicate option")
            result[name] = i
        return result


def resources(game):
    player = game._state["player"]
    act, floor, room, *_ = game.progress()
    return dict(act=act, floor=floor, room=room, phase=game.phase,
                hp=player["hp"], max_hp=player.get("max_hp"), gold=player.get("gold"),
                potions=[p["id"] for p in player["potions"]] if "potions" in player else None,
                deck_size=len(player["deck"]) if "deck" in player else player.get("deck_size"),
                relic_count=len(player["relics"]) if "relics" in player else None)


def terminal(game, bosses):
    _, _, _, victory, abandoned = game.progress()
    require(not abandoned and type(victory) is bool, "Unverified terminal")
    require(not victory or len(bosses) >= 2, "Missing A10 double boss proof")
    return victory


def observe_boss(game, bosses):
    act, floor, room, *_ = game.progress()
    if act == 3 and room == "Boss" and game.phase == "combat_play" and floor is not None:
        bosses.add(floor)


def smith(game, menu, key, deck):
    """Resolve the actual host prompt. Prompt indices need not be deck positions."""
    s = game._state
    require(game.phase == "card_select" and not s.get("in_combat")
            and s["context"]["room_type"] == "RestSite"
            and s["card_selection"]["kind"] == "smith"
            and s["min_select"] == s["max_select"] == 1
            and all(a.kind == "select_cards" for a in menu.actions), "Uncommitted SMITH menu")
    targets = [(i, c) for i, c in enumerate(deck) if c.get("after_upgrade") is not None]
    cards = s["cards"]
    indices = [c["index"] for c in cards]
    offered = [int(a.args["indices"]) for a in menu.actions]
    require(len(indices) == len(set(indices)) and sorted(indices) == sorted(offered)
            and [(c["id"], c["upgrades"]) for _, c in targets]
            == [(c["id"], c["upgrades"]) for c in cards], "SMITH target mismatch")
    choice = pick(menu.p, "upgrade", *key)
    index = offered[choice]
    pos, card = targets[indices.index(index)]
    before = [(c["id"], c["upgrades"]) for c in deck]
    game.step(menu.ticket, choice)
    after = game._state["player"]["deck"]
    before[pos] = (card["id"], before[pos][1] + 1)
    require(before == [(c["id"], c["upgrades"]) for c in after], "Upgrade not confirmed")
    return dict(card_id=card["id"], deck_index=pos, prompt_index=index,
                upgrades=after[pos]["upgrades"], probability=menu.p[choice])


class Trial:
    def __init__(self, adapter, policy, identity, cap, save_path=None):
        self.adapter = adapter
        self.policy = policy
        self.identity = identity
        self.cap = cap
        self.save_path = save_path

    def menu(self, game):
        ticket, row = game.features(include_teacher=False)
        actions = tuple(game._pending[1])
        p = list(map(float, self.policy(row)))
        require(actions and len(actions) == len(p) == len(row[1]) == len(row[2])
                and all(0 <= x <= 1 for x in p) and abs(sum(p) - 1) < 1e-10,
                "Invalid policy distribution")
        return Menu(ticket, actions, row, p)

    def witness(self, game, menu):
        return digest([game._game._observation_digest(), self.adapter.snapshot_memory(game),
                       menu.bindings(), menu.features(), menu.p])

    def original(self, game, menu, seed, step):
        index = pick(menu.p, "source", seed, step)
        before = self.witness(game, menu)
        command, after = game.step(menu.ticket, index)
        return digest([before, index, command, after])

    def capture(self, game, seed, sites):
        """One untouched trajectory. Save first eligible visits, independent of outcomes."""
        game.reset(seed)
        roots, seen, bosses = [], set(), set()
        pending = None
        steps = 0
        while steps < self.cap and game.phase != "game_over":
            observe_boss(game, bosses)
            menu = self.menu(game)
            if self.save_path is not None and game.phase == "map_select":
                action = menu.actions[pick(menu.p, "source", seed, steps)]
                pending = None
                if action.kind == "select_map_node":
                    pending = (self.adapter.capture_continue_save(game, self.save_path),
                               len(game._game.history))
            location = game.progress()[:2]
            if game.phase == "rest_site" and location not in seen and len(roots) < sites:
                seen.add(location)
                options = menu.options(game._state)
                if all(a in options for a in ARMS):
                    require(self.save_path is None or pending is not None, "Missing map save")
                    saved = (self.adapter.snapshot_game(game) if self.save_path is None else
                             self.adapter.snapshot_saved_encounter(game, *pending))
                    # Rollout's snapshot may alias live memory. Freeze it before stepping.
                    roots.append(dict(step=steps, saved=json.loads(wire(saved)), bosses=sorted(bosses),
                                      witness=self.witness(game, menu), audit=[]))
            auditing = roots and len(roots[-1]["audit"]) < AUDIT_STEPS
            if auditing:
                token = self.original(game, menu, seed, steps)
                for root in roots:
                    if len(root["audit"]) < AUDIT_STEPS:
                        root["audit"].append(token)
            else:
                game.step(menu.ticket, pick(menu.p, "source", seed, steps))
            steps += 1
            if len(roots) == sites and len(roots[-1]["audit"]) == AUDIT_STEPS:
                break
        if game.phase == "game_over":
            terminal(game, bosses)
        status = "captured" if roots else ("no_site" if game.phase == "game_over" else "cap")
        data = dict(seed=seed, identity=self.identity, cap=self.cap, status=status,
                    steps=steps, roots=roots)
        return dict(data=data, sha256=digest(data))

    def restore(self, game, seed, root):
        saved = deepcopy(root["saved"])
        fork = saved if self.save_path is not None else saved["fork"]
        spec = fork["specification"]
        require(spec["seed"] == seed and spec["ascension"] == 10 and spec["act_list"] == "seeded",
                "Wrong game specification")
        if self.save_path is not None:
            raw = zlib.decompress(base64.b64decode(saved["continue_save"], validate=True))
            require(json.loads(raw)["rng"]["seed"] == seed, "Wrong engine RNG seed")
            require(saved["commands"][0]["action"] == "select_map_node" and "map_relics" in saved,
                    "Missing map boundary")
        self.adapter.restore_game(game, saved)
        menu = self.menu(game)
        require(game.phase == "rest_site" and self.witness(game, menu) == root["witness"],
                "Restored input mismatch")
        options = menu.options(game._state)
        require(all(a in options for a in ARMS), "Missing intervention")
        return menu, options

    def verify(self, game, seed, root):
        menu, options = self.restore(game, seed, root)
        player = game._state["player"]
        context = dict(resources(game), deck=[[c["id"], c["upgrades"]] for c in player["deck"]],
                       relics=[r["id"] for r in player["relics"]], legal=menu.bindings(), p=menu.p)
        inputs = dict(menu.features(), arms={a: options[a] for a in ARMS})
        require(0 < len(root["audit"]) <= min(AUDIT_STEPS, self.cap - root["step"]), "Invalid audit")
        for j, expected in enumerate(root["audit"]):
            current = menu if not j else self.menu(game)
            require(self.original(game, current, seed, root["step"] + j) == expected,
                    "Unmodified continuation diverged")
        return context, inputs

    def branch(self, game, seed, root, repeat, arm):
        start = perf_counter()
        info = dict(arm=arm, steps=0, draws=0, uses=0, discards=0, status="error", stage="restore")
        trace = []
        key = (seed, root["step"], repeat)
        bosses = set(root["bosses"])
        try:
            menu, options = self.restore(game, seed, root)
            info["restore_seconds"] = perf_counter() - start
            deck = game._state["player"]["deck"]
            info["stage"] = "choice"
            game.step(menu.ticket, options[arm])
            info["steps"] = 1
            remaining = self.cap - root["step"]
            if arm == "SMITH" and remaining > 1:
                info["stage"] = "upgrade"
                info["upgrade"] = smith(game, self.menu(game), key, deck)
                info["steps"] += 1
            info["stage"] = "continuation"
            info["post_choice"] = resources(game)
            while game.phase != "game_over" and info["steps"] < remaining:
                observe_boss(game, bosses)
                menu = self.menu(game)
                index = pick(menu.p, "continuation", *key, info["draws"])
                action = menu.actions[index]
                info["draws"] += 1
                command, after = game.step(menu.ticket, index)
                info["steps"] += 1
                info["uses"] += int(action.kind == "use_potion")
                info["discards"] += int(action.kind == "discard_potion")
                trace.append((digest(menu.bindings()), command, after, digest(menu.p)))
                if game.phase == "map_select" and "next_map" not in info:
                    info["next_map"] = resources(game)
            info["end"] = resources(game)
            info["boss_floors"] = sorted(bosses)
            if game.phase == "game_over":
                require(arm != "SMITH" or "upgrade" in info, "Missing upgrade")
                info.update(win=terminal(game, bosses), status="terminal")
            else:
                info["status"] = "cap"
            del info["stage"]
        except Exception as error:
            # No exception text in receipts. Native errors can contain private RPC data.
            info.update(failure(error))
        info["seconds"] = perf_counter() - start
        return info, trace

    def play(self, game, package, repeats, results, inputs):
        data = package["data"]
        require(package["sha256"] == digest(data) and data["identity"] == self.identity
                and data["cap"] == self.cap, "Capture or protocol mismatch")
        seed = data["seed"]
        for root in data["roots"]:
            site = digest([seed, root["step"]])
            context, row = self.verify(game, seed, root)
            record = dict(site=site, step=root["step"], context=context,
                          audit_steps=len(root["audit"]), pairs=[])
            results.append(record)
            inputs[site] = row
            for repeat in range(repeats):
                pair = dict(repeat=repeat)
                record["pairs"].append(pair)
                traces = []
                for arm in ARMS:
                    pair[arm], trace = self.branch(game, seed, root, repeat, arm)
                    require(pair[arm]["status"] != "error", "Branch failure")
                    traces.append(trace)
                pair["rng"] = pairing(*traces)


def pairing(left, right):
    def first(column):
        return next((i for i, (a, b) in enumerate(zip(left, right)) if a[column] != b[column]), None)

    return dict(shared_draws=min(len(left), len(right)), unmatched_draws=abs(len(left) - len(right)),
                first_menu_difference=first(0), first_command_difference=first(1),
                first_post_state_difference=first(2), first_policy_difference=first(3),
                engine_rng="unobserved")
