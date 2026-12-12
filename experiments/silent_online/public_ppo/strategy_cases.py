"""ARCH-08 public macro fixtures. Read only the pinned JSON ranges, never a save or a game host."""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MANIFEST = HERE / "strategy_cases.json"
PANEL = json.loads(MANIFEST.read_bytes())
ARCHIVE = REPO / PANEL["archive"]
SOURCE = REPO / "artifacts/public-ppo-source-9fa35b1986a8e689bbd4b1040bb30c621738a9be/src"
HELPERS = {
    "native.py": "5a8543e3fae4dd4b96f9775504ebf71a2402adbe5bd7994d160b8128619ad3ce",
    "combat_search_v2/_feature_kernels.py": "cd134fb277bf6627d4a10ac4258a50a32282e78468d8e9683d33342b4ed029ad",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(path=ARCHIVE):
    states = {}
    with path.open("rb") as stream:
        for name, (start, length, digest) in PANEL["slices"].items():
            stream.seek(start)
            data = stream.read(length)
            require(hashlib.sha256(data).hexdigest() == digest, f"Wrong archive slice: {name}")
            # Exclude the archive's seed, value estimate and sampling metadata.
            states[name] = json.loads(data)["state"]
    return states


@dataclass(frozen=True)
class Case:
    name: str
    axes: tuple[str, ...]
    focus: str
    reference: str
    states: dict
    collision: bool = False


def grid(state, change_x, change_y):
    cells = {}
    for key in ("base", "x", "y", "xy"):
        cell = deepcopy(state)
        if "x" in key:
            change_x(cell)
        if "y" in key:
            change_y(cell)
        cells[key] = cell
    return cells


def draft(src, key, focus, slot, before, after, hp):
    state = src[key]
    donor, = (c for c in src["cards"]["player"]["deck"] if c["id"] == after)
    original = state["player"]["deck"][slot]
    require(original["id"] == before and all(original[k] == donor[k] for k in ("cost", "type", "upgrades")),
            "Unmatched deck intervention")
    require(sum(c["id"] == before for c in state["player"]["deck"]) > 1, "Removing a unique card")

    def change_card(s):
        s["player"]["deck"][slot] = deepcopy(donor)

    def change_hp(s):
        p = s["player"]
        require(0 < hp <= p["max_hp"] - p["schema12_enemy_hp_loss"], "Inconsistent HP")
        p["hp"] = hp
        p["schema12_end_combat_hp"] = hp / p["max_hp"]

    return Case(key, (f"{before} -> {after}", f"HP {state['player']['hp']} -> {hp}"),
                focus, "skip", grid(state, change_card, change_hp))


def approach(src):
    base = src["approach"]
    donor = src["potions"]["player"]["potions"][0]
    old = base["player"]["potions"][0]
    require(old["index"] == donor["index"] == 0 and not old["can_use"] and not donor["can_use"],
            "Different potion binding or usability")
    boss = src["boss"]["context"]
    require(base["context"]["boss"] == boss["boss"], "Different first boss")

    def potion(s):
        s["player"]["potions"][0] = deepcopy(donor)

    def second(s):
        s["context"]["second_boss_id"] = boss["second_boss_id"]

    return Case("approach", (f"{old['id']} -> {donor['id']}",
                             f"{base['context']['second_boss_id']} -> {boss['second_boss_id']}"),
                "11,4:Shop", "11,2:Elite", grid(base, potion, second))


def nodes(state):
    return {(node["row"], node["col"]): node for row in state["map_rows"] for node in row}


def fights(state):
    """Minimum visible Monster count along paths reaching a first elite, by choice."""
    graph = nodes(state)

    @lru_cache(None)
    def visit(row, col):
        point = graph.get((row, col))
        if not point:
            return None
        if point["type"] == "Elite":
            return 0
        costs = [visit(c["row"], c["col"]) for c in point.get("children", ())]
        best = min((n for n in costs if n is not None), default=None)
        return None if best is None else best + int(point["type"] == "Monster")

    return [visit(c["row"], c["col"]) for c in state["choices"]]


def route(state):
    other = deepcopy(state)
    graph = nodes(other)
    a, b = graph[7, 5], graph[11, 6]
    require((a["type"], b["type"]) == ("Unknown", "Monster"), "Different future rooms")
    a["type"], b["type"] = b["type"], a["type"]
    costs = fights(state), fights(other)
    require(costs == ([0, 2], [1, 2]), f"Unexpected first elite costs: {costs}")
    return Case("route", ("Monster rooms before first elite [0,2] -> [1,2]",),
                "5,6:Unknown", "5,5:Monster", dict(base=state, x=other), collision=True)


def cases(src):
    return (
        draft(src, "finisher", "CARD.FINISHER", 5, "CARD.DEFEND_SILENT", "CARD.CLOAK_AND_DAGGER", 14),
        draft(src, "reflex", "CARD.REFLEX", 0, "CARD.STRIKE_SILENT", "CARD.DAGGER_THROW", 32),
        approach(src),
        route(src["map"]),
    )


@lru_cache(None)
def legal_actions():
    # The archived bridge is Python. Importing rollout would read a runtime DLL.
    from sts2rl import native
    from sts2rl.combat_search_v2 import _feature_kernels
    for module, name in ((native, "native.py"), (_feature_kernels, "combat_search_v2/_feature_kernels.py")):
        require(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == HELPERS[name],
                f"Expected the certified helper {name}")
    return native.legal_actions


def bindings(state):
    phase, player = state["decision"], state["player"]
    require(phase in ("map_select", "card_reward") and not state.get("reward_alternatives")
            and not state.get("in_combat"), "Unsupported decision")
    require(len(player["deck"]) == player["deck_size"] and 0 < player["hp"] <= player["max_hp"],
            "Invalid player data")
    if phase == "card_reward":
        require([c["index"] for c in state["cards"]] == list(range(len(state["cards"]))),
                "Broken reward indices")
    else:
        graph = nodes(state)
        for c in state["choices"]:
            require(graph[c["row"], c["col"]]["type"] == c["type"], "Broken map choice")
    actions = legal_actions()(state)
    keys = []
    for action in actions:
        if action.kind == "select_card_reward":
            key = state["cards"][action.args["card_index"]]["id"]
        elif action.kind == "select_map_node":
            r, c = action.args["row"], action.args["col"]
            key = f"{r},{c}:{graph[r, c]['type']}"
        else:
            require(action.kind == "skip_card_reward", "Unexpected legal move")
            key = "skip"
        keys.append(key)
    require(len(set(keys)) == len(keys) >= 2, "Ambiguous or forced menu")
    return keys, actions


def encode(state, *, rotate=False):
    import numeric
    from policy_options import ACTIVE
    from schema13_features import CommandHistory, ID_VERSION, MODEL_IDS, ROLE_IDS, decoded_rows

    require(numeric.SCHEMA == 13 and ID_VERSION == 3 and ACTIVE == {"commit_smith": True},
            "Use Schema 13, v0.114 vocabulary and only PUBLIC_COMMIT_SMITH=1")
    if rotate:
        cards = state["cards"]
        state = dict(state, cards=[dict(card, index=i) for i, card in enumerate(cards[1:] + cards[:1])])
    keys, actions = bindings(state)
    public = dict(state, observed_history=CommandHistory(state["observed_history"]))
    row = numeric.encode(public, actions, include_teacher=False, schema=13)[:3]
    domain, groups, _, board, refs, docs, _ = next(decoded_rows([row]))
    require(not domain and len(docs) == len(keys), "Expected a complete macro row")
    for key, action, (card, target), doc in zip(keys, actions, refs, docs, strict=True):
        require(target == -1 and doc["ids"][0, 0] == ROLE_IDS["action/" + action.kind], "Wrong action role")
        if action.kind == "select_card_reward":
            require(0 <= card < len(groups), "Missing card link")
            token = board["ids"][int(groups[:card].sum())]
            require(tuple(token) == (ROLE_IDS["selectable"], MODEL_IDS[key])
                    and doc["ids"][0, 1] == MODEL_IDS[key], "Wrong bound card")
        else:
            require(card == -1, "Unexpected card link")
    return keys, actions, row
