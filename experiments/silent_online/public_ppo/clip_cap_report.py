"""Observer for frozen REG-04 replays and a reader for their private traces."""
import json
from collections import Counter


def observe(ep, game, probabilities, chosen, identity):
    """Call after sampling, before stepping. Never read or advance the RNG."""
    state = game._state
    board = state.get("combat_state") or state
    cards = {c["index"]: c["id"] for c in board.get("hand") or []}

    def label(action):
        if action.kind == "play_card":
            return cards.get(action.args["card_index"], action.kind)
        return action.kind

    labels = [label(action) for action in game._pending[1]]
    if len(labels) != len(probabilities):
        raise ValueError("Incomplete menu")
    snapshot = {}
    if ep.steps % 100 == 0 or ep.steps == 2999:
        snapshot = dict(player_powers=board.get("player_powers"),
                        monster_powers=[x.get("powers") for x in board.get("enemies") or []],
                        hand=board.get("hand"))
    return dict(step=ep.steps, floor=sum(ep.floors), phase=game.phase, enemy=identity(state),
                energy=board.get("energy"), **snapshot,
                monsters=[(x.get("id"), x.get("hp"), x.get("block"))
                          for x in board.get("enemies") or []],
                hp=state["player"]["hp"], turn=board.get("round"), picked=labels[chosen],
                menu=list(zip(labels, map(float, probabilities))))


def summarize(trace):
    """Describe the final elite floor and last 200 sampled decisions before the cap."""
    floor = trace[-1]["floor"]
    rows = [r for r in trace if r["floor"] == floor]
    steps = [r["step"] for r in rows]
    if steps != sorted(set(steps)) or steps[-1] != 2999:
        raise ValueError("Incomplete or unordered replay")
    tail = rows[-200:]
    hp = [tuple(x[1] for x in r["monsters"]) for r in tail]
    offers = Counter()
    for r in tail:
        offers.update(set(name for name, _ in r["menu"]))
    return dict(floor=floor, first_step=steps[0], decisions=len(rows),
                encounters=sorted(set(r["enemy"] for r in rows if r["enemy"])),
                tail=len(tail), tail_actions=Counter(r["picked"] for r in tail),
                tail_offers=offers, tail_enemy_hp_changes=sum(a != b for a, b in zip(hp, hp[1:])),
                tail_player_hp_range=[min(r["hp"] for r in tail), max(r["hp"] for r in tail)],
                final_monsters=rows[-1]["monsters"], final_menu=rows[-1]["menu"])


def caps(base, panels):
    from policy_pilot import digest
    from clip_strength import BLOCK, FIRST, GROUP
    cases = []
    for arm, panel in panels.items():
        for seed in panel["cap_seeds"]:
            index = int(seed.removeprefix("TIME1129_EVAL_"))
            group = FIRST + (index-FIRST)//GROUP*GROUP
            first = FIRST + (index-FIRST)//BLOCK*BLOCK
            folder = "start-eval" if arm == "start" else "eval"
            receipt = base / folder / f"{arm}-{group}" / f"sample-{first}.json"
            path = base / "cap-replay" / f"{arm}-{index}.json"
            data = json.loads(path.read_bytes())
            if (data["seed"], data["arm"], data["source"]) != (index, arm, digest(receipt)):
                raise ValueError("Wrong replay source")
            if data["rows"] != json.loads(receipt.read_bytes())["rows"]:
                raise ValueError("Replayed block differs from the original")
            target, = (r for r in data["rows"] if r["seed"] == seed)
            if (target["status"], target["steps"], target["floor"]) != (
                    "step_limit", 3000, data["trace"][-1]["floor"]):
                raise ValueError("Unexpected replay endpoint")
            cases.append(dict(seed=seed, arm=arm, receipt=data["source"], trace_sha=digest(path),
                              **summarize(data["trace"])))
    return cases
