"""Collect pre-decision inputs and subsequent fight outcomes for a frozen EMA.

Run with py -3.14 pre_fight_probe.py CHECKPOINT OUTPUT --seeds 192.
One low-priority native actor plays complete seeded episodes without search. Only
direct Monster and Elite map choices get labels. A fight interrupted by the
decision limit supplies no label. Receipts are atomic and resumable by seed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOMS = {"Monster": "hallway_odds", "Elite": "elite_odds"}


def map_features(state, room):
    player, ctx = state["player"], state["context"]
    features = {"hp": player["hp"] / 80, "max_hp": player["max_hp"] / 80,
                "gold": player["gold"] / 300, "floor": ctx["floor"] / 17,
                "act:" + str(ctx["act"]): 1, "biome:" + ctx["act_name"]: 1, "room:" + room: 1}
    for key in ("deck", "relics", "potions"):
        for item in player[key]:
            ident = item["id"]
            if key == "deck":
                ident += "+" * int(item.get("upgrades", 0))
            features[ident] = features.get(ident, 0) + 1
    return features


def current_encounter(state, biome, room):
    from public_odds import WIKI, PATCH
    board = state.get("combat_state") or state
    for part in (board, state, board.get("context", {}), state["context"]):
        if ident := part.get("encounter_id"):
            return ident.removeprefix("ENCOUNTER.")
    monsters = {e["id"].removeprefix("MONSTER.") for e in board.get("enemies", [])}
    act = {**WIKI["acts"][biome], **PATCH["acts"].get(biome, {})}
    pool = act["elite_encounters"] if room == "Elite" else act["weak_encounters"] + act["regular_encounters"]
    matches = {i for i in pool if monsters and monsters <= set(WIKI["encounters"][i]["monsters"])}
    return matches.pop() if len(matches) == 1 else None


class Probe:
    def __init__(self):
        self.result = []
        self.pending = None
        self.skips = Counter()

    def enter(self, game):
        self.game = game
        return game.phase == "map_select" or self.pending is not None

    def action(self, action):
        if self.game.phase != "map_select":
            return
        state = self.game._state
        node = next(n for n in state["choices"] if all(n[k] == action.args[k] for k in ("row", "col")))
        room = node["type"]
        if room in ROOMS:
            odds = self.game.macro.odds.inputs(state, schema=12).get(ROOMS[room])
            self.pending = dict(features=map_features(state, room), room=room, odds=odds,
                                biome=state["context"]["act_name"], encounter=None)

    def after(self, game):
        from ppo_actor import combat_active
        row = self.pending
        if row is None:
            return
        if combat_active(game):
            if row["encounter"] is None:
                row["encounter"] = current_encounter(game._state, row["biome"], row["room"])
                if row["encounter"] is None:
                    self.skips["unidentified_at_entry"] += 1
                    self.pending = None
            return
        if row["encounter"]:
            dead = game.phase == "game_over" and not game._state.get("victory")
            self.result.append(dict(row, dead=dead, hp_out=0 if dead else game._state["player"]["hp"]))
        else:
            self.skips["no_immediate_fight"] += 1
        self.pending = None


def collect(checkpoint, directory, seeds):
    import pimc_v2 as runner
    with checkpoint.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    identity = directory / "checkpoint.json"
    if identity.exists() and json.loads(identity.read_bytes())["sha256"] != fingerprint:
        raise ValueError("Choose a separate output directory for each checkpoint")
    runner.write_result(identity, dict(sha256=fingerprint, source=str(checkpoint.resolve()), weights="ema"))
    runner.configure_runtime(checkpoint)
    with TemporaryDirectory(dir=directory) as work:
        worker = runner.Worker(checkpoint, runner.Budget(lanes=1, batch_size=1), Path(work), "below_normal")
        try:
            worker.game = worker.game_open()
            for index in range(seeds):
                dest = directory / f"seed-{index:05}.json"
                if dest.exists():
                    continue
                probe = Probe()
                receipt, *_ = worker.episode(index, fight_probe=probe)
                if probe.pending:
                    probe.skips["incomplete"] += 1
                runner.write_result(dest, dict(seed=receipt["seed"], status=receipt["status"],
                                               rows=probe.result, skips=probe.skips))
        finally:
            worker.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--seeds", type=int, default=192)
    args = cli.parse_args()
    collect(args.checkpoint, args.directory, args.seeds)
