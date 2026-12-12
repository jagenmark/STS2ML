"""Swap the policy independently at the two Act 3 bosses in a frozen CPU panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import draft_trial
from decision_panel import MAIN, choose, digest, read, ready, setup, validate, write


def variants(prefix):
    """Each child differs from its immediate parent at just one boss."""
    if prefix not in ("A", "B"):
        raise ValueError("Unknown prefix")
    a, b = prefix, "B" if prefix == "A" else "A"
    return ((a+a+a, None, 0), (a+b+a, a+a+a, 1),
            (a+a+b, a+a+a, 2), (a+b+b, a+b+a, 2))


def boss_number(ep, combat):
    """Use the actor's decision domain, including card prompts during a fight."""
    if not combat or ep.act != 3 or ep.floors[2] < 15:
        return 0
    if ep.floors[2] not in (15, 16):
        raise ValueError("Unexpected Act 3 floor")
    return ep.floors[2]-14


def input_sha(row):
    """Preserve both the action order and the actual prior seen by the actor."""
    h = sha256()
    for data in (row[0], *row[1], row[2]):
        blob = bytes(data)
        h.update(len(blob).to_bytes(8, "little"))
        h.update(blob)
    return h.hexdigest()


def entry(ep, game, row, prefix):
    from ppo_actor import encounter_identity

    state = game._state
    player = state.get("player") or (state.get("combat_state") or {})["player"]
    deck = player.get("deck")
    return dict(step=ep.steps, prefix=prefix.hexdigest(), inputs=input_sha(row),
                rng=sha256(json.dumps(ep.rng.bit_generator.state, sort_keys=True).encode()).hexdigest(),
                enemy=encounter_identity(state), phase=game.phase,
                hp=player["hp"], max_hp=player["max_hp"],
                potions=[p["id"] for p in player.get("potions") or ()],
                relics=[r["id"] for r in player.get("relics") or ()],
                deck=None if deck is None else [[c["id"], c.get("upgrades", 0)] for c in deck])


class Trace:
    def __init__(self):
        self.prefix = sha256()
        self.openings = {}
        self.actions = [0, 0, 0]
        self.multi = [0, 0, 0]
        self.substituted = [0, 0, 0]
        self.top_changed = [0, 0, 0]

    def select(self, ep, game, p, combat, mode, alternate):
        boss = boss_number(ep, combat)
        if boss:
            if game.progress()[2] not in ("Boss", None):
                raise ValueError("Act 3 boss selector entered a different room")
            if str(boss) not in self.openings:
                self.openings[str(boss)] = entry(ep, game, game.current_row(), self.prefix)
        probs = p
        if mode[boss] != mode[0]:
            probs = alternate(game.current_row())
            if len(probs) != len(p):
                raise ValueError("Policy changed the legal actions")
            self.substituted[boss] += 1
            self.top_changed[boss] += int(probs.argmax() != p.argmax())
        choice = choose(probs, 1., ep.rng)
        self.actions[boss] += 1
        self.multi[boss] += int(len(p) > 1)
        # One draw per decision even on forced moves. Hash all actual menu
        # indices and choices before crossing the next intervention boundary.
        action = game._pending[1][choice]
        command = json.dumps([game.phase, len(p), choice, action.kind, action.args],
                             separators=(",", ":"), sort_keys=True).encode()
        self.prefix.update(len(command).to_bytes(4, "little"))
        self.prefix.update(command)
        return choice

    def summary(self):
        return dict(openings=self.openings, actions=self.actions, multi=self.multi,
                    substituted=self.substituted, top_changed=self.top_changed, path=self.prefix.hexdigest())


def menu_comparison(ep, game, p, choice, prefix, alternate):
    """Score the identical input after choosing. Never draw from the other model."""
    if game.phase not in ("rest_site", "card_reward") or len(p) < 2:
        return None
    actions = game._pending[1]
    if game.phase == "rest_site":
        ids = [game._state["options"][a.args["option_index"]]["option_id"]
               if a.kind == "choose_option" else None for a in actions]
        if "HEAL" not in ids or "SMITH" not in ids:
            return None
        wanted = ("HEAL", "SMITH")
    else:
        ids = [a.kind for a in actions]
        if "skip_card_reward" not in ids:
            return None
        wanted = ("skip_card_reward",)
    if any(ids.count(name) != 1 for name in wanted):
        raise ValueError("Repeated comparison option")
    q = alternate(game.current_row())
    if len(p) != len(q) or len(p) != len(ids) or not abs(float(q.sum())-1.) <= 1e-6:
        raise ValueError("Changed menu or unnormalized comparison")
    a, b = (p, q) if prefix == "A" else (q, p)
    player = game._state["player"]
    return dict(act=ep.act, hp=player["hp"], max_hp=player["max_hp"], selected=ids[choice],
                scores={name: [float(a[ids.index(name)]), float(b[ids.index(name)])] for name in wanted},
                changed=bool(a.argmax() != b.argmax()), max_gap=float(abs(a-b).max()))


def play(actor, ids, mode, model, alternate, *, compare_menus=False):
    from ppo_actor import combat_active

    traces = {}
    menus = {}

    def select(ep, game, p):
        if ep.seed not in traces:
            traces[ep.seed] = Trace()
        choice = traces[ep.seed].select(ep, game, p, combat_active(game), mode, alternate)
        if compare_menus:
            log = menus.setdefault(ep.seed, [])
            observation = menu_comparison(ep, game, p, choice, mode[0], alternate)
            if observation is not None:
                log.append(observation)
        return choice

    receipts = actor.evaluate(model, seed_indices=ids, select_action=select)
    rows = {e["seed"]: dict(e, **traces[e["seed"]].summary()) for e in receipts}
    if len(rows) != len(receipts) or len(rows) != len(ids):
        raise ValueError("Incomplete playthroughs")
    if compare_menus:
        for key in rows:
            rows[key]["menus"] = menus[key]
    return rows


def seed(index):
    return f"TIME1129_EVAL_{index:07d}"


def check_row(row, mode, i):
    validate([row], dict(first=i, seeds=1))
    moves, multi, sub, changed = (row[k] for k in ("actions", "multi", "substituted", "top_changed"))
    if (sum(moves) != row["steps"] or len(moves) != 3 or
            set(row["openings"]) != {str(j) for j in (1, 2) if moves[j]}):
        raise ValueError("Missing or repeated play")
    for j, (n, m, u, c) in enumerate(zip(moves, multi, sub, changed, strict=True)):
        if not (0 <= c <= m <= n and c <= u and u == (n if mode[j] != mode[0] else 0)):
            raise ValueError("Bad policy coverage")
        if j and n:
            info = row["openings"][str(j)]
            if (not 0 <= info["step"] < row["steps"] or not 0 <= info["hp"] <= info["max_hp"]
                    or not info["enemy"] or not all(len(info[k]) == 64 for k in ("inputs", "prefix", "rng"))):
                raise ValueError("Invalid boss observation")


def restore(mode, parent, boss, ids, original, played):
    """Omit a rerun only when that model would make zero decisions."""
    active = [i for i in ids if not parent or str(boss) in original[seed(i)]["openings"]]
    if set(played) != {seed(i) for i in active}:
        raise ValueError("Missing or redundant boss replay")
    result = {}
    for i in ids:
        name = seed(i)
        if name in played:
            row = played[name]
            if parent:
                ref = original[name]["openings"][str(boss)]
                if row["openings"].get(str(boss)) != ref:
                    raise ValueError(f"Different entry state before {mode} at {name}")
        else:
            row = original[name]
        check_row(row, mode, i)
        result[name] = row
    return result


def paused_at(version, main=MAIN):
    if version is None:
        return True
    marker = main.parent / "STOP"
    if not marker.is_file() or "Manual pause requested" not in marker.read_text(encoding="utf-8-sig"):
        return False
    with (main.parent / "segments.jsonl").open("rb") as f:
        f.seek(max(0, f.seek(0, 2)-8192))
        tail = f.read().strip().split(b"\n")
    try:
        log = json.loads(tail[-1])
    except ValueError:
        return False
    return (log.get("event") == "end" and log.get("reason") == "user" and log.get("returncode") == 0
            and log.get("emergency") is False and log.get("end_generation") == version)


def run(args):
    folder = args.folder.resolve()
    if (folder.is_relative_to(MAIN.parent) or args.first < 0 or args.seeds < 1 or args.block < 1
            or not args.min_gib >= 5 or not paused_at(args.paused_at)):
        raise ValueError("Expected private outputs, valid resources and the requested pause")
    args.modes = ["sample"]
    cfg = setup(args)
    from ppo_actor import evaluation_weights
    from ppo_timed import TimedActor

    cfg["swap"] = dict(phase="act3_bosses", donor=str(args.donor.resolve()), sha256=digest(args.donor))
    if args.compare_menus:
        cfg["paired_menus"] = ["rest_site", "card_reward"]
    cfg["source"].update({"boss_switch.py": digest(Path(__file__)), "draft_trial.py": digest(Path(draft_trial.__file__))})
    cfg["action_selection"] = {m: [1., 1.] for a in "AB" for m, _, _ in variants(a)}
    if cfg["policy_options"] != dict(commit_smith=True):
        raise ValueError("Expected the committed campfire rule alone")
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "manifest.json"
    if file.exists():
        if read(file) != cfg:
            raise ValueError("Trial conditions changed")
    elif any(folder.iterdir()):
        raise ValueError("Use a fresh trial directory")
    else:
        write(file, cfg)
    identity = digest(file)
    models = {k: evaluation_weights(p, args.weights) for k, p in zip("AB", (args.checkpoint, args.donor))}
    if digest(args.checkpoint) != cfg["checkpoint_sha256"] or digest(args.donor) != cfg["swap"]["sha256"]:
        raise ValueError("Checkpoint changed during load")

    def available():
        return (ready(folder, args.min_gib) and not (folder.parent / "STOP").exists()
                and paused_at(args.paused_at))

    if not available():
        return
    with (tempfile.TemporaryDirectory() as work, closing(TimedActor(0, work, folder)) as actor,
          ThreadPoolExecutor(max_workers=1) as pool):
        actor.panel = []
        actor.games[:] = [draft_trial.MenuView(game) for game in actor.games]
        stop = args.first + args.seeds
        for first in range(args.first, stop, args.block):
            ids = list(range(first, min(first + args.block, stop)))
            for prefix in ("AB" if (first // args.block) % 2 == 0 else "BA"):
                base = models[prefix]
                other = models["B" if prefix == "A" else "A"]

                def alternate(row, weights=other):
                    return pool.submit(draft_trial.scores, weights, row).result()

                arms = {}
                for mode, parent, boss in variants(prefix):
                    path = folder / f"{mode}-{first:07d}.json"
                    original = arms.get(parent)
                    if path.exists():
                        block = read(path)
                        if (block["manifest"], block["mode"]) != (identity, mode):
                            raise ValueError("Block mismatch")
                        played = block["played"]
                    else:
                        if not available():
                            return
                        active = [i for i in ids if not parent or str(boss) in original[seed(i)]["openings"]]
                        played = play(actor, active, mode, base, alternate,
                                      compare_menus=args.compare_menus and parent is None) if active else {}
                    arms[mode] = restore(mode, parent, boss, ids, original, played)
                    if not path.exists():
                        write(path, dict(manifest=identity, mode=mode, played=played))
                        print(mode, first, len(played), sum(row["win"] for row in played.values()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("donor", type=Path)
    cli.add_argument("--weights", choices=("raw", "ema"), default="ema")
    cli.add_argument("--lanes", type=int, choices=(2, 3, 4), default=2)
    cli.add_argument("--first", type=int, default=130000)
    cli.add_argument("--seeds", type=int, default=128)
    cli.add_argument("--block", type=int, default=16)
    cli.add_argument("--min-gib", type=float, default=5.5)
    cli.add_argument("--paused-at", type=int)
    cli.add_argument("--compare-menus", action="store_true", help="Score both policies on identical endpoint offers")
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--dll", type=Path, required=True)
    run(cli.parse_args())
