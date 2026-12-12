"""Compare policies on the same saved decisions, aligning expanded rest menus."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys

from policy_pilot import ALL_ARMS, ART, MAIN, SUPPLEMENT, digest, environment, read, write


def decisions():
    from check_policy_options import frozen
    from audit_schema13 import archive_actions
    from schema13_features import CommandHistory

    for i, (s, actions) in enumerate(frozen()):
        if s["decision"] in ("combat_play", "rest_site", "event_choice", "card_select"):
            s["observed_history"] = CommandHistory(s["observed_history"].export())
            yield f"v16916/{i}", s, actions
    for version in (16265, 16421, 16698, 16916):
        for i, item in enumerate(read(MAIN.parent / f"ema-eval/v{version}/macro-states.json")):
            s = item["state"]
            s["observed_history"] = CommandHistory(s["observed_history"])
            yield f"macro{version}/{i}", s, archive_actions(s)


def menu_key(phase, state, action):
    if phase == "rest_site" and action.kind == "choose_option":
        return state["options"][action.args["option_index"]]["option_id"]
    return action.kind + "/" + json.dumps(action.args, sort_keys=True)


def score(folder, name, post):
    from audit_schema13 import encode
    from check_policy_options import layout
    from map_context import augment
    from policy_options import ACTIVE
    from ppo_actor import distribution, evaluation_weights
    from potion_choices import extend_actions
    from rollout import direct_rest_menu, native
    from schema13_model import infer

    checkpoint = folder / "initial.npz"
    if not post and digest(checkpoint) != read(folder / "manifest.json")["files"]["initial.npz"]:
        raise ValueError("Unexpected initial weights")
    if post:
        checkpoint = folder / name / f"v{read(folder / 'manifest.json')['generations']:03d}.npz"
        if digest(checkpoint) != read(folder / name / "panel.json")["checkpoint"]:
            raise ValueError("Unexpected endpoint")
    weights = evaluation_weights(checkpoint, "raw")
    rows = {}
    for key, state, actions in decisions():
        phase = state["decision"]
        if len(actions) < 2 or (name == "potions" and key.startswith("macro")
                                and sum(a.kind != "use_potion" for a in actions) < 2):
            continue
        if name != "control" and phase not in PHASES[name]:
            continue
        if "potion_choices" in ACTIVE and phase in ("event_choice", "rest_site"):
            # archive_actions already constructs the expanded menu on macro samples.
            extend_actions(state, actions, "audit", native)
        direct = "direct_smith" in ACTIVE and phase == "rest_site"
        if direct:
            actions = direct_rest_menu(state, actions)
        row = encode(state, actions)
        if direct:
            row[2].fill(0)
        if "map_context" in ACTIVE and phase == "map_select":
            row = augment(row, state, actions, layout(state))
        probs = distribution(infer(weights, [row])[0, :len(actions)])
        mass = Counter()
        for a, p in zip(actions, probs, strict=True):
            mass[menu_key(phase, state, a)] += float(p)
        rows[key] = dict(phase=phase, mass=mass)
    write(folder / name / ("post.json" if post else "pre.json"), rows)


POTION_PHASES = {"event_choice", "rest_site", "card_reward", "map_select"}
PHASES = dict(map={"map_select"}, routes={"map_select"}, hand={"combat_play"}, turn={"combat_play"},
              cards={"card_reward"}, position={"combat_play", "map_select", "card_reward", "event_choice",
                                               "shop", "card_select", "rest_site"},
              kind={"combat_play"}, potions_control=POTION_PHASES, potions=POTION_PHASES,
              camp={"rest_site"}, deck={"event_choice"}, fraction={"combat_play"}, commit={"rest_site"})


def compare(control, candidate, allow_new=False):
    import numpy as np

    grouped = defaultdict(list)
    for key, row in candidate.items():
        base = control[key]
        a, b = base["mass"], row["mass"]
        if (row["phase"] != base["phase"] or not set(a) <= set(b)
                or (not allow_new and set(a) != set(b)) or
                any(not np.isclose(sum(p.values()), 1.) or min(p.values()) < 0 for p in (a, b))):
            raise ValueError(f"Different or invalid menus at {key}")
        grouped[row["phase"]].append((a, b))
    result = {}
    for phase, pairs in grouped.items():
        tv = [sum(abs(a.get(k, 0.) - b[k]) for k in b) / 2 for a, b in pairs]
        changes = sum(max(a, key=a.get) != max(b, key=b.get) for a, b in pairs)

        def mass(field, prefix):
            return float(np.mean([sum(v for k, v in p[field].items() if k.startswith(prefix)) for p in pairs]))

        result[phase] = dict(menus=len(tv), changed=changes, mean_tv=float(np.mean(tv)),
                             expanded=sum(len(b) > len(a) for a, b, *_ in pairs),
                             mean_probability={k: [mass(i, k) for i in (0, 1)] for k in
                                               ("end_turn/", "use_potion/", "HEAL", "SMITH")
                                               if any(k0.startswith(k) for _, b, *_ in pairs for k0 in b)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score", choices=ALL_ARMS)
    parser.add_argument("--post", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_relative_to(ART / "schema13-pilots"):
        parser.error("Choose a policy pilot directory")
    if args.score:
        return score(folder, args.score, args.post)
    cfg = read(folder / "manifest.json")
    label = "post" if args.post else "pre"
    report = {}
    for name in cfg.get("panel_arms", ("control", *PHASES)):
        if args.post and not (folder / name / "panel.json").exists():
            if name in SUPPLEMENT:
                continue
            raise RuntimeError(f"No completed panel in {name}")
        dest = folder / name / f"{label}.json"
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            subprocess.run([sys.executable, "-B", __file__, str(folder), "--score", name,
                            *(["--post"] if args.post else [])], check=True, env=environment(name, cfg))
        if name in ("control", "potions_control"):
            continue
        baseline = "potions_control" if name == "potions" else "control"
        report[name] = compare(read(folder / baseline / dest.name), read(dest), name == "potions")
        print(name, [(k, v["changed"], v["menus"]) for k, v in report[name].items()], flush=True)
    write(folder / f"shift-{label}.json", report)


if __name__ == "__main__":
    main()
