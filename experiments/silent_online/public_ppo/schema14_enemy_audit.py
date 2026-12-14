"""Offline enemy coverage audit. No host launches, Torch, GPU or training reads."""
import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import pickle
import re
from types import SimpleNamespace

from schema14_actions import encode_actions
from schema14_env import legal_actions, _RUNTIME, _HOST_SHA, _DLL
from schema14_public import encode_public, _enemy
from schema14_vocab import build_public_vocab, public_vocab_manifest


ART = _RUNTIME.parent
SRC = ART / "v114-parity-inspect"
CACHE_SHA = "4ce75d76506f3503e1122f0f4b22b5b11a97729f4b389375b7015af017a5a910"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sources(folder):
    files = sorted((SRC / ("MegaCrit.Sts2.Core." + folder)).glob("*.cs"))
    require(files, folder)
    return {f.stem: f.read_text(encoding="utf-8-sig") for f in files}


def index(vocab, family):
    result = {}
    for key in vocab:
        if key.startswith('["str", "id", "' + family + '.'):
            name = json.loads(key)[2]
            short = name.split(".")[1].replace("_", "").lower()
            require(short not in result, name)
            result[short] = name
    return result


def check_terms(rows, vocab):
    for row in rows:
        for key, x in row.items():
            terms = (["str", key, x],) if isinstance(x, str) else (["present", key], ["number", key])
            for term in terms:
                require(json.dumps(term) in vocab, term)


def paired_menu(identity, intents=(), powers=()):
    # Same species, different slots. One active, one disabled by revival.
    enemy = dict(id=identity, hp=40, max_hp=50, block=3, intents=intents, powers=powers)
    return dict(decision="combat_play", player=dict(hp=44, potions=[
        dict(id="POTION.FIRE_POTION", target_type="AnyEnemy", can_use=True, index=0)]),
        hand=[dict(id="CARD.NEUTRALIZE", target_type="AnyEnemy", can_play=True, index=0)],
        enemies=[dict(enemy, index=0), dict(enemy, hp=0, index=-2, is_reviving=True),
                 dict(enemy, index=1, hp=12)])


def check_menu(state, commands, vocab):
    public = encode_public(state)
    menu = encode_actions(state, commands, public)
    check_terms(public["records"] + menu["records"], vocab)
    for action, (_, target) in zip(commands, menu["refs"], strict=True):
        if "target_index" in action.args:
            require(target == public["refs"]["enemy", action.args["target_index"]], action)
    return public


def inventory(vocab):
    monsters = sources("Models.Monsters")
    encounters = sources("Models.Encounters")
    powers = sources("Models.Powers")
    intent_src = sources("MonsterMoves.Intents")
    monster_ids = index(vocab, "MONSTER")
    power_ids = index(vocab, "POWER")
    locations = defaultdict(list)
    for name, code in encounters.items():
        rooms = set(re.findall(r"RoomType\.(\w+)", code))
        for ref in set(re.findall(r'Monster<([\w.]+)>', code)):
            locations[ref.split(".")[-1]].append("/".join(sorted(rooms)) + ":" + name)
    require(not locations.keys() - monsters.keys(), sorted(locations.keys() - monsters.keys()))
    enum = re.findall(r"^\s*(\w+),?\s*$", intent_src["IntentType"].split("{", 1)[1], re.M)
    gaps = []
    require(len(enum) == 15, enum)
    for kind in enum:
        try:
            check_terms([_enemy(dict(id=monster_ids["testsubject"], intents=[dict(type=kind)]))], vocab)
        except ValueError:
            gaps.append(kind)
    report = {}
    for name, code in monsters.items():
        if "abstract class " + name in code:
            continue
        parent = re.search(r"class " + name + r" : (\w+)", code)[1]
        code += monsters.get(parent, "")
        identity = monster_ids[name.lower()]
        refs = sorted(set(re.findall(r"\b(\w+Power)\b", code)) & powers.keys())
        constructors = sorted(set(re.findall(r"new (\w+Intent)\(", code)))
        state = paired_menu(identity)
        commands = legal_actions(state)
        require([(a.kind, a.args.get("target_index")) for a in commands] ==
                [(kind, t) for kind in ("play_card", "use_potion") for t in (0, 1)] +
                [("end_turn", None)], name)
        check_menu(state, commands, vocab)
        unresolved = []
        for power in refs:
            pid = power_ids.get(power.lower())
            if not pid:
                unresolved.append(power)
                continue
            check_terms([_enemy(dict(id=identity, powers=[dict(id=pid, amount=1, display_amount=1)]))], vocab)
        hooks = [p for p in refs if "ShouldCreatureBeRemovedFromCombatAfterDeath" in powers[p]]
        review = []
        if "IllusionPower" in hooks:
            review.append("reviving_body_omitted")
        if "ReattachPower" in hooks or "AdaptablePower" in hooks:
            review.append("host_revival_rule")
        if "HpDisplay." in code:
            review.append("hp_display_override")
        if "HiddenIntent" in constructors and "Hidden" in gaps:
            review.append("hidden_intent_outside_vocabulary")
        if not locations.get(name):
            review.append("no_direct_encounter_reference")
        report[identity] = dict(source=name, encounters=sorted(locations.get(name, [])),
            intent_constructors=constructors, power_references=refs, unresolved_power_ids=unresolved,
            death_hooks=hooks, review=review,
            display_overrides="HpDisplay." in code,
            distinct_attack_states=len(set(re.findall(r'new MoveState\("([^"]+)"[^\n]*?new (?:SingleAttack|MultiAttack|DeathBlow)Intent', code))))
    return report, gaps, sorted(set(monster_ids.values()) - report.keys())


class Archive(pickle.Unpickler):
    def find_class(self, module, name):
        return {("sts2rl.native", "Action"): SimpleNamespace, ("collections", "deque"): deque,
                ("schema12_features", "CommandHistory"): SimpleNamespace}[module, name]


def command(a):
    return a.kind, tuple(sorted(a.args.items()))


def replay(vocab, report):
    counts = Counter()
    seen = Counter()
    with (ART / "pimc-tuning-v16916/inputs.pkl").open("rb") as stream:
        require(sha256(stream.read()).hexdigest() == CACHE_SHA, "unknown archive")
        stream.seek(0)
        for _ in range(500):
            (state, actions), _ = Archive(stream).load()
            if state["decision"] != "combat_play":
                continue
            state["observed_history"] = [(k, v) for k, v, _ in state["observed_history"]._commands]
            require(list(map(command, legal_actions(state))) == list(map(command, actions)), "menu mismatch")
            check_menu(state, actions, vocab)
            counts["combat_menus"] += 1
            counts["commands"] += len(actions)
            counts["multi_enemy"] += len(state["enemies"]) > 1
            counts["targeted"] += sum("target_index" in a.args for a in actions)
            counts["potential_discard"] += any(p.get("can_discard", True) for p in state["player"]["potions"])
            for enemy in state["enemies"]:
                seen[enemy["id"]] += 1
        require(not stream.read(1), "unexpected extra frames")
    for identity, n in seen.items():
        report[identity]["archived_observations"] = n
    counts["archived_species"] = len(seen)
    forms = set()
    for path in sorted((ART / "test-subject-check-v26805").glob("block*.json")):
        for trace in json.loads(path.read_bytes()).values():
            counts["subject_visits"] += 1
            for sample in trace:
                e = sample["enemy"]
                x = encode_public(dict(decision="combat_play", player={"hp":sample["hp"]}, enemies=[e]))
                row, = [r for r in x["records"] if r["role"] == "enemy"]
                check_terms([row], vocab)
                require(row["max_hp"] == e["max_hp"] and row["id"] == e["id"] and
                        (("enemy", e["index"]) in x["refs"]) == e["targetable"], "subject mismatch")
                forms.add(e["max_hp"])
                counts["subject_rows"] += 1
                counts["subject_reviving"] += e["is_reviving"]
    require(forms == {111, 212, 313} and counts["subject_visits"] == 55, "partial trace set")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require(sha256((_RUNTIME / _DLL).read_bytes()).hexdigest() == _HOST_SHA, "different host")
    vocab = build_public_vocab()
    report, gaps, extra = inventory(vocab)
    counts = replay(vocab, report)
    result = dict(host_sha256=_HOST_SHA, vocab_sha256=public_vocab_manifest()["vocab_sha256"],
                  archive_sha256=CACHE_SHA, counts=counts, missing_intent_types=gaps,
                  registry_only=extra, monsters=report)
    print(len(report), counts, gaps)
    print({k: r["unresolved_power_ids"] for k, r in report.items() if r["unresolved_power_ids"]})
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
