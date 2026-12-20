"""Offline extraction of public, literal v0.114.0 rules. Never used during play."""

from collections import defaultdict
import json
from pathlib import Path
import re

HERE = Path(__file__).parent
ENGINE = HERE.parents[3] / "artifacts/v114-parity-inspect"
MODELS = "MegaCrit.Sts2.Core.Models."


def machine(source, tags):
    # Recognize simple assignments, including decompiler chains. A dynamic
    # edge or an unparsed branch weights the entire successor set as unknown.
    body = source.partition("GenerateMoveStateMachine()")[2].partition("\n\t}")[0]
    names, moves, edges, branches = {}, {}, {}, defaultdict(list)
    for line in body.splitlines():
        match = re.search(r'(\w+) = .*?new MoveState\("([^"]+)"', line)
        if not match:
            continue
        name, move = match.groups()
        if move not in tags or name in names or move in moves:
            return {}
        names[name] = move
        signature = []
        hits = 0
        for kind, args in re.findall(r"new (\w+)Intent\(([^)]*)\)", line):
            if kind in ("SingleAttack", "MultiAttack"):
                hits = 1
                if kind == "MultiAttack":
                    n = args.split(",")[-1].strip()
                    prop = re.search(rf"\b{re.escape(n)} => (\d+);", source)
                    hits = int(n) if n.isdigit() else int(prop[1]) if prop else None
                kind = "Attack"
            if kind == "Debuff" and "strong: true" in args:
                kind = "DebuffStrong"
            signature.append(kind)
        info = moves[move] = dict(intent=signature, hits=hits)
        attack = re.search(r"new (?:Single|Multi)AttackIntent\((\w+)[,)]", line)
        if attack and hits and signature.count("Attack") == 1:
            var = attack[1]
            expr = re.search(rf"\b{var} => ([^;]+);", source)
            value = expr[1] if expr else var
            pair = re.fullmatch(
                r"AscensionHelper.GetValueIfAscension\(AscensionLevel.\w+, (\d+), (\d+)\)", value
            )
            if pair or value.isdigit():
                info["base"] = sorted(
                    int(i) * hits for i in (pair.groups() if pair else [value, value])
                )
    if len(moves) != body.count("new MoveState("):
        return {}
    for line in body.splitlines():
        owners = re.findall(r"(\w+)\.FollowUpState = ", line)
        if owners:
            dest = line.rsplit(" = ", 1)[-1].rstrip(");")
            if dest.startswith("new "):
                dest = line.partition(" = ")[0].split()[-1]
            for owner in owners:
                if owner in edges:
                    return {}
                edges[owner] = dest
        branch = re.search(r"(\w+)\.AddBranch\((.*)\);", line)
        if branch:
            key, args = branch.groups()
            terms = args.split(", ")
            target = names.get(terms.pop(0))
            if terms and re.fullmatch(r"[1-9]\d*(?:\.\d+)?f", terms[-1]):
                terms.pop()
            cd = int(terms.pop(0)) if len(terms) == 2 and terms[0].isdigit() else 0
            limit = (
                {
                    "MoveRepeatType.CannotRepeat": 1,
                    "MoveRepeatType.CanRepeatForever": 0,
                    "MoveRepeatType.UseOnlyOnce": -1,
                }.get(terms[0], terms[0])
                if len(terms) == 1
                else None
            )
            if target and (isinstance(limit, int) or str(limit).isdigit()):
                branches[key].append([target, cd, int(limit)])
            else:
                branches[key].append(None)
    for owner, dest in edges.items():
        if owner not in names:
            continue
        if dest in names:
            moves[names[owner]]["next"] = [[names[dest], 0, 0]]
        elif branches[dest] and None not in branches[dest]:
            moves[names[owner]]["next"] = branches[dest]
    return moves


def extract():
    catalog = json.loads((HERE / "catalog.json").read_bytes())
    ids = {k.replace("_", "").lower(): k for k in catalog["models"]}
    pools, monsters, selectors = {}, {}, defaultdict(list)
    for file in sorted((ENGINE / (MODELS + "CardPools")).glob("*.cs")):
        pool = file.stem.removesuffix("CardPool").upper()
        body = (
            file.read_text(encoding="utf8").partition("GenerateAllCards()")[2].partition("\n\t}")[0]
        )
        for cls in re.findall(r"ModelDb.Card<(\w+)>", body):
            key = ids.get("card." + cls.lower())
            if key:
                if pools.setdefault(key, pool) != pool:
                    raise ValueError(key)
    for file in sorted((ENGINE / (MODELS + "Monsters")).glob("*.cs")):
        key = ids.get("monster." + file.stem.lower())
        rules = machine(file.read_text(encoding="utf8"), catalog["moves"])
        if key and rules:
            if key == "MONSTER.WATERFALL_GIANT":
                # ExplodeMove kills the owner before its nominal self-loop.
                rules["EXPLODE_MOVE"]["next"] = []
            monsters[key] = rules
    for file in sorted(ENGINE.glob("*/*.cs")):
        for entry in re.findall(r"CardSelectCmd\.(From\w+)\(", file.read_text(encoding="utf8")):
            selectors[entry].append(file.stem)
    return dict(pools=pools, monsters=monsters, selectors=selectors)


if __name__ == "__main__":
    (HERE / "rules.json").write_text(
        json.dumps(extract(), sort_keys=True, indent=1) + "\n", encoding="utf8"
    )
