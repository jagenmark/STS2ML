"""Freeze independent claims before timing. A present field is a claim even on a partial row."""

from collections import Counter, defaultdict
import gzip
import json
import hashlib

from schema14_env import Action, _canonical
from .trace import ART, transcript, guard, bundle
from .oracle import claims, execute_witness
from .projection import project
from .calc import Facts, values
from .calc_combat import CAP, coupled_search
from .manifest import VOCAB, RULES, execution_fingerprint
from .selection import PAIRS, normalize

CORPUS = "2ad6b434963d18ed59a4707646d1aa9a707ed3ad52a1c30c09fa7b08cff1a572"
ORACLE = "46022e851da9e2c5ad85e647318318d3dacf7e6c1ac1dfc8ba6e31dc4fdd8ed7"
MOVES = {v: k[5:] for k, v in VOCAB.items() if k.startswith("move:")}


# Applicable strata on the pinned corpus. Never infer requirements from
# the predictions or from the claims that happened to be scored.
INVENTORY = {
    "end_turn": {
        "decidable": "calc.hp_after calc.hp_loss calc.lethal calc.unblocked_damage calc.incoming_damage calc.incoming_hits",
        "hidden": "calc.incoming_damage calc.incoming_hits",
    },
    "action": {
        "decidable": "calc.energy_now calc.block_gained calc.aoe_kills_count calc.damage",
        "hidden": "calc.block_gained",
    },
    "hand": {
        "decidable": "calc.hand_max_block calc.hand_max_kills calc.hand_can_kill_all",
        "coupled": "calc.hand_max_block calc.hand_max_kills calc.hand_can_kill_all",
        "hidden": "calc.hand_max_block",
    },
    "forecast": {"decidable": "set certain base", "hidden": "certain"},
    "macro": {
        "decidable": "deck.size selection.hand_delta selection.deck_delta",
        "hidden": "replacement_identity",
    },
}
REQUIRED = frozenset(
    f"{group}{suffix}:{stratum}"
    for group, strata in INVENTORY.items()
    for stratum, fields in strata.items()
    for suffix in ("", *("/" + field for field in fields.split()))
) | {"hand_witness:decidable"}


def panel():
    guard()
    rows = []
    proof = json.loads((ART / "proof.json").read_bytes())
    for name, evidence in (("trace", proof), ("stress", proof["stress"])):
        data = gzip.decompress((ART / (name + ".json.gz")).read_bytes())
        if (
            hashlib.sha256(data).hexdigest() != evidence["corpus"]
            or evidence["baseline"] != bundle.baseline.SIGNATURE
            or evidence["candidate"] != bundle.SIGNATURE
        ):
            raise ValueError("Unpinned replay")
        part = json.loads(data)
        if hashlib.sha256(transcript(part)).hexdigest() != evidence["teacher_sha256"]:
            raise ValueError("Divergent transcript")
        rows.extend(part)
    if hashlib.sha256(_canonical(rows)).hexdigest() != CORPUS:
        raise ValueError("Changed panel")
    oracle = [list(claims(r)) for r in rows]
    frozen = _canonical(dict(corpus=CORPUS, cap=CAP, answers=oracle))
    checksum = hashlib.sha256(frozen).hexdigest()
    if checksum != ORACLE:
        raise ValueError(f"Unfrozen oracle {checksum}")
    for r, answers in zip(rows, oracle, strict=True):
        r["answers"] = answers
        r["actions"] = tuple(Action(**a) for a in r["teacher"]["actions"])
    return rows


def prediction(decision, row, group, field, expected):
    if group == "forecast":
        kind, i = field.split(".")
        enemy = decision.board[1 + int(i)]
        if not enemy.fields["forecast_valid"]:
            return None, "unproved_move_set"
        moves = {}
        for child in enemy.children:
            if child.role != "enemy_forecast":
                continue
            (move,) = (MOVES[t] for t in child.tags if t in MOVES)
            rule = RULES["monsters"][enemy.identity][move]
            sig = tuple(
                (
                    "StatusCard" if k == "Status" else k,
                    child.fields.get("min_hits") if k == "Attack" else 0,
                )
                for k in rule["intent"]
            )
            moves[sig] = child.fields
        if kind == "set":
            return sorted(moves), ""
        if kind == "certain":
            certain = [k for k, v in moves.items() if v["certain"]]
            if len(certain) > 1:
                return False, "multiple_certain"
            return (certain[0], "") if certain else (None, "random_branch")
        sig, n = expected
        f = moves.get(sig, {})
        if "min_base_damage" not in f or "max_base_damage" not in f:
            return None, "unknown_base"
        return (expected if f["min_base_damage"] <= n <= f["max_base_damage"] else False), ""
    record = decision.board[0] if group == "hand" else decision.menu[row["pick"]]
    if field == "replacement_identity":
        return next(
            (c.identity for c in record.children if c.relation == "target"), None
        ), "random_transform"
    return values(record).get(field), ",".join(record.reasons) or "absent"


def summarize(counts):
    total = sum(counts.values())
    masked = sum(n for k, n in counts.items() if k.startswith("mask:"))
    return dict(
        n=total,
        correct=counts["correct"],
        false=counts["false"],
        masked=masked,
        rate=counts["correct"] / total if total else None,
        mask_rate=masked / total if total else None,
        reasons={k[5:]: v for k, v in counts.items() if k.startswith("mask:")},
    )


def evaluate(rows, *, optimized=None, search=coupled_search):
    results = defaultdict(Counter)
    errors = []
    nodes = Counter()
    pairs = Counter()
    for i, r in enumerate(rows):
        if i % 64 == 0:
            guard()
        if r["source"]:
            pair = (r["source"]["entry"], normalize(r["caller"]))
            if PAIRS[pair] != r["source"]["purpose"]:
                raise ValueError("Unreviewed purpose")
            pairs["/".join(pair)] += 1
        witnesses = {}

        def capture(*args, **kwargs):
            result = search(*args, **kwargs)
            witnesses.update(result.witnesses)
            return result

        facts = Facts(search=capture)
        if optimized is None:
            d = project(
                r["state"], r["actions"], selection_source=r["source"], calculate=True, facts=facts
            )
        else:
            d = optimized(r, facts)
        if tuple(d.bindings) != r["actions"]:
            raise ValueError("Menu changed")
        ctx = values(d.board[0])
        if "calc.search_nodes" in ctx:
            nodes["searched"] += 1
            nodes["nodes"] += ctx["calc.search_nodes"]
            nodes["exhausted"] += ctx["calc.exhausted"]
        for group, field, expected, coupled in r["answers"]:
            actual, reason = prediction(d, r, group, field, expected)
            stratum = "hidden" if expected is None else "decidable"
            if actual is None:
                outcome = "mask:" + reason
            elif actual == expected and expected is not None:
                outcome = "correct"
            else:
                outcome = "false"
                errors.append([i, field, expected, actual])
            for label in (
                group,
                group + "/" + field.split(".")[0] if group == "forecast" else group + "/" + field,
            ):
                results[label + ":" + stratum][outcome] += 1
                if coupled:
                    results[label + ":coupled"][outcome] += 1
            if field == "calc.hand_can_kill_all" and expected:
                path = witnesses.get("hand_can_kill_all")
                if path is None:
                    witness = "false" if actual else "mask:missing_witness"
                else:
                    witness = "correct" if execute_witness(r, path) else "false"
                if witness == "false":
                    errors.append([i, "hand_witness", "legal kill plan", repr(path)])
                results["hand_witness:decidable"][witness] += 1
    summary = {k: summarize(v) for k, v in results.items()}
    for label in sorted(REQUIRED):
        summary.setdefault(label, summarize(Counter()))
    passed = {
        k: (
            v["n"] > 0
            and not v["false"]
            and (
                v["masked"] == v["n"]
                if k.endswith(":hidden")
                else v["rate"] >= (0.8 if k.endswith(":coupled") else 0.95)
            )
        )
        for k, v in summary.items()
    }
    return dict(
        corpus=CORPUS,
        oracle=ORACLE,
        execution_fingerprint=execution_fingerprint(),
        required=sorted(REQUIRED),
        cap=CAP,
        passed=passed,
        scores=summary,
        errors=errors,
        search=nodes,
        selectors=pairs,
        unobserved=sorted("/".join(pair) for pair in PAIRS if "/".join(pair) not in pairs),
    )


def accelerated_report(rows):
    from .accelerated import FastRows, kernels
    from .benchmark import Control
    from .fast_search import Native
    from schema14_env import _codec

    cache = None
    templates = {}
    encode = Control().encoder.encode_actions

    def optimized(row, facts):
        nonlocal cache
        if not row["teacher"]["steps"]:
            cache = FastRows(_codec().json.encode, encode, templates=templates)
        return project(
            row["state"],
            row["actions"],
            selection_source=row["source"],
            calculate=True,
            facts=facts,
            cache=cache,
        )

    return evaluate(rows, optimized=optimized, search=Native(solve=kernels().solve))


if __name__ == "__main__":
    from .accelerated import HERE

    rows = panel()
    reference = evaluate(rows)
    report = accelerated_report(rows)
    if (
        _canonical(reference) != _canonical(report)
        or report["errors"]
        or not all(report["passed"].values())
    ):
        raise ValueError("Coverage regression or false claim")
    (HERE / "coverage.json").write_bytes(_canonical(report))
    print({k: v for k, v in report["scores"].items() if "/" not in k})
    print(report["search"], report["errors"][:16])
