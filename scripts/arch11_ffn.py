"""Short guarded ARCH-11 FFN comparison with no actor-context side channel."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import arch11_cost as cost
import arch11_deck as deck
import arch11_native as native
import arch11_policy as policy

MODELS = {f"L{n}F{f}": native.Shape(n, 4, f) for n in (4, 5) for f in (512, 768)}
ORDERS = ("a", "b", "c", "d")


def order(choice):
    if choice not in ORDERS:
        raise ValueError("Unknown order")
    keys = ["s13", *MODELS] if choice in ("a", "b") else ["L5F768", "s13", "L4F768", "L4F512", "L5F512"]
    return keys, "a" if choice in ("a", "c") else "b"


def load_receipt(folder, label):
    return json.loads((folder / f"{label}.json").read_bytes())


def candidate(folder, label):
    spec = MODELS[label]
    key = f"ffn{spec.ffn}"
    actor = policy.actor(folder, key, spec=spec)
    if (actor.context is not None or hasattr(actor.dll, "arch11_bind") or
            actor.dll.schema13_abi_version() != policy.ABI[key] or
            b"SINGLE_THREADED" not in actor.dll.schema13_blas_config()):
        raise RuntimeError("Unexpected public actor binding")
    return actor


def validate_check(receipt, spec):
    if (receipt["shape"] != spec.key or not receipt["rebind"] or receipt["rows"] != 512 or
            receipt["choices"] != 2642 or receipt["max_context"] is not None or
            receipt["abi"] != policy.ABI[f"ffn{spec.ffn}"] or
            receipt["panel_bytes"] != spec.layers * (4*256**2 + 512*spec.ffn)*4 or
            any(not 0 <= receipt[k] <= 2e-5 for k in ("max_prob", "max_logit"))):
        raise ValueError(f"Unverified parity for {spec.key}")


def check(folder, label, rows, guard):
    import numpy as np

    spec = MODELS[label]
    actor = candidate(folder, label)
    verify = policy.check(actor, rows, spec, guard)
    if verify["max_context"] is not None or verify["max_logit"] > 2e-5:
        raise ValueError(f"Unexpected public output {verify}")
    # Rebinding identical weights invalidates cached projections. Changing only
    # value arrays must leave action scores bit-identical.
    old = actor.weights
    expected = {key: old[key].shape for key in actor.names}
    probe = [rows[0], max(rows, key=lambda x: len(x[1])), max(rows, key=lambda x: len(x[0]))]
    ref = cost.forward(actor, probe)[0].copy()
    alternate = dict(old, value=np.ones_like(old["value"]), value_bias=np.ones_like(old["value_bias"]))
    actor.bind(alternate, expected)
    if not np.array_equal(ref, cost.forward(actor, probe)[0]):
        raise ValueError("Value array changed public results")
    actor.bind(old, expected)
    if not np.array_equal(ref, cost.forward(actor, probe)[0]):
        raise ValueError("Rebind changed public results")
    weights = sum(old[k].size for k in actor.names if k not in ("value", "value_bias"))
    panel = spec.layers * (4 * 256**2 + 2 * 256 * spec.ffn) * 4
    return dict(shape=spec.key, rebind=True, public_parameters=weights, panel_bytes=panel,
                abi=actor.dll.schema13_abi_version(), **verify)


def run(folder, mode, choice):
    start = time.time()
    checks = []

    def guard():
        current = native.guard()
        if checks and checks[0][0] != current[0]:
            raise RuntimeError("Training segment changed")
        checks.append(current)

    guard()
    if mode == "build":
        return policy.build(choice)
    rows = cost.frozen_rows()
    variants, decks, _ = deck.layouts(rows)
    data = variants["deck_macro"]
    info, labels = cost.layout_info(data)
    if mode == "check":
        result = check(folder, choice, data, guard)
        validate_check(result, MODELS[choice])
    else:
        actors, plans = {}, {}
        # The second pair changes neighbor order, too. Each pair uses a
        # whole-block rotation and its exact reverse on the same calls.
        keys, direction = order(choice)
        for key in keys:
            guard()
            if key == "s13":
                spec = cost.SHAPES["s13"]
                actors[key] = spec.actor(cost.library(spec, folder), cost.SEED)
                plans[key] = cost.batches(rows, mode == "mix")
            else:
                passed = load_receipt(folder, "check-" + key)
                validate_check(passed, MODELS[key])
                m = passed["meta"]
                if (m["segment"] != checks[0][0] or m["seed"] != cost.SEED or
                        m["cpu"] != native.psutil.Process().cpu_affinity()):
                    raise ValueError("Changed segment, seed or CPU since parity")
                actors[key] = candidate(folder, key)
                plans[key] = cost.batches(data, mode == "mix")
        results = cost.paired(actors, plans, direction, guard, labels if mode == "one" else None)
        result = dict(results=results, layout=info, deck_cards=sum(map(len, decks)), order=keys,
                      control=cost.layout_info(rows)[0], direction=direction)
    guard()
    result["meta"] = dict(segment=checks[0][0], start=start, duration=round(time.time()-start, 4),
                          cpu=native.psutil.Process().cpu_affinity(), seed=cost.SEED,
                          peak_mib=native.psutil.Process().memory_info().peak_wset / 2**20,
                          minimum_gib=[round(min(v), 3) for v in zip(*(s[1:] for s in checks))])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("new", "build", "check", "one", "mix", "report"))
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("choice", nargs="?")
    args = parser.parse_args()
    native.setup()
    if args.mode == "new":
        native.guard()
        print(tempfile.mkdtemp(prefix="arch11-shape-", dir=native.ART))
        return
    if not args.folder:
        parser.error("Supply the private build folder")
    folder = args.folder.resolve(strict=True)
    if folder.parent != native.ART or not folder.name.startswith("arch11-shape-"):
        parser.error("Expected a private build directory")
    if args.mode == "report":
        from arch11_ffn_report import aggregate
        native.guard()
        result = aggregate(folder)
        native.guard()
        target = folder / "ffn-report.json"
    else:
        options = dict(build=("ffn512", "ffn768"), check=MODELS, one=ORDERS, mix=ORDERS)
        if args.choice not in options[args.mode]:
            parser.error(f"Choose one of {list(options[args.mode])}")
        prefix = "policy-build" if args.mode == "build" else args.mode
        target = folder / f"{prefix}-{args.choice}.json"
        if target.exists():
            raise FileExistsError(target)
        result = run(folder, args.mode, args.choice)
    with target.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False, default=float)
        file.write("\n")
    print(target.name, result.get("meta", {}).get("minimum_gib"))
    if args.mode in ("mix", "one"):
        print({k: (round(v["sum_cycles"] / 512e6, 3), round(v["wall_us"]["p95"]))
               for k, v in result["results"].items()})
    elif args.mode == "report":
        print({k: r["dps_sensitivity"] for k, r in result["projection"].items()})
    else:
        print(result)


if __name__ == "__main__":
    main()
