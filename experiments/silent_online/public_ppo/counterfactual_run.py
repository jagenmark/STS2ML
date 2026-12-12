"""Private RL-05 CPU harness. Both subcommands start the engine."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

from counterfactual import Trial, digest, failure, require, wire
from counterfactual_report import summarize

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    raw = (wire(data) + "\n").encode()
    require(shutil.disk_usage(path.parent).free > 10 * 2**30 + len(raw), "Storage reserve")
    with path.open("xb") as f:
        f.write(raw)


def engine(args, work, config):
    """CLI only. Import the production adapter after setting the private process environment."""
    for name in list(os.environ):
        if name.startswith(("PUBLIC_", "STS2_TRAINING")):
            del os.environ[name]
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_COMMIT_SMITH="1", PUBLIC_ACT_LIST="seeded",
                      PUBLIC_PATCH_RUNTIME=str(args.runtime.resolve(strict=True)),
                      PUBLIC_SCHEMA13_DLL=str(args.dll.resolve(strict=True)), PUBLIC_SCHEMA13_INFERENCE="native",
                      DOTNET_TieredCompilation="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    from pimc_eval import CLONE_HOST, build_clone_host, lower_priority
    lower_priority()
    from certified import ARM
    exported = REPO / "artifacts" / ("public-ppo-source-" + ARM["commit"])
    cached = Path(tempfile.gettempdir()) / "sts2-csv44dev-v92-certification/candidate"
    require(any((p / "src/sts2rl/native.py").is_file() for p in (exported, cached)),
            "Pre-materialize the certified Python source")
    import rollout
    from numeric import infer_np
    from policy_options import ACTIVE
    from ppo_actor import distribution, evaluation_weights
    from prior_withdrawal import bind
    require(ACTIVE == {"commit_smith": True}, "Unexpected menu options")
    identity = dict(schema=13, weights="ema", policy_options=ACTIVE, ascension=10, act_list="seeded",
                    protocol="RL-05-v1", checkpoint=sha(args.checkpoint), actor=sha(args.dll),
                    host=sha(rollout.host), runtime=sha(rollout.PATCH_RUNTIME / "runtime.json"),
                    helper_source=digest(CLONE_HOST) if config["save_backed"] else None,
                    source={name: sha(CODE / name) for name in (
                        "counterfactual.py", "counterfactual_run.py", "counterfactual_report.py",
                        "rollout.py", "numeric.py", "schema13_features.py", "ppo_actor.py")})
    if args.command == "play":
        require(identity == config["identity"], "Frozen policy or runtime changed")
    weights = evaluation_weights(args.checkpoint, "ema")
    require(int(weights["schema"]) == 13 and sha(args.checkpoint) == identity["checkpoint"],
            "Expected an immutable Schema 13 EMA checkpoint")

    def policy(row):
        return distribution(infer_np(weights, [row])[0, :len(row[1])])

    helper = None
    if config["save_backed"]:
        helper = build_clone_host(work, rollout.host, runtime=rollout.PATCH_RUNTIME)
    trial = Trial(rollout, policy, identity, config["cap"], work / "map.json" if helper else None)
    prior = bind(weights)
    game = rollout.Rollout(work / "session", act_list="seeded", process_host=helper)
    game.bound_prior = prior
    return game, trial


def capture(game, trial, folder, config):
    files = []
    for i in range(config["first"], config["first"] + config["seeds"]):
        seed = f"RL05_CAMP_{i:07d}"
        started = perf_counter()
        try:
            package = trial.capture(game, seed, config["sites"])
            path = folder / f"{seed}.json"
            write(path, package)
            files.append(dict(seed=seed, sha256=package["sha256"], status=package["data"]["status"],
                              bytes=path.stat().st_size, seconds=perf_counter() - started))
        except Exception as error:
            write(folder / "failure.json", dict(seed=seed, completed=files, **failure(error)))
            raise
    write(folder / "manifest.json", dict(config, identity=trial.identity, files=files))


def play(game, trial, folder, config, source, repeats):
    receipts, inputs = [], {}
    write(folder / "protocol.json", dict(config, repeats=repeats))
    try:
        require(len(config["files"]) == config["seeds"], "Incomplete capture")
        for i, item in enumerate(config["files"], config["first"]):
            started = perf_counter()
            seed = f"RL05_CAMP_{i:07d}"
            receipt = dict(seed=seed, sites=[], status="error")
            receipts.append(receipt)
            package = read(source / f"{seed}.json")
            data = package["data"]
            require(seed == item["seed"] == data["seed"] and item["sha256"] == package["sha256"]
                    and item["status"] == data["status"], "Capture index mismatch")
            trial.play(game, package, repeats, receipt["sites"], inputs)
            receipt.update(status=data["status"], seconds=perf_counter() - started)
        summary, labels = summarize(receipts, repeats)
    except Exception as error:
        write(folder / "failure.json", dict(receipts=receipts, **failure(error)))
        raise
    write(folder / "receipts.json", receipts)
    for split, rows in labels.items():
        write(folder / f"{split}-inputs.json", {r["site"]: inputs[r["site"]] for r in rows})
        write(folder / f"{split}-targets.json", rows)
    write(folder / "summary.json", summary)
    print(wire(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("capture", "play"):
        sub = commands.add_parser(command)
        for option in ("checkpoint", "runtime", "dll", "out"):
            sub.add_argument("--" + option, type=Path, required=True)
        if command == "capture":
            sub.add_argument("--save-backed", action="store_true")
            sub.add_argument("--first", type=int, default=0)
            sub.add_argument("--seeds", type=int, default=1)
            sub.add_argument("--sites", type=int, default=1)
            sub.add_argument("--cap", type=int, default=3000)
        else:
            sub.add_argument("--source", type=Path, required=True)
            sub.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    folder = args.out.resolve()
    require(not folder.is_relative_to(REPO) and not folder.exists(), "Use a fresh folder outside this repo")
    if args.command == "capture":
        config = {k: vars(args)[k] for k in ("first", "seeds", "sites", "cap", "save_backed")}
    else:
        config = read(args.source / "manifest.json")
        require(2 <= args.repeats <= 128, "Use 2 to 128 repeats")
    require(0 <= config["first"] < 10**7 and 1 <= config["seeds"] <= 128
            and 1 <= config["sites"] <= 12 and 2 <= config["cap"] <= 3000, "Invalid pilot budget")
    require(shutil.disk_usage(folder.parent).free > 11 * 2**30, "Insufficient output headroom")
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        game, trial = engine(args, Path(temp), config)
        with closing(game):
            if args.command == "capture":
                capture(game, trial, folder, config)
            else:
                play(game, trial, folder, config, args.source, args.repeats)


if __name__ == "__main__":
    main()
