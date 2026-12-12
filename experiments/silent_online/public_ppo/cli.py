"""Normal PPO training, boundary recovery and frozen evaluation."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--eval-seeds", type=int, default=192)
    parser.add_argument("--schema", type=int, choices=(7, 8, 9, 10, 11, 12, 13))
    parser.add_argument("--width", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--eval-weights", choices=("raw", "ema"),
                        help="Default EMA for Schema 13 with saved EMA weights, raw otherwise")
    parser.add_argument("--act-list", choices=("default", "seeded"),
                        help="Evaluation act list. Schema 13 defaults to seeded")
    parser.add_argument("--eval-workers", type=int, default=1)
    parser.add_argument("--train-seed", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=128)
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument("--warm-start-pair", type=Path)
    warm.add_argument("--warm-start-ema", type=Path)
    parser.add_argument("--patch-runtime", type=Path)
    parser.add_argument("--recycle-every", type=int, default=0)
    parser.add_argument("--legacy-schema", choices=("base", "visible", "control"))
    args = parser.parse_args()
    if args.eval_seeds < int(bool(args.evaluate)) or args.generations < 1 or args.resume < 0:
        parser.error("Expected a positive generation target and nonnegative counts")
    if args.legacy_schema and not args.evaluate:
        parser.error("--legacy-schema requires --evaluate")
    if not args.evaluate and (args.act_list or args.eval_weights):
        parser.error("--act-list and --eval-weights require --evaluate")
    if args.eval_weights == "ema" and args.legacy_schema:
        parser.error("--eval-weights ema requires a schema 10–13 checkpoint")
    if not 1 <= args.eval_workers <= 12 or (args.eval_workers != 1 and not args.evaluate):
        parser.error("--eval-workers requires --evaluate and must be between 1 and 12")
    if args.legacy_schema and args.eval_workers != 1:
        parser.error("Legacy evaluation uses one worker")
    if args.resume:
        protocol = json.loads((args.output / "protocol.json").read_text())
        recorded_seed = protocol.get("train_seed")
        if args.train_seed not in (None, recorded_seed):
            parser.error("--train-seed does not match the checkpoint")
        args.train_seed = recorded_seed
    if args.train_seed is not None:
        if args.evaluate or not 0 <= args.train_seed < 2**32:
            parser.error("--train-seed requires training and a 32-bit unsigned integer")
        os.environ["PUBLIC_TRAIN_SEED"] = str(args.train_seed)
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.recycle_every < 0 or (args.recycle_every and args.evaluate):
        parser.error("--recycle-every requires training and a nonnegative interval")
    if (args.warm_start_ema or args.warm_start_pair) and (args.resume or args.evaluate):
        parser.error("Warm starts require a new training run")
    if args.patch_runtime:
        os.environ["PUBLIC_PATCH_RUNTIME"] = str(args.patch_runtime.resolve())
    os.environ["PUBLIC_GENERATIONS"] = str(args.generations)
    os.environ["PUBLIC_EVAL_SEEDS"] = str(args.eval_seeds)
    if args.schema is not None:
        os.environ["PUBLIC_MODEL_SCHEMA"] = str(args.schema)
    for key in ("width", "heads", "layers"):
        if (value := getattr(args, key)) is not None:
            os.environ[f"PUBLIC_MODEL_{key.upper()}"] = str(value)
    if (args.evaluate and not args.legacy_schema) or args.resume or args.warm_start_ema or args.warm_start_pair:
        import numpy as np
        source = args.warm_start_ema or args.warm_start_pair or args.evaluate or args.output / f"v{args.resume:03d}.npz"
        with np.load(source) as w:
            version = int(w.get("schema", 0))
            if args.evaluate and args.eval_weights is None:
                args.eval_weights = "ema" if version == 13 and "ema_steps" in w else "raw"
            if version in (10, 11, 12, 13):
                for key in (("width", "heads", "layers") if version >= 11 else ("width", "heads")):
                    written = int(w[key])
                    if getattr(args, key) not in (None, written):
                        parser.error(f"--{key} does not match the checkpoint")
                    os.environ[f"PUBLIC_MODEL_{key.upper()}"] = str(written)
        if version not in (7, 8, 9, 10, 11, 12, 13):
            parser.error("Unknown checkpoint schema")
        if args.warm_start_pair and version != 13:
            parser.error("--warm-start-pair requires a Schema 13 pair")
        if args.warm_start_ema and version not in (10, 11, 12, 13):
            parser.error("--warm-start-ema requires a schema 10–13 checkpoint")
        if args.schema not in (None, version):
            parser.error("--schema does not match the checkpoint")
        os.environ["PUBLIC_MODEL_SCHEMA"] = str(version)
    if (args.width is not None or args.heads is not None) and os.getenv("PUBLIC_MODEL_SCHEMA", "9") not in ("10", "11", "12", "13"):
        parser.error("--width and --heads require schema 10–13")
    if args.layers is not None and (args.layers < 1 or os.getenv("PUBLIC_MODEL_SCHEMA") not in ("11", "12", "13")):
        parser.error("--layers requires schema 11 or later and a positive layer count")
    if args.evaluate:
        if args.act_list:
            os.environ["PUBLIC_ACT_LIST"] = args.act_list
        elif not args.legacy_schema and version == 13:
            os.environ.setdefault("PUBLIC_ACT_LIST", "seeded")
        evaluate(args)
    else:
        from ppo_timed import run

        run(args.output.resolve(), resume=args.resume, checkpoint_every=args.checkpoint_every,
            warm_start_ema=args.warm_start_ema, warm_start_pair=args.warm_start_pair, recycle_every=args.recycle_every)


def evaluation_actors(seeds, lanes):
    from pipeline_state import LANES

    return min(LANES // lanes, (seeds + lanes - 1) // lanes)


def verify_panel(receipts, seeds):
    expected = {f"TIME1129_EVAL_{i:07d}" for i in range(seeds)}
    if len(receipts) != seeds or {r["seed"] for r in receipts} != expected:
        raise RuntimeError("Duplicate, unexpected or missing evaluation seeds")


def evaluate(args):
    import tempfile
    from settings import REPO
    import numpy as np

    # V1 and intent control/visible have no schema tag; select the frozen code
    # explicitly as control and visible use identical input dimensions.
    if args.legacy_schema:
        code = (
            "silent-topology-1130/code/prefetch-12-p1"
            if args.legacy_schema == "base"
            else "silent-intent-1130/code"
        )
        sys.path.insert(0, str(REPO / "artifacts" / code))
        os.environ["INTENT_ARM"] = args.legacy_schema
    import ppo_actor

    ppo_actor.EVAL_SEEDS = args.eval_seeds
    if args.legacy_schema:
        from numeric import DIM

        with np.load(args.evaluate) as checkpoint:
            w = dict(checkpoint)
        if "schema" in w or w["inp"].shape != (DIM, 128):
            raise ValueError("Incompatible legacy checkpoint")
    else:
        from numeric import SCHEMA

        w = ppo_actor.evaluation_weights(args.evaluate, args.eval_weights)
        if int(w.get("schema", 0)) != SCHEMA:
            raise ValueError("For legacy weights specify --legacy-schema base, visible or control")
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = []
    if args.legacy_schema:
        count = min(12, (args.eval_seeds + 1) // 2)
    else:
        from evaluation_protocol import describe
        from pipeline_state import actor_lanes
        from settings import PATCH_RUNTIME, act_list_mode

        count = evaluation_actors(args.eval_seeds, actor_lanes(SCHEMA))
        protocol = describe(args.evaluate, SCHEMA, args.eval_weights, act_list_mode(),
                            args.eval_seeds, ppo_actor.MAX_EPISODE, runtime=PATCH_RUNTIME)
        (args.output / "eval-protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        if args.eval_workers == 1:
            for i in range(count):
                receipts.extend(evaluate_actor(i, Path(tmp), args.output, w))
        else:
            from concurrent.futures import ProcessPoolExecutor
            from itertools import repeat

            with ProcessPoolExecutor(max_workers=min(count, args.eval_workers)) as pool:
                for group in pool.map(
                    evaluate_actor, range(count), repeat(Path(tmp)), repeat(args.output),
                    repeat(args.evaluate), repeat(args.eval_weights),
                ):
                    receipts.extend(group)
    if args.legacy_schema:
        if len(receipts) != args.eval_seeds or len({r["seed"] for r in receipts}) != args.eval_seeds:
            raise RuntimeError("Incomplete legacy evaluation")
    else:
        verify_panel(receipts, args.eval_seeds)
    (args.output / "eval.json").write_text(
        json.dumps(sorted(receipts, key=lambda r: r["seed"]), indent=2)
    )


def evaluate_actor(i, work, output, weights, mode="raw"):
    from ppo_timed import TimedActor

    if isinstance(weights, Path):
        from ppo_actor import evaluation_weights

        weights = evaluation_weights(weights, mode)
    actor = TimedActor(i, work / str(i), output)
    actor.panel = []
    try:
        return actor.evaluate(weights)
    finally:
        actor.close()


if __name__ == "__main__":
    main()
