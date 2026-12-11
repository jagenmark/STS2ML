"""CPU policy fitting, native export checks and held-out three-arm evaluation."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pimc_expert import CHECKPOINT, SPLITS, open_shard, pilot_budget, pimc, sha, read, write_result
from pimc_eval import metrics, paired_progress

TRAINABLE = ("policy_in", "policy_bias", "policy_out")


def fit_student(args, manifest):
    import numpy as np
    import torch
    from schema10_torch import EMA
    from schema11_distill import batches
    from schema13_features import collate
    from schema13_model import load_weights, metadata
    from schema13_torch import Net13
    run = args.run
    if not (1 <= args.batch_size <= 512 and args.epochs > 0 and 0 < args.lr < float("inf")):
        raise ValueError("Invalid fit settings")
    config = dict(lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, seed=1313)
    student = run / "student.npz"
    report_path = run / "fit.json"
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    with np.load(run / CHECKPOINT, allow_pickle=False) as archive:
        original = load_weights(archive, ema=True)
    net = Net13(manifest["width"], manifest["heads"], layers=manifest["layers"]).cpu()
    net.load_state_dict({k: torch.from_numpy(original[k]) for k in net.state_dict()})
    for name, param in net.named_parameters():
        param.requires_grad_(name in TRAINABLE)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=args.lr, eps=1e-5)

    def epoch(db, split, train=False):
        rows_seen = 0
        total = 0.
        with torch.set_grad_enabled(train):
            for batch, targets, masks, _, active, _ in batches(db, split, args.batch_size, rng if train else None):
                arrays = collate(batch)
                if (not active.all() or not arrays[14].all() or not np.array_equal(masks, arrays[13])
                        or not np.isfinite(targets).all() or (targets < 0).any() or targets[~masks].any()
                        or not np.allclose(targets.sum(-1), 1)):
                    raise ValueError("Invalid policy target or encoded combat mask")
                tensors = tuple(map(torch.from_numpy, arrays))
                p = torch.from_numpy(targets)
                logits, _ = net(*tensors)
                mask = tensors[13]
                logp = logits.masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)
                kl = (torch.xlogy(p, p) - p * logp).sum(-1)
                if not torch.isfinite(kl).all():
                    raise ValueError("Nonfinite policy loss")
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    kl.mean().backward()
                    torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 0.5,
                                                   error_if_nonfinite=True)
                    optimizer.step()
                total += kl.detach().double().sum().item()
                rows_seen += len(batch)
        return total / rows_seen

    with ExitStack() as stack:
        shards = {s: stack.enter_context(closing(open_shard(run, s, False))) for s in SPLITS}
        for s, db in shards.items():
            n, = db.execute("SELECT count(*) FROM decisions").fetchone()
            if n < manifest["goals"][s]:
                raise ValueError(f"{s} has {n} roots; finish collection before fitting")
        if not shards["train"].execute("SELECT 1 FROM decisions WHERE reason LIKE 'supported_%' LIMIT 1").fetchone():
            raise ValueError("The training split has no supported search comparisons")
        provenance = dict(config=config, manifest_sha256=sha(run / "manifest.json"),
                          dataset_sha256={s: sha(run / f"{s}.sqlite3") for s in SPLITS})
        if report_path.exists():
            saved = read(report_path)
            if any(saved[k] != v for k, v in provenance.items()) or sha(student) != saved["student_sha256"]:
                raise ValueError("Existing fit differs; use a separate pilot for a different student")
            print(json.dumps(saved))
            return
        history = []
        initial = {s: epoch(shards[s], s) for s in SPLITS}
        best = float("inf")
        for i in range(1, args.epochs + 1):
            loss = epoch(shards["train"], "train", True)
            valid = epoch(shards["validation"], "validation")
            history.append(dict(epoch=i, train_kl=loss, validation_kl=valid))
            if valid < best:
                best = valid
                selected = i
                chosen = {k: getattr(net, k).detach().clone() for k in TRAINABLE}
        with torch.no_grad():
            for k, tensor in chosen.items():
                getattr(net, k).copy_(tensor)
        for k, tensor in net.named_parameters():
            a = tensor.detach().numpy()
            if not np.array_equal(a[0] if k in TRAINABLE else a,
                                  original[k][0] if k in TRAINABLE else original[k]):
                raise ValueError(f"Frozen parameter changed: {k}")
        raw, shadow = EMA(net).export_pair(net)
        temp = run / "student.tmp.npz"
        np.savez(temp, schema=np.array(13), act_list=np.array("seeded"), **metadata(net.width, net.heads, net.layers),
                 **raw, **shadow)
        with np.load(temp, allow_pickle=False) as archive:
            weights = load_weights(archive, ema=True)
            for k in raw:
                np.testing.assert_array_equal(weights[k], archive[k])
        # Read the exported EMA back through the actual native actor on a validation root.
        batch = next(batches(shards["validation"], "validation", 1))[0]
        native_logits, combat, macro = pimc.Inference(weights, 1, pimc.Profile()).run(batch)[0]
        with torch.no_grad():
            logits, v, mv = net(*map(torch.from_numpy, collate(batch)), all_values=True)
        native = np.r_[native_logits, combat, macro]
        reference = np.r_[logits[0].numpy(), v[0].item(), mv[0].item()]
        np.testing.assert_allclose(native, reference, rtol=2e-4, atol=3e-4)
        temp.replace(student)
        report = dict(**provenance, initial_kl=initial, history=history, selected_epoch=selected,
                      student_sha256=sha(student), native_max_abs_error=float(abs(native - reference).max()))
        write_result(report_path, report)
        print(json.dumps(report), flush=True)


def initialize_eval(original, student, work, budget):
    from ppo_actor import evaluation_weights
    global STUDENT
    pimc.initialize_worker(original, budget, work, "below_normal")
    STUDENT = pimc.Inference(evaluation_weights(student, "ema"), 1, pimc.Profile())


def triplet(index):
    from rollout import native
    worker = pimc.WORKER
    pair, _ = worker.pair(index)
    original, worker.inference = worker.inference, STUDENT
    errors = []
    try:
        for attempt in range(3):
            try:
                student = worker.episode(index)[0]
                break
            except (native.NativeError, TimeoutError, json.JSONDecodeError) as error:
                worker.game.close()
                worker.game = None
                if attempt == 2:
                    raise
                errors.append(str(error))
                worker.game = worker.game_open()
    finally:
        worker.inference = original
    return dict(**pair, student=student, student_retry_errors=errors)


def paired(a, b):
    progress = paired_progress(a, b)
    outcomes = {}
    for key in ("a1", "reached_a2_boss", "a2", "reached_a3_boss", "act3_boss1_clear", "win"):
        left = [r[key] for r in a]
        right = [r[key] for r in b]
        outcomes[key] = {label: sum((x, y) == event for x, y in zip(left, right, strict=True))
                         for label, event in (("both", (True, True)), ("left_only", (True, False)),
                                              ("right_only", (False, True)), ("neither", (False, False)))}
    return dict(progress=progress, outcomes=outcomes)


def evaluate_student(args, manifest):
    run = args.run
    if not 0 <= args.seed_start < args.seed_start + args.seeds <= 192:
        raise ValueError("Choose a nonempty range in the held-out 192-seed panel")
    student = run / "student.npz"
    student_sha = sha(student)
    fit = read(run / "fit.json")
    ident = dict(student_sha256=student_sha, manifest_sha256=sha(run / "manifest.json"))
    if any(fit[k] != v for k, v in ident.items()):
        raise ValueError("Student or fit provenance mismatch")
    out = run / "evaluation"
    out.mkdir(exist_ok=True)
    indices = range(args.seed_start, args.seed_start + args.seeds)
    pairs = []
    started = perf_counter()
    with TemporaryDirectory(prefix="exit13-eval-") as work, ProcessPoolExecutor(
        args.workers, initializer=initialize_eval, initargs=(run / CHECKPOINT, student, Path(work), pilot_budget(manifest))
    ) as pool:
        futures = {i: pool.submit(triplet, i) for i in indices if not (out / f"{i:03}.json").exists()}
        for i in indices:
            path = out / f"{i:03}.json"
            if i in futures:
                record = dict(**ident, result=futures[i].result())
                write_result(path, record)
            else:
                record = read(path)
            pair = record["result"]
            if (any(record[k] != v for k, v in ident.items()) or
                    any(pair[k]["seed"] != f"TIME1129_EVAL_{i:07d}" for k in ("baseline", "pimc", "student"))):
                raise ValueError("Mismatched paired seed or checkpoint")
            pairs.append(pair)
    arms = {k: [r[k] for r in pairs] for k in ("baseline", "pimc", "student")}
    comparisons = {(a + "_vs_" + b): paired(arms[a], arms[b]) for a, b in (
        ("baseline", "pimc"), ("baseline", "student"), ("pimc", "student"))}
    stages, _ = pimc.paired_boss_summary(pairs)
    report = dict(**ident, original_sha256=manifest["checkpoint_sha256"], seeds=args.seeds, seed_start=args.seed_start,
                  arms={k: metrics(v) for k, v in arms.items()}, paired=comparisons, boss_stages=stages,
                  retries=sum(r["retries"] + len(r["student_retry_errors"]) for r in pairs),
                  invocation_seconds=perf_counter() - started)
    write_result(out / f"report-{indices.start}-{indices.stop}.json", report)
    print(json.dumps(report), flush=True)
