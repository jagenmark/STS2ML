"""Compare packed actor rows against ROCm FP32 and replay fixed training lanes."""

import base64
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from uuid import uuid4

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CODE = ROOT / "experiments/silent_online/public_ppo"
CHECKPOINT = OUT / "checkpoint-v1755"
RUNTIME = OUT / "runtime-v114-fixed"
FIXTURE = OUT.parent / "public-ppo-schema10-speed-gpu/A-fixture/shards"
FIELDS = ("action", "command", "digest", "cut", "next_combat", "done", "seed", "episode_step",
          "combat", "reward", "parts", "lane", "x", "xo", "a", "ao", "p", "offsets")
FLOATS = ("logp", "value", "macro_v", "next_v", "next_macro_v")


def report(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def numeric_parity():
    import numpy as np
    import torch

    from numeric import unpack
    from schema10_features import collate
    from schema10_model import infer, shapes
    from schema10_native import library
    from schema10_torch import Net10

    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(CHECKPOINT / "v1755.npz") as archive:
        w = {k: archive[k] for k in archive.files if not k.startswith("ema__")}
    width, heads, layers = map(int, (w["width"], w["heads"], w["layers"]))
    net = Net10(width, heads, layers=layers).eval().cuda()
    net.load_state_dict({k: torch.from_numpy(w[k]) for k in shapes(width, layers)})
    dll = library()
    assert dll is not None
    samples = []
    for path in sorted(FIXTURE.glob("g*-actor*.npz")):
        with np.load(path) as a:
            boards = unpack(a["x"], a["xo"])
            choices = unpack(a["a"], a["ao"])
            offsets = a["offsets"]
            prior = a["p"]
            for i in range(0, len(boards), 24):
                start, end = offsets[i:i + 2]
                samples.append((boards[i], choices[start:end], prior[start:end]))
    assert len(samples) >= 240
    macro = [r for r in samples if r[0][0] == 0]
    combat = [r for r in samples if r[0][0] == 1]
    assert macro and combat
    mixed = [(macro[i % len(macro)], combat[i % len(combat)]) for i in range(max(len(macro), len(combat)))]
    for i, rows in enumerate(mixed):
        if i % 2:
            mixed[i] = rows[::-1]
    masked = []
    for board, choices, prior in (r for r in samples if len(r[1]) > 1):
        p = prior.copy()
        p[-1] = -1e6
        masked.append((board, choices, p))
        if len(masked) == 16:
            break
    by_size = {}
    for batch, groups in ((1, [(r,) for r in [*samples, *masked]]), (2, mixed)):
        errors = Counter()
        mask_count = 0
        with torch.inference_mode():
            for rows in groups:
                arrays = collate(rows)
                valid = arrays[-3]
                mask_count += valid.size - valid.sum().item()
                inputs = tuple(torch.from_numpy(a).cuda() for a in arrays)
                expected = net(*inputs, all_values=True)
                actual = infer(w, rows, all_values=True, borrow=True)
                np.testing.assert_array_equal(actual[0] > -1e6, valid)
                np.testing.assert_array_equal(actual[0][~valid], arrays[-1][~valid])
                expected_lp = torch.log_softmax(expected[0], dim=-1).cpu().numpy()
                m = np.max(actual[0], axis=1, keepdims=True)
                centered = actual[0] - m
                logp = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
                for name, a, b in (
                    ("logits", actual[0][valid], expected[0].cpu().numpy()[valid]),
                    ("logp", logp[valid], expected_lp[valid]),
                    ("value", actual[1], expected[1].cpu().numpy()),
                    ("macro_value", actual[2], expected[2].cpu().numpy()),
                ):
                    error = np.max(np.abs(a - b)).item()
                    assert error < 1e-4, (name, batch, error)
                    errors[name] = max(errors[name], error)
        by_size[str(batch)] = dict(calls=len(groups), masked=mask_count,
                                  max_absolute_error=dict(errors), exact_mask=True)
    report("numeric-parity.json", dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
           tf32=False, blas=dll.schema10_blas_config().decode(), samples=len(samples),
           combat=len(combat), macro=len(macro), by_batch=by_size))


def replay(arm):
    import numpy as np
    from ppo_timed import TimedActor

    data = json.loads((CHECKPOINT / "boundary-1755.json").read_bytes())
    with np.load(CHECKPOINT / "v1755.npz") as archive:
        w = {k: archive[k] for k in archive.files if not k.startswith("ema__")}
    root = OUT / f"fixed-{arm}"
    root.mkdir(exist_ok=True)
    for i in (0, 3, 5, 9):
        actor = TimedActor(i, root / f"host-{i}-{uuid4().hex[:8]}", root)
        try:
            actor.panel = []
            actor.recover(data["actors"][i])
            receipts = []
            batches = []
            for generation in range(1755, 1758):
                receipts.extend(actor.collect(generation, w))
                batches.append(getattr(actor, "inference_batches", [256, 0]))
            payload = dict(state=actor.snapshot(), receipts=receipts, batches=batches)
            (root / f"state-{i}.json").write_text(json.dumps(payload), encoding="utf-8")
        finally:
            actor.close()


def digest_rows(arm):
    import numpy as np
    from rollout import Rollout, native
    from history import PublicHistory
    from macro import MacroMemory
    import numeric
    from schema10_features import ADDRESS
    from types import SimpleNamespace

    f = CODE / "test_speed_step1_observations.json.gz"
    with gzip.open(f) as stream:
        samples = json.load(stream)
    results = {}
    for sample in samples:
        state = sample["state"]
        game = Rollout.__new__(Rollout)
        game._game = SimpleNamespace(closed=False, _observation_digest=lambda: native.digest(state))
        game._state = state
        game._encode = numeric.encode
        game.selected, game.cursor = sample["selected"], sample["cursor"]
        game.previous_choice = sample["previous"]
        game.observed_history = PublicHistory(sample["history"])
        game.macro = MacroMemory(state)
        game.macro.restore(sample["macro"])
        game.public_map_layout = lambda: sample["map_layout"]
        for _ in range(3):
            _, (board, docs, prior, _) = game.features(include_teacher=False)
            assert board == base64.b64decode(sample["board"])
            assert docs == list(map(base64.b64decode, sample["candidates"]))
            assert prior.tobytes() == base64.b64decode(sample["prior"])
            assert [list(ADDRESS.unpack_from(doc)) for doc in docs] == sample["refs"]
            assert [[a.kind, a.args] for a in game._pending[1]] == sample["order"]
            sha = hashlib.sha256()
            for item in (board, *docs, prior.tobytes()):
                sha.update(struct.pack("<I", len(item)))
                sha.update(item)
            results[sample["label"]] = dict(features_sha256=sha.hexdigest(),
                                            observation_sha256=native.digest(state))
    report(f"encoder-{arm}.json", results)


def compare():
    import numpy as np

    a, b = OUT / "fixed-before", OUT / "fixed-after"
    errors = Counter()
    count = cuts = terminals = pairs = 0
    host_errors = 0
    for path in sorted(a.glob("g*-actor*.npz")):
        with np.load(path) as before, np.load(b / path.name) as after:
            for field in FIELDS:
                np.testing.assert_array_equal(before[field], after[field], err_msg=f"{path.name}: {field}")
            for field in FLOATS:
                error = np.max(np.abs(before[field] - after[field])).item()
                assert error < 1e-4, (path, field, error)
                errors[field] = max(errors[field], error)
            count += before["action"].size
            cuts += before["cut"].sum().item()
            terminals += before["done"].sum().item()
    assert count == 4 * 3 * 256
    for path in sorted(a.glob("state-*.json")):
        before = json.loads(path.read_bytes())
        after = json.loads((b / path.name).read_bytes())
        assert before["state"] == after["state"], path.name
        assert sorted(before["receipts"], key=str) == sorted(after["receipts"], key=str)
        host_errors += sum(row["status"] == "host_error" for row in after["receipts"])
        pairs += sum(n for _, n in after["batches"])
    assert pairs and cuts > terminals
    left = json.loads((OUT / "encoder-before.json").read_bytes())
    right = json.loads((OUT / "encoder-after.json").read_bytes())
    assert left == right
    report("replay-parity.json", dict(decisions=count, cuts=cuts, terminals=terminals, paired_calls=pairs,
           max_absolute_error=dict(errors), exact_fields=FIELDS, host_errors=host_errors,
           exact_final_rng_and_forks=True, saved_encoder_rows=len(left), all_encoder_hashes_equal=True))


if __name__ == "__main__":
    task, *args = sys.argv[1:]
    if task == "all-cpu":
        code = {"before": OUT / "code-A1", "after": CODE}
        for arm, source in code.items():
            env = dict(os.environ, PYTHONPATH=str(source), PUBLIC_PATCH_RUNTIME=str(RUNTIME),
                       PUBLIC_MODEL_SCHEMA="10", PUBLIC_SCHEMA10_INFERENCE="numpy" if arm == "before" else "native")
            for mode in ("encoder", "replay"):
                subprocess.run([sys.executable, "-B", __file__, mode, arm], env=env, check=True)
        compare()
    elif task == "numeric":
        numeric_parity()
    elif task == "replay":
        replay(*args)
    elif task == "encoder":
        digest_rows(*args)
