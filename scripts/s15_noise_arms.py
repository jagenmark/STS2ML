"""Two-epoch private CPU comparisons. Discard experimental weights after each replay."""

import json
import multiprocessing as mp
import time
import psutil
import torch

from s15_noise_probe import ROOT, V, Cached, restore, r, mix, report, DiagnosticMonitor


@torch.no_grad()
def score(model, held, reference=None):
    rows = []
    for b in held:
        logits = model.policy(b.public).logits
        logs = logits.log_softmax(1)
        behavior, adv, _, _, start, _ = b.targets.unbind(1)
        ratio = (logs.gather(1, b.choices[:, None]).flatten() - start).exp()
        weight = (start - behavior).exp() * adv
        gain = torch.minimum(ratio * weight, ratio.clamp(0.8, 1.2) * weight) - weight
        rows.append((logs, gain, b.public.macro, (ratio - 1).abs() > 0.2))
    if reference is None:
        return rows
    result = {}
    deltas = []
    for macro, name in enumerate(("combat", "macro")):
        selected = []
        for (logs, gain, domain, clip), (ref, baseline, _, _) in zip(rows, reference, strict=True):
            p = ref.exp()
            mask = (domain == bool(macro)) & (torch.isfinite(ref).sum(1) > 1)
            kl = (p * (ref - logs).masked_fill(p == 0, 0)).sum(1)
            delta = logs.exp() - p
            selected.append(
                torch.stack([gain - baseline, kl, clip.float(), delta.abs().sum(1) / 2], 1)[mask]
            )
            deltas.append(delta[mask].flatten())
        values = torch.cat(selected)
        result[name] = dict(zip(("gain", "kl", "clip", "tv"), values.mean(0).tolist()))
        result[name]["n"] = len(values)
    return result, torch.cat(deltas)


def run(training, monitor):
    # Hold out two 512-row micros per group for the same-policy diagnostic.
    held = [training[i] for i in range(len(training)) if i % 24 >= 22]
    train = [i for i in range(len(training)) if i % 24 < 22]
    candidates = [(4096, 150), (8192, 150), (4096, 100), (8192, 175), (8192, 200)]
    for seed in range(2):
        for size, rate in candidates:
            name = f"arm_{size}_{rate}_{seed}"
            if (ROOT / (name + ".json")).exists():
                continue
            monitor.check()
            learner, _, _ = restore()
            reference = score(learner.model, held)
            learner.effective_rows = size
            learner.begin_update()
            for group in learner.optimizer.param_groups:
                group["lr"] = rate / 1e6
            begin = time.monotonic()
            for step, indices in enumerate(mix.epochs(len(train), V + seed, size), 1):
                monitor.check()
                learner.step([training[train[i]] for i in indices])
                if step == 1 or step % 4 == 0:
                    print(name, step, round(time.monotonic() - begin, 1), r.free(), flush=True)
            if step * size != 2 * len(train) * 512:
                raise ValueError("Incomplete epochs")
            learner.end_update()
            result, delta = score(learner.model, held, reference)
            if seed:
                prev = torch.load(ROOT / f"arm_{size}_{rate}_0.pt", weights_only=True)
                result["cosine"] = torch.nn.functional.cosine_similarity(delta, prev, dim=0).item()
                result["order_sd"] = (delta - prev).norm().item() / 2**0.5
                result["shared_dot"] = (delta @ prev).item()
            else:
                torch.save(delta, ROOT / (name + ".pt"))
            result.update(steps=step, seconds=time.monotonic() - begin, metrics=learner.metrics())
            report(name, result)
            (ROOT / (name + ".json")).write_text(json.dumps(result, allow_nan=False))
            del learner


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with DiagnosticMonitor(mp.get_context("spawn").Event()) as monitor:
        run(Cached(), monitor)
