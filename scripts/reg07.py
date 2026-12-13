"""Build an isolated REG-07 source tree. No training or checkpoint writes."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/silent_online/public_ppo"
BASE = ROOT / "reg07-runs"
PINS = {
    "ppo_learner.py": "d7b2f06c483104edfc480698b8e93eba9b37c411a85214f27a45d073081f1ed9",
    "ppo_timed.py": "07050f30e3eb2008116ab5e1ac748ffa61b7b0a9127e2060c0d43911b25abf26",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def instrument(name, source, factor):
    source = source.replace("\r\n", "\n")
    if type(factor) is not int or factor not in (1, 4, 8):
        raise ValueError("Expected 1, 4 or 8")
    if sha(source.encode()) != PINS[name]:
        raise ValueError(f"Unreviewed source {name}")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected source around {old}")
        source = source.replace(old, new)

    if name == "ppo_timed.py":
        replace("    opt = adam_optimizer(net.parameters(), saved", f"""    from reg07_group import check_resume
    if not any(folder.resolve().is_relative_to((REPO / parent).resolve())
               for parent in ("combat_practice_runs", "reg07-runs")):
        raise ValueError("REG-07 requires an isolated training folder")
    check_resume(saved, {factor})
    opt = adam_optimizer(net.parameters(), saved""")
        replace("                    adam=opt.state_dict(),",
                f"                    reg07_factor={factor}, adam=opt.state_dict(),")
    else:
        replace("    updates = 0", f"""    from reg07_group import Group, validate, movement, snapshot
    factor = {factor}
    validate(SCHEMA, bf16, expert_pairs, len(rows), MINIBATCH, factor, ema)
    updates = 0""")
        replace("    training = perf_counter()", """    if diagnostics and lagged:
        from reg07_group import audit_indices
        audit_ix = audit_indices(len(rows), MINIBATCH)
        def probes(*models):
            context = batch.prefetch([audit_ix]) if gpu_batch else nullcontext([batch.select(audit_ix)])
            with context as staged:
                inputs, = staged
                return [snapshot(model, inputs) for model in models]
        actor_probe, start_probe = probes(behavior_net, net)
    training = perf_counter()""")
        replace("        report_choices = SCHEMA == 13 and rollout is not None", """        if lagged:
            end_probe, = probes(net)
            choices = tensor(np.array([len(rows[i][1]) > 1 for i in audit_ix]))
            extra["reg07_movement"] = movement(actor_probe, start_probe, end_probe,
                                                combat[tensor(audit_ix)], choices)
        report_choices = SCHEMA == 13 and rollout is not None""")
        replace("    term_norms = None", """    group = Group(opt, ema, parameters, factor)
    term_norms = None""")
        start = source.index("                opt.zero_grad(set_to_none=True)")
        end = source.index("                mean_entropy = ent.detach().mean()", start)
        # Preserve every existing loss and the shuffled auxiliary row allocation.
        # Only the last group needs a per-term gradient decomposition.
        source = source[:start] + """                diagnostic = None
                if updates > final_update - factor:
                    diagnostic = (critic_weight * value_term, critic_weight * continuation_term, aux_loss)
                if timing:
                    t2 = perf_counter()
                ready = group.backward(loss, diagnostic, loss_gradients)
                if timing:
                    t3 = perf_counter()
                if context_stats is not None:
                    context_stats["ctx_skip_grad_norm_by_channel"] = net.ctx_skip.grad.detach().norm(dim=0)
                    extra.update(zip(context_stats, torch.stack(tuple(context_stats.values())).tolist(), strict=True))
                if sample_terms:
                    term_norms = term_grad_norms(parameters, *group.terms[:2], aux_gradients=group.terms[2],
                                                 foreach=True if gpu_batch else None)
                if ready:
                    grad = group.clip(gpu_batch)
                if timing:
                    t4 = perf_counter()
                if ready:
                    group.step()
                minibatch_metrics.append(torch.stack((
                    loss.detach(), grad.detach() if ready else loss.new_zeros(()), auxiliary.detach(),
                    (ent.detach() * is_combat).sum(), (ent.detach() * ~is_combat).sum(),
                )))
""" + source[end:]
        replace("    trained = perf_counter()", """    if group.losses or group.steps * factor != updates:
        raise ValueError("Incomplete optimizer sequence")
    trained = perf_counter()""")
        replace("        optimizer_steps=updates,", """        optimizer_steps=group.steps,
        reg07_factor=factor, microbatches=updates, effective_minibatch=MINIBATCH * factor,
        ema_step_decay=ema.decay ** factor,""")
    compile(source, name, "exec")
    return source


def sources(factor):
    files = {}
    for path in CODE.iterdir():
        if path.suffix not in (".py", ".pyx", ".json", ".pyd") or path.name.startswith("test_"):
            continue
        if path.name in PINS:
            files[path.name] = instrument(path.name, path.read_text(encoding="utf-8"), factor).encode()
        else:
            files[path.name] = path.read_bytes()
    if not PINS.keys() <= files.keys() or "reg07_group.py" in files:
        raise ValueError("Incomplete or previously instrumented source")
    files["reg07_group.py"] = Path(__file__).with_name("reg07_group.py").read_bytes()
    return files


def build(factor, trial=None):
    files = sources(factor)
    spec = dict(experiment="REG-07", factor=factor, start=21618, microbatches=48,
                optimizer_steps=48 // factor, effective_minibatch=1024 * factor,
                ema_step_decay=.999 ** factor, inputs=PINS,
                files={name: sha(data) for name, data in sorted(files.items())})
    if trial is not None:
        if not re.fullmatch("[a-z][a-z0-9-]{0,30}", trial) or BASE.resolve() != BASE:
            raise ValueError("Invalid trial path")
        destination = BASE / trial
        BASE.mkdir(exist_ok=True)
        if destination.exists() or destination.resolve() != destination:
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(dir=BASE) as tmp:
            staged = Path(tmp) / "trial"
            code = staged / "code"
            code.mkdir(parents=True)
            for name, data in files.items():
                (code / name).write_bytes(data)
            if {p.name: sha(p.read_bytes()) for p in code.iterdir()} != spec["files"]:
                raise ValueError("Invalid source copy")
            (staged / "manifest.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
            staged.rename(destination)
    return spec


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--factor", type=int, required=True, choices=(1, 4, 8))
    cli.add_argument("--stage", help="Fresh private trial name. Omit for a read-only plan.")
    args = cli.parse_args()
    print(json.dumps(build(args.factor, args.stage), indent=2))
