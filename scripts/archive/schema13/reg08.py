"""Plan a private behavior vs full or local critic refresh pair. No launch by default."""

from pathlib import Path
from types import ModuleType

import reg07


PINS = {
    "ppo_long.py": "5923b90d466195ffb78572dc6508a0c10e44968d94d342ce9a89fe7720aefb17",
    "ppo_actor.py": "31b5a43241117fa5e06775af493fd459b3a42071432a28ea1c5f5c781aad33fc",
    "ppo_timed.py": "07050f30e3eb2008116ab5e1ac748ffa61b7b0a9127e2060c0d43911b25abf26",
    "ppo_learner.py": "d7b2f06c483104edfc480698b8e93eba9b37c411a85214f27a45d073081f1ed9",
    "schema10_credit.py": "3cf77a3423e2ab63744000f3c22a6eba4b84b0fe6a688689b81a05af5ecba280",
    "learning_pair.py": "0ef7da1beb3bcd871e5571cdc9c6cc68cfcb6fc98fa581786712c5ec47a6dc62",
}


def instrument(name, source, mode):
    source = source.replace("\r\n", "\n")
    if mode not in ("behavior", "local", "full") or reg07.sha(source.encode()) != PINS[name]:
        raise ValueError(f"Unreviewed REG-08 mode or source {name}")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Review REG-08 insertion at {old}")
        source = source.replace(old, new)

    if name == "ppo_long.py":
        replace("def supervise(args):", f"""def supervise(args):
    from reg08_refresh import private_output
    private_output(__file__, args.output, {mode!r})""")
    elif name == "ppo_actor.py" and mode == "full":
        replace("                        previous.update(cut=True", """                        if not previous["done"]:
                            previous["r8_next"] = row
                        previous.update(cut=True""")
        replace("                    rec.update(cut=True, next_v=next_v)", """                    rec["r8_next"] = last
                    rec.update(cut=True, next_v=next_v)""")
        replace("        payload.update(\n", """        from reg08_refresh import pack_cuts
        payload.update(pack_cuts(recs))
        payload.update(
""")
    elif name == "ppo_timed.py":
        for marker in ("    from ppo_learner import adam_optimizer, save, save_behavior, update",
                       "    folder.mkdir(exist_ok=bool(resume), parents=True)"):
            replace(marker, f"""    from reg08_refresh import private_output
    private_output(__file__, folder, {mode!r}, train=True)
""" + marker)
        if mode == "full":
            replace("        fields = (*keys, *AUX_FIELDS,", """        from reg08_refresh import FIELDS
        fields = (*keys, *FIELDS, *AUX_FIELDS,""")
        replace("    opt = adam_optimizer(net.parameters(), saved", """    if (not saved or saved.get("generation") != 21618
            or any(k in saved for k in ("reg07_factor", "reg08_mode", "reg09_arm"))):
        raise ValueError("REG-08 requires a fresh private v21618 pair")
    opt = adam_optimizer(net.parameters(), saved""")
        replace("                    adam=opt.state_dict(),", f"                    reg08_mode={mode!r}, adam=opt.state_dict(),")
    elif name == "ppo_learner.py":
        if mode == "full":
            replace("    arrays = []", "    arrays = []\n    successors = []")
            replace("        arrays.append(arr)", """        from reg08_refresh import unpack_cuts
        successors.extend(unpack_cuts(data))
        arrays.append(arr)""")
            replace("    if fight_aux:", """    arr["r8_rows"] = successors
    if fight_aux:""")
        replace('        macro_target = tensor(a["macro_target"])\n', "")
        replace("    returns = tensor(target).float()\n", "")
        replace("        return_labels = net.gauss_labels(returns)\n        continuation_labels = net.gauss_labels(macro_target)\n", "")
        replace("    decoded = perf_counter()", f"""    from reg08_refresh import refresh, snapshot, movement
    if SCHEMA != 13 or bf16 or expert_pairs:
        raise ValueError("REG-08 requires ordinary Schema 13 FP32")
    target, continuation, refresh_stats = refresh({mode!r}, a, target, net, batch, MINIBATCH, GAMMA, LAMBDA)
    returns = tensor(target).float()
    macro_target = tensor(continuation)
    return_labels = net.gauss_labels(returns)
    continuation_labels = net.gauss_labels(macro_target)
    decoded = perf_counter()""")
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
            extra["reg08_movement"] = movement(actor_probe, start_probe, end_probe,
                                                combat[tensor(audit_ix)], choices)
        report_choices = SCHEMA == 13 and rollout is not None""")
        replace("        optimizer_steps=updates,", """        optimizer_steps=updates,
        reg08_refresh=refresh_stats,""")
    elif name == "learning_pair.py":
        # Adapt a private copy only. Keep the existing pause, pin, resource, stop,
        # weight-chain, shuffle, optimizer, endpoint and report reconstruction gates.
        replace('("volume", "selection", "acc4", "acc8")', '("full", "local")')
        replace('("volume", "selection", "acc4", "acc8", "report")', '("full", "local", "report")')
        start = source.index("    spec = practice.plan(")
        source = source[:start] + '''    spec = practice.plan("volume", 3, name)
    spec.update(experiment="REG-08", phase=mode, lanes=0, fast=fast, preserved=preserved)
    del spec["private_timed_sha256"]
    for job in spec["jobs"]:
        argv, env = job["argv"], job["env"]
        if preserved:
            argv[argv.index("--resume-from") + 1] = str(PRESERVED)
        if fast:
            env.update(perf.OPTIONS, PUBLIC_SCHEMA13_DLL=str(FAST))
        env["PUBLIC_FULL_DIAGNOSTICS_THROUGH"] = str(END)
        job["refresh"] = "behavior" if job["arm"] == "control" else mode
        job.pop("allocation")
        job.pop("reserved")
        env.pop("COMBAT_PRACTICE_ALLOCATION")
        argv[3] = str(Path(spec["root"]) / ("code-" + job["arm"]) / "ppo_long.py")
    return spec


''' + source[source.index("def paused(spec):", start):]
        replace('            require("reg07_factor" not in m, "Mixed interventions")',
                '''            require("reg07_factor" not in m, "Mixed interventions")
            audit_refresh(m, job["refresh"])''')
        replace('result = dict(factor=job["factor"],', '''result = dict(mode=job["refresh"],
                      refresh=[m["reg08_refresh"] for m in metrics],''')
        source = source.replace("reg07_movement", "reg08_movement")
        replace('spec["launcher"] = perf.digest(Path(__file__))',
                'spec["launcher"] = perf.digest(Path(__file__))\n    spec["pair_source"] = pair_sha')
    compile(source, name, "exec")
    return source


def audit_refresh(metric, mode):
    stats = metric["reg08_refresh"]
    n = metric["unique"]
    if (stats["mode"] != mode or not metric.get("reg08_movement")
            or stats["successors"] != (metric["nonterminal_cuts"] if mode == "full" else 0)
            or (mode == "behavior" and stats["anchors"] != 0)
            or (mode == "full" and stats["anchors"] != n)
            or (mode == "local" and not 0 < stats["anchors"] <= n)):
        raise ValueError("REG-08 protocol mismatch")


def private_files(job):
    files = {}
    for path in pair.practice.private_sources():
        if path.name in PINS:
            files[path.name] = instrument(path.name, path.read_text(encoding="utf-8"), job["refresh"]).encode()
        else:
            files[path.name] = path.read_bytes()
    if not PINS.keys() - {"learning_pair.py"} <= files.keys():
        raise ValueError("Missing REG-08 input")
    for name in ("reg08_refresh.py", "reg07_group.py"):
        if name in files:
            raise ValueError("Already instrumented")
        files[name] = Path(__file__).with_name(name).read_bytes()
    return files


pair = ModuleType("reg08_pair")
pair.__dict__.update(__file__=__file__, private_files=private_files, audit_refresh=audit_refresh,
                     pair_sha=PINS["learning_pair.py"], __doc__=__doc__)
path = Path(__file__).with_name("learning_pair.py")
exec(compile(instrument(path.name, path.read_text(encoding="utf-8"), "behavior"), str(path), "exec"), pair.__dict__)


if __name__ == "__main__":
    pair.main()
