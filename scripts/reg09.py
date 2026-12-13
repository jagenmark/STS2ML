"""Prepare private REG-09 sources. No workers, checkpoint copies or training."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/silent_online/public_ppo"
BASE = ROOT / "reg09-runs"
ARMS = ("gae", "refresh", "vtrace")
PINS = {
    "ppo_actor.py": "31b5a43241117fa5e06775af493fd459b3a42071432a28ea1c5f5c781aad33fc",
    "ppo_long.py": "5923b90d466195ffb78572dc6508a0c10e44968d94d342ce9a89fe7720aefb17",
    "ppo_timed.py": "07050f30e3eb2008116ab5e1ac748ffa61b7b0a9127e2060c0d43911b25abf26",
    "ppo_learner.py": "a4db1cb625736e777e57cdb870ec0ee54b64406cdb15d7cff8f555f1d33f54ca",
    "schema10_credit.py": "3cf77a3423e2ab63744000f3c22a6eba4b84b0fe6a688689b81a05af5ecba280",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def instrument(name, source, arm):
    source = source.replace("\r\n", "\n")
    if arm not in ARMS or sha(source.encode()) != PINS[name]:
        raise ValueError(f"Unreviewed source or arm for {name}")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected source around {old}")
        source = source.replace(old, new)

    if name == "ppo_long.py":
        replace("def supervise(args):", """def supervise(args):
    from reg09_vtrace import private_output
    private_output(args.output)""")
    elif name == "ppo_timed.py":
        check = """    from reg09_vtrace import private_output
    private_output(folder, train=True)
"""
        for marker in ("    from ppo_learner import adam_optimizer, save, save_behavior, update",
                       "    if rollout_mode is None:"):
            replace(marker, check + marker)
        replace("    opt = adam_optimizer(net.parameters(), saved", f"""    if saved and (
        saved.get("reg09_arm", "{arm}") != "{arm}" or "reg07_factor" in saved or "reg08_mode" in saved
    ):
        raise ValueError("Mixed private interventions")
    opt = adam_optimizer(net.parameters(), saved""")
        replace("                    adam=opt.state_dict(),",
                f'                    reg09_arm="{arm}", adam=opt.state_dict(),')
    elif name == "ppo_learner.py" and arm != "gae":
        # Delay only the two labels. Both epochs consume the same frozen targets.
        replace('        macro_target = tensor(a["macro_target"])', "")
        replace("    returns = tensor(target).float()", "")
        replace("""        return_labels = net.gauss_labels(returns)
        continuation_labels = net.gauss_labels(macro_target)""", "")
        logits = 'a["logp"]' if arm == "refresh" else "current_lp"
        replace("    lagged = rollout is not None and rollout.behavior_version != gen", f"""    from reg09_vtrace import targets
    if SCHEMA != 13 or bf16 or expert_pairs:
        raise ValueError("REG-09 requires ordinary FP32 Schema 13 PPO")
    trace_started = perf_counter()
    current_lp, current_v, current_m = inspect()
    target, continuation, trace_stats = targets(
        a, {logits}, current_v, current_m, gamma=GAMMA, lam=LAMBDA)
    returns = tensor(target)
    macro_target = tensor(continuation)
    return_labels = net.gauss_labels(returns)
    continuation_labels = net.gauss_labels(macro_target)
    trace_stats.update(arm="{arm}", seconds=perf_counter() - trace_started)
    lagged = rollout is not None and rollout.behavior_version != gen""")
        replace("    if diagnostics and SCHEMA < 10:", """    extra["reg09_vtrace"] = trace_stats
    if diagnostics and SCHEMA < 10:""")
    compile(source, name, "exec")
    return source


def build(arm="gae", trial=None):
    files = {}
    for path in CODE.iterdir():
        if path.suffix not in (".py", ".pyx", ".json", ".pyd") or path.name.startswith("test_"):
            continue
        files[path.name] = (instrument(path.name, path.read_text(encoding="utf-8"), arm).encode()
                            if path.name in PINS else path.read_bytes())
    if not PINS.keys() <= files.keys() or "reg09_vtrace.py" in files:
        raise ValueError("Incomplete or previously instrumented source")
    files["reg09_vtrace.py"] = Path(__file__).with_name("reg09_vtrace.py").read_bytes()
    spec = dict(experiment="REG-09", arm=arm, inputs=PINS,
                files={k: sha(v) for k, v in sorted(files.items())})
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
    cli.add_argument("--arm", choices=ARMS, default="gae")
    cli.add_argument("--stage", help="Fresh private trial name. Omit for a read-only plan.")
    args = cli.parse_args()
    print(json.dumps(build(args.arm, args.stage), indent=2))
