"""Plan or stage one private REG-07 learning-rate arm without starting any workers."""

import argparse
import json
from pathlib import Path
import re
import tempfile

import reg07


BASE_LR = 5e-5
ARMS = {"control": (1, BASE_LR), "ga4-1x": (4, BASE_LR),
        "ga4-2x": (4, 2 * BASE_LR), "ga4-4x": (4, 4 * BASE_LR)}


def sources(arm):
    factor, lr = ARMS[arm]
    files = reg07.sources(factor)
    timed = files["ppo_timed.py"].decode()

    def replace(old, new):
        nonlocal timed
        if timed.count(old) != 1:
            raise ValueError(f"Unexpected REG-07 source around {old}")
        timed = timed.replace(old, new)

    # The standard resume path restores both Adam states before overriding
    # the main optimizer's rate. The separate pre-fight optimizer stays fixed.
    anchor = "        setup_head(net, opt, saved)"
    replace(anchor, anchor + f"""
        if (not saved or "prefight_adam" not in saved or "prefight" not in saved
                or lr is None or positive_learning_rate(lr) != {lr!r}
                or any(g["lr"] != {lr!r} for g in opt.param_groups)
                or any(g["lr"] != {BASE_LR!r} for g in opt.prefight_adam.param_groups)
                or saved.get("reg07_lr_arm", None if "reg07_factor" in saved else "{arm}") != "{arm}"):
            raise ValueError("Invalid REG-07 learning-rate resume")""")
    replace('    elif saved and "prefight" in saved:', '    else:')
    replace("adam=opt.state_dict(),", f'reg07_lr_arm="{arm}", adam=opt.state_dict(),')
    anchor = '            result["learning_rate"] = opt.param_groups[0]["lr"]'
    replace(anchor, anchor + f'''
            result["reg07_lr_arm"] = "{arm}"
            result["prefight_learning_rate"] = opt.prefight_adam.param_groups[0]["lr"]''')
    compile(timed, "ppo_timed.py", "exec")
    files["ppo_timed.py"] = timed.encode()
    return files


def build(arm, trial=None):
    files = sources(arm)
    factor, lr = ARMS[arm]
    spec = dict(experiment="REG-07", arm=arm, factor=factor, learning_rate=lr,
                prefight_learning_rate=BASE_LR, start=21618, microbatches=48,
                optimizer_steps=48 // factor, effective_minibatch=1024 * factor,
                ema_step_decay=.999 ** factor, inputs=reg07.PINS,
                files={name: reg07.sha(data) for name, data in sorted(files.items())})
    if trial is None:
        return spec
    base = reg07.BASE
    if not re.fullmatch("[a-z][a-z0-9-]{0,30}", trial) or base.resolve() != base:
        raise ValueError("Invalid trial path")
    destination = base / trial
    base.mkdir(exist_ok=True)
    if destination.exists() or destination.resolve() != destination:
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        staged = Path(tmp) / "trial"
        code = staged / "code"
        code.mkdir(parents=True)
        for name, data in files.items():
            (code / name).write_bytes(data)
        if {p.name: reg07.sha(p.read_bytes()) for p in code.iterdir()} != spec["files"]:
            raise ValueError("Invalid source copy")
        (staged / "manifest.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        staged.rename(destination)
    return spec


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--stage", help="Fresh private trial name. Omit for a read-only plan.")
    args = cli.parse_args()
    print(json.dumps(build(args.arm, args.stage), indent=2))
