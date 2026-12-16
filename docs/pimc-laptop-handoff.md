# Laptop handoff · PIMC on Omarchy

**14 December 2026 · PIMC-06, planning only.** The next owner works on the laptop, an Arch Linux / Omarchy Lenovo Yoga Slim 7i with 32 GB RAM according to the user. CPU model, sustained performance and power limits are unverified. There is no measured laptop-to-Helmer ratio. The laptop is also a daily driver. The first deliverable is a small, responsive local GUI and a safe, resumable CPU worker. Neither has been built yet.

## Start here on the laptop

Read [project status](../PROJECT_STATUS.md), [active training rules](../AGENTS.md#active-main-run), [scaling pilot](archive/pimc/pimc-scaling.md) and [reference design](archive/pimc/pimc-reference-design.md). Keep Helmer training Schema 14 continuously. Do not start a second trainer, touch Helmer flags, change its scheduled jobs or share its writable run directory. No GPU required. Run locally with the owner's account, no network listener. Do not need a continuously running agent.

For a new checkout use the owner's GitHub access. In an existing checkout check for edits first, then fast-forward a clean main branch. Never reset local work.

```bash
git clone https://github.com/jagenmark/STS2ML.git
cd STS2ML
git rev-parse HEAD
lscpu
free -h
df -h .
python --version
dotnet --list-sdks
dotnet --list-runtimes
pkg-config --modversion openblas
```

Record missing dependencies rather than assuming a Windows environment. Check the installed game's version, local host sources and Python dependencies. Use a project virtual environment. Check CPU affinity and core topology before choosing workers. Start with one worker and one BLAS thread, then try two and four if the machine remains responsive, plugged in and thermally stable.

## First milestone · user controls before heavy jobs

- Build a desktop window, for example Python Tk with a separate worker process. Visible Start, Pause, Resume, Stop and a CPU worker limit. Swedish UI, English documentation. Show job, model, method, progress, ETA after calibration, recent error, disk and RAM headroom. No automatic start on login.
- Default to one low-priority worker. Offer a light profile for concurrent use and a configurable plugged-in profile. Pause on battery by default. Allow an immediate request to stop even during a long search. Check cancellation between simulations. Close child hosts on exit and verify that no owned processes remain. Never terminate unrelated processes.
- Use a laptop-local lock and output root outside tracked files. Atomically save completed paired worlds with hashes. On pause keep completed work, discard an interrupted unit and repeat it deterministically on resume. Stop closes the job without deleting results. Never combine different model, code, runtime or seed manifests.
- Test controls with a fake job first, including double Start, closing the window, interrupted writes, crash and resume, and changed manifest rejection. Verify controls with one real world before unattended runs. Do not schedule a large panel yet.

## Port and validate before comparing policies

The existing [runner](../scripts/archive/pimc/pimc_scaling.py) and [isolated host](../scripts/archive/pimc/pimc_scaling_host.py) are **Windows and Schema 13 v22016 specific**. They require a Helmer pause digest and local artifacts. Do not run these commands unchanged, fabricate STOP files or weaken Helmer's checks. Introduce a separate fail-closed laptop entry point with local ownership, resource and cancellation checks. Keep at least 10 GiB disk free and room for the desktop. Calibrate per-worker memory including both simulator processes.

1. Inventory required inputs. A clone alone does not include game binaries, generated runtimes, private saves, model weights or frozen panels. Obtain a matching game installation locally and a **read-only, explicitly exported** Schema 14 snapshot from Helmer. Pin SHA-256 for the public EMA actor, vocabulary, shape, host version, public encoder, action binding and native build. No optimizer, private critic inputs, live log stream or credentials. Use the user's approved private transfer channel. Never commit these inputs.
2. Build the matching .NET combat host on Linux. Check [enemy parity](schema14-enemies.md). Port [native inference](../experiments/silent_online/public_ppo/schema14_native.c) and its loader to a Linux shared library with compatible OpenBLAS. Use the portable path first, no AVX-512 assumption. CPU Torch is a useful parity reference. Check whether a Linux build of the compiled encoder is available.
3. Adapt [PIMC](../experiments/silent_online/public_ppo/pimc_v2.py) to Schema 14 and validate the leaf scorer. The public actor alone does not supply a critic. If a public value fallback is required, export and verify it separately or explicitly use terminal rollouts. Never feed future content to public search. Verify ordered legal commands, visible history, state and action digests, logits within stated tolerance, restore and identical prefixes before intervention. Stop on divergence.
4. Use new Schema 14 entries for current-policy claims. The historical 16-position panel may start mid-fight. Keep it separate. Prefer true encounter openings on fresh independent games and freeze the panel before looking at search gains. Use paired worlds and policy RNG streams. Run four calibration worlds first, record actual costs and report whether expansion is justified.

## Research sequence

1. Compare sampled and greedy EMA, then PIMC 1×, 4× and 16× at the same eligible decisions through combat exit. Scale world counts only initially. Count actual simulations, model calls, simulated decisions, restores, elapsed and CPU time, median and p95 latency. Track survival separately from HP and potion differences among paired survivors. Keep entry HP, deck, enemy, act and source game. Include caps, failures and unsupported states.
2. If useful, tune depth, breadth, turn eligibility, sampling, switch threshold and simulation budgets with Bayesian optimization. Keep a held-out panel. Report the strength versus cost Pareto frontier. Calibrate finalists on identical inputs on Helmer only in a coordinated window. Relative speed can change across architectures, particularly with different batching or vector kernels. Never extrapolate from a single speed ratio.
3. For selected losses try a deeper public reference, then an isolated perfect-information diagnostic as specified in [PIMC-07](archive/pimc/pimc-reference-design.md). A replayed win establishes feasibility only. A failed search is inconclusive. Keep privileged outputs out of policy training and Expert Iteration labels.
4. Track each enemy across frozen checkpoints on matched entry states. Combine exposure, mortality, HP loss, consumable use, improvement per million decisions and the gap to public search. Separate trends on natural games from fixed-entry comparisons. A search gap suggests headroom, not the causal benefit of extra practice. Verify transfer on fresh full games before changing training.

Return only compact reports, manifests and reproducible commands to the coordinator. Report the first blocking dependency, observed one-worker cost and recommended desktop settings before scaling. No change to training or practice allocation is implied.
