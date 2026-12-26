# RL-05 · Paired campfire decisions

The [fixed-menu comparison](schema13-boss-crossover.md#changes-in-expected-choices) found a change in upgrade preference. To estimate its consequences, hold the game and frozen player fixed at a legal campfire. Force HEAL as the baseline or SMITH as the alternative. Let the same EMA policy select the upgrade and all subsequent actions. The primary contrast is the paired difference in final A10 wins, SMITH minus HEAL.

## Status and decision

The [runner](../../../experiments/silent_online/public_ppo/counterfactual_run.py), [branch logic](../../../experiments/silent_online/public_ppo/counterfactual.py) and [export](../../../experiments/silent_online/public_ppo/counterfactual_report.py) are isolated from PPO. This handoff used one CPU thread and synthetic fixtures only. No weights, simulator or GPU were used. Run the [tests](../../../experiments/silent_online/public_ppo/test_counterfactual.py) from the repository root.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/test_counterfactual.py -v
```

In a separately scheduled engine check, budget one serial CPU host at a time, two new seeds, at most one eligible site per seed and two repeats per arm. Each path has a 3,000-decision limit including the original prefix. Require a captured site, exact replay checks, a confirmed upgrade on every SMITH branch and clean terminal receipts for all pairs. Stop at the first discrepancy. No site or any cap makes the check inconclusive. Keep the tool isolated until the failing case is understood. This small panel tests the procedure only.

Before any larger study, predeclare seed counts, repeats and a budget for an independent test of preference prediction. Freeze the predictor on the training split. On untouched test seeds compare its chosen arm with HEAL and with the frozen policy restricted to these two choices. Require a positive lower paired 95% bound against both before proposing a separate equal-time auxiliary-loss trial. Otherwise retain ordinary PPO. Eventual adoption requires improved unaided play on fresh games.

## Later engine check

Use the workstation's CPython 3.14 actor environment with NumPy, the materialized certified source, game assets, staged .NET 9 SDK, Schema 13 native CPU library and a readable EMA checkpoint. See [the saved run](../../windows-workstation.md#run-settings) for dependencies and [storage and timing](../../windows-workstation.md#experiment-storage) before scheduling. The paths below pin a reproduction case. No supervisor, boundary edit, training directory output or STOP change is involved. Keep the local captures private.

```powershell
$script = "experiments/silent_online/public_ppo/counterfactual_run.py"
$common = @(
  "--checkpoint", "artifacts/public-ppo-schema13-v114-main/train/v21618.npz",
  "--runtime", "artifacts/public-ppo-schema13-v114-fast18b",
  "--dll", "artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll"
)
$dir = Join-Path $env:TEMP ("rl05-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $dir | Out-Null
py -3.14 -B $script capture @common --save-backed --first 0 --seeds 2 --sites 1 --cap 3000 --out "$dir/private"
if ($LASTEXITCODE) { throw "Capture failed" }
py -3.14 -B $script play @common --source "$dir/private" --repeats 2 --out "$dir/results"
if ($LASTEXITCODE) { throw "Branch check failed" }
Get-Content "$dir/results/summary.json"
```

Both subcommands launch a game host. Use fresh output directories outside the checkout with more than 11 GiB free before launch. The runner checks the 10 GiB reserve on each output file. In save-backed mode each command builds the existing clone helper in its own temporary directory. Capture calls `capture_continue_save` on map departure and `snapshot_saved_encounter` at the decision. Replay checks the private RNG seed and passes the compressed save, ordered relic metadata, map entry commands and policy memory to `restore_game`. Omitting `--save-backed` selects `snapshot_game` and native command replay from the beginning instead. Replay follows the manifest. Neither mode edits the host or installs a new runtime.

## What makes a valid pair

1. Sample ordinary trajectories from the separate `RL05_CAMP_` seed family. On each floor inspect only the first rest menu. Take the first requested sites with both actions legal, without filtering on disagreement, HP, outcomes or the policy's favorite. Keep no-site and capped source attempts in the denominator of capture coverage.
2. Freeze the snapshot before advancing the source. Check SHA-256 identities for the checkpoint, runtime manifest, host, actor, selected code and capture. Use only locally generated, trusted captures. Checksums detect drift, not malicious input. For every restore compare observation digest, memory, ordered actions and arguments, encoded board, candidate bytes, priors and action probabilities. First replay up to four original draws and compare their inputs, commands and resulting digests. This is a bounded check of visible behavior. It cannot certify hidden state equivalence.
3. Restore a fresh copy for each arm and repeat. Use a single-use legal ticket for each action. Resolve SMITH through the real one-card prompt. Match ordered candidates against upgradable deck positions including duplicate copies. Require exactly the selected copy to gain one upgrade. Extra rest actions such as Miniature Tent remain under policy control. The effect includes these follow-up decisions.
4. Sample each categorical choice by inverse CDF from 53 bits of SHA-256. Separate source draws keyed by seed and step, the SMITH-only upgrade draw keyed by seed, site step and repeat, and common continuation draws keyed by those same values plus the zero-based continuation index. No arm key enters the shared draws. Repeats vary policy sampling while retaining the same hidden game seed. Later menus can differ, and matching draw indices need not represent the same task. Receipts record shared and unmatched draws and the first visible differences in actions, menus and subsequent states. The host does not expose per-command RNG consumption here. Never infer synchronized game randomness from paired policy draws.

## Reading the files

- The private manifest lists captures, source status, elapsed time and bytes. The results protocol pins identity and repeat count. Receipts include root HP, act, deck, relics, menu and probabilities, chosen upgrade, resources after the forced choice and at the next observed map and end, potion usage, step counts, timings and terminal evidence. A win needs two distinct Act 3 boss floors with playable combat. Abandonment, an unverified win or a host fault stops replay with a failure receipt and no targets. Treat only a folder with a final summary as complete.
- Each split has separate inputs and targets joined by an opaque site key. Decode board and candidate strings from base64 and priors as FP32. Arm indices refer to the full legal list. Only these pre-choice fields belong in a model. Keep identifiers, frozen probabilities, upgrades, future observations, scores, private saves and branch commands out of inputs. Use only the training files for development. Never feed these trajectories into on-policy storage.
- The stable seed hash assigns about one fifth of seeds to test, including all sites and repeats. For each site average paired binary differences across repeats. Average sites within seed and give seeds equal weight. The summary gives raw pair counts including caps, separate split estimates with 2,000 seed bootstrap resamples and a conservative bounded 95% Hoeffding interval for independent seed means in [-1, 1]. A single seed has no bootstrap interval. A degenerate bootstrap does not establish equivalence.
- Count caps as losses in the primary diagnostic. Also show complete-only results and withhold the entire capped seed from preference export. This exclusion can select easier games. Per-site bounds apply only to policy sampling at a fixed game state. Emit a directional preference only when this bound excludes zero. With two repeats even two matching wins leave the direction unresolved. Retain the signed estimate and paired counts for auditing.
