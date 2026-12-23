# SIGNAL-01 through SIGNAL-03 · Learning from complete Silent runs

The user authorized three sequential diagnostic screens on 23 December 2026. The queue opens at 23:30 Europe/Stockholm, after [KICK-03](../kick03/README.md) finishes its v256 evaluation and releases the workstation. A late handoff defers the first start. The private control directory is `artifacts/signal-queue-20261223`. The queue owner handles execution and reporting. An independent recovery agent checks progress. No production changes, promotion, long training comparison or use of final evaluation seeds.

## Shared design

Use the frozen raw [KICK-02](../kick02/README.md) v128 starting point for the available behavior and optimizer state. Pin one policy before sampling and use it throughout. Verify its receipt, native actor, simulation bundle, public command bindings and private training contract. Use complete natural v0.114.0 Silent A10 games, with distinct fresh training seeds by screen and split. Keep the public actor search-free. Never give it hidden state, seed information or solver outputs. Count deaths and caps as losses. Report failures separately and preserve each seed and its assignment through retries.

Budget all simulator commands including smoke checks, failures, replays, branches and confirmations. Reserve room to finish open games at the cap of 3,000 commands per game. Count all CPU, GPU, rollout, scoring, fitting and recovery time. Separate fresh starts, practice, seed replay and inherited training in the report. Use one game seed as the randomization and inference unit. Include games with no exposure in population effects. Freeze analyses before scoring and report 95% intervals. Wide intervals are inconclusive. The [evaluation contract](../../evaluation.md) still governs any later claim of strength.

## SIGNAL-01 · Can an ordinary game identify a useful policy update?

Target 8M decisions. Allow up to 12M only for a precision extension declared before reading effect signs. Use frozen stochastic play at T = 0.5. Record the full behavior probabilities after every mask, bias and temperature change, including forced actions. Join every retained decision to its final outcome. A selected log probability alone cannot center an arbitrary direction.

Split by seed into fitting and independent scoring halves. On fitting games only, fit a small public action readout on frozen features. Center each action score against the true behavior distribution and regress the sum across a game on terminal victory minus a pre-run baseline. Compute one actual matched PPO update on an isolated model copy from fitting data. Keep the full rule and state of the reference update documented. Freeze both directions before scoring. Report any mismatch with production separately.

For a fixed direction, let z be the selected change in sampling logits minus its behavior mean on the menu. The local win derivative is the mean over games of the sum of z times the terminal outcome minus the pre-action baseline, with the subtraction inside the product. For the readout also score the held-out improvement in squared loss against the pre-run baseline. Compare directions at common root mean square of the game score, including unscaled macro and combat contributions.

Compare uncertainty of the same derivative with a constant baseline, public and pre-action privileged forecasts, then a future-action control variate. Subtract only later behavior-centered corrections. Fit forecasts, corrections and shrinkage independently of scored games. Use only action-independent pre-existing information for the private baseline. Report sampling variance times total cost, separate from predicted win gain. Retire a readout if the held-out gain's upper bound is nonpositive or it convincingly loses to PPO. A positive sampled derivative still requires later greedy validation.

## SIGNAL-02 · Does greedy combat change strategic preferences?

Cap 5M decisions. Use the first natural rest menu with both legal Smith and Heal actions. Follow the frozen greedy policy to that public trigger. Randomize both the strategic action and the subsequent combat policy independently with fair assignment. Continue all later strategic choices, including the upgrade selection, with the same greedy public policy. Choose combat greedily or sample at T = 0.5 for the rest of the run. Log the assignment probabilities. This four-cell design uses one full trajectory per start. It needs no simulator clone.

Estimate the Smith minus Heal difference under greedy combat minus the same difference under sampled combat. Report each contrast, reach, uncertainty and any evidence of changed rankings. Distinguish a general combat improvement from an interaction. Do not infer the best deck policy from one family. The [prior campfire swap](../../archive/schema13/schema13-campfire-swap.md) changed policies and did not isolate this interaction.

## SIGNAL-03 · Can deliberate exploration recover a neglected choice?

Cap 5M decisions. Use one opportunity per natural game. Predefine the suppressed-card family from the [prior offer audit](../phase3/cards.md). Use the first comparable Tactician or Reflex after a discard marker, or Burst after a poison-skill marker, where the incumbent would skip. Freeze the exact public markers and deterministic tie-break before sampling. Randomize the legal acquisition versus the incumbent skip with equal probability. Keep the same greedy continuation on both arms. Log propensities. No selection by eventual win or loss.

Fit a small public selector on a separate seed split. Score it on independent randomized games against always skipping and always taking the proposed card. Use the recorded randomization probabilities, report a direct randomized estimate alongside any adjusted estimate, and include all non-triggering starts in the total. Count rescued and displaced wins only when genuinely paired outcomes exist. Report reach, effective sample sizes and uncertainty. Low exposure or wide intervals leave the question open.

## Closeout

Record a per-stage verdict and evidence paths before advancing. A negative scientific result still permits the next independent screen. A safety stop halts the queue. Register results and reconcile the [roadmap](../../roadmap.md) and [backlog](../../ideas.md). The maximum combined allocation is 22M decisions. Unused budget does not transfer between screens.
