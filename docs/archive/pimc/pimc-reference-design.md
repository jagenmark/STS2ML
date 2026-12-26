# PIMC-07 · How much can public combat search recover?

## Solver review, 15 December 2026

**Decision.** Prefer an offline compatibility check of CombatSolver before building a privileged reference. The [subsequent Omarchy run](../../human-combat.md) verified 16 private lines with CombatSolver 1.0.4. Keep live search, training and the laptop campaign unchanged.

### How strong is the published evidence?

[Spire Solver's English report](https://github.com/rank-Yu/sts2-solver/blob/d735845499dec20cbe5be71d21157fa334e3c6df/README.en.md) compares Spire Solver 0.2.7 and CombatSolver 0.51.5 on game 0.113.1. The author reports headless execution on the same 126 full-HP A10 fights with random decks and encounters, six characters, medium settings, four threads, smart potions and optional opening choices skipped. In that order the solvers won 103 and 102 fights. Only one ordinary encounter changed survival. Both won 36/48 elites, 19/30 bosses and the same 15/21 Silent fights. Mean Silent HP loss on joint wins was 13.7 versus 13.9. Median opening search took 1.7 versus 6.0 seconds. Nodes expanded per second and simulated actions per second have different denominators. No human, public agent or exhaustive control was reported in this comparison. These figures cannot estimate full-run strength, late Silent performance or speed on Omarchy. The two solvers share search and scoring ancestry.

### What the solvers know

The 0.114-compatible [Spire Solver importer](https://github.com/rank-Yu/sts2-solver/blob/v0.2.16/src/Import/Combat/BattleImporter.cs#L317-L336) and [CombatSolver importer](https://github.com/Torch1230/CombatSolver/blob/v1.0.4/src/HotKernel/Import/HotRootBuilder.cs#L482-L491) copy RNG streams for shuffles, monster AI, random targets, generation, selection and costs. CombatSolver also [imports the live draw pile](https://github.com/Torch1230/CombatSolver/blob/v1.0.4/src/HotKernel/Import/HotRootBuilder.cs#L303). The simulation can advance copies differently for each action sequence. An accurate prediction requires matching both the rules and RNG consumption. A public player must branch on newly observed information and cannot choose today's move using tomorrow's realized draw.

Both use bounded beam search. Inspect [Spire Solver's turn frontier](https://github.com/rank-Yu/sts2-solver/blob/d735845499dec20cbe5be71d21157fa334e3c6df/src/Core/Ai/Combat/Search/BeamSolver.cs) and [CombatSolver's transpositions and suffix replanning](https://github.com/Torch1230/CombatSolver/blob/4b70ef5ff87470330bbbf91f0f97975ac019c5eb/src/HotSearch/HotSearchCoordinator.cs). Search extensions of promising partial lines, deduplicate equivalent states and revisit weak continuations. Preserve trigger state, pile order, counters and RNG in private equivalence checks. Never expose a private state key to public action selection.

### First diagnostic

1. [CombatSolver 1.0.4](https://github.com/Torch1230/CombatSolver/releases/tag/v1.0.4) offers persistent evaluation. Its [batch loader](https://github.com/Torch1230/CombatSolver/blob/v1.0.4/tools/search/OfflineSearchHarness/SpecBatchEvaluator.cs#L811-L828) accepts setup, replay bundle or scenario request. Its [project](https://github.com/Torch1230/CombatSolver/blob/v1.0.4/tools/search/OfflineSearchHarness/OfflineSearchHarness.csproj) includes Linux paths and .NET 9. Verify dependencies, patch and bundle conversion before timing anything. [Spire Solver 0.2.16](https://github.com/rank-Yu/sts2-solver/releases/tag/v0.2.16) is a second compatible candidate.
2. Start with the lab's Decimillipede world 0 at 70 HP. Verify commands, hand, enemies, relics, potions, private piles and RNG at entry. Replay the human and solver lines in our host, stopping at the first discrepancy. Match the human 41 HP and one potion first. A newly generated deck with the same cards is insufficient. Report damage, survival, potion use and terminal state separately.
3. In the archived EMA v10176 lab traces both 1x and 4x followed sampling for four decisions before their first recorded search. Greedy shared the human first target and diverged at the next decision. Reproduce from local notes-lab attempts and campaign-v1 arms by matching opening and world index, comparing public hashes up to first divergence and checking trace columns 2-4 (zero-based draw, executed action and search proof). This does not identify a causal mistake.
4. Force a public search at those matched decisions. Log candidate inclusion, pruning and score. Inject a missing human prefix as a diagnostic only, then use the same continuation policy across candidates on fresh paired draws. Compare with a wider turn beam under equal simulated work. If the prefix vanishes, inspect generation and pruning. If retained but underrated, inspect continuation and leaf scoring. Reserve independent worlds for confirmation. Never train the public actor on future-conditioned choices.

[Multi-action planning](https://njustesen.github.io/njustesen/publications/justesen2017playing.pdf) motivates comparing turn sequences. [Gumbel planning](https://openreview.net/pdf?id=bERaNdoegnO) suggests sampling distinct candidates when the policy misses useful actions. [POMCP](https://proceedings.neurips.cc/paper/2010/hash/edfbe1afcf9246bb0d40eb4d8027d90f-Abstract.html) gives a public observation-history alternative if future uncertainty dominates. These are hypotheses for this game.

## Original design

Design review, 13 December 2026. No implementation, run or adoption decision. The [roadmap](../roadmap-2026-12-26.md#whole-fight-search-pilot) assigns whole-fight scaling to PIMC-06. Use its result to choose **one** mechanism check below. Keep standard search until a separately approved comparison supports a change.

The public reference asks whether spending more at a particular decision can improve survival with the information available to the player. The privileged diagnostic asks whether a legal winning line exists in one particular simulator world. Neither provides an optimal action label.

## What the current interfaces support

- [Root.capture, Lane.restore and search](../../../experiments/silent_online/public_ppo/pimc_v2.py) separate a public digest from the private reconstruction payload. Restore checks observation, ordered legal actions and memory. Preserve these checks, the frozen EMA, actor inputs, runtime, checkpoint discount and policy options across arms. Reject divergence before the first intervention.
- The sampled root action stays in the paired comparison in `sequential_halving`. The first entry of `halving_schedule` limits candidate count. Later entries reduce the field and add shared worlds. Increasing worlds alone cannot recover an omitted move. `beam_search` ranks openings. Its simulated continuation is no commitment to play the second card.
- `Lane.rollout` uses greedy continuation and bootstraps short forecasts. `rollout_turns` and `max_rollout_decisions` can independently truncate a line. Record which bound fired, terminal fraction and leaf contribution. A higher return can reflect the critic or later rewards even when fight survival falls.
- [Quality scoring](../../../scripts/archive/pimc/pimc_quality_eval.py) separates short forecasts from sampled continuations. [Conditional execution](../../../scripts/archive/pimc/pimc_public_sequence.py) supplies a public key, fallback and replay checks. Adapt the endpoint explicitly to first fight exit for every stage. Existing boss continuations can extend through another boss. A one-opening intervention estimates a different effect from repeated search throughout a fight.

The [previous independent checks](pimc-quality-v22016.md) found equal Act 3 win totals despite 36 gains and 36 losses. Only 10 of 256 positions passed the conditional plan gate. Require a specific failure pattern before revisiting either mechanism.

## Choose the cheapest discriminating check

Start with available PIMC-06 records. Missing traces leave a mechanism unknown. Use differences before trajectories diverge, or restore a common public root in a later approved pilot. Comparing unrelated later menus confounds search with the states it reached.

| Whole-fight observation | First check and decision |
|---|---|
| 4x and 16x improve over 1x and both policies | Count changed first decisions and paired rescues versus reversals per unit of time. Check whether 16x adds rescues beyond 4x. Prefer the cheapest supported budget for fresh confirmation. Defer tree search. |
| 4x helps but 16x plateaus or regresses | Inspect common candidates, paired margins and rank changes under independent search salts at fixed depth. Stable rankings with worse survival point toward the forecast objective. Unstable rankings justify testing extra verification only near ties. |
| Flat curve with nearly identical choices | Check eligibility, actual worlds spent, singleton menus and excluded legal actions. Audit one omitted opening at unchanged depth if coverage binds. If all relevant openings were scored, test depth instead. |
| Flat or worse despite frequent switches, especially if greedy wins | Separate gains and losses against both policies. Compare the same two openings at two and four turns. If rankings persist, compare greedy and sampled continuation at fixed horizon before widening. |
| Early choices agree but later play loses the advantage | At the first common follow-up compare opening alone with a keyed second move. If later observations already differ, audit the last shared decision instead. |
| Survival improves but paired survivors spend more potions or lose HP | Tabulate paired resource changes and potion openings. Check the same candidate set with a resource-preserving tie break on development data. Defer any claim about run wins. |
| Few discordant outcomes, opposing encounter effects or broad uncertainty | Check floor and ceiling effects, missing pairs and independent start count. Use PIMC-05 exposure only to propose new strata. Avoid choosing a winner from a favorable subgroup. |

## Public reference and information boundary

A world supplies hidden state consistent with the observed history, including unknown draw order and future random events. Respect revealed cards, known ordering and prior constraints. A private save can retain fixed hidden facts across restores. Audit which quantities actually vary and which remain fixed. Matching the public root alone cannot establish that the sampler represents the correct conditional distribution. Limit conclusions to the audited sampler and starts.

Keep the evaluation world inside the simulator. The planner receives only public observations, ordered menus and public memory. Generate planning worlds independently of the evaluation seed. Never rank with the live save, generator state, hidden pile order, world identifier, restore timing or a cache keyed by private state. If a retained private fact changes planning at an otherwise identical public history, stop and repair the sampler or narrow the claim to privileged diagnosis.

**Strategy fusion** occurs when a rollout chooses one second card in a world with a useful next draw and another in a different world before that draw becomes visible. Averaging those individually optimized returns overstates what a player can execute. Aggregate action values across worlds sharing the same public history before selecting a move. Branch only after a visible difference. For identical public histories and fixed planner randomness, swapping hidden payloads must preserve the proposed action distribution. Reverse job order and replay cold to detect stale cache effects.

The following are proposed extensions, each compared with its immediate control at matched simulator work where possible.

1. **Depth.** Freeze the opening shortlist and world indices. Compare two with four turns at the same decision cap. If both hit the cap, label the depth comparison inconclusive. Keep deeper estimates separate from shallow ones.
2. **Breadth.** Expand from four to at most eight distinct legal openings, retaining the sampled move and standard choice. Include available end-turn and potion alternatives alongside card and target variants. Log exclusions and policy ranks. Compare the best added move against the retained incumbent on fresh worlds.
3. **Sequences.** Attach at most one second card to a public response using `public_key` and `Plan.execute`. Consume the ordinary policy draw even on override. Fall back to it on mismatch. Measure coverage, actual overrides and the incremental effect against the identical opening alone. Never drop mismatches from scoring.
4. **Adaptive verification.** Keep the incumbent and one challenger. On four fresh paired forecasts accept a switch if mean reward gain minus one paired standard error reaches 0.005. If the mean plus one standard error is below 0.005, retain the incumbent. Otherwise add four pairs once and apply the lower rule on all eight. Retain the incumbent on ties or undefined uncertainty. This is a selection heuristic. Reserve independent outcomes for testing.
5. **Optional information-set MCTS.** Consider only if delayed branching repeatedly defeats the two-move plan. Sample a consistent world per simulation, share visits and action returns by full public history, expand legal actions with policy priors and branch on observed responses. Back up sampled returns across visits. Keep hidden states inside transitions. Require repeat visits to shared decision nodes and compare with flat search at equal transition cost. Stop if most paths never revisit a decision or if information consistency fails.

## Smallest proposed prototype

If depth is implicated, use **one frozen decision point per start**. Take eight independent, previously unused starts selected by a fixed public eligibility rule. Compare standard 1x with a rerank of its choice and the highest-ranked distinct finalist on four fresh shared worlds at four turns, capped at 48 decisions. Use the existing reward forecast and fixed four-pair lower rule above, without adaptive expansion. Retain standard when no alternative qualifies. Reuse the same pairs at two turns as a diagnostic control to isolate depth from resampling. Freeze all choices before outcome scoring.

Allow at most 128 additional short forecasts and 256 fight continuations (eight starts, two arms, 16 paired worlds). Use one CPU lane, no GPU, with a proposed 15-minute wall limit including baseline search. No training pause. These are future ceilings subject to coordination. Stop at the first limit, contention, restore or replay failure, leakage, stream collision or incomplete outcome. Report unfinished pairs explicitly. Do not expand an inconclusive pilot.

Use disjoint screening, search, verification and outcome streams with recorded salts and collision checks. Pair the hidden world and policy draws by decision ordinal across arms. After the opening, sample the same frozen public policy without further search. Record survival first, then HP and potion use among paired survivors, costs and caps. Include unchanged choices. Report gains and losses by start and average within-start differences with equal start weights. Resample independent starts for uncertainty, grouping related roots by source run. Extra worlds cannot replace independent starts.

Advance only to a fresh whole-fight proposal if at least two starts change choice, at least two show net rescues, the overall paired survival difference is positive and neither mean paired survivor HP nor remaining potions declines. Missing resource comparisons are inconclusive. This feasibility screen cannot establish efficacy. Freeze the resulting method before testing on new runs with equal search opportunities. A full-game claim requires independent complete games.

## Privileged diagnostic only

Use a separate offline process and output set if exact private replay becomes available and is approved. The ordinary resampled restore interface alone does not certify access to the original hidden trajectory. Freeze a specific underlying state and random streams. Allow a bounded search to inspect hidden draws and future effects, then replay its legal commands from that same state without editing outcomes or rerolling failures. Check each resulting menu and terminal survival. Never feed these lines, rankings, seeds or selected cases back into public evaluation, training or teacher labels.

- A reproduced privileged win witnesses feasibility on that world. It cannot establish that the player could identify the line or that hidden information was necessary. A public win on the same case demonstrates one executable success under that policy.
- A privileged win and public loss motivate a public coverage or information check. Different search budgets and heuristic errors can also explain the gap. A finite privileged solver provides no guaranteed upper bound.
- An unresolved case includes exhausted search, failed reconstruction and truncated play. Separate these reasons. Only exhaustive coverage of every legal continuation under a precisely fixed model and horizon could certify absence of a win there.
