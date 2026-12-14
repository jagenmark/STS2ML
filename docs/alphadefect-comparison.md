# What AlphaDefect's Silent run can tell us

**Keep Adam as the control.** The most informative comparison for a mature STS2ML player concerns how far each update moves from its starting policy. AlphaDefect also suggests experiments with gradient accumulation and combat practice. Its history gives little reason to switch optimizers mid-run.

This **12 December 2026** review compares the historical STS2ML v21618 boundary on game v0.114.0 with AlphaDefect Silent v26428 on game v0.111.0, trained 9–12 November 2026. Operating instructions belong in [Active Main Run](../AGENTS.md#active-main-run). The external links below pin revision `51b6ccba61d181740a040be0d76874a8f72ad544`. Use the [Silent configuration](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json) and its versioned code alongside the [paper, Tables 3–4 and Appendix C](https://arxiv.org/pdf/2611.31076).

## Compare like measurements

AlphaDefect reports **71.2% greedy and 73.6% with Act 3 boss search** for EMA on 1,000 fresh RV1 seeds. The earlier W1 search result was 74.0%. The [result tables](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/README.md) identify both pools. [Routine evaluation](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/data/README.md) instead used raw greedy play on 384 recurring P1 seeds per round. Neither estimates the sampled win rate of a training actor.

By v26428 Silent had logged about 1.33 billion decisions. STS2ML inherited Schema 12 weights. Version numbers hide both data volume and initialization. Locally, [REG-01](schema13-win-trend.md) found a 1.80 percentage point decline in sampled fresh training wins and a 3.22 point decline across two frozen raw comparisons on 2,048 paired seeds (95% interval −4.64 to −1.81). That evidence concerns specific policies. It cannot identify a causal hyperparameter or establish the strength of the paused EMA.

## Effective updates and EMA

The following arithmetic uses the two historical endpoints, two complete PPO epochs and nominal batch sizes. Actual intake can vary at segment boundaries. An early epoch stop also changes the step count.

| Quantity | STS2ML v21618 | Silent v26428 |
|---|---:|---:|
| Collected decisions per generation | 24,576 | 131,072 |
| Minibatch × accumulation | 1,024 × 1 | 4,096 × 2 |
| Decisions per optimizer step | 1,024 | 8,192 |
| Steps per generation | 48 | 32 |
| Applications of EMA decay 0.999 per generation | 48 | 1 |
| EMA half-life in generations | 14.4 | 692.8 |
| EMA half-life in collected decisions | 0.355 million | 90.8 million |

The [local learner](../experiments/silent_online/public_ppo/ppo_learner.py#L832) advances [EMA](../experiments/silent_online/public_ppo/schema10_torch.py#L130) after optimizer steps. [Silent advances it once after training the batch](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L1298-L1311). Divide `log(0.5) / log(0.999)` by applications per generation, then multiply by collected decisions per generation. At constant settings STS2ML took eight times as many steps per collected decision and Silent smoothed over 256 times as many decisions. Both ordinarily collected with raw weights. A slower shadow can conceal recent changes and does not directly stabilize those actors.

The [Silent history, decisions 1–2, 8, 11 and 17](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/20_silent.md) records three useful confounds.

- At v18638 and v23321 rollout targets doubled from 32,768 to 65,536 to 131,072 while **both** learning rates halved each time. Routine clears rose from roughly 29% to 47% and 53% to 63%. The effective minibatch remained 4,096.
- At v24722 accumulation doubled and raw weights were replaced by EMA together. Optimizer state survived. Fully simulated training clears rose from 48.48% to 53.07% and approximate KL fell from 0.0051 to 0.0031. Neither intervention has an isolated effect estimate.
- EMA led raw by about 0.6 points at v24721 and 4.8 points at v26428 on W1. A longer averaging window deserves a separate offline comparison across phases.

## Timing, lag and policy movement

**Throughput.** Silent used 336 environments with GPU inference and asynchronous queues. The [learner timer](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L1298-L1316) divides counted steps by elapsed time between rate samples. [Collection time](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L879-L939) measures learner intake while actors can work concurrently. Locally, [warm intervals](schema13-ppo-cost.md) run from learner start to learner start, pairing update `t` with collection `t+1`. Summing learner and actor times double counts overlap. Report elapsed time, decisions and fully simulated games separately when practice or skipped fights change.

**Policy age.** Across [4,507 local updates](schema13-critic-timeline.md) from v17111 through v21617, [the actor was one version behind](../experiments/silent_online/public_ppo/critic_timeline.py#L62). Learner v21504 fit actor v21503 data and published v21505. Silent normally split runs at map decisions after at least 64 steps. It [filtered decisions individually](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L907-L919) at ages 0–6, allowing older decisions in segments of at least 1,000 steps. Its [logged lag](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L1416) averages the age of the **last decision of completed episodes** relative to the pre-update learner. The published CSV omits the detailed `lag_split`.

| Last version of 500-update window | Mean logged lag | Approximate KL | Clip fraction |
|---|---:|---:|---:|
| v18637 | 0.659 | 0.00885 | 8.21% |
| v23320 | 0.488 | 0.00707 | 6.67% |
| v25221 | 0.392 | 0.00305 | 2.96% |
| v26428 | 0.388 | 0.00355 | 3.34% |

These are unweighted means of update summaries from the [Silent learner log](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/data/training/learner_log_silent.csv.gz). Sort by time and separate superseded branches before selecting windows. The final 0.388 cannot estimate mean age over trained decisions. The [release notes for the logs](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/data/README.md) exclude raw value probes, so these aggregates cannot rule out alternating policies.

**KL.** [Silent](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L1149-L1189) estimated movement during minibatches, excluded certain forced exploration rows and stopped after an epoch above 0.045 mean KL. Both epochs ran throughout the last window. [Local diagnostics](../experiments/silent_online/public_ppo/ppo_learner.py#L849) compare the fitted policy to the actor. On [fixed local combat menus](schema13-critic-stability.md), exact forward KL from that actor averaged 0.05452 before fitting and 0.00401 afterward. The raw mean value changed direction 63 times in 63 opportunities. Track movement from both actor and starting learner on identical states across consecutive versions.

## Optimizers and failed transfers

[Muon](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/muon.py#L19-L34) handled 44 hidden matrices, about 43% of Silent parameters. It split Q, K and V and selected large linear weights excluding final sequential outputs. Adam retained embeddings, small projections, output layers, biases and normalization. [AdamW](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L750-L766) belongs to an optional win predictor. Neither this PPO pair nor [local Adam](../experiments/silent_online/public_ppo/ppo_learner.py#L28) tests decoupled weight decay.

Silent started with Muon at 0.0006 and Adam at 0.0003, eventually reaching 0.00015 and 0.0001. Its fast start lacked a Silent Adam control. The [Regent trial, decisions 25 and 27](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/19_regent.md) is closer to a late switch. Matching policy KL suggested Muon near 0.00055, but relative encoder updates grew 2.6–4.5 times and training clears fell from about 51–54% to 46–48%. Lowering Muon to 0.00025 restored roughly 51% with no clear gain. The team restored v54603 including Adam and EMA.

## What the models learned from

- **Full runs.** The [pinned configuration](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json#L39-L60), [terminal code](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/actor.py#L1299-L1334) and [local reward components](../experiments/silent_online/public_ppo/pipeline_state.py#L20) agree on the major milestones. In order, floor, Act 1, Act 2, first Act 3 boss and victory paid +0.02, +0.10, +0.50, +1.50 and +4. Silent split the last amount into +2 and +2. Its history describes +0.5 for Act 1, so use the pinned configuration for this endpoint. Potion discard and stall handling still differ.
- **Practice.** Half of Silent's environments played full runs. Within [combat practice](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json#L66-L89), boss shares were about 6%, 12% and 34% by act, with 33% other snapshot slots and 15% random-deck slots. See the [actual sampling branches](#silent-practice-sampling) for additional synthetic bosses and fallbacks. The [paper's sampling rule](https://arxiv.org/pdf/2611.31076#page=7) favored uncertain Act 3 pairs with weight proportional to `[p(1−p)]³` for estimated win probability `p`. Practice rewards included outcomes, HP changes and partial boss damage credit. Environment shares, episode draws, local replay probabilities and percentages of decisions have different denominators.
- **Critics and exploration.** Both used undiscounted returns and GAE λ 0.95. Silent trained [scalar and distributional heads](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/train.py#L1072-L1085). Logged `hl_beta` was zero in these windows, leaving scalar predictions in use. Its [privileged value path](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/model.py#L487-L515) included pre-generated future content hidden from the policy. The [Schema 14 decision](schema14_design.md#training-only-information-and-macro-credit) keeps the policy public and adds a training-only value path. Silent also used higher macro entropy and targeted event exploration. These are separate hypotheses.
- **Withdrawals.** [Silent decisions 12–14 and 20–21](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/20_silent.md) reversed longer segments after sampled play worsened, despite mixed greedy evidence. Predicting near-certain fight outcomes increased full runs per hour by about 33% with no clear strength gain. Skipping every eligible fight in permitted runs hurt late boss practice and was withdrawn.

## Implications for STS2ML

1. **Separate the two feedback effects.** [Refreshing targets](schema13-critic-update.md) largely removed value reversal but left 73–79% of combat policy retracing. [Freezing the clipping reference](schema13-ppo-reference.md) reduced retracing and also shrank total movement. The [local timing trial](schema13-ppo-cost.md) cost 4.63% of warm throughput. Only replicated equal-time training with paired, held-out games can establish a strength gain. The link between oscillation and lost wins remains open.
2. **Isolate accumulation.** Hold rollout size, initial raw and EMA weights, optimizer state, learning rate, lag and reward fixed. Match EMA decay per collected decision. Report gradient norms, both KL references and outcomes per hour. The [earlier local batch comparison](../AGENTS.md#active-main-run) changed two sizes together and its win interval included zero.
3. **Test practice separately.** Count unique encounters, fully simulated runs, macro decisions and downstream boss entries per hour. Evaluate on complete games without skips. Check missed deaths, HP and potions before considering shortcuts.
4. **Keep capacity and optimizer trials independent.** Silent used six transformer layers at width 256 with four heads, compared with four layers and eight heads at the same width locally. A [residual depth trial](schema14_design.md) would need its own cost control. Reserve Muon for a controlled fresh start. No comparison here justifies a main-run change.

## Silent practice sampling

In the pinned Silent configuration, shares are targets per practice draw. The [sampler](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/curriculum.py#L80-L115) selects a boss act first. With all pools populated, 25% of Act 1 and Act 2 boss slots use generated decks, adding 4.5 percentage points to the 15% mix for a nominal 19.5% synthetic share. Act 3 prefers real openings, including direct second-boss starts and linked pairs. Missing boss pools generate a fight in the requested act. Missing non-boss snapshots fall back to Act 2, then mix. The nominal 19.5% is neither an observed decision share nor a historical schedule.

The [mix and deck generator](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/curriculum.py#L222-L277) gives neglected cards exposure in ordinary and elite fights. Acts are drawn 40/40/20 with 40% elites. From the A10 starting deck remove up to 1/2/3 basic attacks or blocks, add 5–9/11–16/17–23 class cards with rarity weights 55/35/10, roll upgrades at 15/35/55%, draw 1–3/3–6/5–9 relics before deduplication and 0–2 potions, and sample 50–100% starting HP. This models size without drafting for synergy.
