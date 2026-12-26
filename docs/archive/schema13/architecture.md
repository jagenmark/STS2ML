# How Schema 13 learns a full run (historical snapshot)

> Archived on 26 December 2026. Historical only. Use [current operations](../../windows-workstation.md#run-settings) for the live run.

[Documentation](../../README.md) · [PPO code map](../../../experiments/silent_online/public_ppo/README.md) · [Workstation guide](../../windows-workstation.md)

A **lane** is one ongoing game. An **actor** drives several lanes and batches their policy requests on the CPU. A **rollout** collects a fixed number of decisions per lane, often spanning parts of several games. A **generation** advances the learner by one rollout, which can involve multiple optimizer steps. The [active run record](../../windows-workstation.md#run-settings) specifies the deployed model, process counts and optimization settings.

```text
Windows supervisor (ppo_long.py)
  └─ timed segment (ppo_timed.py)
       ├─ CPU actors ⇄ headless C# game hosts
       │     │
       │     └─ rollout shards ────────────────┐
       │                                       ▼
       └─ behavior weights ◄──────────── PyTorch learner
                                               │
                                 raw + EMA weights, optimizer
```

The segment coordinator also collects lane snapshots and episode receipts. It publishes restart boundaries separately from the stream of weights that actors consume.

## From the host to a legal choice

The patched v0.114.0 host implements game rules and transitions. Before collection, [runtime verification](../../../experiments/silent_online/public_ppo/ppo_timed.py) checks observation compatibility, the game assembly against the ID catalog, the library junction and the manifest's file hashes. Schema 13 is a model version. Its host can still describe the observation format with an earlier schema number.

The Python bridge projects the visible state, legal commands and public history into a decision. A card play binds the command to the specific hand card and target. A shop purchase binds it to an offer. Physical potion slots can differ from the command indices for occupied slots. Public counters and previews are useful features even when multiple objects share an ID.

| Information | Where it belongs |
| --- | --- |
| Visible entities, announced intents, public pile contents, legal actions and past commands | Actor input and corresponding learner input |
| Run seed, hidden draw order, private saves and restore digests | Engine, replay and integrity checks only |
| Encounter identified after entering a room, eventual combat HP and run outcome | Training labels computed after the decision |
| Simulated continuations and search rankings | Separate search and feedback experiments |

For example, the actor picks a map node before the host reveals the exact fight. [Pre-fight supervision](../../../experiments/silent_online/public_ppo/online_prefight.py) retains the original map observation and chosen action, obtains an encounter ID after entry and records death or surviving HP after combat. That label travels separately from the map policy's inputs.

## What the transformer scores

The encoder turns public fields into typed records with roles and versioned model IDs. Related records are pooled into entities. Board attention contextualizes entities within a state, while command history supplies information about previous decisions. The policy scores legal candidates using their own features, references to board entities and shared context.

Schema 13 reuses the Schema 12 wire format. Its [deck plan](../../../experiments/silent_online/public_ppo/schema13_features.py) lets each candidate attend to individual cards in the permanent deck. For eligible rewards, shops, rest sites, card selections and map choices, two offers can assign different importance to the same card. The plan skips combat, single-choice menus and empty decks. A normalized context residual also contributes to scoring. Optional experiments can change the eligible phases.

The native CPU actor, NumPy reference and PyTorch learner implement the same inference contract. The learner also trains auxiliary predictions for combat HP, incoming damage, remaining floors, clearing the next boss and winning the run. Clean episode outcomes can supply delayed targets for earlier macro decisions. Training-only heads stay out of native inference.

The [auxiliary label audit](schema13-aux-coverage.md) counts each original decision once per target. The buffer can recover the first eligible macro observation on a floor. Combat observations receive no delayed outcome labels. The ordinary heads share their per-output denominators with the delayed rows. Pre-fight risk and survivor HP each use a separate minibatch mean. The logged auxiliary norm samples the final optimizer step.

## What enters a rollout

Fresh runs, encounter practice and seed replay answer different training needs. [Replay bookkeeping](../../../experiments/silent_online/public_ppo/encounter_replay.py) tracks eligibility and reuse.

| Source | Starting state | Consequence |
| --- | --- | --- |
| Fresh play | A new run | Supplies ordinary progression, outcomes and eligible practice examples |
| Save-backed encounter replay | A saved entry to a difficult encounter | Repeats a fight with the original deck and resources. The first Act 3 boss can lead into the second on the same host state. |
| Seed replay | Floor one of an eligible seed | Replays early decisions with the current policy. Sampling favors encounter groups with higher estimated mortality. |

An actor sends encoded observations, legal candidates, selected actions, behavior log probabilities, values and trajectory information. The learner validates actor identity, rollout ID, behavior version and weight digest. [Shard transport](../../../experiments/silent_online/public_ppo/rollout_shard.py) supports shared memory and disk. CRC checks protect the stored arrays. Lossless packing reduces transfer size while retaining FP32 field values.

## How learning crosses a combat boundary

[Split credit assignment](../../../experiments/silent_online/public_ppo/schema10_credit.py) runs generalized advantage estimation separately for combat and macro choices. Suppose a map choice leads to a fight and then a reward screen. The map decision receives the intervening fight rewards and bootstraps from the next macro state. Combat decisions receive their own per-step advantages. If the rollout ends mid-fight, the macro continuation critic estimates the unfinished interval.

The learner standardizes advantages separately for each domain and applies the PPO clipped objective. The value heads learn distributions over return bins using Gaussian-smoothed targets (HL-Gauss). The actors consume their expected values. A live decision-limit failure carries a penalty and zero bootstrap. Ordinary replay truncations retain their bootstrap. The [run record](../../windows-workstation.md#run-settings) specifies numerical rewards and loss weights.

## Why a restart needs two weight files

During steady-state overlap, the learner updates `W[g]` to `W[g+1]` using rollout `g`, collected with `W[g-1]`. Meanwhile actors can collect rollout `g+1` using `W[g]`. A fresh start without a previous version uses the initial weights first. Half-speed pacing can postpone dispatch under memory pressure while preserving the choice of behavior weights.

On diagnostic updates the learner compares recorded log probabilities and critic values with predictions from the **behavior** model. Comparing those rows only against the newest model would conflate policy drift with implementation differences. Adam updates the raw weights. The learner also maintains an exponential moving average (EMA) for frozen evaluation.

A resumable boundary includes the current **and previous** weight digests, optimizer state, actor snapshots and replay state. Lane snapshots are stored in pairs so a change in process grouping preserves lane identity. The [supervisor](../../../experiments/silent_online/public_ppo/ppo_long.py) validates a published boundary before continuing. A single weight file suffices for some evaluations but cannot resume an overlapping training run.

New boundaries also preserve the protocol snapshot and optimizer digest. The [storage preflight](schema13-checkpoint-retention.md#reproduce-the-inventory) checks the lagged pair, the optimizer container and the recorded runtime. Older publications can depend on a historical protocol kept outside the main folder.

## Reading the evidence

Use episode receipts to investigate a particular game, update metrics to diagnose collection and learning, and frozen evaluations to compare policies. The sibling dashboard reads local files out of band. Search-assisted results need their own protocol and budget. See the [evaluation guide](../../evaluation.md) and [experiment register](../../experiments/README.md) for what can be compared.
