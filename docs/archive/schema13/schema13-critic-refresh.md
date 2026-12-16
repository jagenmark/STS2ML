# REG-02 · Approximating a full value refresh

[The fixed-trajectory check](schema13-critic-stability.md#what-survives-into-a-training-target) found that alternating estimates can carry through the PPO target calculation. The purpose of this check is to measure how much of a full recomputation can be recovered with fewer reference scores. It does not update the policy, change the training runtime or establish that a full recomputation would improve play.

## Protocol

[critic_refresh.py](../../../experiments/silent_online/public_ppo/critic_refresh.py) reads private CPU captures. The original actor sampled all commands. Preserve its action likelihoods under every alternative. The primary reference scores every stored state and every nonterminal horizon successor with the **learner immediately before fitting**. The secondary analysis uses its EMA. Actual performance of a partial refresh on the GPU is unknown. A proportion of rows scored is a workload measure only.

For the first test, choose 96 combat and 32 non-combat decisions without replacement from each of the two lanes. Fit a separate offset and a separate affine transformation for combat, macro and continuation estimates. Apply each fit only to the opposite lane. Game seeds are disjoint between lanes. Each approximation receives only the selected reference scores, with no rewards or outcomes. Estimate the unseen horizon successors by mapping the corresponding actor estimates. Both tests use 256 reference positions, about 1.04% of the batch.

The primary metric is the fraction of target RMS difference remaining. The numerator compares the approximation with a full refresh. The denominator compares the original actor targets with the same full refresh. A value of zero indicates exact recovery, one means the distances are equal and a value above one means the approximation is farther away. Also check the residual projected on the original difference, changes in standardized advantages on multi-action menus, and errors against observed returns. Resampling for return differences groups all decisions with the same game seed. It conditions on the fitted correction.

## Second test selected on development data

The two original batches showed that a common change across the entire sample left substantial residuals. A second method scores the first state of every block, episode and switch into or out of combat. Within each uninterrupted span it scores another state every 32 decisions. Carry the changes in the two scalar value estimates forward only to the next selected position. This method has no learned parameters. It reads no future position to set a baseline and keeps the original actor estimates for unseen successors at rollout cuts.

The matched control uses **exactly the same positions and number of reference estimates**, fits the affine transformation separately in each lane and applies it to the other. It preserves the same unseen successors. The development screen also tried only switching on transitions and refreshing every eight decisions. We chose the intermediate 32-decision cadence before scoring the reserved pair. It is an exploratory tradeoff between cost and approximation error.

| Older checkpoint | Selected positions | Combat residual, 256-row affine | Combat residual, matched affine | Combat residual, local | Macro residual, local | Continuation residual, local |
|---|---:|---:|---:|---:|---:|---:|
| v21119 | 1,660 / 24,576 | 47.4% | 47.6% | 12.9% | 35.2% | 16.2% |
| v21160 | 1,655 / 24,576 | 39.3% | 40.1% | 11.6% | 27.9% | 12.4% |

In these two batches the local adjustment approached the full learner's targets more closely. The realized combat errors moved in opposite directions between batches. A better approximation alone gives no basis to switch the live critic or the PPO advantages.

## Reserved check

Use raw v21292 to act, v21293 as the learner and a separate training seed prefix of 21163. Check both hashes against publication and use in the main training logs. Require the same frozen actor source, DLL, host, width, lane count and settings as the original pair. Reject repeated training seeds. Keep the 256-row affine comparison primary and check the local correction against its equal-cost control separately. Report unfavorable comparisons as well as favorable ones. An actual learning experiment still needs matched starting state, independently evaluated policies and a wall-time budget.

The initial development report in the private laboratory, `refresh-dev.json`, had SHA-256 `63d833881d6a367e0f6a79ba333939bdf4f72288ba22c990167ca9128e2cd0fa`. Its pair summaries must be identical when the new pair is added.

## Held-out result

The [v21292 capture](../../evidence/critic-targets-v21292.json) contained 53 distinct game seeds, including both games unfinished at the end of the last sampled block. Both were followed to a terminal outcome. It had 24 nonterminal horizon cuts, zero caps and no overlap with either development sample. The sampled log probabilities reproduced exactly. The largest absolute value discrepancy was 1.2 × 10⁻⁷.

The [three-batch report](../../evidence/critic-refresh-v21292.json) reproduced the two original summaries without changes. The learner's combat target projection was 1.037 on the reserved batch. Projections may exceed one because they measure a change along a direction. The unadjusted RMS difference in combat targets was 0.464.

| Method | Reference states | Combat residual | Macro residual | Continuation residual |
|---|---:|---:|---:|---:|
| Common offset | 256 | 70.7% | 60.6% | 70.1% |
| Affine, prespecified primary test | 256 | 44.9% | 36.1% | 43.1% |
| Matched affine | 1,609 | 45.0% | 41.7% | 43.3% |
| Local | 1,609 | 9.2% | 30.6% | 6.8% |

The local method used 925 combat and 684 non-combat scores (6.55% of the batch) and reduced the combat RMS gap to 0.043. Its advantage over the matched fit held on the reserved seeds. The fit also uses lane separation while the local method measures each new span within the lane. This comparison therefore combines two design differences.

**Keep the actor's original advantages.** For the 19,499 multi-action combat choices, the local and full recalculations disagreed in sign on 2,317 (11.88%). The remaining RMS difference in standardized advantages was 86.7% of the original gap. A small error in the value targets can still matter when computing a difference between two similar numbers. Neither percentage measures a change in the trained policy.

The combat target errors against realized returns were 1.845 for the behavior critic, 1.803 for the learner and 1.803 for local corrections. The local change was −0.042 with a paired interval of −0.402 to +0.409. Within this same batch the less faithful 256-row affine fit had an error of 1.756. This separates reproducing another critic from forecasting outcomes. Three batches do not establish which target improves wins.

### Decision

Limit any next prototype to the **critic labels**. Verify that behavior probabilities, normalized advantages and the update order are identical at entry, and measure the resulting change through the shared network. A first comparison should include unmodified targets and a full refresh as references. Assess cost on the actual learner. These offline tests evaluated all states so they could score the approximations. They did not save time during training.

The [next controlled test](schema13-critic-step.md) holds the action and advantage vectors fixed in a CPU Adam step. It measures the change in gradient clipping, the shared network and held-out policy probabilities.

## Reproduction on the training workstation

Use the [original private lab and frozen environment](schema13-critic-stability.md#reproduction-on-the-training-workstation) and both original captures. Use a new directory for the analysis scripts. The new collector supports the reserved seed prefix while the other imported modules still come from the frozen source manifest. Require v21292 and v21293 under the private checkpoints directory. The capture uses two additional CPU game hosts. Keep it outside benchmark and maintenance windows.

```powershell
$cf = "$lab/critic-src-holdout"
New-Item -ItemType Directory -Path $cf | Out-Null
foreach ($name in 'critic_stability.py','critic_outcomes.py','critic_targets.py','frozen_win_audit.py','win_trend.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$cf/$name"
}
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_TRAIN_SEED = '21163'
$env:PUBLIC_HORIZON = '1024'
$env:PUBLIC_GAMMA = '1.0'
py -3.14 -B "$p/critic_refresh.py" "$lab/targets-21119" "$lab/targets-21160" --out "$lab/refresh-dev.json"
py -3.14 -B "$cf/critic_targets.py" "$lab/targets-21292" --behavior 21292 --checkpoints "$lab/checkpoints" --min-gib 5.75
py -3.14 -B "$p/critic_targets.py" "$lab/targets-21292" --report "$lab/targets-21292.json"
py -3.14 -B "$p/critic_refresh.py" "$lab/targets-21119" "$lab/targets-21160" "$lab/targets-21292" --out "$lab/refresh-full.json"
py -3.14 -B -m pytest "$p/test_critic_refresh.py" "$p/test_critic_targets.py" "$p/test_critic_signal.py" -q
```
