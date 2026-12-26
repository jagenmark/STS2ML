# REG-08 · Policy motion across the v21618 restart

**Keep the current PPO clipping reference and update frequency.** The raw combat policy still moves substantially on identical menus. Short stretches show recurring changes, but a single even-versus-odd preference does not hold across the retained post-restart pairs. EMA moves much less. No evidence here identifies a win benefit from changing either setting.

## Design and coverage

This is a retrospective follow-up to [REG-02](schema13-critic-stability.md) and [REG-08](reg08-refresh.md). The decision before scoring was to require repeatable parity alignment beyond sign noise for a claim of oscillation and independent strength evidence for a training change. The budget was 80 checkpoint reads for scoring, one low-priority CPU thread, no hosts, no learner and small predictions only. Defer on evaluation or resource pressure, fail on receipt disagreement and keep current settings if inconclusive.

The [offline report](../../evidence/reg08-policy-v24704.json) uses three samples.

- **Dense baseline** uses 65 consecutive REG-02 probability snapshots from v21164 through v21228. File hashes must match the [original panel](../../evidence/critic-stability-v21228.json).
- **Near baseline** uses the last four retained pairs through v21618. All raw and EMA summaries must reproduce the [published timeline](schema13-critic-timeline.md) exactly.
- **After** uses all 29 retained main pairs from v21631–21632 through v24703–24704, including four off the regular 128-generation grid. The raw learner published v21619 after the first refresh. The v21617–21618 pair belongs to the old regime. Private pilots with different weight hashes cannot fill the gaps.

All comparisons use the same legal order and the full probability vector. There are 118 non-forced combat and 102 non-forced macro menus. The latter cover card rewards, map choices and shops. These historical inputs need not represent current play. Each menu has equal weight. No sampled action is used to measure motion. The EMA scores come from the shadow weights in the same publications.

## One generation

Mean total variation (TV) is half the sum of absolute changes in action probabilities, averaged over menus and edges. A top change compares first argmax actions. Value RMS uses all 128 inputs per domain including forced choices, computed per edge then averaged.

| Series | Dense TV | Near TV | After TV | Top changed near → after | Value RMS near → after |
|---|---:|---:|---:|---:|---:|
| Raw combat | 7.76% | 10.31% | 5.54% | 9.75% → 6.84% | 0.534 → 0.086 |
| Raw macro | 2.86% | 2.96% | 2.06% | 3.43% → 2.67% | 0.532 → 0.109 |
| EMA combat | 0.23% | 0.24% | 0.24% | 0.21% → 0.26% | 0.009 → 0.011 |
| EMA macro | 0.14% | 0.16% | 0.19% | 0.00% → 0.24% | 0.010 → 0.013 |

## How much of the first change remained?

For a fixed menu let A, B and C be its probabilities at t, t+1 and t+h. Returned mass is (TV(A,B) + TV(B,C) − TV(A,C)) / 2. This caps each reversed action at its initial change. Retained mass is TV(A,B) minus returned mass. Net TV measures the entire displacement from A to C, including new motion. A later return can follow several other changes. The path between snapshots is unknown. The share returned divides summed returned mass by summed initial movement.

Each cell gives **share returned / retained mass / net TV**. The first is relative to the original step. The other two are absolute TV percentages.

| Sample | Lag | Raw combat | Raw macro | EMA combat | EMA macro |
|---|---:|---:|---:|---:|---:|
| Before | 2 | 86.9% / 1.01% / 2.09% | 74.8% / 0.71% / 1.43% | 6.5% / 0.22% / 0.44% | 8.0% / 0.12% / 0.25% |
| Before | 4 | 82.6% / 1.34% / 2.90% | 69.8% / 0.85% / 1.95% | 8.6% / 0.21% / 0.84% | 9.5% / 0.12% / 0.48% |
| Before | 8 | 78.2% / 1.67% / 3.92% | 64.3% / 1.01% / 2.60% | 13.7% / 0.20% / 1.56% | 14.2% / 0.12% / 0.88% |
| Before | 16 | 72.5% / 2.04% / 5.52% | 58.3% / 1.20% / 3.27% | 21.1% / 0.19% / 2.76% | 20.0% / 0.11% / 1.56% |
| After | 8 | 59.9% / 1.47% / 3.70% | 40.4% / 1.05% / 3.04% | 15.8% / 0.18% / 1.44% | 19.5% / 0.17% / 1.14% |
| After | 16 | 52.4% / 2.88% / 4.74% | 33.8% / 1.03% / 4.81% | 14.5% / 0.22% / 2.58% | 14.9% / 0.12% / 2.02% |

The pre-switch 2, 4, 8 and 16 estimates have 63, 61, 57 and 49 overlapping starts. **No post-switch start supports 2 or 4.** Only v24595 supports 8 and only v23792 supports 16. Both cross segment boundaries. Changes between those rows cannot estimate a time trend or a treatment effect.

## Is it oscillation?

Two checks distinguish a local reversal from persistent parity bias. They are exploratory, with 9,999 randomizations at seed 21618. Their tails describe the chosen null models. The historical menus, time spacing and starts are dependent, so they do not supply independent training replications.

1. For each disjoint pair, form one vector of even minus odd action probabilities over all menus. Measure the cosine between neighboring vectors. Shuffle the order of whole vectors to check whether similarity is local in time. After the restart raw combat averaged **+0.330**, positive in 22 of 28 comparisons (upper tail 0.0002). Macro averaged −0.043 (0.775). EMA averaged +0.041 and −0.070. Most pairs start on odd versions, so autocorrelated drift could mimic this result.
2. Check whether the mean direction persists across the two halves. Randomly reverse signs in blocks of two or four whole vectors and compare squared norms of the sum. Dense baseline raw combat and macro half cosines were +0.794 and +0.701 (four-pair tails 0.0071 each). Afterward they were −0.075 and −0.028 (tails 0.621 and 0.850). The full post-switch period has no clear single parity direction. Spacing differs too much to estimate a causal reduction.

At lags 8 and 16 we also have the previous publication D at t+h−1. Compare mean TV over same-parity pairs (A,C and B,D) against opposite-parity pairs (A,D and B,C). A linear drift gives equal averages. Raw combat gave **3.51% vs 4.72%** and **4.60% vs 6.65%**. The first top-action flip reversed on 5/8 and 8/12 menus. Macro gave 2.88% vs 2.83% and 4.31% vs 4.24%. Neither EMA domain showed a gap larger than 0.01 percentage points. The two combat examples are consistent with local alternation. They cannot establish how often it happens.

### Which choices moved?

For each short post-switch window select the action with the largest absolute initial change, before looking at the last pair. Menu indices refer to the zero-based combined fixture. Probabilities are shown in chronological order, with the missing interval marked by a gap.

| Raw combat action | Versions | A → B | D → C |
|---|---|---:|---:|
| End turn, menu 210 | 24595, 24596 … 24602, 24603 | 68.4% → 31.5% | 24.1% → 56.7% |
| Noxious Fumes, menu 180 | 23792, 23793 … 23807, 23808 | 88.2% → 54.7% | 40.8% → 87.7% |

Across 29 pairs card plays changed by 2.18 points per legal slot on average, end turn by 0.83 and potions by 0.21. Survivor on menu 145 moved at least ten points in 18 pairs and changed top status eight times. Its even-minus-odd preference went from +8.9 points in the first 14 pairs to −4.4 in the last 15. On macro menu 108 the Noxious Fumes reward shifted from +4.2 to −0.7. These examples were selected on the first half. Neither is evidence for changing a general card prior.

## Wins and training diagnostics

| Updates | Fresh wins / games | Rate | Change vs before, pp (95%) | Diagnostic rows (odd) | Two-step combat / macro KL |
|---|---:|---:|---:|---:|---:|
| 20850–21617 | 2463 / 34991 | 7.04% | Reference | 53 (51) | 0.0037 / 0.0021 |
| 21618–22385 | 3174 / 33904 | 9.36% | 2.32 [1.68, 2.95] | 51 (49) | 0.0041 / 0.0029 |
| 22386–23153 | 3251 / 32442 | 10.02% | 2.98 [2.37, 3.63] | 48 (48) | 0.0040 / 0.0029 |
| 23154–23921 | 3674 / 31805 | 11.55% | 4.51 [3.93, 5.10] | 50 (49) | 0.0042 / 0.0029 |
| 23922–24689 | 3750 / 31094 | 12.06% | 5.02 [4.42, 5.66] | 52 (50) | 0.0043 / 0.0029 |

These are non-overlapping 768-update periods aligned to the switch. Exclude replays, include fresh step limits as losses and group by reporting update. Resample 32-update blocks separately on each side, 10,000 draws at seed 21618. The intervals measure within-run sensitivity only. The last 14 updates outside whole windows remain in the log audit. At v22293 the 40-update abandoned prefix is excluded by filename. The retained chain reaches v23793 and agrees with the published hashes. Neither its discarded episodes nor any private arm enter the totals.

Logged approximate KL compares sampled behavior actions at t−1 with the fitted policy at t+1. The diagnostics strongly favor odd updates and use different states. They provide no fixed-menu return fraction. The [private REG-08 figure of 88.4%](reg08-refresh.md#local-gpu-result) also used different menus at each update. It cannot fill the two-generation gap here.

On the regular post-switch grid, compare one-step TV to fresh win rate in the **following** 128 updates over 24 disjoint windows. Pearson correlation was −0.62 for raw combat and −0.40 for raw macro. Correlating successive differences instead gave −0.11 and +0.01. The level association is sensitive to time trends. The matching 192-seed frozen EMA panels scored 18, 24 and 26 wins at v21293, v22293 and v24596. Against v21293 the final panel gained 18 wins and lost 10. These are small reused panels. Continued training, runtime changes and changed trajectories prevent attributing the gains to refresh or reduced oscillation.

The [earlier clipping trial](schema13-ppo-strength.md) reduced reversal yet gained only 0.46 percentage points with a paired 95% interval from −0.68 to +1.64. The [accumulation screen](private-learning.md#reg-07-result) lost most of its motion. A lower one-step TV alone cannot justify either change. Reopen the policy diagnosis with consecutive post-switch scores, preserving parity and both domains. Before adoption require a separately authorized equal-time training comparison with fresh paired strength evaluation.

## Offline reproduction

Use the original Windows workstation, a clean shell without PUBLIC_* overrides, CPython 3.14 with NumPy, psutil and pytest, the checked native encoder, the archived tokens7 DLL and the [main runtime resources](../../windows-workstation.md#run-settings). No game process is launched. The fixture reader checks the v16916 combat cache, v18583 archive and actor hashes. Local-only inputs also include the original REG-02 critic-65-a folder under artifacts/schema13-pilots/run-trend-v205xx, retained main weights, EMA receipts and training logs through the cutoff. The report pins the exact log prefixes. Use an unused direct child of artifacts on the training volume.

~~~powershell
py -3.14 -B scripts/reg08_panel.py artifacts/reg08-offline-panel01
py -3.14 -B scripts/reg08_policy.py artifacts/reg08-offline-panel01
~~~

The [reader](../../../scripts/archive/schema13/reg08_panel.py) takes the shared offline CPU lock and checks free RAM and commit, disk, maintenance and evaluation before scoring. The [analysis](../../../scripts/archive/schema13/reg08_policy.py) only summarizes saved files under memory, disk and evaluation guards. It requires no model inference. The two commands leave compressed predictions and result.json in the private folder. Use a fresh folder after interruption. Never remove another job's lock.

The optional follow mode is inactive. It requires separate permission and an explicit count of 17–65 future publications. It follows one segment for at most 900 seconds, uses Windows delete-sharing, checks hashes and lag, stores only compressed predictions and aborts on a gap. The same analysis command recognizes its manifest. Prefer 65 publications to give 49 starts at lag 16. A single block diagnoses local behavior only. Replicate in separate periods before inferring persistence.

Run the [offline tests](../../../scripts/archive/schema13/test_reg08_policy.py) with [the original series tests](../../../experiments/silent_online/public_ppo/test_critic_stability.py) in a clean shell. All 21 passed. This includes a simulated 17-publication series through the report, linear drift, missing lags, gaps, hash rejection and lock release. After the 66 retained weights were scored, a separate disk safety hold stopped training. The offline test replayed saved v21631 and v21632 receipts under the CPU lock and reproduced both compressed files byte for byte. The full report also reproduced exactly. No future publications were collected. The safety hold remained untouched.

~~~powershell
$env:REG08_OFFLINE_PANEL='artifacts/reg08-offline-panel01'
py -3.14 -B -c "import sys; sys.path.insert(0,'scripts'); import reg08_panel as p; p.configure(); import pytest; sys.exit(pytest.main(['scripts/test_reg08_policy.py','experiments/silent_online/public_ppo/test_critic_stability.py','-q','-p','no:cacheprovider']))"
~~~
