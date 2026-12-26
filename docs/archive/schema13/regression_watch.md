# RL-04 · Offline checks for a loss of strength

## Decision after independent validation

**Keep manual paired evaluation. Do not start a read-only monitoring
trial.** Across three completed runs, all 730 candidate comparisons
fell below the frozen minimum of 30 expected wins. Neither rule could
score a single comparison. A silent detector provides no estimate of
false alarm risk or warning time. The [validation report](../../evidence/regression-watch-validation.json)
keeps unmeasurable criteria as `null`. No setting or operational alert
changed.

The [fixed sample](#independent-validation-plan) contained 795,818
fresh games in 757 complete blocks. For each comparison, multiply the
reference win rate by the smaller game count. The last column shows
the largest such expectation in each run.

| Schema | Primary grid, end exclusive | Fresh wins / games | Caps | Comparisons after warm-up | Largest expected wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 | [1792, 47232) | 1 / 483,326 | 0 | 346 | 0.26 |
| 11 | [125568, 167680) | 1,096 / 254,315 | 24 | 320 | 18.12 |
| 12 | [0, 9344) | 585 / 58,177 | 8 | 64 | 21.66 |

**Independent labels.** Eleven nominal control intervals covered 281
candidate checks. Three unverified falls covered 81. Of the 16 pairs,
none verified a decline. The strongest evidence for one was Schema 11
v157050 to v160638, with three losses and one gain on 192 matched seeds
(−1.04 points, one-sided exact p = 0.3125 versus a cutoff of 0.003125).
Such small panels leave large uncertainty. The labels concern EMA
snapshots. They cannot exclude a transient loss in the sampled player
between snapshots.

One host error at Schema 10 v38687 left 191 complete seeds in each
adjacent comparison. Both comparisons remain unlabelled (203 candidate
checks). Assigning either result to the missing seed leaves the first
pair a nominal control and makes the second a tie or a one-win loss.
Neither assignment verifies a decline. Another 165 checks fell outside
the EMA intervals. No alerts were possible in any group.

**Robustness.** Shifting the origin by 32, 64 or 96 updates left all
729 comparisons per shift below the same guard. These grids reuse the
same games. There were 2,071 scorable conditional checks on the
primary grid and no confirmations. Only the +32 grid confirmed a
conditional change, in Schema 11 Act 1 clears at v143648 (5,134/6,145
to 1,253/1,569, −3.69 points). It occurred in a nominal win control
and did not persist across origins. The conditional final-boss win
screen had no scorable checks on the primary grid.

Six Schema 11 control intervals and one Schema 12 interval supplied
19 or more dense blocks. The sole complete Schema 10 control was too
short. Across both resampling lengths, **zero of 1,024 control paths**
and **zero of 1,024 altered paths** had even one scorable win check.
Subtracting two points hit the zero floor. The actual pooled shocks
were only 0.40–0.42 points in Schema 11 and 1.07–1.10 in Schema 12.
These paths cannot quantify sensitivity to a full two-point loss.

### Baseline comparison on the original design case

This supplementary check uses the [original Schema 13 data](#what-the-replay-found)
after discovering the lack of coverage. It contributes **nothing** to
the independent decision. The simple rule alerted at v19930 and v20442.
The first crossing cleared at v20186. The second led the end of the
follow-up by 1,152 updates. Confirmation at v20698 cost 256 updates,
leaving 896 updates of lead. Neither rule alerted on the observed
nominal controls.

All entries below are counts out of 256 matched paths. The original
19 control blocks, draw seeds and resampling lengths are unchanged.
The artificial loss here was 2.00 points after rounding.

| Resampled span | Rule | Any control alarm | Detected by 512 updates | Detected by 1,024 updates |
| --- | --- | ---: | ---: | ---: |
| 256 updates | Frozen | 9 | 178 | 189 |
| 256 updates | Simple | 122 | 254 | 256 |
| 512 updates | Frozen | 9 | 211 | 217 |
| 512 updates | Simple | 95 | 249 | 251 |

The frozen rule alerted less often on these controls and missed more
injected losses. At 1,024 updates the Wilson 95% intervals for its
detection frequency were 68.12–78.83% and 79.85–88.65%. They cover
Monte Carlo variation alone, conditional on one selected history.
Repeated blocks, artificial joins and the deterministic loss do not
reproduce a natural policy regression.

## Independent validation plan

Commit `2a23598` fixed this design before scoring the archived wins. Compare
[the unchanged detector](../../../experiments/silent_online/public_ppo/regression_watch.py)
from commit `8287fa2` with a simple warning on the **first** loss of
one point, without a score threshold or confirmation. Give both the
same eight-block reference, two-block test, exposure and expected-count
guards, locked reference and disjoint recovery checks. Start each run
empty. Use starts divisible by 128 from v0, discarding partial edge
blocks. Also report all three fixed quarter-block offsets (+32, +64,
+96) as sensitivity checks. Never choose an origin based on results.

Use the closed v0.114 main archives below. Boundaries are exclusive on
the right. The sample covers three separate training histories outside
the Schema 13 design case. Their ancestry and evaluation seeds are
shared, so they cannot establish independent replication across models.

| Schema | Updates | Archived EMA checkpoints |
| --- | --- | --- |
| 10 | [1755, 47261) | 15476, 38687, 41373, 42309 |
| 11 | [125443, 167769) | 128326, 131975, 135635, 137963, 141320, 142355, 144388, 150708, 157050, 160638, 164335, 167700 |
| 12 | [0, 9345) | 3110, 6191, 9119 |

Use the full Schema 10 main continuation, the Schema 11 suffix after
the last ambiguous restart and the clean Schema 12 prefix before the
rollback. Stream only the named, closed training and evaluation records
on one low-priority CPU thread. Budget under 512 MiB of source reads
per extraction and 1 MiB of new evidence. Stop on ambiguous ordering,
incomplete accounting or invalid counts. Do not repair a failure by
choosing a better window. Keep caps as losses and discard practice.
Never read the paused run or launch the engine.

Label **all 16 adjacent pairs** after replay using the separate 192-seed
EMA receipts, matched by seed within each run. Call a nonnegative win
change a nominal control and count every alert ending in it as a
possible false alarm, even across a boundary. This does not establish
equivalence. Require a loss of at least one point and a one-sided exact
paired sign test on discordant wins at 0.05/16 to verify a decline.
Other falls are unresolved. Report alert counts there separately.
Require the first test to begin at or after the older checkpoint to
credit detection. Measure lead in updates to the newer checkpoint,
without claiming a known onset. Report unlabelled exposure separately.
Keep all five conditional screens exploratory.

For each run pool contiguous starts of length two and four inside
nominal controls of at least 19 complete dense blocks. For each length
draw 256 histories of 19 blocks with replacement as in the original
check. Record the fraction with any win alarm for both methods. On
the same draws inject a sustained two-point loss after block eight by
subtracting the nearest 2% of games from each subsequent win count,
floored at zero. Report detection by 512 and 1,024 updates. This is a
sensitivity check with known timing, separate from historical evidence.

Recommend a read-only trial only with an eligible control and a
separately verified decline, no possible false win confirmations,
at most 10% of control draws alerting at either length in every
eligible run, and confirmation before each verified endpoint on all
four grids. Require fewer possible false alarms than the simple rule
on the primary grid. Otherwise keep manual paired comparisons and
offline replay only. No alert, automation or operational change follows.

## Original decision and budget

Can a rule using only completed training summaries raise a useful warning
before the full [REG-01 follow-up](schema13-win-trend.md)? The drop and the
archived counts were known when designing this retrospective check. Fix
the following rule before running the backtest. The block grid comes from
the archive. Keep the same origin when appending data.

- Use the previous eight complete 128-update blocks as the reference and
  the next two as the test. Advance one block at a time. Require a loss of
  at least **one percentage point and two estimated standard errors** in
  fresh wins. Freeze that reference and require the same loss again over
  the next two disjoint blocks. Count only the first confirmation until
  the gap falls below half a point over another disjoint pair.
- Screen the five conditional milestone rates separately for losses of
  at least two points and three estimated standard errors with the same
  confirmation and recovery rule. These exploratory signals can reveal
  changes hidden by aggregate wins. They never confirm a full-game loss.
- Treat v17114–18521 and v18522–19545 as nominal controls using the
  [earlier periods](schema13-critic-timeline.md). Count all warnings there
  as possible false alarms. Use the end of the first published comparison
  (v20570) as the reference date for delay. This is not a known onset.
  Look for a fresh-win confirmation after the controls and by v20826,
  before the 1,024-update follow-up ended at v21594.
- Retain for offline triage only if that timing holds, the controls have
  no confirmed win loss and at most 10% of 256 resampled control histories
  per block size show a confirmed win loss. Resample whole rows in runs of
  two and four blocks, preserving the original control length. Count
  milestone flags across the entire family separately. If inconclusive,
  keep the existing manual comparisons and wait for independent history.
  Even a pass requires independent calibration before operational use.
- Use only small, named, completed summaries on one low-priority CPU
  thread. Stop on invalid stage counts or ambiguous order. No game,
  model, live log, blind evaluation, notification or training action is
  involved.


## What the replay found

**Keep this as an offline diagnostic.** The [compact report](../../../experiments/silent_online/public_ppo/regression_watch_report.json)
records a confirmation at **v20698**, 128 updates after the first audit
and 896 before the full follow-up. Every version below is the exclusive
end of the data available for a decision. A version is neither a wall-clock
timestamp nor the weights responsible for all the games. The first
crossing in the confirmed episode was v20442. The earlier warning at
v19930 did not persist.

| Boundary | Reference wins / games | Test wins / games | Change in points | Loss score | Decision |
| ---: | ---: | ---: | ---: | ---: | --- |
| 19930 | 4,229 / 44,043 | 925 / 10,805 | −1.04 | 2.24 | Watch |
| 20186 | 4,229 / 44,043 | 1,079 / 10,774 | +0.41 | −0.89 | Discard |
| 20442 | 4,198 / 43,756 | 868 / 11,464 | −2.02 | 2.54 | Watch |
| 20698 | 4,198 / 43,756 | 829 / 11,777 | −2.55 | 3.21 | Confirm |
| 20954 | 4,198 / 43,756 | 763 / 11,490 | −2.95 | 3.71 | Still open |
| 21210 | 4,198 / 43,756 | 887 / 11,485 | −1.87 | 2.35 | Still open |
| 21466 | 4,198 / 43,756 | 846 / 11,726 | −2.38 | 2.99 | Still open |

The reference for the confirmed episode spans v19162–20185. It crosses
the [Smith change](../../windows-workstation.md#run-settings). The two tests span
v20186–20441 and v20442–20697. Winning conditional on reaching the last
boss fell from 38.19% to 32.74% in the confirmation window. This was the
only conditional signal confirmed alongside the win loss. It shares the
same wins. It cannot locate the decision that caused the loss. One final
128-update block remained at v21594, too little for the next recovery
check. Nothing is inferred about the last 24 updates to the pause.

Independently of the detector's choice of windows, the original
[fixed comparison](../../evidence/decision-win-trend-v21594.json) found
3,893 / 44,343 versus 3,256 / 46,642 wins, −1.80 percentage points
(pointwise 95% block bootstrap interval −2.46 to −1.14). Both analyses
reuse games. The interval applies only to the original comparison.

## False alarms and calibration

| Nominal control updates | Win rate | Eligible win looks | Win watches / confirmations | Exploratory confirmations |
| --- | ---: | ---: | ---: | --- |
| 17114–18521 | 8.54% | 2 | 0 / 0 | None |
| 18522–19545 | 9.47% | 8 | 0 / 0 | Act 2 given Act 1 at v19418 |

The early reference periods include warm-up. Attribute decisions by
their end boundary without resetting there. The Act 2 watch at v19162
confirmed with a 2.02-point loss and recovered at v19674. Count it as
one possible false alarm. A genuine local change is also possible. The
controls were relatively stable or improving in overall wins, with
changes in cap incidence and strategy. Ten overlapping checks on a single
path cannot establish a false-positive probability.

| Consecutive updates resampled | Paths with a win confirmation | Any of five milestone confirmations | Either |
| ---: | ---: | ---: | ---: |
| 256 | 9 / 256 | 11 / 256 | 15 / 256 |
| 512 | 9 / 256 | 20 / 256 | 26 / 256 |

Sample runs uniformly with replacement from all starts that fit in the
19 control blocks. Concatenate and trim to 19 rows. Preserve the six
counts and caps jointly. Replay every rule including warm-up and
confirmation on each path. The whole-path frequency includes repeated
looks and the milestone column includes all five screens. For 9/256
(3.52%), the Wilson 95% interval **for Monte Carlo variation alone** is
1.86–6.55%. Joins can create artificial jumps. Longer dependence, real
training drift, alternative block origins, rare failures and selection
of this historical decline remain uncalibrated. Treat the two lengths as
sensitivity checks on the same history.

## Frozen diagnostics outside the warning rule

The [panel reader](../../../experiments/silent_online/public_ppo/regression_watch_panels.py)
uses only the following closed summaries. All findings here are
retrospective. Intervals for menu preferences are pointwise and clustered
by seed. The two origin populations overlap and selection by survival
changes the population.

- [Consecutive publications](../../evidence/critic-stability-v21228.json)
  v21164–21228 gave 63/63 mean raw critic reversals in both domains.
  Combat critic RMS change was 0.560 at lag one and 0.059 at lag two.
  Policy total variation fell from 7.76% to 2.09% across those lags.
  EMA values moved by 0.010 and 0.015, with policy variation of 0.23%
  and 0.44%. The [later pairs](../../evidence/critic-timeline-v21618.json)
  show a final raw combat value gap of 0.251 with 9.53% policy variation.
  Isolated pairs cannot prove alternation. Training pre-fit MSE increased
  from 0.230 to 0.288 in the original comparison, with 69/75 and 68/72
  diagnostics on odd updates. None of these probes dates the onset.
- On the [shared 2,048 seeds](../../evidence/checkpoint-comparison-v21618.json),
  EMA wins fell from 192 at v18583 to 117 at v21618. Raw wins fell from
  174 to 114. At v21618 EMA gained 78 and lost 75 against raw, +0.15
  points (simultaneous 95% interval −2.15 to +2.44 over 14 contrasts).
  Keep the [paired comparison design](schema13-checkpoint-comparison.md).
  The same two EMA arms recur in the crossover.
- On [identical menus](../../evidence/boss-crossover-v21618.json) scored by EMA
  v19903 and v21618, expected SMITH fell 12.34 points after averaging
  over both origins. In Act 2 from two thirds to below 90% HP, it fell
  **35.67 points** on 1,598 older-origin offers from 950 seeds (95%
  interval −37.12 to −34.22) and **32.47** on 1,652 later-origin offers
  from 1,032 seeds (−33.82 to −31.11). Keep HEAL separate because the
  menu can include other options. SMITH preference does not identify a
  specific upgrade or its value.
- On the [earlier card offers](../../evidence/decision-draft-shift-v20630.json),
  skip probability changed by +8.22 points for the EMA pair and by −1.80
  and +9.17 points for the raw pairs on the same 774 menus from 176 seeds.
  The report gives the archived seed intervals for overall skips. It
  retains cards with at least 30 offers. Individual cards lack distinct
  seed counts. PIERCING_WAIL fell on all three comparisons (−17.12,
  −3.79 and −7.18 points on 63 offers). This is an exploratory observation
  after inspecting multiple cards.
- The [boss crossover](schema13-boss-crossover.md) switches one boss on
  matching entries. AAA uses the earlier EMA throughout and BBB the later
  one. The letters assign earlier play, first boss and second boss in
  order. Enemy outcomes count reaching the last room or winning,
  respectively. Against AEONGLASS in the final room, AAA to AAB gained
  nine and lost nine wins on 151 entries. BBA to BBB gained six and lost
  14 on 137. Both cells have fewer than 30 discordances. Keep counts
  visible and make no enemy ranking. Among 201 seeds reaching a choice
  against the same final enemy under both full policies, mean HP fell
  from 38.96 to 37.88, upgrades from 10.60 to 9.61 and potions from
  0.97 to 0.89. Potion inventory does not reveal use or opportunities.
  No paired variance is available for those full-player resource means.

## Next decision

Keep the full-game rule fixed. Reopen only for a separate completed
history with scorable controls and a separately verified decline on
the fixed grid. Check exposure before interpreting silence. At a 1%
reference rate a test needs at least 3,000 fresh games to expect 30
wins. At 8% it needs 375, with the separate 500-game minimum per block
still in force. Shorter private continuations do not supply the 12
complete blocks needed for a first confirmation. Do not splice arms
or lower the guard to obtain a result.

Use the existing paired evaluation for model decisions. Preserve
low-HP controls and the Act 2 upper HP band in
[RL-05](counterfactual.md). Only better paired
continuations on independent sites would support a change to campfire
learning. Recheck PIERCING_WAIL on unseen offers before allocating a
card-specific trial. This analysis provides no basis for distillation,
an automatic stop or a restart.

## Reproduce the report

### Independent validation

The [validation script](../../../experiments/silent_online/public_ppo/regression_watch_validation.py)
reads only the [32-update counts and matched wins](../../evidence/regression-watch-archives.json)
and the original [REG-01 summary](../../evidence/decision-win-trend-v21594.json).
It prints the [committed report](../../evidence/regression-watch-validation.json)
on stdout. Run from the repository root on CPython 3.14 using the
standard library. The final command also needs pytest. On Windows,
the wrapper sets only the child Python process to idle priority.

```powershell
$p = 'experiments/silent_online/public_ppo'
$idle = @'
import ctypes, os, runpy, sys
if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 64):
    raise ctypes.WinError()
sys.argv.pop(0)
if sys.argv[0] == "pytest":
    runpy.run_module("pytest", run_name="__main__")
else:
    sys.path.insert(0, os.path.dirname(sys.argv[0]))
    runpy.run_path(sys.argv[0], run_name="__main__")
'@
py -3.14 -B -c $idle "$p/regression_watch_validation.py"
py -3.14 -B -c $idle pytest -p no:cacheprovider "$p/test_regression_watch.py" "$p/test_regression_watch_validation.py" -q
```

In the report, `tests` counts candidate comparisons and `looks` counts
those with a score. The period records follow checkpoint order.
`first_lead` counts updates from the first qualifying alert to the
endpoint. A value of zero means an alert exactly at the endpoint.
`scored_control` and `scored_injected` count paths with any eligible
comparison. Resampling uses seed `1000 * schema + run length in blocks`
on the primary grid. The separate `design_case_only` uses the original
seeds 17116 and 17118. A path is one draw, regardless of repeated looks.

The optional [extractor](../../../experiments/silent_online/public_ppo/regression_watch_archive.py)
requires the private closed directories
`artifacts/public-ppo-schema{10,11,12}-v114-main`. Run
`py -3.14 -B -c $idle "$p/regression_watch_archive.py"` in the same shell
to print the input JSON. It reads 427.27 MiB, one file at a time.
The SHA-256 covers ordered relative paths, a zero byte and each file's
binary SHA-256. It includes superseded tails even though only prefixes
before the next segment start enter the counts. No checkpoint,
individual seed or trajectory is needed to reproduce the report.

The extractor verified 429 segments and 97,177 consecutive updates
within their own runs. Each update had 3,072 decisions. It checked
terminal receipts against metrics before excluding replay. It excluded
1,970 fresh host errors and retained the 32 reported fresh caps on the
primary grid. These older metrics did not tally caps independently.
Fresh seeds were unique across the three samples. The training histories
share a model lineage and the evaluation panel recurs across versions.
The [validation tests](../../../experiments/silent_online/public_ppo/test_regression_watch_validation.py)
check the archived report, exposure gates, incomplete labels, baseline
timing and injection controls without any private files.

### Original replay

Run the [CLI](../../../experiments/silent_online/public_ppo/regression_watch.py)
from the repository root in an available CPU window. The standard library
and the local repository suffice. Only the [tests](../../../experiments/silent_online/public_ppo/test_regression_watch.py)
need pytest. The commands leave the calling shell's priority unchanged.

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/regression_watch.py"
py -3.14 -B "$p/regression_watch.py" --as-of 20570 --json
py -3.14 -B "$p/regression_watch.py" --brief-json
py -3.14 -B "$p/regression_watch.py" --json
Get-Content -Raw docs/evidence/decision-win-trend-v20570.json | py -3.14 -B "$p/regression_watch.py" --stdin
py -3.14 -B -m pytest -p no:cacheprovider "$p/test_regression_watch.py" -q
```

The CLI writes to stdout. The full JSON has a compact `summary`,
`rules`, `limits` and a `replay` with the ordered history, per-metric
traces, counts and latest two matched periods. Rates and differences are
fractions. A trace pair is [successes, exposures]. The default archive
also supplies `retrospective` and `diagnostics_only`. Missing optional
panels carry `unavailable`. Neither `--stdin` nor `--as-of` loads those
panels or scores controls. A cutoff between boundaries excludes the
unfinished row. No directory scan or run files are needed.

For another **completed** summary use the [win_trend.py](../../../experiments/silent_online/public_ppo/win_trend.py)
format, at most 256 KiB. Supply `stages` in the exact order below and
`history` with one row per complete, non-overlapping 128-update period.

```json
{
  "stages": ["games", "act1_clear", "act2_clear", "act3_boss1", "act3_boss2", "win"],
  "history": [[17114, 5660, 4321, 2860, 2272, 1390, 493, 4]]
}
```

The first field is the start update. The final field counts caps,
already included as losses. Count a fresh game where its outcome was
reported. Exclude both practice sources upstream. A summary cannot verify
individual seeds, partial receipts, protocol drift or replay exclusion
independently. Keep one block origin and never append overlapping exports.
The [source archive](../../evidence/decision-win-trend-v21594.json) has 195,530
fresh games. The first three updates have 134 games outside the 35 whole
blocks. All 195,396 remaining games enter the replay once.

## Scoring and checks

Pool counts by exposure within each side. Let `p` and `q` be the old
and test rates with denominators `n` and `m`. For each reference block
compute `e = successes - p * exposures`. Estimate the variance of the
old pooled rate as `k / (k - 1) * sum(e²) / n²` for eight blocks and
again for four adjacent pairs after summing residuals within each pair.
Multiply the larger estimate by `1 + 8/2` to approximate the variance
of a difference with a shorter test under comparable block variability.
Use `p * (1 - p) * (1/n + 1/m)` as a floor. The loss score divides
`p - q` by the resulting standard error. These are screening thresholds.
Four pairs are too few to trust a normal tail calibration. A frozen
reference also makes the confirmation dependent on the first look.

Missing whole blocks or fewer than 500 games reset the history needed
for a decision. A conditional screen also resets below 100 exposures
per block. Suppress the score when either side expects fewer than 30
successes or failures at the reference rate. A true drop to zero remains
observable. Empty histories stay in warm-up. Invalid counts, overlap
and off-grid starts fail validation. A gap cancels pending evidence.
An unresolved confirmation stays open until a disjoint recovery check.

Every historical prefix reproduced the corresponding trace of the full
replay. Earlier snapshots at [v20570](../../evidence/decision-win-trend-v20570.json),
[v20826](../../evidence/decision-win-trend-v20826.json),
[v21082](../../evidence/decision-win-trend-v21082.json) and
[v21338](../../evidence/decision-win-trend-v21338.json) matched all their
overlapping rows. This checks temporal ordering conditional on the
published grid. It does not turn a retrospective design into a
prospective test.
