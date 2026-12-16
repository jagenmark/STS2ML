# Do promising PIMC actions survive new worlds?

An offline check on the frozen Schema 13 v8727 Act 3 boss pilot finds a
substantial gap between the first estimate and a fresh estimate. Among 142
positive validation decisions, the mean advantage over the sampled baseline
fell from **0.05821 to 0.03228**. The paired gap was **0.02593** with a
seed-clustered 95% interval of **[0.01370, 0.03946]**. In 25 decisions the
advantage became strictly negative. Two more became ties.

These are paired short-horizon rollout returns with critic bootstrapping.
They do not measure win probability or the effect of deploying a new policy.

## What was measured

The [script](../../../scripts/archive/pimc/pimc_heldout_worlds.py) reads every decision in the
two archived SQLite shards in read-only mode. It picks the best nonbaseline
action by mean paired delta in worlds 0 and 1, using the original slate
order for ties. It looks up that same action in worlds 2 through 5, which
use the same horizon of two turns or 48 decisions. Missing confirmation,
repeated world indices or a changed horizon fail the analysis. It ignores
the optional longer stage, final scores, teacher gate, action taken and
supervision mask. All 2,003 decisions had the required confirmation.

The margin is the archived 0.005 switch threshold. The stability check
requires the candidate to beat the baseline and all other challengers
strictly when either screening world is left out. No threshold was fitted
on validation. The pilot had already selected which positions to search.
Changing earlier decisions might change which later positions are reached.

| Split and screening rule | Accepted / roots | Strict reversals / nonzero | Screen mean | Fresh mean | Fresh per root |
|---|---:|---:|---:|---:|---:|
| Train, all | 1,801 / 1,801 | 356 / 1,689 | .02784 | .01007 | .01007 |
| Train, positive | 1,210 / 1,801 | 275 / 1,210 | .05211 | .02201 | .01478 |
| Train, margin | 607 / 1,801 | 167 / 607 | .10298 | .04512 | .01521 |
| Train, stable margin | 346 / 1,801 | 64 / 346 | .12088 | .06633 | .01274 |
| Validation, all | 202 / 202 | 36 / 192 | .03360 | .01522 | .01522 |
| Validation, positive | 142 / 202 | 25 / 142 | .05821 | .03228 | .02269 |
| Validation, margin | 78 / 202 | 13 / 78 | .10544 | .05914 | .02283 |
| Validation, stable margin | 46 / 202 | 5 / 46 | .11125 | .07798 | .01776 |

Screen and fresh means use only accepted roots. Fresh per root credits
zero change where the rule keeps the baseline. Reversal means opposite
strict signs. The [full results](../../evidence/pimc-heldout-v8727.json) include
percentile intervals from 4,000 bootstrap resamples of complete seeds
using seed 8727. Each split is resampled separately, retaining the number
of decisions in each seed. Validation contains just 27 independent game
seeds, training 252. Treat differences between rules as exploratory.

## Next experiment

The stability filter improves the point estimate per accepted action, but
the per-root estimate drops in both splits. Test directing extra worlds to
unstable close calls at a fixed simulation budget. Keep a separate set of
worlds for final confirmation and compare full-run wins on fresh paired seeds.

## Follow-up with a matched simulation budget

Of the 78 validation challengers above the archived margin, 32 were unstable.
For these 32, add two worlds, pool them with the screening pair, and revert
to the baseline if the four-world mean drops below 0.005. Score the veto on
the other two worlds. Average all six splits within each decision before
bootstrapping by seed. The control checks the same number of uniformly
selected eligible challengers, using its analytic expectation. This matches
the number of paired worlds. Individual simulations can take different times.

Against that control, the change in short-horizon return per root was
+0.00051 on train and −0.00034 on validation. The validation 95% interval
was [−0.00123, +0.00024]. This exploratory rule reused the pilot after
the first analysis. The data do not establish an advantage. Keep the current
search defaults. A new test should measure full-run wins per CPU hour on
fresh seeds, including positions where the system declines to search.

Run locally with Python 3.14 and NumPy from the repository root.

```powershell
py -3.14 scripts/pimc_heldout_worlds.py
py -3.14 -m pytest -q tests/test_pimc_heldout_worlds.py
```
