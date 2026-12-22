# KICK-02 · Entropy ablation after v128

## Protocol

Use the full [KICK-01](../kick01/README.md) v128 checkpoint, SHA-256 `3827e87766be58b53496d9548198e462a9923cdff461f367d9cf8231aa1900c5`. Keep the parent intact. Set combat and macro entropy bonuses to zero from v129. Preserve entropy diagnostics, T=0.5 sampling and PPO, optimizer, controller, EMA, curriculum, RNG, stream prefixes, bank, teacher and all other training settings. The parent completed 126 policy updates and two critic warmups. Update 127 at v129 has β = 0.30/127. Update 128 at v130 has β = 0. No inference or labels from v130.

The isolated branch uses `artifacts/s15-kick01-noent/online`. Retain the full restart set, raw and EMA at v128, v130, v192 and v256, the original v0 panel and lock, training journals, evaluation games and receipts. Budget about 2.2 GiB including host logs. Preserve the existing memory, disk and retry guards. The branch stops at v256 regardless of results. No other GPU run overlaps it. Use the CPU environment from the project root for the supervisor and offline report.

```powershell
.venv/cpu/Scripts/python.exe scripts/schema15_kick_watch.py --no-entropy
.venv/cpu/Scripts/python.exe scripts/schema15_kick_report.py
```

## Measurements

- Compare raw and EMA on the same 192 Block 1 seeds at the fork and both v256 endpoints. The final panel stays sealed. Count actual elite encounters, runs encountering at least one elite, smiths per rest decision, card skips per reward decision and wins per Act 3 entry.
- Group fresh training completions by completed update, v129–256 with two equal halves and a final 32-update window. Exclude practice and seed replay. Return is the undiscounted sum of actual environment rewards. Reconstruct from terminal progress for the parent and for episodes crossing the resume boundary. The fresh reset pays zero on floor one. Each subsequent floor pays 0.02, act advances pay 0.10 and 0.50, the first final boss pays 1.50, victory pays 4 and a step limit costs 1. Verify reconstruction against all complete reward traces in the branch.
- Measure natural-log entropy and forward KL on the identical multi-choice v0 panel at T=0.5. Keep online raw observations and CPU replay for raw and EMA separate. Cumulative KL sums the final full-menu update-start to update-end KL for each of the 128 updates on its own sampled choice panel, weighted by domain choice counts within each update. Also report behavior-reference and sampled approximate sums. Endpoint KL from v128 or v0 on a single fixed panel is a separate measurement.
- The supervisor writes `comparison.json` in the branch root. Confidence intervals use seed pairing. Training episodes come from evolving policies and can span updates. The experiment has one training continuation per condition.

## Launch verification

Native parity passed on 10,000 rows with zero mask errors. CPU restore verified the raw, EMA, optimizer and controller hashes, all 24 streams and bank generation 128. At v129 the teacher covered 58,930 combat and 7,052 macro choices with no failures. The same 111 fresh episodes produced 38 wins in both arms. Entropy probe gradients were zero in both domains. The v130 publication recorded zero bonuses and no teacher labels.

## Result at v256

Removing the bonuses improved fresh sampled outcomes throughout this continuation. It did not establish a greedy improvement. Raw gained seven wins against the parent but remained twelve below the fork. EMA lost nine wins against the parent. The raw policy became much more concentrated on the fixed panel while its cumulative KL increased. A lower entropy alone did not restore the fork's elite frequency or Act 3 conversion.

The [comparison](comparison.json) contains the original report. The KICK-02 v256 full checkpoint SHA-256 is `9aa89cdd0d47dc23c710608026a6f4bd5ef57fc06c00e1dce7d28026bc4a1aa9`. All 192 development seeds were paired across all six policies. No final seeds were used. Against the parent, raw had 28 branch-only wins and 21 parent-only wins (+3.65 percentage points, paired bootstrap 95% interval −3.65 to +10.94, exact paired p = 0.392). EMA had 8 and 17 (−4.69 points, −9.90 to +0.52, p = 0.108). These intervals capture seed variation for these checkpoints. Each condition has only one training trajectory.

| Greedy policy | Wins / 192 | Runs with elite | Elites/run | Smith | Skip | Act 3 wins/entries | Macro H | Combat H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fork raw | 91 (47.4%) | 189 | 4.62 | 49.8% | 36.5% | 91/146 (62.3%) | .337 | .666 |
| KICK-01 raw | 72 (37.5%) | 178 | 3.17 | 51.4% | 41.8% | 72/135 (53.3%) | .443 | .678 |
| KICK-02 raw | 79 (41.1%) | 185 | 3.66 | 48.6% | 41.0% | 79/145 (54.5%) | .241 | .474 |
| Fork EMA | 98 (51.0%) | 189 | 4.72 | 54.7% | 32.5% | 98/148 (66.2%) | .287 | .601 |
| KICK-01 EMA | 106 (55.2%) | 189 | 4.66 | 54.4% | 33.5% | 106/153 (69.3%) | .306 | .613 |
| KICK-02 EMA | 97 (50.5%) | 190 | 4.60 | 54.6% | 33.8% | 97/147 (66.0%) | .280 | .580 |

H is entropy in nats on the fixed v0 panel, 128 choices per domain, computed separately from greedy play. The fork is v128. Both endpoints are v256.

| Fresh window | KICK-01 wins | KICK-02 wins | Mean return 01 / 02 | Cumulative KL 01 / 02 |
|---|---:|---:|---:|---:|
| v129–192 | 2,111/7,221 (29.23%) | 2,501/7,100 (35.23%) | 3.076 / 3.468 | .0804 / .0960 |
| v193–256 | 1,855/7,748 (23.94%) | 2,654/7,447 (35.64%) | 2.750 / 3.469 | .0859 / .1011 |
| v225–256 | 932/3,931 (23.71%) | 1,303/3,764 (34.62%) | 2.720 / 3.400 | .0438 / .0511 |
| v129–256 | 3,966/14,969 (26.49%) | 5,155/14,547 (35.44%) | 2.907 / 3.469 | .1663 / .1971 |

Sampled Act 3 conversion rose from 40.77% to 50.04%. All 14,511 complete branch reward traces matched reconstruction. The other 36 crossed a restore boundary. The parent recorded only the fields needed for reconstruction. Cumulative combat KL was .1713 / .2023, macro .1169 / .1454. Behavior-reference sums were .3546 / .4171 and sampled approximate sums .1071 / .1245.

The disk guard interrupted the first segment after v219. The watcher restored v192 once four restart samples passed. The comparison discards the original v193–219 tail and uses the completed replacement segment through v256. The guard thresholds and treatment stayed unchanged. Retain the full restart sets and paired evidence. No extension was launched.
