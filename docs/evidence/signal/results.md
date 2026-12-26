# SIGNAL closeout · 25 December 2026

**Keep the production players frozen.** On KICK-02 raw v128, changing how the actor chose combat actions improved wins without training. Hold action selection fixed when comparing learning methods. These [diagnostics](README.md) and the [paired extension](overnight.md) used development seeds. The [numerical archive](results.json) includes result hashes, contrasts and pointwise 95% intervals.

## Full runs with four sampling modes

On the fixed first 4,096 seeds with sampled strategy, greedy combat won 38.16% versus 34.33% for sampled combat. It rescued 684 wins and displaced 527. The difference was **+3.83 percentage points** (paired empirical Bernstein 95% interval +0.82 to +6.84, exact two-sided McNemar p = 0.00000716). The two arms cost 5,535,020 decisions.

Across all 7,147 complete groups, the following rates are descriptive. The sample overlaps the primary test. Three additional games count toward cost only.

| Combat | Strategy | Wins | Win rate |
|---|---|---:|---:|
| Sampled | Sampled | 2,455 | 34.35% |
| Greedy | Sampled | 2,745 | 38.41% |
| Sampled | Greedy | 2,944 | 41.19% |
| Greedy | Greedy | 3,237 | 45.29% |

The interaction was +0.04 points (−3.05 to +3.14). The highest observed rate gives no independent confirmation of a selected policy.

## Three independent screens

- **SIGNAL-01.** Fit used 4,796 games and calibration used 1,163. On 5,945 scoring games the readout increased squared loss against the pre-run baseline by 0.00287 (0.00114 to 0.00460). Retire this readout. The isolated 24-step update measured a local direction only.
- **SIGNAL-02.** Among 7,250 of 7,325 games reaching the rest choice, greedy combat gained 5.75 points (+3.48 to +8.02). The change in Smith versus Heal advantage was +1.06 points (−3.48 to +5.60). The evidence leaves the ranking unresolved.
- **SIGNAL-03.** After 3,601 fit games, the frozen selector reached 579 eligible choices in 3,627 scoring games. Population gains were +0.50 points versus skipping (−0.88 to +1.88) and +0.94 versus taking (−0.43 to +2.31). Keep the existing acquisition rule.

## Cost and recovery

| Study | Completed games | Charged decisions | Observed CPU seconds |
|---|---:|---:|---:|
| 01 | 11,904 | 7,991,684 | 45,455.86 |
| 02 | 7,325 | 4,997,043 | 20,212.97 |
| 03 | 7,228 | 4,994,645 | 19,958.14 |
| 04 | 28,591 | 19,540,991 | 79,535.73 |

The first three studies used 26,457 independent games. The extension used 7,148 first assignments and 21,443 matched games. Total charges of 37,524,363 include smoke replays of 685, 675, 371 and 910 decisions respectively. Five reboot interruptions cost 1,911 decisions and their original assignments used 3,048 more on retry. One extension failure before reset cost zero decisions. No practice or GPU time. Inherited training is excluded.

Observed CPU time is a lower bound. The first fit meter missed startup for 112 hosts. Extension blocks 11, 28, 29, 36, 41 and 53 each had one process acquisition race. Extension sessions took 16,949 seconds over 84,864 elapsed seconds including holds. External setup and final reporting are excluded.

The [admission revision](resume.md) preserved assignments. A source change after the five scoring workers loaded caused one SIGNAL-03 finish failure. Recovery verified the original DLL and isolated revision 1b3864a5, repeated only the analysis and retained the failure cost. No games ran during the later watchdog outage. Resource holds preserved every block.

The last reservation was at 22:59:59.596 UTC on 24 December. Block 55 retained 431 games and 299,201 decisions. The last game drained at 23:00:03 UTC with zero reservations left. Both queues released the lock and the independent guard retired. The verified receipts, ledgers, meters, source pins and logs remain under the private artifacts roots signal-queue-20261224-r14b and signal-overnight-20261224-r14b.
