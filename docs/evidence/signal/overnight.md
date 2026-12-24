# Silent A10 signal studies, 23–24 December 2026

The user stopped both queues at **09:35:26 CET on 24 December**. No learner ran, no weights changed and no restart is scheduled. Keep the current policy and training settings. The clearest observation concerns how a frozen model plays. The experiment cannot determine how a different training distribution would affect learning.

The [three original screens](README.md) and [sampling study](modes.md) used the same frozen public KICK-02 raw BF16 v128 policy on v0.114.0. The [verified counts and estimates](overnight.json) include the policy hash, decision charges, individual block counts, paired results and hashes of the local evidence. All times below are Stockholm time.

## What ran

| Study | Games excluding checks | Charged decisions | Verdict at stop |
|---|---:|---:|---|
| SIGNAL-01 · update value | 4,796 | 3,197,174 | Fit collection complete. No update estimate. |
| SIGNAL-02 · Smith versus Heal by combat mode | 0 | 0 | Never started. The interaction remains untested. |
| SIGNAL-03 · take versus skip | 0 | 0 | Never started. No evidence on Tactician, Reflex or Burst. |
| SIGNAL-04 · full-game sampling | 3,540 | 2,424,519 | 885 complete four-way comparisons. Descriptive only. |
| **Total** | **8,336** | **5,621,693** | **5,681 distinct development seeds** |

### SIGNAL-01

The frozen player won **1,577/4,796 games (32.88%, Wilson 95% interval 31.57–34.22%)** in the fit sample. No games failed or hit the cap. The fit allocation had 2,826 decisions left out of 3.2M, below the 3,000 needed to admit another game. The collection step closed normally. These outcomes describe a different set of seeds from SIGNAL-04 and should be kept separate.

The queue never admitted the learner. The planned readout, matched PPO step, calibration (0.8M) and independent scoring (4M) did not run. The fixed 8M plan therefore yielded no evidence about update value or variance reduction. SIGNAL-02 and SIGNAL-03 were sequential successors with separate 5M caps. Neither used any budget.

### SIGNAL-04

Each seed was played once in each mode. **S** samples legal actions at temperature 0.5. **G** picks the first highest-ranked legal action. Macro covers decisions outside combat. All four modes share a per-seed random stream, advanced even for greedy actions. Their later positions can differ. The comparison unit is the seed.

| Combat | Macro | Wins / 885 | Win rate (Wilson 95%) | Decisions | Mean length | Cap losses | Wins / 1M decisions |
|---|---|---:|---:|---:|---:|---:|---:|
| S | S | 300 | 33.90% (30.86–37.08) | 594,799 | 672.09 | 0 | 504.37 |
| G | S | 344 | 38.87% (35.71–42.12) | 599,400 | 677.29 | 0 | 573.91 |
| S | G | 367 | 41.47% (38.27–44.74) | 613,019 | 692.68 | 1 | 598.68 |
| G | G | 407 | 45.99% (42.73–49.28) | 616,391 | 696.49 | 0 | 660.30 |

The one game reaching 3,000 decisions counted as a loss. Six sealed blocks of 128 seeds and 117 complete groups from partial block 6 (468/512 games) give consecutive ordinals 0–884. There were no unpaired completed games. The fixed primary test required **4,096** groups. Only **21.6%** were available, so its result is null. The exported primary status of `pending` records this unmet sample requirement. The queue is closed.

With macro sampling held fixed, greedy combat gained 157 wins and displaced 113. Both players won 187 games and both lost 428. The **44 net wins** translate to **+4.97 percentage points**. The paired interval includes a possible loss. Changing both roles together gained 107 net wins, which cannot be attributed to combat alone.

| From → to (combat / macro) | Wins gained | Wins lost | Net wins | Difference in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| S/S → G/S | 157 | 113 | +44 | +4.97 | −2.82 to +12.76 |
| S/G → G/G | 133 | 93 | +40 | +4.52 | −2.80 to +11.84 |
| S/S → S/G | 157 | 90 | +67 | +7.57 | +0.05 to +15.09 |
| G/S → G/G | 175 | 112 | +63 | +7.12 | −0.82 to +15.06 |
| S/S → G/G | 192 | 85 | +107 | +12.09 | +4.34 to +19.84 |
| G/S → S/G | 152 | 129 | +23 | +2.60 | −5.32 to +10.52 |

The combat effect under greedy macro minus that under sampled macro was **−0.45 points** (−12.35 to +11.45). The data do not establish an interaction or which role contributes more. All paired intervals use pointwise empirical Bernstein bounds across seeds without adjustment for multiple comparisons. All comparisons are descriptive. No checkpoint, mode or training scheme was selected.

## Time, interruption and stop

| Stockholm time | Event |
|---|---|
| 23 Dec 23:30 | Queue window opened. |
| 23:38:18–00:24:50 | SIGNAL-01 collected the fit games on CPU. |
| 24 Dec 00:25:14 | First memory hold for the learner. |
| 00:25:31–00:41:16 and 00:43:08–01:03:16 | SIGNAL-04 used otherwise idle CPU time while the first queue waited. |
| 01:03:15–01:03:16 | A watchdog check rejected the next game before reset. Four in-flight games finished. |
| 01:03:16–09:35:26 | No further games. The final memory check was at 09:29:57. |
| 09:35:26 | User stop applied to both queues. The owner retry and independent watchdog were disabled. |

The failed attempt at index 3540 used zero decisions. An immediate read reproduced a negative receipt age in 165/250 cross-interpreter checks and 0/250 checks with the same interpreter. The precise age seen by the worker was not logged. The watchdog writer was aligned with the CPU runner's Python 3.11.15 and the next scheduled receipt passed. The clock, interval and resource gates stayed unchanged.

After the interruption, the partial block could resume only after the original queue finished and the full restart checks passed. Across **48 admission checks**, all **192** samples showed **14.126–14.785 GiB** available RAM against a 15 GiB requirement. Available commit (31.162–31.833 GiB) and disk (28.663–30.057 GiB) cleared the respective 26 and 15.25 GiB gates. No restart qualified. For any separately authorized learner run, check sustained memory headroom before booking the window.

## Accounting and verification

| Work | First games / decisions | Matched games / decisions | Control replays / decisions | Session wall | Observed CPU seconds |
|---|---:|---:|---:|---:|---:|
| SIGNAL-01 | 4,796 / 3,196,489 | 0 / 0 | 1 / 685 | 46m 32s | 13,332.125 |
| SIGNAL-04 | 885 / 594,799 | 2,655 / 1,828,810 | 1 / 910 | 35m 52s | 10,073.016 |
| **Total** | **5,681 / 3,791,288** | **2,655 / 1,828,810** | **2 / 1,595** | **1h 22m 24s** | **23,405.141** |

Both control replays reproduced their trajectories and are excluded from win rates. Charges include forced decisions. There were 8,338 resets, 4,797 initial saves, zero practice games and zero GPU seconds. SIGNAL-04 used 2,423,609 decisions on the scored games. Its 144M decision and 49,152 group limits were ceilings. No allocation moved between studies.

Sessions occupied 13.6% of the 10h 05m 27s window. The final 8h 32m 10s elapsed without a new game. Observed CPU time is a lower bound of 6.50 core-hours. The meter covered multiple processes, with only game CPU available for 112 early hosts. Polling can miss short-lived processes. External setup, recovery and monitoring costs are outside the measured sessions.

The stop audit reconciled both ledgers, all 4,797 trajectory files and 168 saved-state files, the extension blocks and the frozen input identities. The shared lock was free and there were no workers or outstanding reservations. Both pre-stop states were retained. The local stop record is `artifacts/signal-queue-20261223/stop-receipt-20261224.json`. The verified partial result is `artifacts/signal-overnight-20261224/report-1798101436946605300.json`. The [portable evidence](overnight.json) records SHA-256 values for these receipts and their supporting files.
