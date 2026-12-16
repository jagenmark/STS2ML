# Critic behavior leading up to the v21618 pause

The [retrospective audit](../../evidence/critic-timeline-v21618.json) covers all 4,507 updates from v17111 through v21617. It verifies episode accounting and the logged policy lag. The original [fixed follow-up](schema13-win-trend.md) remains the primary result. This additional check includes the latest 24 updates and the four remaining pairs of adjacent checkpoint files after v21228.

## Fresh games and training diagnostics

| Updates | Fresh wins / completed games | Win rate | Value MSE before | Value MSE after | Odd / all diagnostic updates |
|---|---:|---:|---:|---:|---:|
| v17498–18521 | 3,866 / 43,834 | 8.82% | 0.164 | 0.087 | 68 / 74 |
| v18522–19545 | 4,124 / 43,534 | 9.47% | 0.142 | 0.088 | 69 / 74 |
| v19546–20569 | 3,893 / 44,343 | 8.78% | 0.230 | 0.078 | 69 / 75 |
| v20570–21593 | 3,256 / 46,642 | 6.98% | 0.288 | 0.083 | 68 / 72 |

MSE means squared error against the batch's bootstrapped targets. Both pre-fit and post-fit measurements use the same selected updates. The states and targets change across updates. The diagnostic schedule heavily favors odd learner versions. The pre-fit gap grew well before the last 1,024-update period. This time association cannot identify the cause of the decline.

All fresh outcomes are counted at the update where the game finished, including decision caps as losses. Grouping by even reporting updates gives 8.95% to 6.96% for the original comparison. Odd reporting updates give 8.62% to 7.00%. A game can span updates. The parity split by itself does not evaluate a single frozen player.

Moving both 1,024-update windows forward 24 updates yields 3,861 wins in 44,434 games and 3,240 in 46,623 games. The difference is −1.74 percentage points (95% interval −2.42 to −1.08 using 32-update blocks). This is a sensitivity check on heavily overlapping periods.

## Four later pairs on the same historical boards

Use the [same inputs](schema13-critic-stability.md#what-happened-on-the-same-inputs) for every checkpoint, including the final pair. Compare each earlier raw distribution with the next raw distribution. The last row describes the entry gap between two saved models. Training stopped before a new update could use them as a pair.

| Earlier → later | Combat value RMS | EMA value RMS | Mean policy TV | Forward KL | Earlier action mass outside [0.8, 1.2] | Top actions changed |
|---|---:|---:|---:|---:|---:|---:|
| v21292 → v21293 | 0.600 | 0.009 | 9.17% | 0.057 | 26.72% | 10 / 118 |
| v21375 → v21376 | 0.667 | 0.006 | 10.86% | 0.099 | 36.20% | 14 / 118 |
| v21503 → v21504 | 0.616 | 0.011 | 11.67% | 0.117 | 35.36% | 13 / 118 |
| v21617 → v21618 | 0.251 | 0.010 | 9.53% | 0.086 | 28.39% | 9 / 118 |

Each value RMS uses 128 combat decisions. Policy metrics average the 118 non-forced menus. Total variation (TV) is half the sum of absolute differences in probabilities in one menu. The ratio statistic sums the earlier probability of actions whose later-to-earlier probability ratio is outside the PPO interval. It does not measure how often a particular gradient was clipped. The evidence also gives the corresponding 128 non-combat states and 102 non-forced menus.

The smaller value gap in the last pair coexists with a sizable policy change. Check policy mismatch directly when comparing critic interventions. Four retained pairs cannot replace the original consecutive series for measuring oscillation or establish whether a change would win more games.

## Reproduction on the training workstation

Use the same [frozen environment](schema13-win-trend.md#historical-reproduction) through `DOTNET_TieredCompilation` in the second block. Require the recorded manual pause and the eight recorded weights, including v21618. No game host or optimizer is required. Every model hash is checked against its publication. The last two models lack a later training receipt for their use by a lagged actor.

```powershell
$cf = "$lab/timeline-src"
New-Item -ItemType Directory -Path $cf | Out-Null
foreach ($name in 'critic_timeline.py','critic_stability.py','win_trend.py','boss_switch.py','draft_trial.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$cf/$name"
}
py -3.14 -B "$cf/critic_timeline.py" --out "$lab/timeline.json"
py -3.14 -B -m pytest "$p/test_critic_timeline.py" -q
```
