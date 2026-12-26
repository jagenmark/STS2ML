# Silent A10 • Where did the last 135M decisions help?

## Interim result at the requested stop

The [first 80 of 192 games](boss-switch-interim.json) ran in seed order, 0–79. All 160 ordinary results matched the stored receipts. The 11 assignments shared paths until a decision differed, with 533 verified forks. This prefix includes all six boss orders, one B decision cap and every earlier death. The diagnostic stopped on request. The remaining 112 games are unplayed and the full-panel decision rule remains pending.

| Change from v30208 | Won / 80 | Gained | Displaced | Net |
|---|---:|---:|---:|---:|
| None | 42 | — | — | — |
| v28836 on boss one | 47 | 7 | 2 | +5 |
| v28836 on boss two | 40 | 4 | 6 | −2 |
| v28836 on both | 46 | 7 | 3 | +4 |
| Practice mode on boss one | 43 | 5 | 4 | +1 |
| Practice mode on boss two | 42 | 3 | 3 | 0 |
| Practice mode on both | 42 | 3 | 3 | 0 |

Both BBB and BAB reached boss one 68 times and died there seven times, with one first-fight death changing in each direction. On their 60 shared second entries, using v28836 in fight one consumed **79 vs 59 potions** there and reached fight two with **4.32 more HP on average**. The winner entered healthier in seven of the eight shared reversals. In game 12 both used two potions against Queen. The alternate reached Aeonglass at 62 HP rather than 43 and won. In game 22 it entered Queen with 60 HP and an empty belt and lost, while ordinary greedy arrived with 42 HP and one potion and won.

Fight one is a lead. The nominal conservative 95% interval for +5/80 spans −6.66 to +18.29 percentage points, before accounting for multiple comparisons or interim inspection. On A openings, playing B on the first boss also added one win (42 vs 41). No universal preference or causal effect of potion timing follows. The [single choice](one-choice.md) and [potion](boss-potions.md) tests were not run. Keep both pinned actors and the verified local records in `artifacts/s14-boss-switch`. The [report](../../../scripts/schema14_boss_report.py) still requires all 192 before a final result.

The source for the saved prefix is available at `a7f9446d`. The logged file hashes match that revision with the original on-disk line endings (CRLF for schema14_actions, schema14_env and schema14_macro). The working copies of schema14_eval and schema14_sequence_lane changed independently after the stop. Use the original matching code for any continuation. Keep the protocol check intact.

## Plan fixed before playing the comparisons

The [progress audit](progress.md) found 97 wins at v28836 and 96 at v30208 on the same 192 development games. It also found that the winner usually entered the last fight with more HP when both reached it. This comparison tests changes in play at identical openings. The older [Schema 13 control](../../archive/schema13/schema13-boss-crossover.md) is a precedent, not evidence about the new policy.

Use the two frozen public EMA actors from the audit. **A** is v28836 and **B** is v30208. Play all eight assignments on the existing S14_EVAL indices 0 through 191. The letters specify three roles in order.

1. All decisions outside the final two combats, including every earlier combat and intervening map or inventory choices.
2. Combat decisions, including combat prompts, at the Act 3 floor 15 boss.
3. Combat decisions, including combat prompts, at the Act 3 floor 16 boss.

**Primary comparison.** On B's opening, substitute A only in the first fight (BAB) or only in the second (BBA). Compare each to BBB. Also compare both substitutions (BAA). Use the reverse switches on A's openings to check dependence on the opening distribution. Average each role's change over the six orders of replacing A with B to allocate the observed difference. These are endpoint comparisons. Several architecture and training changes separate the versions.

**Practice check.** The current actor has [separate learned modes](../../archive/schema14/schema14-mode.md) for full games and practice. Use the same frozen B actor with its practice embedding (P) in fight one only (BPB), fight two only (BBP) and both (BPP). Everything else stays in full-game mode. No practice rewards, restarts or practice decks are introduced. This tests whether changing that one input at inference would help. It cannot measure the training effect of practice.

**Controls.** Use v0.114.0, fast18b combat-v2, seeded acts, v2 menus, the standard Smith constraint, the frozen FP32 CPU actor and greedy choices throughout. Preserve the checkpoint-specific projection, including the scheduled event gain. Compare both ordinary policies with their complete stored receipts. Reproduce the exact host action prefix, public state, legal commands and sequencing preview at the switch. Score from before the first boss. A role with no playable decision cannot change the path. Do not select by survival, a favorable sampled draw or the final outcome. Count the 3,000-decision cap as a non-win. Record any replay failure separately and resolve it before reporting a complete panel.

**Scoring.** Count gains and displaced wins per 192, with paired 95% intervals. Also give results per first-boss opening, first-fight deaths, HP and potions on shared second-boss entries and results by ordered boss pair. The shared subset is descriptive. Keep the 25-HP cost cut from [AUDIT-01](solver-losses.md). Do not use any of these games for training or change the live policy from a development result.

**Budget.** One idle CPU worker and one simulator, with the normal evaluation lock, resource checks and reduced window. Yield to scheduled evaluations and to recovery. Allow up to two hours of CPU evaluation windows including controls, with at most 100 MiB of local evidence. Keep the training mode, architecture, reward, weights and sampling unchanged. Check a prospective candidate on unused games before considering deployment.
