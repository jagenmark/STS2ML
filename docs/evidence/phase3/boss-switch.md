# Silent A10 • Where did the last 135M decisions help?

## Plan fixed before playing the comparisons

The [progress audit](progress.md) found 97 wins at v28836 and 96 at v30208 on the same 192 development games. It also found that the winner usually entered the last fight with more HP when both reached it. This comparison tests changes in play at identical openings. The older [Schema 13 control](../../archive/schema13/schema13-boss-crossover.md) is a precedent, not evidence about the new policy.

Use the two frozen public EMA actors from the audit. **A** is v28836 and **B** is v30208. Play all eight assignments on the existing S14_EVAL indices 0 through 191. The letters specify three roles in order.

1. All decisions outside the final two combats, including every earlier combat and intervening map or inventory choices.
2. Combat decisions, including combat prompts, at the Act 3 floor 15 boss.
3. Combat decisions, including combat prompts, at the Act 3 floor 16 boss.

**Primary comparison.** On B's opening, substitute A only in the first fight (BAB) or only in the second (BBA). Compare each to BBB. Also compare both substitutions (BAA). Use the reverse switches on A's openings to check dependence on the opening distribution. Average each role's change over the six orders of replacing A with B to allocate the observed difference. These are endpoint comparisons. Several architecture and training changes separate the versions.

**Practice check.** The current actor has [separate learned modes](../../schema14-mode.md) for full games and practice. Use the same frozen B actor with its practice embedding (P) in fight one only (BPB), fight two only (BBP) and both (BPP). Everything else stays in full-game mode. No practice rewards, restarts or practice decks are introduced. This tests whether changing that one input at inference would help. It cannot measure the training effect of practice.

**Controls.** Use v0.114.0, fast18b combat-v2, seeded acts, v2 menus, the standard Smith constraint, the frozen FP32 CPU actor and greedy choices throughout. Preserve the checkpoint-specific projection, including the scheduled event gain. Compare both ordinary policies with their complete stored receipts. Reproduce the exact host action prefix, public state, legal commands and sequencing preview at the switch. Score from before the first boss. A role with no playable decision cannot change the path. Do not select by survival, a favorable sampled draw or the final outcome. Count the 3,000-decision cap as a non-win. Record any replay failure separately and resolve it before reporting a complete panel.

**Scoring.** Count gains and displaced wins per 192, with paired 95% intervals. Also give results per first-boss opening, first-fight deaths, HP and potions on shared second-boss entries and results by ordered boss pair. The shared subset is descriptive. Keep the 25-HP cost cut from [AUDIT-01](solver-losses.md). Do not use any of these games for training or change the live policy from a development result.

**Budget.** One idle CPU worker and one simulator, with the normal evaluation lock, resource checks and reduced window. Yield to scheduled evaluations and to recovery. Allow up to two hours of CPU evaluation windows including controls, with at most 100 MiB of local evidence. Keep the training mode, architecture, reward, weights and sampling unchanged. Check a prospective candidate on unused games before considering deployment.
