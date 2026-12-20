# Silent A10 • Does saving a potion help?

## Scope fixed before the potion replays

In the [progress audit](progress.md), 29 of 46 second-boss deaths at v30208 began with an empty belt. A stronger deck can both save potions and win more often. This exploratory check changes voluntary potion use on the [same public greedy openings](boss-switch.md) and counts every first-fight death. It cannot change a training or deployment decision on its own.

**Primary rule.** During the first Act 3 boss, if the policy wants to use its only remaining potion and can play another legal move, choose the highest-scoring legal non-potion move. Reapply on each eligible decision. The rule counts occupied slots, including passive potions. It cannot prevent automatic use, potion creation or other effects. Keep ordinary greedy everywhere else, including the second fight.

**Separate controls.** Disable voluntary potion use throughout fight one only, or throughout fight two only. In each case use the same fallback, excluding both use and discard when replacing a use. Each comparison starts independently from ordinary greedy. Never combine these changes or select a rule by opponent. Use only host-provided legal actions, preserve the actor's original scores and break ties in original menu order. No lookahead, private information, forced gifts or injected resources.

**Checks.** Freeze v30208, including its event gain. Compare every game reaching boss one with its entire verified BBB result from [AUDIT-03](boss-switch.md), including the exact final digest. Require the same prefix at every fork and the same boss entries until a choice differs. Leave earlier failures and decision caps in the 192-game denominator. Record decisions changed, affected games, gained and lost wins, first-boss deaths, both fights' potion use, shared second-boss HP and inventories. Use the same paired intervals as AUDIT-03. Report all three comparisons.

**Mechanism.** The combat advantage [bootstraps at the map](../../../experiments/silent_online/public_ppo/schema10_credit.py) between fights. Measure how well the public EMA value there ranks outcomes on the unchanged branch and whether it favors the winner on paired first-fight changes when both reach the second fight. Compare the logged difference between consecutive map values to the original route. Use public values only as a diagnostic. The training critic receives additional information. No forecast influences an action.

**Limits.** Run only after the boss comparison and its conditional one-choice check, if time permits. One idle CPU worker for at most 25 minutes, within the original two-hour total, including control replays and earlier checks. Use the same headroom and scheduling guards and keep all results inside the existing 100 MiB allocation. Do not pause or reconfigure training. Report incomplete coverage and refrain from strength claims if the checks fail.
