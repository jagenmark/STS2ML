# Silent A10 • One decision before the bosses

## Conditional plan

If none of the six [boss substitutions](boss-switch.md) on v30208 openings has a positive lower bound for the paired 95% change in wins, check the earlier [card hypotheses](cards.md). This is an exploratory screen on the same development games. It does not authorize changes to training or a new training branch.

Use the archived v30208 public greedy policy with its actual event gain on the same 192 seeds. Count decision caps as losses. Do not select by outcome. Run only if it fits within the remaining two-hour CPU allocation for this investigation, with a maximum of 15 minutes for this part. Keep the same host, policy checks, CPU lock, priority, storage limits and stop conditions. Use one alternate action per continuation and resume ordinary greedy immediately.

- **Tactician** is the first reward test. At the first skip of a qualifying three-card reward containing Tactician after a qualifying discard pick, verify a discard source is still present in the deck. If so, take Tactician instead. Use the same qualifying menus and card lists as the [reward audit](../../../scripts/silent_card_audit.py), including its filters on room, options and card pool.
- Evaluate **Reflex after discard** and **Burst after a poison skill** separately under the same conditions. Never change two choices in one playthrough, even if a game qualifies for several comparisons.
- As a distinct check on a [fixed option collision](../../archive/schema14/event-audit.md), replay the first multi-choice visit to **The Future of Potions?**. Compare ordinary v30208 greedy with choosing the first legal option, the observed behavior when all those logits were tied before the event update. Keep the same v30208 actor on both branches. A matched first slot changes nothing. This measures an action change at this menu alone. It cannot estimate a training effect.

Identify candidates from the archived routes, including capped games, and reconcile every trigger against the public replay. Verify the entire original receipt and the decision prefix, including any detached public offer information, before counting a continuation. Treat games with no trigger or missing enabler as unchanged. Count wins gained and displaced, earlier deaths and final-boss outcomes on all 192 games. Report conditional opportunity counts separately. Use conservative sparse paired intervals where appropriate. Keep the four comparisons separate, with no hindsight combination. Replicate a promising rule on unused games before selection.
