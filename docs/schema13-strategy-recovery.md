# ARCH-08 · Strategy before and after the pause

## Fixed comparison plan

Which decisions beyond Smith changed on the way to v21618 and moved
back in both [private continuations](schema13-ppo-start.md)? The
[previous analysis](schema13-strategy-history.md) and 49-offer skip
results are known. Freeze the following screen before rescoring the
expanded panel. This follow-up selects questions for paired play. It
cannot measure the effect of a different decision on wins.

- Use the 256 public macro records from each of v18583, v19903, v20630
  and v21293. Hold each state, HP, legal menu and physical bindings
  fixed across models. Omit forced choices. Count identical encoded
  inputs once. Check dependence on repeated visits by retaining one
  decision per seed, act, floor and phase. Report HP bands below one
  third, one third to below two thirds and at least two thirds. Keep
  both archived v16916 removal prompts as separate case studies.
- Compare EMA v19903 to v21618, then v21618 to A v22293 and B v22290.
  At temperature one measure the probability of skipping an Act 1 or 2
  reward, opening removal when legal, buying any card, relic or potion
  when at least one is for sale to this player, and choosing an Elite
  when there is another room type. Include every legal alternative in
  each denominator. Treat individual cards, purchase types, other rooms,
  top choices and total variation as descriptive. Inspect raw policies,
  intervening checkpoints and each arm at v22016 separately.
- For the twelve primary changes resample whole seeds together across
  all menus and models, weighting each menu once. Use 10,000 draws
  with seed 21618. Use the 95th percentile of the largest absolute
  centered error in each draw for a simultaneous band. Require at least
  20 seeds, changes of at least three percentage points, bands excluding
  zero and opposite signs in both continuations relative to the earlier
  change. Require the directions to survive removing all fixed offsets,
  changing menu presentation without offsets and retaining one decision
  per site. Keep the primary analysis on the original presentations.
- A pass prioritizes a matched continuation check on new positions.
  Otherwise keep existing priorities. A failure to detect common
  movement leaves specific decisions open. No policy change follows.
- Use one low-priority CPU thread, existing frozen data and the NumPy
  reference. No engine, GPU, training or new game evaluation. Keep new
  outputs under 10 MiB and leave at least 23.3 GiB free. Stop on changed
  checkpoint identity, invalid bindings, failed order or value controls,
  or a timing conflict. Do not repair a failure by selecting new endpoints.
