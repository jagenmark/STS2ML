# PIMC-02 · Which combat decisions survive independent play?

## Decision on 13 December 2026

**Keep the standard reference.** Independent confirmation rejected many interventions without improving the primary outcome. From Act 3 the two methods each won 1,497 of 4,096 continuations. The new rule gained 36 and lost 36, a difference of 0.000 percentage points [−0.317, +0.317]. It changed 33 of 128 decisions. The first and second panels differed by +0.146 and −0.146 points respectively. Act 2 survival moved +0.146 [−0.269, +0.586]. Neither result supports changing the teacher or player.

The [aggregate evidence](evidence/pimc-quality-v22016.json) covers all 256 positions. All 18,464 distinct plan continuations finished, totaling 856,748 game decisions. These are repeated conditional trials. The 8,192 bootstrap draws resample **game positions** within the eight stage and source strata. The table shows percentage point changes from standard search. The win metric includes both bosses when starting from the first one.

| Opening decision | Act 2 changes from sampled / 128 | Survival difference | Act 3 changes from sampled / 128 | Run win difference |
|---|---:|---:|---:|---:|
| Sampled | 0 | −0.854 [−1.855, −0.024] | 0 | −0.317 [−0.903, +0.171] |
| Policy favorite | 55 | −0.732 [−1.636, +0.049] | 45 | −0.537 [−1.074, −0.049] |
| Standard search | 45 | 0 | 48 | 0 |
| Confirm on separate worlds | 28 | +0.146 [−0.269, +0.586] | 22 | 0.000 [−0.317, +0.317] |
| Confirm at four turns | 19 | −0.049 [−0.659, +0.513] | 15 | −0.098 [−0.562, +0.293] |
| Deepen for double boss or potion | 27 | +0.171 [−0.244, +0.610] | 15 | −0.098 [−0.562, +0.293] |
| Win prediction at two turns | 16 | +0.098 [−0.342, +0.562] | 22 | −0.049 [−0.366, +0.244] |
| Separate terminal check in Act 3 | 28 | +0.146 [−0.269, +0.586] | 2 | −0.098 [−0.562, +0.293] |

### What limited the decisions

- **Noisy proposals.** Of 256 proposals, 102 passed the pilot, 27 of those reversed or tied on new worlds and 25 more missed the margin. For the 55 Act 3 proposals passing the pilot, the mean reward advantage fell from 0.1158 to 0.0391. In Act 2 it fell from 0.0810 to 0.0338. Standard halving can keep two challengers plus the baseline. Its final challenger differed from the pilot winner 27 times, including seven switches. The locked comparison changes both selection and the acceptance rule.
- **Win forecasts.** In 79 of 128 Act 3 positions the proposal and sampled action had equal win counts over 32 worlds. Among the 49 remaining pairs the direction agreed with the two-turn critic 28 times, four-turn critic 25 times with eight ties and win head 31 times. In the 40–60% win forecast bin, 22 plan averages predicted 50.4% versus 67.3% observed. Forecasts use greedy leaves and sampled evaluation uses a different continuation policy. Small correlated bins cannot establish calibration or a ranking advantage.
- **Outcome scarcity.** After a positive pilot, eight independent terminal pairs with a one-standard-error deduction confirmed only two Act 3 moves. This cost 53,003 simulated decisions in 880 additional continuations. A zero net outcome at that budget says little about small differences. The standard search used 6,324 rollouts. Testing every pilot and its fixed pair used 2,028 and 2,048 respectively, before auxiliary forecasts and independent evaluation. These are counts of work, with no speed comparison.
- **Sequences.** The private certificate only admitted two complete same-turn leaves at one position. Neither passed. Retaining the locked action everywhere says nothing about the potential of wider, observation-dependent sequences. Investigate which public effects could safely extend coverage before increasing beam width.
- **Action type.** Of 48 standard Act 3 overrides, 29 moved away from the policy favorite and six moved to it. The respective differences from sampling were +0.647 and −0.521 points with both intervals crossing zero. Only six immediately spent a potion in place of another action. No potion rule follows from these counts. On all Act 2 roots the new confirmation changed HP by +0.146 and explicit potion use by +0.006 per fight against standard. Death counts as zero HP. Automatic potion consumption is outside the explicit action count.
- **Where to spend a search.** Against sampling, standard gained 65 and lost 28 survivals at the Act 2 boss (+1.807 points [0.293, 3.564]), versus 17 and 19 at elites (−0.098 [−0.879, +0.635]). There were 64 positions in each stratum. The earlier encounter and reaching the later one depend on play. These subgroup estimates motivate a separate fresh-game comparison. They cannot establish that routing will improve wins.

### Reproduce the diagnostic

Use the local PIMC-01 inputs, including both complete audited panels, v22016 EMA and its private ticket build. The [collector](../scripts/pimc_quality.py) checks the source, runtime, model, observation, memory, ordered actions and policy outputs. The [scorer](../scripts/pimc_quality_eval.py) verifies the pilot and confirmation deltas against native search to 1e-6. Its win score uses auxiliary logit 5, with a maximum shared-critic reconstruction error of 0.00000573. Standard and diagnostic worlds have separate counters. The scorer pairs the public policy's sampling stream by decision ordinal. No further search runs during the scored continuations. Up to 48 decisions bound each short forecast. The win margin is 0.00125, the reward margin 0.005. The card line checks up to three nonbaseline starts and two certified continuations per start. Fallback is the independently confirmed choice.

The [report](../scripts/pimc_quality_report.py) verifies both capture and score manifests and hashes against local files in `artifacts/pimc-quality-v22016`. The [cold check](../scripts/pimc_quality_recheck.py) ran the first case per stage with alternating source panels in a fresh host each, verified every search round and repeated **352/352** outcomes exactly in reverse world and action order. Its initial validator compared sorted integer keys to sorted text keys. Parsing the integer-keyed object to JSON before comparison fixed ordering for actions with two digits, without changing any result.

```powershell
py -3.14 -I -B scripts/test_pimc_quality.py -q
py -3.14 -I -B scripts/pimc_quality_report.py
```

Historical collection used `py -3.14 -I -B scripts/pimc_quality.py capture --workers 1 --take 4`, followed by capture with three workers and score with three workers. The [cold check](../scripts/pimc_quality_recheck.py) also requires the reserved slot. These launchers fail closed on a different pause or an expired reservation. No need to remove a release marker or restart training.

## PIMC-03 allocation check

**Decision before new games.** Test the Act 2 observation on two fresh panels of 896 games, indices 6,740,000–6,740,895 and 6,750,000–6,750,895. Freeze the same v22016 EMA, sampled policy, ordinary search and private ticket host. Change only eligible rooms from bosses and elites to bosses. Protect both Act 3 searches under the existing budget. Run the sampled policy without search as a second reference. Pair all arms by original seed, validate the prefix before a switch and alternate search order. Use full-game A10 wins against standard search as the primary endpoint. Record Act 2 clearance, first disagreements, search counts and comparison to the policy as secondary. No timing comparisons.

The candidate warrants independent replication if the pooled paired 95% interval on wins excludes zero in its favor, with no negative point effect in either panel and no clear Act 2 clearance regression. Use 8,192 paired bootstrap resamples stratified by panel and an exact paired sign test. Exclude no seed from a complete result. Abort on mismatched identity or a dropped search. Hold on step limits, incomplete panels or inconclusive evidence. Keep all defaults unchanged. This check uses the remainder of the same PIMC-02 reservation with GA finished, up to six below-normal CPU workers, the same resource guards and no extension.

## PIMC-04 conditional card sequence pilot

**Decision before replay.** PIMC-02 admitted a certified two-card line in only one position. The private host permits only unmodified Silent Strike and Defend with restricted combat listeners and nonlethal attacks. Test whether a conditional second move can increase coverage while preserving legal public play. This pilot uses the same v22016 positions with new world streams. It does not assess strength on unseen games.

After PIMC-03 releases all engines, use the same headroom, CPU and pre-handoff cutoff. Select the sample size once by the time remaining, without seeing any pilot outcome. If the reservation permits a start before 01:04:30 CET use all 256 positions. Otherwise take the first 128 before 01:07:30, the first 64 before 01:08:40, or defer. Each consecutive eight positions balance both panels and all four stages. Keep partial panels descriptive. No timing comparison, GPU, active code or scheduler change.

Compare the standard opening with a two-card plan. Consider the sampled opening and the original two-world challenger. For card openings with an identical public second decision across two fresh pilot worlds, test at most two high-probability card plays other than the normal greedy follow-up. Compare two-turn greedy rollouts on the same worlds. Freeze the best plan above 0.005, require the same public continuation and a paired mean improvement less one standard error of at least 0.005 over four further worlds. No reselection. At execution commit to the first move only. Use the planned second move only if the public state, action order, policy input and memory still match. Otherwise resume sampled play immediately. Never look up a move by hidden world identity.

Evaluate each confirmed plan on 32 disjoint world pairs using sampled continuation, the same combat and double-boss endpoints and an additional control that plays the same opening without the prescribed second action. Equal plans share outcomes. Count an unchanged plan as zero difference without simulation. Record availability, confirmation, public matches on execution, explicit fallbacks and paired effects by stage. Shut down on mismatched inputs, incorrect application, or a guard violation.

Advance to independent validation only if at least 25% of positions permit a comparison, at least 5% confirm, at least 90% of prescribed follow-ups match, no clear adverse interval occurs on the two stage endpoints and all scored continuations finish. Otherwise retain the standard behavior. Even a pass establishes feasibility only.

## Decision before collection

Identify changes worth testing on complete, unseen A10 games. This is a private diagnostic with frozen weights. Keep the standard search, teacher, training and service configurations unchanged. The earlier [PIMC-01](pimc-budget-v22016.md) measured whole games and corrected Wongo's visible ticket variable on the private host.

**Sampling.** Use v22016 EMA and that same ticket build. In each of the two audited panels take 32 standard-search positions per stage, at most one per seed. Allocate Act 2 boss, Act 3 second boss, Act 3 first boss and Act 2 elite in that order. Order positions by a fixed digest within each stratum. Ignore outcomes and the chosen action when selecting. This deliberately balances four encounter types. It cannot estimate a population win rate. Check original menu order, policy sample, digest and standard search results during replay. Keep the first panel and second panel identifiable. Exclude debugging fixtures.

**Comparisons.** Recreate standard PIMC and its sampled baseline. Lock a challenger after the first two proposal worlds. Verify on four independent worlds with the teacher's 0.005 screen and a one-standard-error deduction. Compare this with an equally locked challenger using the auxiliary win output at two turns, a deeper four-turn check and a certified in-turn sequence where available. Also track the greedy action. Do not select contenders on the final evaluation worlds. Assess which stages, policy disagreements and resource decisions merit additional search. Record proposal and verification work independently of held-out play. This is a quality trial, with no speed comparison.

**Outcomes.** Pair all distinct chosen actions or plans on 32 fresh worlds per position. Share the sampled continuation stream within a world and never expose hidden state to the actor. Play to the end of the fight. In Act 3 follow through the second boss to the end of the run. Count survival, HP remaining with zero on death, potions spent and final wins. Report action changes and uncertainty by resampling original positions within each stratum. Worlds are repeated measurements of one position. Treat capped or unresolved continuations separately. Report partial panels as such and draw no adoption conclusion from them.

**Screen.** The primary comparison is separate confirmation versus standard search on Act 3 run wins. A positive paired 95% lower limit with no adverse survival interval in Act 2 merits a fresh complete-game trial. Examine the other variants as exploratory. For inconclusive evidence retain standard settings. Look for decision errors on independent worlds and distinguish disagreement with the sampled action from disagreement with the policy favorite.

**Resources.** Use one below-normal CPU worker initially, up to three during the independent GA screen and up to six after that job exits. Keep more than 23.5 GiB free disk and 7 GiB physical and commit headroom. Pause before consuming either margin. No GPU. Stop new work with time to exit by 01:14 CET on 13 December 2026. Preserve the existing release marker, frozen code and scheduled handoff. Fail closed on changed bindings or unmatched roots. Use atomic local files and matching manifests for resume.
