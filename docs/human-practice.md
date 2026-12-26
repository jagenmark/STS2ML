# HUM-02 Silent practice

## Expanded greedy comparison, 16 December 2026

The original 20-per-map pilot was a balanced sample. The expanded panel
uses every eligible independent source run on those same six maps. Of
20,961 reconstructed v0.114 snapshots, 1,605 qualified after quarantine,
inventory checks and matching by act, room and floor (within two floors,
exactly floor 47 for boss one). This gives 556 distinct games. Prefer
first boss of the final chain, then Pyramid, Plans, Tools, later act,
non-monster and finally the inventory digest. The ranking never uses a
model outcome. These are synthetic encounters with intact inventories,
fresh relic counters and supported enchantments. The weighting differs
from both the pilot and a natural game distribution.

Use the same CPU setup as below. Run `scripts/human_paired_wide.py run`
then `scripts/human_paired_wide.py middle run` sequentially in a free
CPU slot. Omit run to summarize the respective file without a simulator.
Use `scripts/human_paired_wide.py timeline` to validate and join both
complete files. Each pair alternates execution order, verifies identical
opening and private audit and writes only completed pairs by inventory
digest. Each invocation can resume after yielding to the main run.

The endpoint comparison gained 32 and lost 16 (paired exact two-sided
p=0.0293). The 381 common wins averaged +0.57 HP. The 436 games outside
the original pilot gained 22 and lost 11 (p=0.0801). Of the 556 games,
511 occur in the reset training rosters. All 45 source-slot holdouts
were absent from both roster versions. They gained two and lost zero.
This tests checkpoint differences, not the causal contribution of HUM-02.
The six encounter fixtures limit generalization. Inventory subgroups
overlap and their comparisons are exploratory.

All 2,224 plays completed. All 60 exact pilot matches reproduced the
outcome, final HP, action count and second-boss indicator at every version.

| Group | Games | v11840 | v13056 | v14080 | v15120 |
|---|---:|---:|---:|---:|---:|
| All | 556 | 397 | 407 | 412 | 413 |
| Outside pilot | 436 | 329 | 337 | 342 | 340 |
| Outside training rosters | 45 | 31 | 32 | 32 | 33 |
| Elite | 148 | 105 | 108 | 112 | 111 |
| Reached boss two | 60 | 33 | 32 | 33 | 35 |
| Won both | 60 | 8 | 9 | 9 | 10 |
| Blade Dance or Accuracy | 245 | 166 | 170 | 173 | 177 |
| Reflex, Tactician or Calculated Gamble | 219 | 137 | 146 | 152 | 147 |
| Well-Laid Plans | 71 | 44 | 44 | 48 | 46 |
| Tools of the Trade | 73 | 47 | 49 | 47 | 49 |
| Runic Pyramid | 9 | 8 | 8 | 8 | 8 |

Net endpoint gains split into 6 with both Shiv and discard tags, 5 with
only Shiv, 4 with only discard and 1 with neither. Outside the pilot those
counts become 3, 1, 5 and 2. Card presence cannot establish tactical use.
All checkpoints precede training on human inventories in the final chain.

## Paired combat check, 16 December 2026

Run `py -3.14 -B scripts/human_paired.py 15120` with public_ppo on PYTHONPATH,
single-thread CPU libraries and an isolated slot clear of evaluation and
supervised rotation. The local JSONL in artifacts/human-decks resumes by
inventory digest. A complete file only reruns the summary. Use plan in place
of the version to validate the roster without a host.

After the 15120 panel, run the same command with `timeline` instead of
`15120`. All 480 full-mode greedy plays completed with matching openings.
Both endpoints reproduced the stored win, HP, step count and second-boss
flag on all 120 starts. Counts in checkpoint order follow.

| Inventory or encounter | Starts | v11840 | v13056 | v14080 | v15120 |
|---|---:|---:|---:|---:|---:|
| All | 120 | 90 | 88 | 91 | 96 |
| Elite | 40 | 32 | 32 | 34 | 36 |
| Act 3 chain | 20 | 4 | 2 | 3 | 4 |
| Blade Dance or Accuracy | 55 | 40 | 39 | 41 | 45 |
| Reflex, Tactician or Calculated Gamble | 51 | 34 | 34 | 38 | 39 |
| Well-Laid Plans | 20 | 12 | 12 | 12 | 12 |
| Tools of the Trade | 24 | 18 | 17 | 18 | 18 |
| Runic Pyramid | 3 | 1 | 2 | 2 | 1 |

Four of seven gains belong to both the Shiv and discard groups. Tags
measure inventory presence only. All four policies won the same 12 Plans
cases. Among the 83 starts won throughout, mean HP was 39.47, 38.98,
40.89 and 39.53. The last checkpoint predates exposure to human boss
chains. This panel cannot assess the new v3 training rule.

120 distinct source runs, 20 per frozen v11712 map in acts 2 and 3
(normal, elite, boss), reset rosters, greedy, identical opening digest and
private audit for all three plays. A3 requires both bosses. EMA v11840 won
90, v15120 full and practice each won the same 96 (7 gains, 1 loss, paired
two-sided exact p=0.0703). Full gained 0.57 HP on 89 shared wins, practice
2.16. Elite wins went from 32 to 36 of 40, A3 chains stayed at 4/20.
Among 75 inventories with any of the eight cards in RARE (present in at least
100 human games and zero greedy reward picks across v10688/11264/11840,
at least 30 offers), wins rose from 53 to 57. The 20 Well-Laid Plans
inventories stayed at 12 wins. The groups overlap by card.

This compares checkpoint skill on synthetic human inventories. The source
pool overlaps training, only six map fixtures were used and general learning
and ARCH-14 changed too. No causal attribution to human practice or to any
card. v15120 predates the first v3 training update.

## Human mix v3, 16 December 2026

From v15120, 16 December 2026, HUM-02 human-mix-v3 supersedes v2 on ARCH-14. Keep both pinned roster sets, silent-mix-v2, six practice lanes, full native and all guards. Verify human_mix, practice_selection.human_chain_requests, human_a3_boss and human_chain_rows_1/2 over several updates. Only eligible first boss starts change. Preserve active recipes and never replace the second boss.

The worker receives the actual bank generation with each v3 plan. A deterministic
25% gate over generation, lane and plan offset mirrors the early boss mix rate.
The original bank draw still consumes one use. Only the inventory changes, using
the corresponding map save, fresh relic counters and supported enchantments.
Missing or incompatible maps and unmatched sources retain the original ticket.
The existing per-generation source cap and four-generation partition remain.
Only the 56 floor 47 inventories from 56 distinct source games are eligible.
The 40 floor 48 inventories are already after the first boss. The 25% gate
controls requests. Source limits and earlier draws can reduce realized exposure.
The normal chain bridge carries the resulting state into boss two. Standalone
second boss draws and previously active recipes are unchanged.

Count human_a3_boss as assigned starts, human_chain_no_map and
human_chain_no_match as fallbacks, human_chain_second as transitions and
human_chain_rows_1 and human_chain_rows_2 as actual decision counts.
The isolated scripts/human_chain_check.py run used CPU EMA v14592 on the
v11712 map fixture. It reached boss two, replayed both stages against exact
snapshots and private audits and ended after 139 decisions. This checks replay
integrity on one scenario. It does not measure transfer or win rate.

## Human mix v2, 15 December 2026

From v12112 rebuild with scripts/human_roster.py --reset and retain the original six files for old checkpoints. The new six pinned files contain 19,048 snapshots from 2,597 games. Act 3 has 150 elite and 498 monster entries plus 96 boss entries excluded from replacement. Lane assignment and exposure budget are unchanged. Existing active starts keep their saved recipes.

These are synthetic fights using human inventories. Unknown relic counters start fresh, so a historically exhausted Lizard Tail can revive again. Initialize Wuppy at 60 HP and Pumpkin Candle at five to cover skipped pickup hooks. Keep supported positive static enchantments and strip only unsupported modifiers on otherwise eligible cards. Earlier export exclusions and quarantine still apply. The private roster contains no reliable historical counter values.

Run scripts/human_pool_check.py reset sampled and scripts/human_worker_check.py reset in the test environment below. Six elite openings matched with five modifier placements and 259 decisions. Worker resume reproduced 36 decisions. The first nine live updates drew human decks on 663/679 mix requests, including 274 with enchantments, 21/29 Act 3 elite and 60/64 Act 3 monster requests. They recorded 22,907 human decisions. Three practice rejections across 3,227 draws cannot be attributed by source from these counters. Monitor rejections and compare held-out choices before drawing conclusions about learning.

## Late coverage audit, 15 December 2026

The first 64 published updates from v11904 recorded 6 human draws against 284 generated Act 3 elite draws and 48 against 453 generated Act 3 monster draws. Generated counts include any generated fallback. Boss chains are separate. Among 825 Act 3 rows, 809 pass quarantine, 303 remain after excluding enchantments, 272 after the game split and slot check, and 48 after the roster filters. Of those only 5 are elite, 39 monster and 4 ineligible boss entries.

Offline only. Run scripts/human_late.py with the environment below. Retain the active early roster and reserve each game at most once in its original generation phase. The alternative allocates matching late games across lanes before early draws, with elites first. Same act, room and two-floor tolerance. Static modifier support increases the eligible elite pool to 17 from 14 games and monster pool to 90 from 36 games. The fixed 32-generation fixture yielded 0/125 elite and 16/195 monster matches under current rules, 12 and 58 with modifiers, then 47 and 91 with shared reservation. Early matches fell from 1,288 to 1,250. Only 18 late games were selected, at most eight times each. These are fixed-demand estimates. Production plans are longer than consumed prefixes, so do not allocate to unused tails without testing.

CPU test scripts/human_pool_check.py late sampled verified four separate elite inventories matching the frozen floor 42 shell, all 18 card modifiers including amounts, four private restores and 145 decisions with EMA v11264. Other effect combinations remain untested. The next step is replaying actual worker plan prefixes and checking resume and exposure before changing live scheduling.

## Live generated-slot replacement, 15 December 2026

See [active settings](windows-workstation.md#run-settings). The v11904 resume at 474,218,496 decisions enabled human-mix-v1 on the normal memory recovery path. The preceding v11921 pressure trip occurred before activation. In the first three complete updates of segment fec8a9e4b1b94a34be1c71e0a3fdea59, 107/187 planned mix starts used human inventories. The remaining 80 kept generated inventories. Human decisions accounted for 3,493/36,864 practice rows and 3,493/147,456 total rows. Zero practice rejections. This verifies exposure only.

The main process checks six SHA-256 digests before worker startup. Each reserved group loads its own private roster. The worker applies the bounded rule below to planned mix tickets only. Real saves, generated fallback, Act 3 boss chains, fresh games, total allocation and rewards remain unchanged. The source digest and restart recipe stay in private practice state. Resuming an already active encounter uses its exact recipe. Count practice_selection.human_draws, human_fallback, human_aN_room and human_rows. Human rows can cross updates. Synthetic counts include replacements.

From the repo root with PYTHONPATH set as below, run scripts/human_roster.py with Python 3.14 to regenerate the private files. Keep the two pinned source exports and the v114-parity-inspect relic sources. The filter requires known IDs, distinct relics, supported upgrades and no unverified persistent relic fields. Eight exceptions have cosmetic, reward or post-combat state. Reject whole loadouts including spent-state risks such as Lizard Tail. The roster contains 9,693 snapshots from 2,510 games, including four ineligible Act 3 boss rows. Among other rows, 162 contain Well-Laid Plans, 229 Tools of the Trade, 1,057 Blade Dance and 682 Accuracy. These counts describe the pool, not draws or distinct games. This is a new scenario on a matched map, not a reconstruction of historical RNG, acquisition order, costs or exact potion positions.

Use scripts/human_pool_measure.py roster for the offline plan below. Of 2,155 slots, 1,304 matched from 494 source games and 831 snapshots. Act 3 elites matched 0/125. This stricter sample supersedes the earlier candidate. With the CPU Torch environment and isolated host checks below, scripts/human_pool_check.py 0 sampled roster completed six matched encounters (184 decisions, six exact restores, two misses). scripts/human_worker_check.py used one actual worker lane and three sequential host instances. Two fresh restores from the same two-action boundary produced identical 36-decision shard hashes and continuation states. No live learner was used in those tests.

Check sustained exposure and failures after publication. Evaluate picks per offer and full games on unseen seeds. Do not infer transfer from the short replay test. The sections below document earlier offline proposals and a separate historical replay adapter.

## Bounded candidate, 15 December 2026

Offline only. The bounded index verifies both export hashes, holds out about one game in ten by source hash and assigns each remaining game to one lane in one of four generation phases. Draw a game at most once per generation. Use one persistent pool per lane and replay the same ticket order from a generation boundary. A mid-generation resume would also need the used source set. Keep the original synthetic draw on a miss.

Run py -3.14 -B scripts/human_pool_measure.py with the environment and map file below. This models 32 generations with 57 requests per lane across six lanes using the actual slot sampler and eight fixed map templates. Of 2,155 planned mix draws, 1,831 matched (1,225 snapshots from 725 games, maximum eight uses per game) and 324 retained the original. Matches over requests by act in monster, elite and boss order were 403/403, 279/279, 172/172 in Act 1, 385/390, 222/261, 265/330 in Act 2 and 69/195, 36/125, no boss requests in Act 3. These are fixture counts. Dispatch cost averaged 1.234 ms for control and 2.100 ms for the candidate per planned slot. Private index deltas were 26.95 MiB for all lanes together and 3.42 MiB for lane zero separately.

With the CPU Torch interpreter run scripts/human_pool_check.py 0 sampled bounded and repeat for group 2. Of 16 attempts, 15 matched, completed and passed three-action private replay with EMA v11264 over 575 decisions. One miss was skipped. All matched fights were survived. The group 0 control and bounded repeats in reversed order took 5.913 and 5.916 s for 249 control decisions versus 6.313 and 6.363 s for 294 candidate decisions per pass, excluding startup and replay. Same eight maps, different decks, one low-priority CPU core. No evidence yet on live throughput or learning.

Capacity now includes Potion Belt (+2), Phial Holster (+1) and Alchemical Coffer (+4). A Belt example passed simulator verification. Stored inventories still have at most two potions. Fresh relic defaults do not reproduce persistent state such as Lizard Tail WasUsed, Happy Flower TurnsSeen or Pen Nib AttacksPlayed. A blanket exclusion of all relic classes with saved fields would leave just two Act 3 elite games before holdout and also removes cosmetic state. Before live use, exclude or verify consequential counters, test worker resume and measure actual decision shares and held-out transfer.

## Generated slots, 15 December 2026

Candidate only. The existing silent-mix-v2 segment starting at v11520 had 12,861 synthetic draws among 65,850 draws over 192 updates (19.53%). Sum practice_selection.synthetic and draws from the segment metrics. All were mix, with no generated fallback. Of these 9,879 were non-boss and 2,982 early bosses. The target is 15% plus a quarter of the 18% early boss allocation. These are counts of starts, not decision shares.

Use schema14_human_pool.HumanPool.load on artifacts/human-decks with held-out run IDs in an offline process. Use scenario on the original generated ticket and the target global floor before entering a fight. Keep the existing ticket when there is no match. The candidate selects uniformly over matching source games, then snapshots from the same act and room within two floors. The nonce is independent of actor sampling. Pin the export and its order for reproduction. Keep the returned provenance digest outside the simulator. No call from live workers.

15,349 v0.114 inventory rows passed input filtering, including 57 Act 3 elite entries from 30 games. Exclude quarantined runs and whole decks with enchantments. The request keeps the map and its RNG and substitutes deck, upgrades, relic IDs, potions and HP. This is a new scenario. Acquisition floors, potion slots and relic states are approximations. The template retains gold, energy assumptions and other resources. Reject incompatible or stateful loadouts before training. Verify actual post-load effects, menu legality, restart parity, coverage, reuse per source and generated decision share. No transfer result yet.

### Audited worker fixture

The offline replacement_report uses the real curriculum Report.take path only for planned mix tickets. It leaves generated_fallback, saved starts and boss chains outside the replacement pool. Source floor is the count of previously visited rooms including ancient events. The human export snapshots precede entry. Use the sum of map_point_history lengths without adding one.

Frozen input is the JSON encoding of training.queues.combat_bank.shells from the private v11712 CPU checkpoint, stored in artifacts/human-decks/shells-v11712.json. Use the existing perf06-map1 bundle in an available CPU window with 24 ordinary engines and no concurrent tests or evaluations. From the repository root set PYTHONPATH to experiments/silent_online/public_ppo and run py -3.14 -B scripts/human_pool_check.py. This checks distinct sources at three actions. Pass a single group number 0 through 5 for one bounded full-combat block at a time.

On 15 December 2026 the distinct-source pass checked 47 inventories, 141 public encodings and 47 matching three-action restores. Six entry HP changes matched Blood Vial, Fake Blood Vial or Pantograph healing with max HP clipping. Six separate blocks of eight fights covered normal and elite encounters in all acts and bosses in Acts 1 and 2. All 48 attempts reached a finite terminal reward without a cap. One inventory repeated across blocks. Decision counts were 296, 262, 280, 412, 302 and 309. Every attempt reloaded the JSON practice boundary and matched the environment snapshot and private audit before continuing. Always taking legal option zero tests the interface only. A separate CPU pass on block zero with the sampled v11264 EMA actor completed eight fights and 280 decisions with eight matching restores and five wins. Use the CPU Torch environment with scripts/human_pool_check.py 0 sampled and single-thread OpenBLAS and OMP. No comparison arm. This does not check every source, original relic counters, worker pool memory, optimizer state or training benefit. Next check a bounded, pinned roster with explicit compatibility exclusions, source reuse and actual worker throughput before adoption.


## Opening validation, 2026-12-15

Run py -3.14 -B scripts/human_decks_verify.py from the repository root after the full HUM-01 import, in a free CPU window with healthy training. One independent combat-v2 host checks up to 100 eligible starts with a 45-second loop budget. It rejects quarantined games, checks the recorded ancient menu and choice, gold and loadout, and tries matching first map nodes against enemy IDs and replay. The private v0.114.0.matched.jsonl contains 32 matched scenarios in the first 100. A matching node does not prove the actual player path or hand. No later fights, human skill labels or training claims. The adapter rejects extra card fields including enchantments until the simulator verifies them.

This opt-in experiment has no launcher, main-run hook or data download. Importing
the modules starts nothing. Use only in an authorized isolated window with a
separate collector and experiment output. Keep human identifiers pseudonymous,
keep replay artifacts private and hold out entire runs from evaluation.

## Admission

Pass an open UTF-8 JSONL file to `schema14_human.read_snapshots`. Each object
has schema `human-deck-v1`, string `run_id`, patch `v0.114.0`, integer `act`
(1–3), nonnegative integer `floor` in host context coordinates, nonempty
ordered `deck` of objects with string `id` and nonnegative integer `upgrades`,
ordered `relics` and `potions` arrays of IDs, positive integer `hp <= max_hp`,
`verified: true` and `issues: []`. Extra fields survive ingestion. Explicit
character and ascension must agree with Silent A10. Use a separate corpus per
patch. Other builds need their own validated adapter. Any invalid or ambiguous
line rejects the file. The key is (run_id, act, floor), one map decision per key.

Verification of provenance, character, difficulty, patch and phase belongs to
the data provider. A deck list or final run summary alone cannot establish
RNG, counters, potion slots, map history or a combat opening. Do not assign
a plausible seed, fill missing values or transplant a deck into another run.

## Restore and collect

A trusted replay provider must independently reproduce the human run with the
pinned combat-v2 Silent A10 seeded host, the same observation settings and the
complete human action history. Audit source parity through the map and first
combat decision, including hidden state where required. Keep a private
`Lane.snapshot()` from that opening keyed to each row. This contains the seed,
version, ordered prefix of digest/index pairs and opening digest. The final
choice must enter combat directly from the recorded map. Reject incomplete
history, unsupported prompts or unproven provenance. Public digest agreement
checks deterministic replay and cannot establish hidden-state parity by itself.

```python
from schema14_human import HumanPractice, read_snapshots

with open(path, encoding="utf-8") as source:
    snapshots = read_snapshots(source)
practice = HumanPractice(collector, snapshots, proofs)
rows = collector.collect(count, behavior)
```

Supply a new synchronous S14 Collector with capture_private=False and restore
overlap off. The caller owns closure of its Lane. Use one collector or disjoint
corpora. Each pass takes each row once in input order. No selection weighting,
synthetic starts or fresh fallback. Fixed decision budgets can end mid-pass.
Report completed passes and fight lengths. The adapter verifies every prefix
menu through Lane.restore, compares the full joint map tuple in order, then
checks the selected node and resulting opening digest. Entry effects can
change HP. The single-fight Practice reward uses actual opening HP. The
collector step clock restarts at zero while simulator state and observed
history continue. Private future fields are explicitly missing. Only combat
rows reach collection. Abort and discard the isolated attempt on any failure.
Stream checkpoints and resume are unsupported.

## Natural selection transfer

Use fresh full-game evaluation on held-out identical seeds, same policy mode,
patch and evaluation settings. Before schema14_report.publish aggregates the
two panels, call `schema14_human_eval.compare_traces(control, candidate, patch="v0.114.0")`
on the two lists of (receipt, trace) pairs. Use complete traces with the value
reader enabled so rewards are recorded. Alternatively create one `Offers(patch=...)`
per arm, call `observe(frame, selected, practice=False)` before each fresh
dispatch and pass both accumulators to `compare`. The latter relies on the
caller for seed matching.

For each card ID count reward menus containing it once, pooling upgrades and
duplicate slots. Divide menus selecting that ID by exposed menus. Skips and
alternatives count as exposure. A rerolled menu is a new decision. Report both
counts and candidate minus control rate, null for absent exposure in either
arm. Shop purchases and deck prevalence are outside this metric. Different
paths can change offer composition even on paired seeds. Treat changes as
descriptive and report full-run outcomes separately.

Run `py -B -m unittest -v test_schema14_human` from the public_ppo directory.
Fixtures exercise Lane with an injected host only. Real source replay evidence,
live simulator parity, learner integration and transfer results remain unverified.
