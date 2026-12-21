# PERF-15 · Redundant S15 collection work after native public route odds

**Test a bounded native staging cache for the last large deck pool in each lane first.** Both existing native caches discard its work above 64 rows. A conservative implementation scenario saves 49 µs of CPU per decision and 0.53 s of training time per update. That takes the measured **2,761 decisions/s** to a modeled **2,803 decisions/s**. Large decks provide a narrow test with a direct byte comparison and no change to feature computation. No optimization was implemented or deployed.

Three quieter controls averaged 35.60 s start to start for 98,304 decisions. The learner ceiling was **3,483 decisions/s** if learner time holds. Control rates ranged from 2,713 to 2,857 decisions/s. That spread exceeds any one central estimate. A repeat with interleaved controls is essential before accepting a win. The following priority weighs evidence, wall time, complexity and parity risk. Estimates of my time cover a private prototype and differential tests. Allow approximately 15–25 more minutes of exclusive machine time for a first interleaved comparison per candidate, longer to resolve small effects.

| Priority | Candidate | Modeled training gain | My implementation estimate | Complexity / risk | Reason |
| --- | --- | ---: | --- | --- | --- |
| 1 | Cache the last oversized deck pool’s CSR and traversal plan | 1.51% | 20–35 min | Medium / medium | The same immutable tree is traversed twice. Keep one bounded entry with a strong owner reference. Rebase offsets and preserve prior interning, target validation and every occurrence. |
| 2 | Reuse unchanged combat section keys and lookups | 0.96% | 30–50 min | Medium / medium | Start with the deck, draw pile and equipment. Only pursue if the decoder can prove equality more cheaply than re-encoding. |
| 3 | Reuse actor tag, numeric and prior projections | 1.67% | 60–100 min | High / high | Largest supported arithmetic opportunity. Much is hidden by the other lanes. Kernel order, cache traffic and export changes can erase the gain. Start with numeric input only. |
| 4 | Materialize referenced simulator rows more cheaply | 1.09% | 40–70 min | Medium / high | Preserve independent nested copies, dictionary ordering, stream resets and isolation from later mutations. Sharing mutable dictionaries is unsafe. |
| 5 | Reduce forest position and history bookkeeping | 1.07% | 35–60 min | Medium / medium | A measured cost with an assumed reduction. No evidence that half is redundant. Preserve history age, masks, offsets, owner order and packed arrays. |
| 6 | Reduce trajectory bookkeeping | 0.81% | 45–75 min | High / high | Speculative. Boundaries, terminal accounting and private targets are sensitive. Keep auxiliary traces and sampling separate. |
| 7 | Validation, history projections, inference tails, sampling and auxiliary traces | 0.02–0.33% each | 20–60 min each | Mixed / medium to high | Small individual ceilings. Preserve safety checks, lane ordering, RNG calls and floating-point order. |

Each percentage is an independent central estimate. No candidate has a guaranteed positive gain. Detailed assumptions, upper scenarios and cost breakdowns follow. The [machine-readable results](perf15.json) include per-worker costs and estimates under both sets of measured arrivals.

## What ran

Two isolated runs used one route-only package on Helmer, Ryzen 7 9800X3D and RX 9070 XT. There were 24 persistent lanes in eight groups of three. Groups 0–5 each carried one gap-v4 practice lane. Each generation contained 98,304 decisions with 24,576 reserved. The student started at pass 6, using the existing 4 × 256 × 768 BF16 actor, NorMuon with its kickstart ramp to 5e-5, two epochs, 24 steps, 512/1,024 micro/target sizes and the actual GPU learner. The first private journal completed 19 updates. A quieter repeat completed nine, with the same pass-6 initialization, model, actor, binary and lane mix. No fused combat projection, cache-policy change, simulator change, publication into the live journal or training restart.

Intervals 4–18 and repeat 4–8 pair learner g with its concurrent collector g, whose data feeds update g + 1. This excludes the initial batch, both critic warmups, first policy overlap and final drain. Off windows disable worker probes and native scorer clocks. The common coordinator receipt clock and a five-second outside Python CPU sampler remain. The [ledger](perf15.json) includes raw interval times, arrival vectors, per-worker CPU and the sensitivity calculations.

| Probe | Generations | Collection s | Start-to-start s | Collection Δ |
| --- | ---: | ---: | ---: | ---: |
| alloc | 13 | 49.59 | 49.74 | 1.7% |
| cache | 9, 16 | 52.34 | 52.51 | 7.4% |
| detail | 8, 17 | 52.55 | 52.71 | 7.8% |
| off | 4, 7, 11, 15, 18 | 48.75 | 48.90 | 0.0% |
| repeat_off | 4, 6, 8 | 35.48 | 35.60 | 0.0% |
| repeat_time | 5, 7 | 38.03 | 38.15 | 7.2% |
| reuse | 6, 12 | 67.05 | 67.20 | 37.5% |
| time | 5, 10, 14 | 51.18 | 51.32 | 5.0% |

Outside CPU work began after launch. During the first run, all five off windows exceeded the 0.10-core filter. The four fully busy controls averaged 1,922 decisions/s. External work wound down in window 18. Five-second increments can miss short jobs. The repeat started once those processes exited. Its off windows recorded 0.00–0.00 outside Python core equivalents. The ranking uses repeat arrivals, exclusive CPU and waits. The initial run supplies occurrence counts, cache diagnostics, allocation samples and the breakdown within projection. Deltas compare each probe with the off windows in its own run. They include workload and scheduling variation.

Throughput uses the interval between consecutive learner start timestamps. The shorter logged update timer misses about 31 ms per control and gives 2,764 decisions/s. The repeat off mean was 35.48 s collection, 28.10 s learner including 8.57 s staging and targets, and 0.120 s outside the slower branch. The remaining 19.54 s of learner time includes training and update work. Only 7.38 s of collection exceeded the learner on average. The conditional ceiling is 3,483 decisions/s under this load. [PERF-14](perf14.md) measured 2,848 decisions/s and a 3,489/s ceiling on seven quieter route-only windows. These are separate runs. The first loss differed by 8.94e-8 between the two new GPU runs while probes were off. Counts by panel and serialized lengths agreed through update 4 and diverged at 5. All nine comparisons are in the ledger. Treat later generations as comparable workloads without assuming identical live trajectories.

| Collection multiplier | Current mix, dec/s | Learner last | Earlier clean, dec/s |
| --- | ---: | ---: | ---: |
| 1.25× | 3,435 | 1/3 | 3,458 |
| 1.5× | 3,483 | 3/3 | 3,489 |
| 2× | 3,483 | 3/3 | 3,489 |
| 3× | 3,483 | 3/3 | 3,489 |

## What repeated within each lane

Two generations contributed four 128-decision bursts per lane each, at offsets 128 and 640 in successive 1,024-row blocks. The counters saw 24,576 decisions and rejected 325 first observations, gaps or resets. The 24,251 accepted pairs had consecutive step and position, the same lane, trajectory and model version. 19,291 pairs ran the scorer twice. Single-choice decisions used a separate analysis-only staging owner for structural counts. No hypothetical score enters the actor savings.

| All adjacent decisions | Current occurrences | Same slot | Exact match | Same object | Equal with different identity |
| --- | ---: | ---: | ---: | ---: | ---: |
| board | 1,414,396 | 32.8% | 54.8% | 764,409 | 10,639 |
| tokens | 932,909 | 41.5% | 68.8% | 613,861 | 10,441 |
| menu | 152,894 | 22.8% | 55.7% | 70,767 | 14,377 |
| base | 9,836,989 | 27.3% | 88.3% | 7,881,747 | 806,513 |
| fused | 9,836,989 | 27.0% | 86.5% | 7,863,800 | 649,408 |
| history | 527,428 | 26.0% | 26.9% | 141,839 | 157 |

The board row counts compare immutable public roots before gathering. Menu roots compare structure only. Every binding and action must still be checked in order. Token counts exclude CLS and include two possible weighted history pools. Feature counts include both forests and all nested rows. The base key compares ordered tag bytes, layout, flags, ordinals, exact binary32 values and dereferenced prior bytes. Fused keys also include ordered children, weights and resolved preview targets. Slot compares the same absolute position. Exact match permits moves within role and consumes each old occurrence once. Identity also requires the same Python object, pinned until comparison. Synthetic pools have no object identity. Matching features with a different object show potential for reuse, including cases already served by a deeper cache.

**No full gathered board repeated in 24,251 pairs.** Among scored pairs, 73.6% of individual tokens and 90.3% of base rows matched. Of the 8,688,260 equal base rows, 90.7% already had the same object. Only 8.2% of all rows matched with different identity. Any change in another token can affect all contextual attention outputs. Board matches alone would also omit the mode, ordered action forest, references, bindings and bias.

| Entity | Tokens | Same slot | Token match | Raw root match | Base rows | Base match | Same object¹ | Fused match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prior | — | — | — | — | 4,708,938 | 96.7% | 87.4% | 96.7% |
| overflow | — | — | — | — | 1,951,367 | 88.1% | 82.6% | 88.1% |
| binding | — | — | — | — | 394,282 | 93.8% | 91.3% | 93.8% |
| history | 24,251 | 0.8% | 0.8% | 6.3% | 380,037 | 43.6% | 6.3% | 6.3% |
| enemy power | — | — | — | — | 359,005 | 93.1% | 88.5% | 93.1% |
| deck pool item | — | — | — | — | 340,819 | 97.9% | 97.8% | 97.8% |
| intent | — | — | — | — | 226,918 | 93.2% | 89.7% | 93.2% |
| relic | 222,980 | 91.0% | 96.5% | 96.5% | 222,980 | 96.5% | 96.3% | 96.5% |
| draw pile | 147,845 | 8.4% | 87.3% | 87.3% | 147,845 | 87.3% | 87.3% | 87.3% |
| past enemy | 21,690 | 40.1% | 80.9% | 80.0% | 147,391 | 80.0% | 79.9% | 80.0% |
| discard pile | 115,695 | 22.3% | 82.5% | 82.5% | 115,695 | 82.6% | 82.5% | 82.5% |
| hand | 98,532 | 24.8% | 42.6% | 51.5% | 98,532 | 53.8% | 51.2% | 42.6% |
| play card | — | — | — | — | 81,530 | 57.9% | 50.6% | 53.8% |
| edge | — | — | — | — | 79,100 | 8.4% | 8.3% | 8.4% |
| map node | 65,845 | 0.2% | 5.7% | 5.7% | 65,845 | 8.1% | 0.0% | 5.7% |
| player power | — | — | — | — | 55,646 | 91.1% | 29.1% | 91.1% |
| deck | 54,291 | 58.7% | 65.3% | 65.3% | 54,291 | 65.4% | 64.1% | 65.3% |
| preview | — | — | — | — | 53,280 | 51.8% | 50.3% | 34.1% |
| deck modifier | — | — | — | — | 42,165 | 95.5% | 83.8% | 95.5% |
| exhaust pile | 38,783 | 45.2% | 94.8% | 94.8% | 38,783 | 94.9% | 94.8% | 94.8% |
| root | — | — | — | — | 32,341 | 0.0% | 0.0% | 0.0% |
| enemy | 32,092 | 51.6% | 51.9% | 51.9% | 32,092 | 63.3% | 39.7% | 51.9% |
| enemy forecast | — | — | — | — | 25,530 | 84.6% | 84.4% | 84.6% |
| context | 24,251 | 1.5% | 1.5% | 1.5% | 24,251 | 2.0% | 0.0% | 1.5% |
| player | 24,251 | 35.7% | 37.3% | 37.3% | 24,251 | 43.7% | 37.2% | 37.3% |
| deck pool | 21,690 | 94.1% | 97.4% | 97.4% | 21,690 | 97.6% | 97.2% | 97.4% |
| end turn | — | — | — | — | 19,976 | 89.9% | 75.5% | 83.6% |
| potion | 19,873 | 81.5% | 83.2% | 83.2% | 19,873 | 83.2% | 83.0% | 83.2% |
| use potion | — | — | — | — | 15,917 | 88.6% | 82.2% | 86.8% |
| discard potion | — | — | — | — | 15,715 | 88.5% | 6.5% | 87.8% |
| select cards | — | — | — | — | 12,476 | 0.0% | 0.0% | 0.0% |
| selectable | 12,072 | 8.7% | 8.8% | 8.8% | 12,072 | 8.8% | 8.8% | 8.8% |
| shop card | 1,946 | 0.0% | 51.5% | 51.5% | 1,946 | 51.5% | 51.5% | 51.5% |
| map | 1,698 | 0.0% | 0.0% | 0.0% | 1,698 | 0.0% | 0.0% | 0.0% |
| select map node | — | — | — | — | 1,698 | 6.4% | 6.3% | 6.4% |
| reward | 1,405 | 0.0% | 0.0% | 0.0% | 1,405 | 0.0% | 0.0% | 0.0% |
| select card reward | — | — | — | — | 1,405 | 1.4% | 0.0% | 0.0% |
| buy card | — | — | — | — | 1,199 | 43.3% | 0.0% | 3.8% |
| option | 1,013 | 0.0% | 0.0% | 0.0% | 1,013 | 1.2% | 0.0% | 0.0% |
| play pile | 1,007 | 1.7% | 1.7% | 1.7% | 1,007 | 1.7% | 1.7% | 1.7% |
| choose option | — | — | — | — | 1,001 | 5.3% | 5.3% | 5.3% |
| shop relic | 864 | 0.0% | 53.7% | 53.7% | 864 | 53.7% | 0.0% | 53.7% |
| shop potion | 834 | 0.0% | 37.2% | 37.2% | 834 | 40.3% | 0.0% | 37.2% |
| skip card reward | — | — | — | — | 471 | 2.8% | 0.0% | 2.8% |
| buy potion | — | — | — | — | 366 | 36.6% | 0.0% | 0.0% |
| leave room | — | — | — | — | 288 | 55.2% | 55.2% | 55.2% |
| event gain item | — | — | — | — | 275 | 0.0% | 0.0% | 0.0% |
| omit card | — | — | — | — | 232 | 0.0% | 0.0% | 0.0% |
| include card | — | — | — | — | 215 | 0.0% | 0.0% | 0.0% |
| buy relic | — | — | — | — | 201 | 34.8% | 0.0% | 1.0% |
| remove card | — | — | — | — | 121 | 35.5% | 0.0% | 0.8% |
| skip select | — | — | — | — | 82 | 0.0% | 0.0% | 0.0% |
| event lose item | — | — | — | — | 33 | 0.0% | 0.0% | 0.0% |
| alternative | 1 | 0.0% | 0.0% | 0.0% | 1 | 0.0% | 0.0% | 0.0% |
| choose card reward alternative | — | — | — | — | 1 | 0.0% | 0.0% | 0.0% |

¹ Same object is the fraction of all base rows with equal bytes and identical Record identity. Blanks denote roles without a gathered token or board root. Counts for small roles can vary substantially. The machine ledger retains all roles for all pairs and for scored pairs separately.

### Incremental combat projection

| Transition | Pairs | Identical tokens | Identical base rows | Identical fused rows | Menu roots |
| --- | ---: | ---: | ---: | ---: | ---: |
| combat same turn | 14,748 | 82.9% | 95.0% | 93.1% | 88.2% |
| combat changed turn | 3,220 | 51.9% | 81.0% | 79.3% | 23.5% |
| card select → combat play | 1,514 | 75.1% | 91.3% | 90.0% | 0.0% |
| combat play → card select | 1,479 | 60.0% | 82.1% | 80.8% | 0.0% |
| map select → combat play | 490 | 22.1% | 44.2% | 42.8% | 0.0% |
| card reward → map select | 460 | 32.0% | 57.5% | 56.1% | 0.0% |
| combat play → card reward | 449 | 18.9% | 55.6% | 53.3% | 0.0% |
| remaining | 277 | 62.4% | 71.1% | 68.4% | 6.1% |
| map select → rest site | 244 | 88.2% | 93.4% | 91.5% | 0.0% |
| card select → card select | 213 | 92.9% | 98.1% | 98.0% | 0.0% |
| map select → event choice | 193 | 26.0% | 78.1% | 76.3% | 0.0% |
| card select → map select | 172 | 31.7% | 55.4% | 54.5% | 0.0% |
| event choice → map select | 166 | 8.1% | 44.3% | 43.4% | 0.0% |
| shop → shop | 159 | 89.1% | 92.1% | 89.4% | 26.4% |
| rest site → map select | 125 | 34.3% | 61.1% | 59.9% | 0.0% |
| rest site → card select | 119 | 63.2% | 56.4% | 55.4% | 0.0% |
| shop → map select | 102 | 33.6% | 56.9% | 56.0% | 0.0% |
| map select → shop | 101 | 66.7% | 66.8% | 65.4% | 0.0% |
| combat play → map select | 20 | 13.6% | 47.4% | 45.8% | 0.0% |

| Consecutive ordinary combat frames | Equal sections | Rate |
| --- | ---: | ---: |
| play pile | 17,514 | 97.5% |
| deck pool item | 17,474 | 97.3% |
| exhaust pile | 15,756 | 87.7% |
| past rows | 14,748 | 82.1% |
| draw pile | 12,840 | 71.5% |
| inventory | 12,711 | 70.7% |
| enemy | 6,856 | 38.2% |
| discard pile | 2,623 | 14.6% |
| hand | 152 | 0.8% |
| all | 0 | 0.0% |

The section denominator is 17,968 adjacent ordinary combat frames. The check compares the existing public JSON encoding and, where needed, enemy addresses. Inventory includes potion slots and enemy count because even an untargetable enemy shifts absolute positions. The hand comparison uses the decoded frame before sequencing previews. Treat that figure as a screening measure only. Zero pairs matched every section. The table’s “all” covers the listed sections, excluding context, player, action and calculator dependencies. Empty sections count as equal. In particular a frequently empty play pile barely costs anything.

| Combat projection component | CPU µs/decision¹ |
| --- | ---: |
| Whole deck pile | 44.0 |
| Draw pile | 24.7 |
| Discard pile | 27.6 |
| Exhaust pile | 8.4 |
| Play pile | 2.1 |
| Past enemies | 32.3 |
| History | 48.1 |
| Equipment | 36.0 |
| Hand and nested calls | 60.1 |
| Enemy | 52.4 |
| Player | 34.9 |
| Context | 20.3 |
| Combat menu | 11.8 |
| First validation | 33.5 |

¹ Detailed clocks across all decisions. The host action encoder separately cost 29.9 µs. Nested clocks add overhead. For estimates, the component fractions are applied to the lighter main timing scope. A possible fast path would reuse immutable sections only while their complete public inputs and address environment match. Changes of turn, targetability, previews, history age, counts, order, references or menu must invalidate the affected work. Neither a turn number nor a card ID alone is a safe key.

## Existing caches

| Existing lookup | Hits | Misses | Hit rate |
| --- | ---: | ---: | ---: |
| records.pile.deck_pool_item | 166,928 | 8,266 | 95.3% |
| records.pool | 170,316 | 4,878 | 97.2% |
| records.pile.draw_pile | 126,587 | 48,607 | 72.3% |
| records.pile.discard_pile | 50,822 | 124,372 | 29.0% |
| records.pile.exhaust_pile | 156,575 | 18,619 | 89.4% |
| records.pile.play_pile | 167,785 | 7,409 | 95.8% |
| records.card.relic | 1,726,285 | 24,084 | 98.6% |
| records.card.potion | 145,385 | 6,424 | 95.8% |
| records.ctx | 156,855 | 5,313 | 96.7% |
| records.player | 84,735 | 111,969 | 43.1% |
| records.enemy | 370,863 | 123,301 | 75.0% |
| records.past_rows | 141,091 | 34,103 | 80.5% |
| records.past | 112 | 235,708 | 0.05% |
| records.forecast | 96,750 | 161,706 | 37.4% |
| templates.card.deck | 438,422 | 2,996 | 99.3% |
| native.cards.deck_pool_item | 131,320 | 45,153 | 74.4% |
| native.cards.hand | 444,560 | 340,969 | 56.6% |
| native.cards.draw_pile | 405,154 | 42,192 | 90.6% |
| native.cards.discard_pile | 959,909 | 37,948 | 96.2% |
| native.counted.discard_pile | 681,662 | 32,620 | 95.4% |
| native.history.base | 2,959,749 | 113,765 | 96.3% |
| native.history.age | 1,398,002 | 1,675,512 | 45.5% |
| native.commands | 955,808 | 103,562 | 90.2% |
| operations | 28,820 | 9,759 | 74.7% |
| native.route.fully_reused | 7,575 | 1,093 | 87.4% |
| native.route.suffix | 1,521,182 | 2,597,357 | 36.9% |
| model.validate.projection | 17,686,564 | 4,808,068 | 78.6% |
| model.validate.stage | 9,388,579 | 419,035 | 95.7% |
| model.csr.board | 6,402,970 | 3,404,644 | 65.3% |
| model.stage.parts | 6,411,228 | 3,396,386 | 65.4% |

The first rows are actual membership checks. Native card, counted-pile and command hits are inferred from insertions within a call. Timeline counters use build callbacks. Native odds return the suffix counts directly. The four model rows simulate the 4,096-slot direct-mapped native cache with an empty first touch and actual object addresses. The separate native batch below measures the entries directly. Query populations differ. For example, a whole-pile hit prevents individual cards from reaching the inner table. The two rates cannot be added.

| Measured leaf | Calls/decision | Bytes/decision | CPU µs/decision | Wall µs/decision |
| --- | ---: | ---: | ---: | ---: |
| encode.pile | 4.46 | 16,422 | 57.85 | 75.40 |
| encode.get | 15.20 | 5,193 | 22.72 | 26.20 |
| encode.card_batch | 12.61 | 5,310 | 18.55 | 22.54 |
| encode.past_rows | 0.89 | 3,515 | 14.85 | 19.31 |
| encode.predict_all | 1.78 | 4,048 | 11.96 | 15.26 |
| encode.history | 15.63 | 946 | 6.90 | 7.43 |
| encode.enemy | 1.31 | 810 | 4.56 | 5.53 |
| encode.player | 1.00 | 512 | 3.30 | 3.81 |
| encode.past | 1.20 | 684 | 2.34 | 2.79 |
| All encoding | 64.98 | 38,321 | 149.07 | 184.92 |
| membership | 42.76 | 0 | 34.09 | 37.99 |
| validate | 2.00 | 0 | 50.31 | 65.20 |
| prepare_actor | 0.89 | 0 | 303.66 | 397.35 |

Each cache window calibrates 1,024 empty calls. CPU estimates use Windows thread cycles scaled to thread CPU and clipped to wall. Encoding counts include callback serialization from the native loops. The records and template tables cleared 450 and 40 times respectively over the two cache windows. The membership line covers the first dictionary test or get, including the first hash. Tuple construction, sanitation and later retrieval are outside these leaf clocks. The [warm replay](perf15-hot.json) prices complete key construction and full lookup on a populated one-entry table separately. Validation occurs on the initial projection and again after forecast and calculator work. The two stages can refer to different observations. Actor preparation includes another native validation, CSR construction and traversal. Never add those internal times to its total.

| Warm lookup, µs/call | Replay items | Encode | Build key incl. encode | Hit incl. key |
| --- | ---: | ---: | ---: | ---: |
| relic | 806 | 0.04 | 0.20 | 0.43 |
| deck_pool_item | 355 | 5.51 | 5.56 | 7.03 |
| draw_pile | 355 | 1.71 | 1.78 | 2.42 |
| discard_pile | 355 | 1.35 | 1.44 | 2.01 |
| exhaust_pile | 355 | 0.11 | 0.19 | 0.44 |
| play_pile | 355 | 0.00 | 0.00 | 0.11 |
| potion | 280 | 0.05 | 0.25 | 0.47 |

There were 12 timed passes with the same keys, hot owner and values. Columns are inclusive, separately timed and cannot be summed. Zero means below the calibration floor. A repeated native validation cost 1.52 µs per scored replay item, versus 32.77 µs for complete actor preparation on the smaller pinned observations. The deck hit alone consumed 79.0% of its time constructing the key. Another table behind the same serialization would leave most of this cost in place.

### Direct native counters

An independent [CPU shadow batch](perf15-stage.json) ran 24 lanes for 98,304 decisions. The [probe](../../experiments/silent_online/public_ppo/schema15/perf15_stage.py) instrumented only a disposable copy of the CPython extension, preserving the route-only actor DLL. The first collection had 86,347 scores and 337,877,344 serialized bytes. Both GPU runs had the same initial byte count. Equal length is a consistency check. Exact contents were verified on replay. The cold batch uses an initially empty practice bank. Its 41.32 s elapsed time is excluded from throughput estimates.

| Native access | Hit | Miss | Hit share | Board rows on hits |
| --- | ---: | ---: | ---: | ---: |
| validate | 16,663,571 | 4,600,435 | 78.4% | — |
| prior | 6,116,784 | 4,056,492 | 60.1% | — |
| csr | 3,074,741 | 1,630,662 | 65.3% | 54.2% |
| parts | 3,078,440 | 1,626,963 | 65.4% | 54.2% |

The validation count covers multiple visits to a board root. A root with an external reference must recheck the owner even when its payload hits. The prior table reuses a converted vector by identity. Neither this table nor CSR hits skip the actor’s dense arithmetic. The last two lines count actual board roots and the fraction of all 31,229,609 nested board rows supplied by a hit. CSR coverage by row was 53.5–54.7% across groups.

| Above 64 rows | Roots | Rows | Same root on prior decision | Row share repeated |
| --- | ---: | ---: | ---: | ---: |
| deck_pool | 59,975 | 6,211,386 | 5,509,063 | 88.7% |

[CSR packing](../../experiments/silent_online/public_ppo/schema15/native.cpp) and [actor preparation](../../experiments/silent_online/public_ppo/schema15/native_stage.h) both cap cached trees at 64 records. Just 1.3% of roots account for 19.9% of board records. All were deck pools. The repeat share is weighted by rows on the identical object at the previous consecutive scored decision in that lane and trajectory. It varied from 86.8–89.5% across workers. No credit crosses a forced decision, reset or generation.

Direct cycle counters put the two oversized traversals at 28.2% of raw staging cycles. The clocks themselves are expensive. Subtracting the measured empty interval of 1,821 cycles per read pair, with two reads per timed call, gives an estimated 38.6% after calibration. The reducer subtracts four reads per board root and four per score for the nested measurements. Repeated work then represents 34.2% of staging or 98.6 CPU µs/decision before paying for reuse. Using raw cycles without any correction lowers this budget to 72.1 µs. Treat this as a sensitivity range. Large trees can have nonlinear traversal cost. Repeated validation inside staging accounts for just 1.6% after calibration.

### Simulator row materialization

| Simulator field | ID references | Definitions | Inline | Reference rate |
| --- | ---: | ---: | ---: | ---: |
| deck | 2,092,958 | 68,592 | 45,099 | 94.8% |
| relics | 776,980 | 30,316 | 7 | 96.2% |
| draw_pile | 685,941 | 5,202 | 32,617 | 94.8% |
| discard_pile | 527,839 | 3,925 | 29,688 | 94.0% |
| play_pile | 3,675 | 137 | 188 | 91.9% |
| exhaust_pile | 155,658 | 2,632 | 12,510 | 91.1% |
| public_combat_history | 330,113 | 17,626 | 19 | 94.9% |

The public wire protocol already sent IDs for 94.8% of these entries. The receiver still made 4,701,594 independent clones, exactly the reference and definition count in each of the eight workers. The calibrated sample totaled 7.69 CPU seconds across workers, or 78.3 µs/decision. Its per-worker range was 64.8–107.7 µs. At equal cost per invocation, references alone represent 76.1 µs. These clocks are from the cold CPU batch. They are a subset of row consumption and independent of wire decoding. Skipping reconstruction without proving immutability would change the simulator contract.

## Actor arithmetic and batching

175,771 actual score submissions out of 196,608 decisions, with 20,837 forced skips (10.6%). Each submission contains exactly one decision. A group can have only one score in flight. The three simulator lanes feed the same single-decision queue. There were 171,565 distinct joint shapes.

| Per real score | Mean | Median | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| board | 38.01 | 37 | 56 | 128 |
| history | 21.70 | 20 | 34 | 115 |
| menu | 6.89 | 6 | 14 | 528 |
| priors | 132.43 | 132 | 219 | 331 |
| records | 405.94 | 397 | 626 | 2,160 |

| Before attention | Compared rows | Misses | Row hits | Panel savings¹ | Coverage² | Scorer CPU potential³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tag | 7,929,649 | 321,518 | 95.9% | 95.8% | 88.6% | 5.55% |
| numeric | 7,929,649 | 519,055 | 93.5% | 93.4% | 88.6% | 12.86% |
| prior | 2,600,791 | 20,062 | 99.2% | 99.0% | 89.2% | 6.06% |
| history | 419,782 | 297,521 | 29.1% | 25.9% | 87.9% | 0.33% |
| qkv | 742,670 | 190,394 | 74.4% | 72.5% | 88.3% | 2.36% |

¹ Potential sharing allows fan-out from any identical input on the preceding scored frame. A forced intervening decision breaks eligibility. Query, key and value projection includes CLS, whose input is fixed. The [isolated CPU replay](perf15-actor.md) measured projection cycles at every remainder length. The model compares the complete call with a compacted call containing only misses. No contextual block is reused.

² Coverage is compared input rows divided by every scored input row in the sampled bursts, including cold starts.

³ The online input mix differs from the 366-score calibration. Scale each phase by the ratio of mean online to replay matrix cost per score, then normalize. Tag cost proxies record traversal and validation, board matrices proxy the four contextual blocks, and action matrices proxy the policy. This yields a 1.72× total calibration weight. Multiply each reweighted phase share by coverage and its panel saving. The resulting potential precedes keying, gathering, writes, version invalidation and cache pressure. Numeric addition, scatter and prior addition are included in those phases. The separate fused-tree recursion remains in the budget. The model cannot infer bitwise interchangeability of different kernels. Any future implementation must test the actual kernels.

Projected tag, numeric and prior work together account for at most 24.47% of the reweighted scorer CPU under the sampled reuse model. Retaining separate 256-wide float outputs for two projections per record and one per prior would occupy about 944 KiB per lane on average before keys and metadata. Reading them back costs bandwidth. A future prototype should compare actual bytes including signed zero, keep accumulation order and discard all weight-dependent entries when the export changes. Fused trees also require dependency-complete targets and ordered children. Adding first-block QKV and history to record reuse increases the central training gain by only 0.18 percentage points.

Of 28,246,394 linear panels, 4,401,495 (15.6%) were short. There are **zero synthetic linear rows**. The scorer uses exact 1–12-row specializations. Full-panel efficiency would save 2.52% of modeled matrix cycles. The exponential kernel masked 15.3% of its SIMD lanes, worth about 0.30% of adjusted scorer cost. Attention reads real keys and values. The tails scenario assumes half of both modeled losses can disappear without delay. Larger batches could instead extend waits and disturb lane ordering.

## Where the time goes

| Group | Last / 3 | Arrival s | Main CPU s | Actor CPU s | Host CPU s | Wait s | Encoding µs/decision | Token match | Base match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 34.53 | 27.52 | 13.83 | 11.40 | 4.43 | 154.7 | 70.8% | 89.3% |
| 1 | 0 | 34.53 | 27.88 | 13.66 | 10.64 | 4.56 | 154.9 | 69.9% | 88.9% |
| 2 | 1 | 34.57 | 27.27 | 13.62 | 11.76 | 4.39 | 156.4 | 67.6% | 87.5% |
| 3 | 0 | 34.04 | 27.77 | 14.41 | 11.44 | 4.19 | 153.1 | 66.6% | 87.4% |
| 4 | 1 | 34.44 | 27.23 | 14.23 | 11.90 | 4.55 | 149.2 | 68.5% | 88.3% |
| 5 | 1 | 34.61 | 27.59 | 14.04 | 11.67 | 4.51 | 146.4 | 70.8% | 89.0% |
| 6 | 0 | 33.98 | 27.01 | 13.20 | 10.86 | 4.55 | 141.3 | 65.7% | 86.9% |
| 7 | 0 | 34.11 | 26.29 | 12.33 | 10.48 | 4.29 | 136.6 | 70.0% | 88.9% |

Mean actor CPU was 13.66 s per group, with 14.98 s service elapsed. Only 4.43 s was measured in score waits, including handoff and scheduling. 34.2% of drains reached 50 µs. Host CPU is the sum for the group’s three simulator processes. Neither service nor host CPU is added to worker elapsed time. The separate actor thread used 1111.8 CPU µs/decision or 1244.7 µs/score. The coordinator waits for the last group and then completes panel and batch work.

Mixed groups 4, 2 and 5 arrived last in the three quieter controls. The two fresh-only groups finished earlier each time. The mean gap from first to last was 1.24 s. Perfect balancing to the mean arrival with no migration cost would save just 0.50 s/update. The 0.64 s after the last receipt would remain. Keep assignment fixed. Arrival and last-worker columns use off windows. CPU and wait columns use separate timed windows. Encoding and reuse come from their dedicated probes.

| Exclusive scope | CPU µs/decision | Wall µs/decision | Eligible µs/decision | CPU s/group range |
| --- | ---: | ---: | ---: | ---: |
| Combat projection | 446.8 | 499.7 | 377.7 | 4.85–5.96 |
| Other projection | 124.0 | 137.5 | 111.6 | 1.40–1.69 |
| Forecast | 40.1 | 44.1 | 34.1 | 0.47–0.51 |
| Snapshot | 32.4 | 36.0 | 26.2 | 0.36–0.41 |
| Variant and group work | 8.4 | 9.4 | 7.4 | 0.07–0.12 |
| Native solve | 0.5 | 0.6 | 0.4 | 0.01–0.01 |
| Fallback search | 38.0 | 40.4 | 37.0 | 0.16–0.76 |
| Annotation | 44.4 | 49.2 | 37.2 | 0.49–0.82 |
| Other combat loop | 34.3 | 38.4 | 28.6 | 0.36–0.69 |
| After projection | 78.9 | 87.1 | 69.1 | 0.88–1.19 |
| Native actor staging | 288.3 | 317.7 | 246.6 | 3.14–3.70 |
| Staging glue | 28.5 | 32.6 | 23.9 | 0.34–0.35 |
| Host frame publication | 141.7 | 161.7 | 120.0 | 1.60–1.87 |
| Row consumption | 129.7 | 148.2 | 109.9 | 1.48–1.80 |
| Wire decode | 67.8 | 78.2 | 59.7 | 0.79–1.06 |
| Receive outside decode | 11.6 | 14.4 | 9.6 | 0.14–0.14 |
| Public state | 35.7 | 40.8 | 30.2 | 0.37–0.70 |
| Step transition | 30.8 | 37.7 | 24.6 | 0.37–0.39 |
| Trajectory generator | 94.8 | 112.6 | 78.3 | 1.07–1.42 |
| Observation caller | 54.5 | 59.4 | 50.0 | 0.63–0.70 |
| Decision construction | 4.0 | 4.9 | 3.3 | 0.05–0.05 |
| Observation construction | 3.5 | 3.8 | 2.8 | 0.04–0.04 |
| Private inputs | 4.0 | 4.5 | 3.3 | 0.05–0.05 |
| Auxiliary traces | 21.5 | 24.4 | 18.0 | 0.25–0.28 |
| Action sampling | 38.1 | 44.3 | 28.8 | 0.45–0.47 |
| Owner indices, history and arrays | 65.4 | 66.1 | 65.4 | 0.65–0.96 |
| Native forest | 93.2 | 94.7 | 93.1 | 1.10–1.19 |
| Route summaries | 8.4 | 9.3 | 8.1 | 0.09–0.13 |
| Practice transitions | 63.9 | 72.1 | 62.2 | 0.73–0.84 |
| Readiness | 20.4 | 24.8 | 15.6 | 0.24–0.26 |
| Actor submit | 18.5 | 27.4 | 18.2 | 0.22–0.23 |
| Score wait | 8.1 | 360.8 | — | 0.10–0.10 |
| Residual loop | 32.7 | 40.2 | 26.1 | 0.40–0.40 |
| Host pipe read | 29.0 | 84.2 | 24.5 | 0.35–0.37 |
| Send | 17.7 | 51.1 | 15.4 | 0.21–0.22 |
| Pickle, mapping, CRC and copy | 4.3 | 4.4 | 4.3 | 0.05–0.05 |

Worker self-time is exclusive to the innermost scope. Suspended generators own no time. Windows thread cycles apportion scheduled CPU. Wall includes descheduling. Eligible CPU discounts the share that ran with a pending score before a wait of at least 50 µs. Scope totals are divided by all 12,288 decisions per group. These are instrumented costs. A large wall-to-CPU gap under external load is not all available for removal.

| Sampled scope | Samples | Net KiB | Peak KiB | p95 peak KiB | Retained blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| forest 1024 | 8 | 3716.09 | 11579.93 | 12777.39 | 3026.1 |
| shard 1024 | 8 | 10.00 | 5067.79 | 5570.72 | 204.4 |
| pack | 687 | 87.29 | 87.84 | 144.27 | 31.9 |
| project with calc | 776 | 35.98 | 46.31 | 97.08 | 384.3 |
| frame | 774 | 5.75 | 40.95 | 55.26 | 84.9 |
| combat projection | 650 | 29.17 | 31.96 | 71.40 | 287.8 |
| decode | 842 | 21.34 | 24.11 | 106.56 | 232.5 |
| combat calc | 630 | 4.29 | 8.26 | 18.69 | 63.3 |
| snapshot | 91 | 1.07 | 2.98 | 4.82 | 14.3 |
| sample | 768 | 0.16 | 1.01 | 1.17 | 3.0 |
| annotate | 1,129 | 0.36 | 0.79 | 2.00 | 7.4 |
| decision row | 768 | 0.25 | 0.37 | 0.37 | 4.0 |
| observation | 768 | 0.25 | 0.37 | 0.37 | 4.0 |
| trace before | 768 | 0.16 | 0.22 | 0.23 | 2.3 |
| trace raw | 768 | 0.00 | 0.08 | 0.14 | 0.1 |
| trace after | 768 | 0.04 | 0.05 | 0.03 | 0.0 |

Separate learner clocks measured 0.044 s copying, 0.238 s checking CRCs, 0.048 s unpickling and 0.067 s in remaining shard reads per update. These are elapsed components of the overlapping learner. Removing them alone would leave the collector last in all three controls.

The allocation windows use short tracemalloc samples with isolated offsets. Net and retained blocks count survivors at return. Peak means high-water growth within that sample. Native heap, complete transient churn and the independent simulator are outside the tracer. Inclusive calls overlap. The forest and shard lines are per 1,024 decisions. The eight samples for each provide only a rough size. No allocator savings are added to the CPU model.

## Sensitivity to implementation and overlap

| Scenario | CPU µs/decision | CPU s/group | Exposed s/update | Collector gain | Training gain | Low–high¹ | Prior clean² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| actor combined | 151.0 | 1.86 | 0.648 | 1.86% | 1.85% | 0.94%–3.58% | 1.83% |
| actor record | 136.0 | 1.67 | 0.586 | 1.68% | 1.67% | 0.85%–3.25% | 1.65% |
| large pool | 49.3 | 0.61 | 0.530 | 1.51% | 1.51% | 0.75%–3.07% | 1.50% |
| decode | 49.4 | 0.61 | 0.512 | 1.46% | 1.46% | 0.72%–6.11% | 1.45% |
| reference clones | 38.1 | 0.47 | 0.382 | 1.09% | 1.09% | 0.57%–2.07% | 0.98% |
| owner indices | 32.7 | 0.40 | 0.376 | 1.07% | 1.07% | 0.53%–2.07% | 1.14% |
| unchanged sections | 32.2 | 0.40 | 0.338 | 0.96% | 0.96% | 0.48%–1.94% | 0.96% |
| actor numeric | 71.5 | 0.88 | 0.315 | 0.90% | 0.89% | 0.45%–1.76% | 0.88% |
| bookkeeping | 26.6 | 0.33 | 0.287 | 0.81% | 0.81% | 0.40%–3.19% | 0.74% |
| pile keys | 17.7 | 0.22 | 0.185 | 0.52% | 0.52% | 0.26%–1.05% | 0.53% |
| actor prior | 33.7 | 0.41 | 0.151 | 0.43% | 0.43% | 0.22%–0.84% | 0.42% |
| actor tag | 30.9 | 0.38 | 0.139 | 0.39% | 0.39% | 0.20%–0.77% | 0.39% |
| sampling | 12.6 | 0.15 | 0.117 | 0.33% | 0.33% | 0.16%–1.01% | 0.33% |
| inventory | 9.1 | 0.11 | 0.095 | 0.27% | 0.27% | 0.13%–0.54% | 0.27% |
| trace | 7.1 | 0.09 | 0.072 | 0.20% | 0.20% | 0.10%–0.62% | 0.20% |
| actor qkv | 13.1 | 0.16 | 0.061 | 0.17% | 0.17% | 0.09%–0.33% | 0.17% |
| past keys | 5.4 | 0.07 | 0.058 | 0.16% | 0.16% | 0.08%–0.33% | 0.16% |
| actor tails | 12.0 | 0.15 | 0.056 | 0.16% | 0.16% | 0.08%–0.31% | 0.16% |
| revalidation | 2.3 | 0.03 | 0.025 | 0.07% | 0.07% | 0.03%–0.14% | 0.07% |
| actor history | 1.8 | 0.02 | 0.009 | 0.02% | 0.02% | 0.01%–0.05% | 0.02% |

¹ The low column halves the assumed local saving. The high column removes the entire specified budget. These are engineering scenarios. No lower bound above zero is established. Implementation overhead, contention or invalidations could make a change slower.

² The earlier clean column transfers the same fractional worker improvements to the seven route-only PERF-14 intervals and recomputes both maxima. It is a sensitivity test. It cannot remove the effect of contention on phase weights, score waits or learner speed.

## How to read the estimates

The [reducer](../../experiments/silent_online/public_ppo/schema15/perf15_report.py) uses the [existing pairing rules](../../experiments/silent_online/public_ppo/schema15/collection_model.py). The main-thread calculation for each group starts with its exclusive CPU, caps it by elapsed time and discounts the fraction hidden before score stalls. The actor calculation starts with that group’s separate thread CPU. For each drain it credits the smaller of the recorded wait rounded down to 10 µs and the estimated mean saving per score. Score savings are capped by measured CPU and service time. This ignores possible CPU contention relief and uses a mean service decrement because the queue exposes no matched per-score duration. Longer worker stalls are a source of uncertainty.

For each control window subtract each group’s saving from its own arrival, then take the maximum again. Hold the tail after the last receipt fixed. Keep the observed learner time and add the measured residual overhead to the slower branch. The speedup is the ratio of the two mean intervals. Amdahl’s law applies separately at both synchronization points. Absolute seconds are more informative than the sum of eight workers’ CPU savings.

The central estimates use these assumptions.

- Large pool reuse saves half of repeated oversized deck-pool traversal. The deck still needs a materialized output, prior interning, offsets and references. Validation reuse saves half of the repeated validation inside preparation only where a trustworthy handoff could exist. Neither estimate removes the initial or post-calculation check.
- Reusable public sections use half of estimated eligible inventory lookup, pile encoding or past-row encoding, weighted by consecutive identical sections and capped by their enclosing projection scope. The combined sections row contains all three. No credit for rebuilding already cached cards, generating the same solver result or avoiding a whole turn.
- The actor keeps half the modeled arithmetic saving after allowing for cache operations and output writes. The record row combines tag, numeric and prior savings. Combined also includes history and first QKV. Waiting ceilings are applied after combining, so adding individual rows would overstate the benefit.
- Reference clones save half the per-worker calibrated clone cost attributable to reference hits, bounded by the online row consumer. The broader decode scenario includes those same calls. Decode and trajectory bookkeeping use 25% of their respective scopes. Owner index work uses 50%, auxiliary trace work and sampling 33%. These are general improvement scenarios without proof that those percentages are redundant. Neither the wire reference check nor the cost of a new invalidation mechanism can be presumed free.
- The upper column for those general scenarios assumes all work in the specified scopes disappears. This is intentionally generous. No projected rate is a measured optimization result.

## Reproduction and safeguards

Use a free Helmer window with the main jobs inactive. Keep the original [collection guards](../../experiments/silent_online/public_ppo/schema15/collection_audit.py), proof, memory gate and exclusive lock. The package builder requires a fresh identifier. Commands below show the recorded identifiers. Use new names for a repeat. For the two GPU runs, start the [external sampler](../../scripts/perf15_external.ps1) just before launching each job, in a separate PowerShell 7 process with `-Name perf15` or `-Name perf15quiet`. The original equivalent shell sampler excluded the idle local dashboard and connector servers. The [actor calibration](perf15-actor.md) has its own CPU-only instructions.

```powershell
$py = ".venv/rocm/Scripts/python.exe"
$ppo = (Resolve-Path experiments/silent_online/public_ppo).Path
$q = (Resolve-Path artifacts/s15-phase2b-qual).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONPATH = $ppo
& $py -m schema15.perf14_build perf15route
& $py -m schema15.perf15_stage perf15native2 --build
foreach ($id in "perf15route","perf15native2") {
    $b = "$q/$id"
    $env:PYTHONPATH = "$b;$ppo"
    $env:S15_PARITY_REPORT = "1"
    & $py -m pytest "$b/schema15/tests/test_phase2b_native.py::test_native_gate[shape1]" -q
    if ($LASTEXITCODE) { throw "Parity gate failed" }
    & $py -m schema15.perf15_parity | Set-Content -Encoding utf8 "$b/parity.json"
    if ($LASTEXITCODE) { throw "Replay failed" }
}
$env:PYTHONPATH = "$q/perf15route;$ppo"
& $py -m schema15.perf15_audit perf15
& $py -m schema15.perf15_controls perf15quiet
& $py -m schema15.perf15_hot | Set-Content -Encoding utf8 docs/evidence/perf15-hot.json
$env:PYTHONPATH = "$q/perf15native2;$ppo"
& $py -m schema15.perf15_stage perf15counts | Set-Content -Encoding utf8 docs/evidence/perf15-stage.json
$env:PYTHONPATH = $ppo
& $py -m schema15.perf15_report "$q/perf15" "$q/perf15route" "$q/perf15quiet" "$q/perf15native2" |
    Set-Content -Encoding utf8 docs/evidence/perf15.json
```

The [lane observer](../../experiments/silent_online/public_ppo/schema15/perf15_reuse.py), [cache hooks](../../experiments/silent_online/public_ppo/schema15/perf15_cache.py) and [sampling modes](../../experiments/silent_online/public_ppo/schema15/perf15_audit.py) run only in the private job. Run the tests matching `tests/test_perf15_*.py` in the original source tree. The transformation test deliberately rejects applying instrumentation twice. Run the native gate and replay in both private builds. The instrumented extension reproduced the same digest as the route-only package. The private v19 and v9 publication hashes were checked against their receipts. The live v51 checkpoint, receipt and production execution fingerprint were unchanged at close.

The [replay check](../../experiments/silent_online/public_ppo/schema15/perf15_parity.py) replays the pinned four-seed corpus with independent identically seeded PCG64 streams. Observations, ordered bindings, actor staging bytes, logits, sampled action, binary log probability and RNG state must match. These checks cover 405 recorded decisions and the [actor replay](perf15-actor.json) additionally compares legal masks and probabilities. The digest is `c6bd457b2c5b0a6fc08713a12a886a7a73817b140f2192394d96695220e98c10`. No equivalence claim extends to every possible simulator input or to an implementation that has yet to be built. Keep the [earlier device assertion](perf14.md) open. Nothing here authorizes a live change.
