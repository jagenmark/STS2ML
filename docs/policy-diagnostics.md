# Policy choice diagnostics

Schema 13 reports separate combat (micro) and macro statistics for RL-03.
The historical `combat_entropy` and `macro_entropy` remain training means
in nats across both PPO epochs, including forced decisions. They cannot
recover per-decision normalized entropy.

On full diagnostic updates, [the learner](../experiments/silent_online/public_ppo/ppo_learner.py)
reuses the post-update raw policy pass on rollout observations, including
replay. It adds no forward pass. Every decision enters once. Auxiliary
backfill and pre-fight rows are excluded. The model's valid mask removes
padding and blocked choices. For each domain, use the same record's
`*_decisions` as the total. The resulting checkpoint is `version + 1`.

| Suffix | Reading |
| --- | --- |
| `forced_fraction` | Fraction of decisions with exactly one legal action |
| `choice_count` | Number of decisions with at least two legal actions |
| `normalized_entropy` | Mean of H(p) / ln(K) over those decisions, where K is the legal count and H(p) = −Σ p ln(p) |
| `top_probability` | Mean of the highest probability on each of those decisions |

An empty domain has no forced fraction. A domain without genuine choices
has no normalized entropy or top probability. A uniform distribution over
two actions and one over four both give normalized entropy 1, but their
top probabilities are 0.5 and 0.25. Confidence says nothing by itself
about move quality. Position mix and replay affect these summaries.
Compare fixed positions before drawing conclusions about exploration.

[Diagnostic timing](../experiments/silent_online/public_ppo/ppo_timed.py)
includes the first update of a segment, normally every 16 completed
updates, and checkpoint and final updates. The running learner picks up
this change at its next ordinary segment boundary. The additional output
is three FP32 values per decision transferred for aggregation on diagnostic
updates, with only eight scalar fields written. CPU fixtures cover masked
and forced choices, uneven probabilities, and two-epoch row accounting.
No GPU throughput measurement or coefficient change is implied.

The private REG-07/08/09 and clip-reference builders pin this exact learner
revision. Use the matching historical checkout to reconstruct older trials.
