# PIMC v2 combat search

Perfect Information Monte Carlo evaluates legal root moves across sampled hidden worlds. The policy sees public observations only. Use common worlds for competing actions in each round, reduce the field by mean return and bootstrap nonterminal leaves with the value head. Restore the exact public state and reject mismatches. A transposition cache must respect order-dependent relics, card history and action arguments. Equal game state alone need not imply equal network input.

## Schema 13 compatibility

On Windows CPython 3.14 with Schema 13 and the fast wire enabled, PIMC now defaults to the [direct reader](../../../experiments/silent_online/public_ppo/response_pipe.py). Each lane reads its own response. The text bridge remains available if setup cannot create the pipe. Set `PUBLIC_SCHEMA13_DIRECT_PIPE=0` before the process starts to request the text bridge. Other schemas, the public reference and the main PPO defaults are unchanged. See [measurements on the same host](../schema13/paired-throughput-v21618.md#four-threaded-lanes-on-fast16).

For CPU-limited one-lane search, [bounded frame and transformer reuse](../schema13/search-reuse-v21618.md#implementation-and-reproduction) are independent opt-ins. The public frame cache is local to one root and lane. The native cache requires matching transformer input bytes and resets when the actor binds weights. Neither option reuses a gameplay transition or a policy decision. Include the environment flags, actor hash, lane count and batch size in timing comparisons.

Idle simulators take the next candidate-world job. Results return in original order. Forced intermediate actions skip inference, while leaf evaluation remains active. Compare with `--no-stream-lanes`. Use gamma 1.0 from main v11801 and explicitly set `--gamma 0.995` for earlier external copies. Keep search budget unchanged on resume. The default samples actions outside search. With `--greedy` both arms take their highest score outside search. Monitor step caps. The optional `--switch-se 1` subtracts one paired standard error from the estimated gain. The default uses zero.

For the CPU example, set `$checkpoint` to frozen weights and `$output` to a fresh path. The historical Schema 12 proposal covered deterministic in-turn expansion, sequential halving and offline distillation. Verify actual flags in [the evaluator](../../../experiments/silent_online/public_ppo/pimc_v2.py).

## Evidence and related work

- [pimc_expert_iteration.md](pimc_expert_iteration.md)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/pimc_v2.py --checkpoint $checkpoint --output $output --seeds 6 --workers 1 --lanes 2 --greedy --acts 1 3 --rooms Elite Boss --boss-per-round --max-roots-per-seed 4 --reserve-act3-bosses 1
```

```powershell
py -3.14 -B experiments/silent_online/public_ppo/pimc_v2.py --seeds 8 --workers 4 --priority below_normal --output artifacts/public-ppo-pimc-v2-staging/pimc-v2-calibration-8.json
```

For the full original lab notes, use `git show 27c805f1e846:docs/pimc_v2_design.md`.
