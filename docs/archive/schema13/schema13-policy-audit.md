# Schema 13 policy audit

The audit separated missing observations, fixed policy offsets, label validity and menu loops. Action scores include a type bias and a penalty by zero-based position. With equal learned scores the play/end-turn odds ratio is exp(2.4), about 11. The network can compensate. The audit alone cannot establish harm.

Test unordered rewards without changing engine indices, map context beyond route selection, individual deck reads at events, potion coverage and hand-level forecasts independently. Isolated practice should neither invent long-run outcomes nor train on unobserved defeats. Treat a conflict between progress rewards and final wins as a hypothesis. See [the register](../../experiments/README.md) for subsequent decisions.

## Repeated cancellations

| EMA | Seeds with repeats | Max cancels per visit | Repeated pair decisions / all | Share |
|---|---:|---:|---:|---:|
| v16265 | 65 | 7 858 | 57 880 / 155 339 | 37.26 % |
| v16421 | 27 | 2 189 | 8 448 / 105 212 | 8.03 % |
| v16698 | 28 | 720 | 6 094 / 104 351 | 5.84 % |
| v16916 | 8 | 281 | 1 036 / 96 016 | 1.08 % |

## First-choice changes across panels

| Choice across four panels | Changed first choice | Decisions with multiple options |
|---|---:|---:|
| Card reward | 15 | 11 135 |
| Route | 5 | 9 681 |
| Shop | 24 | 6 632 |
| Card selection with at least 64 choices | 13 | 50 |

## Evidence and related work

- [Schema 13 exclusions](schema13_design.md#5-do-not-include-in-s13)
- [numeric.py#L198](../../../experiments/silent_online/public_ppo/numeric.py#L198)
- [schema10_actor.c#L611](../../../experiments/silent_online/public_ppo/schema10_actor.c#L611)
- [schema12_torch.py#L117](../../../experiments/silent_online/public_ppo/schema12_torch.py#L117)
- [test_skip_select.py#L56](../../../experiments/silent_online/public_ppo/patch-v0114/test_skip_select.py#L56)
- [eval_macro_choices.py#L68](../../../experiments/silent_online/public_ppo/eval_macro_choices.py#L68)
- [rollout.py](../../../experiments/silent_online/public_ppo/rollout.py)
- [schema10_features.py#L58](../../../experiments/silent_online/public_ppo/schema10_features.py#L58)
- [schema10_features.py#L412](../../../experiments/silent_online/public_ppo/schema10_features.py#L412)
- [online_prefight.py](../../../experiments/silent_online/public_ppo/online_prefight.py)
- [schema13_features.py#L12](../../../experiments/silent_online/public_ppo/schema13_features.py#L12)
- [pipeline_state.py#L19](../../../experiments/silent_online/public_ppo/pipeline_state.py#L19)
- [ppo_actor.py#L164](../../../experiments/silent_online/public_ppo/ppo_actor.py#L164)
- [schema12_aux.py#L46](../../../experiments/silent_online/public_ppo/schema12_aux.py#L46)
- [cli.py#L21](../../../experiments/silent_online/public_ppo/cli.py#L21)
- [pimc_v2.py](../../../experiments/silent_online/public_ppo/pimc_v2.py)
- [pimc_fight_probe.py#L17](../../../experiments/silent_online/public_ppo/pimc_fight_probe.py#L17)
- [audit_schema13.py](../../../experiments/silent_online/public_ppo/audit_schema13.py)
- [schema13-policy-audit-2026-12-12.json](../../evidence/schema13-policy-audit-2026-12-12.json)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```text
logit = network score + type bias - 0.015 * zero-based position
type bias = +1.20 play_card, -1.20 end_turn, -0.15 potion, 0 otherwise
```

```powershell
py -3.14 -B experiments/silent_online/public_ppo/audit_schema13.py
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-policy-audit.md`.
