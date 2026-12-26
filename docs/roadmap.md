# Research roadmap

## S15 learning efficiency

**Next decision**

Does the current Schema 15 scratch run keep improving complete Silent A10 wins as it reaches the final bosses more often? Measure progress per million fresh decisions and per training hour. [Project status](../PROJECT_STATUS.md) identifies the owner and selected branch.

### Establish the baseline

[SCRATCH-01](evidence/scratch01.json) finished its initial 50.33M fresh decisions at v512. Schema 15 reached a mean floor of 25.09 at 45–50M, close to Schema 14's 25.12 at 190–200M. Raw greedy play won just 2 of 192 development games. Early progression alone cannot establish a lasting win-rate advantage.

Keep the fresh-only screen separate from the continuation with practice. Compare raw, 5M EMA and 40M EMA on the same scheduled seeds. Record how often the player reaches each act, what it brings into the first boss fight and how often it survives both. Report displaced wins as well as rescues.

### Decide what to investigate

| Observation | Next question |
| --- | --- |
| Early acts improve while wins stall | Do losses concentrate in the first boss, second boss or preparation? Revisit the [matched boss study](evidence/phase3/boss-switch.md) before designing another. |
| Strategic choices lag behind combat | Are long games missing terminal labels? How often do rollout cuts interrupt strategic credit? Check [signal coverage](ideas.md#s15-learning-efficiency). |
| Training looks stronger but greedy play stalls | Hold action selection fixed. The [sampling study](evidence/signal/results.md) changed wins on frozen weights. |
| Updates slow down | Measure the entire loop across saves and evaluation windows. Start with the [last performance review](evidence/perf17.md). |

### Before changing training

Check the [experiment register](experiments/README.md) for prior attempts. State the unresolved question, one proposed change, its cost and a result that would end the trial. Obtain user approval before changing the algorithm or launching a new experiment. The [earlier promotion and phase proposals](archive/roadmap-2026-12-26.md) are historical options, with no automatic triggers.

For approved comparisons, hold the starting checkpoint, collection distribution and evaluation settings fixed. Use [paired development panels](evaluation.md), then confirm promising improvements with independent training randomness and untouched seeds. Account for offline initialization, practice and replay costs separately.
