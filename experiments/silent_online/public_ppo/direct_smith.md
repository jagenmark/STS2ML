# Direct upgrades at a rest site

Set `PUBLIC_DIRECT_SMITH=1` for a separate Schema 13 experiment. The default is off.
Training records the mode in its protocol and rejects a resume with a different
menu. Supply the same setting to separate evaluation processes. Existing checkpoints
can be evaluated but their logits were trained on a different choice set.

Each enabled SMITH becomes one candidate per public deck card with an upgrade
preview. The model sees the SMITH option and the bound card, including its
upgrade preview. There is no fixed position penalty in this rest menu. No
combat priors or rewards change. The policy makes one choice. The actor
records the two host commands as a JSON array in the shard command field.
The host history, public history and snapshot prefixes retain the ordinary
individual commands. While executing, the adapter checks the selection kind,
cardinality and ordered card IDs and levels before submitting the filtered
index. A mismatch raises a host error instead of silently substituting a card.

Each successor comes from the host. Miniature Tent can leave further options
and an early exit. A later SMITH uses the current deck, including any removals
by Cook. Cook keeps its own two-card prompt and cancel behavior. Other selection
prompts, including event upgrades, are unchanged.

## Two-step alternative

`PUBLIC_COMMIT_SMITH=1` preserves the first menu and removes cancel only
after a genuine rest-site SMITH choice with a valid one-card prompt. It
cannot be combined with the expanded menu. A resumed Schema 13 run also
requires `PUBLIC_COMMIT_SMITH_FROM` set to the exact saved generation on
the first transition. This only permits adding the menu flag to a matching
protocol. The normal runtime compatibility checks still apply. Keep
`PUBLIC_COMMIT_SMITH=1` in training and evaluation after that transition.
Clear the one-time origin flag. Do not mix in a runtime change.
No live transition was made by the [v17664 study](../../../docs/archive/schema13/schema13-followup-v17664.md).

## Frozen-policy diagnostic

Using the v0.114 fast host, seeded act list, Schema 13 native FP32 and EMA,
sampled with NumPy SeedSequence([21129, 2, index]), the two historical loop
seeds ended in boss deaths. v16265 / 174 took 227 policy decisions and v16916 /
160 took 738. Restoring a snapshot after the first upgrade on each run
reproduced its observation digest. Both runs chose SMITH at every rest site
(4 and 12 visits). These are new trajectories, not a replay of the old actions.

At each of those same pre-action states, scoring the original menu with
`game.features(native_menu=True)` gave HEAL more than 50% probability in
7 of 16 cases. The direct menu did so in 0 of 16. For example, on v16265
at 31 HP the probabilities were 97.31% and 0.012%. The old probability is
for the first menu choice before a possible cancellation. Expanding one
option into many changes the total probability assigned to it. Do not infer
a strength improvement from removing the loop. Compare held-out win rate and
rest decisions after adaptation before considering a main-run migration.

Run `test_direct_smith.py` with the Schema 13 CPU test environment. The
fixture enables the experiment locally and checks both real host commands,
the final observation and the resulting public memory.
