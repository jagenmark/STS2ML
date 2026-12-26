# Schema 15 architecture

A single policy plays Silent A10 from route selection to the second final boss. Each decision starts with what the player can observe and ends with one legal action. CPU actors collect games while the GPU learner trains on the previous batch.

## One decision

1. **Observe.** The headless game host advances a lane, which is one game. The collector reads public state and legal choices. Practice can restore a saved fight. Hidden state needed to reproduce a game stays outside policy inputs.
2. **Encode.** The projection builds entities for the board, cards, enemies and choices. References connect actions to their cards and targets. The manifest fixes the vocabulary and layout. The packed path and native actor must agree on those bindings.
3. **Choose.** The policy scores legal candidates. Training samples from the distribution and records the chosen action and its behavior log probability. Greedy evaluation takes the highest score. A rejected action or mismatched replay requires investigation.
4. **Collect.** The collector keeps rewards, successors, terminal flags and rollout cuts. A cut can leave a game unfinished. Its estimate of future reward comes from the next observation. A true terminal ends that credit path.

## One update

The learner scores the batch with its starting weights. It tracks the collection policy separately because actors can lag the learner. Combat and strategic decisions use separate credit calculations. PPO compares action probabilities against the starting policy while the critic learns to predict returns.

Scratch training uses fine-grained shuffling and a hybrid NorMuon and Adam optimizer. The learner maintains raw weights and two exponential moving averages (EMA). The 5M average responds faster to changes than the 40M average. Compare the same weight type across checkpoints and keep fresh games, practice and seed replay separate.

## Publication and evaluation

The supervisor runs bounded segments. The learner publishes a checkpoint and receipt, then updates the latest pointer. Restore checks bind the receipt to the weights and compatible source files. A newer metrics row can precede the next publication.

At scratch milestones, the supervisor pins the publication and verifies paired greedy results on the recurring Block 1 panel. Full traces for the dashboard are a separate CPU export. The primary measure of strength is complete wins on unseen seeds. See [evaluation](evaluation.md).

## Where to look

[Code and tests](../experiments/silent_online/public_ppo/README.md) · [Run settings](windows-workstation.md#run-settings) · [Original design and distillation plan](schema15_design.md) · [Earlier architectures](archive/README.md)
