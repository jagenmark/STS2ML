# Future Ideas & Backlog (`STS2ML`)

> **Status: Backlog / Brainstorm only.** Nothing in this document is active or approved for implementation until explicitly requested by the user. For the active training setup and live flags, see [`AGENTS.md`](../AGENTS.md).

---

## 1. Candidate Tracks to Explore (with Triggers)

### A. Inference & Search (PIMC / Expert Iteration)
- **Test-time PIMC (1A — zero training cost):**
  - Sample `K = 8–16` valid shuffles of `draw_pile` (and optionally next enemy intents) on hard combat decisions (bosses, elites, or close top-2 policy logits), run short 1–2 turn rollouts scored by `V_combat`/`V_macro`, and pick the action with highest mean value across determinizations.
  - *Note:* Within a single turn with no card draw, Silent combat is deterministic (exact beam/DFS works); PIMC takes over whenever draw (`Acrobatics`, `Backflip`, `Prepared`) or multi-turn lookahead is involved.
  - *Trigger:* Once the `4×256×8` policy and value head (`Spearman ρ`) mature on A10.
- **Training with PIMC / Expert Iteration (1B, then 1A on top):**
  - Inline PIMC inside PPO is too slow (~50–100× throughput drop from `0.2–0.4 ms/step` host cost).
  - Instead, run **offline PIMC overnight on CPU** over `10k–30k` hard Act 2/3 boss & elite states → KL-distill PIMC's improved action distribution back into the policy network + continue PPO → optionally repeat 2–3 iterations and layer test-time PIMC (1A) on top.
  - *Trigger:* After pure online PPO begins to plateau on Act 3 bosses / A10 winrate.

### B. Model Architecture & Representation
- **Auxiliary heads (GPU-learner only, ~0 % throughput cost):**
  - Add lightweight prediction heads trained only in `ppo_learner.py` (never executed in the CPU C-DLL actor): e.g. *HP loss in current combat*, *clear next boss*, *final run win*.
  - Forces sharper survival/scaling representations for `< 20 ms/gen` GPU overhead (hidden behind CPU actors).
- **Larger Transformer (`6×256×8` or `4×384`, Schema 12) + Distillation:**
  - Expected throughput impact: ~`-15 %` to `-25 %` (`dec/s`), justified once the current `4×256×8` (~3.05M params) clearly hits a capacity ceiling.
  - Consider distilling from the mature Schema 11 checkpoint for a fast warm-start before resuming online PPO.
  - Consider less aggressive token pooling in combat observations (giving attention full per-card / per-enemy-power resolution for complex `Acrobatics` / `Prepared` / `Finisher` / `Nightmare` lines).
- **Layer looping (adaptive depth):**
  - On our small model size (~12 MB FP32 weights), unique layers already fit comfortably in the 9800X3D's **96 MB L3 cache** and cost the same FLOPs as looping a shared layer while offering more capacity and cleaner PPO stability.
  - Only revisit if we ever want *adaptive test-time compute* (1–2 loops on easy turns, 4–6 loops on hard boss turns).

### C. Critic, Replay & Schedule Tuning
- **Distributional Critic (`HL-Gauss` / `C51`) & PopArt normalization:**
  - Intentionally deferred while winrate is low and scalar MSE is well-calibrated.
  - *Trigger:* Revisit when A10 winrate reaches **~15–40 %** and macro returns become strongly bimodal (Act 2 death vs `+5.0` win) or if `macro_continuation_mse` degrades.
- **Raise `--seed-replay-min-act` from `2 → 3`:**
  - *Trigger:* Once Act 2 clear rate is stably above **~45–50 %** and Act 3 becomes the primary bottleneck.
- **Next LR halving (`2.5e-5 → 1.25e-5`):**
  - *Trigger:* Only if both the eval curve and value calibration (`Spearman ρ`) flatten for **30–40M+ decisions** while `ema_raw_l2` remains elevated.
- **Targeted Act 3 Encounter-PER (`--replay-min-act 3`):**
  - *Trigger:* Only if Act 3 bosses stall despite high Act 2 clear + `seed_replay`.

### D. Repository & Hygiene
- **Branch cleanup:** Fast-forward or merge `codex/windows-training` into local `main` during a planned eval pause (no impact on checkpoints or disk state).
- **C# host hardening (Paket 2 from Astra Max audit):** Mirror Python-mask validation inside C# (`DoMapSelect` phase/edge checks, generic card-select `min/max`/unique indices, `use_potion`/`discard_potion` rules), treasure relic-after-gold order (`Bowler Hat`), `Slippery Bridge` displayed card title, `Fake Merchant` / `Foul Potion` / `Winged Boots` / `Driftwood` / `Pael's Wing` / `Lasting Candy`.

---

## 2. Already Tested & Ruled Out (Do Not Re-Explore Without New Evidence)

- **Synchronous prefix-restore optimization (`schema11-restore-trial`):** Only saved **+1.7 %** (`38.31 s → 37.65 s`); replaying 500–700 prefix commands in C# is the irreducible cost.
- **Async background worker / prefetch host for Encounter-PER (Astra Max analysis):** Ruled out on Helmer (`9800X3D` 8c/16t): CPU already runs **74 % mean / 98 % spikes**, 24 dotnet hosts use ~9.1 GiB RAM near the 12 GiB segment rotation limit, and adding 1–3 gen off-policy lag breaks `ppo_learner.py`'s strict 1-step behavior-parity contract for `< 5 %` net speed gain.
- **5 % Encounter-PER (`--replay-fraction 0.05`) at 300M+ decisions:** Cost **~14.5 %** wall-clock throughput (`1,850 → 1,581 dec/s`) for only **1.21 %** of decisions (single-combat only, no deckbuilding credit assignment). Disabled in favor of zero-overhead `seed_replay` (`0.10`, ~12–14 % of decisions).
