# Future Ideas & Backlog (`STS2ML`)

> **Status: Backlog and experiment history.** For the active training setup and live flags, see [`AGENTS.md`](../AGENTS.md).

---

## 1. Candidate Tracks to Explore (with Triggers)

### A. Inference & Search (PIMC / Expert Iteration)
- **PIMC v2 designspec (2026-12-08, Astra Max):** Fullständig arkitektur- och implementationsspec sparad i [`docs/pimc_v2_design.md`](pimc_v2_design.md) (Fas 1 MVP: batchad native C-DLL `<= 4`, deterministisk TT-beam + Sequential Halving, 0-fusk världssampler + permutationstest; Fas 2: profilstyrd restore-/deltaoptimering + SQLite ExIt-shards med 59-bins HL-Gauss-blandning).
- **Save-backed PIMC roots (`parity4` klar):** `pimc_eval.py` uses `write_continue_save` and `load_save` (warm median **2.3–2.4 ms**, RAM leak fixed in `982ef76`). The `parity4` staging host performs seeded Fisher–Yates on the actual draw pile (`fd3bd42`).
- **Training with PIMC / Expert Iteration:** Run offline CPU PIMC v2 (Phase 2, ~4k–7k labeled elite/boss roots/hour on 6 workers) → distill `KL(pi_pimc || π)` + 59-bin HL-Gauss mixture back into Schema 13.
- **PIMC v2 192-seed paired A/B eval on mature Schema 13 (Trigger: once S13 matures):** Wire `pimc_v2.py` to `schema13_actor.dll` and align its transition reward scale with AlphaDefect `(0.02, 0.05, 4.0, 0.0)` (Astra Max P2 finding), then measure how far test-time search lifts a `3–5 %+` S13 policy.

### B. Model Architecture & Representation
- **Schema 13 (LIVE 2026-12-09, `ad65cc2` / `6331399` / `3a83bca` / `7c9dad0`, spec in [`docs/schema13_design.md`](schema13_design.md)):**
  - Function-preserving **zero-init residual upgrade from Schema 12** (`0.0` max error across 512 frozen `parity4` observations in NumPy, CPU Torch, and `schema13_actor.dll`; `98.0 %` of S12 6×4 CPU throughput):
    1. **Deck-conditioned candidate scoring (`deck_q`, `deck_kv`, `deck_out`):** Zero-init cross-attention over individual deck cards alongside the legacy `mean + 1 query` summary.
    2. **Breaking `tanh` context saturation (`ctx_skip` + LayerNorm):** Zero-init residual skip bypassing the 60.4 %-saturated `tanh` context.
    3. **47 folded preview-correction rows (`fields13`: 288 rows):** Eliminates S12's frozen scalar `preview_mix` bottleneck with zero `v0` OOD shock.
  - **Early breakthrough (`v3509`–`v5222`, 66M S13 decisions):** `3.65 %` (7/192) EMA wins, `49.0 %` A2c, `35.9 %` (69) A3b, `15.1 %` (29) A3b1, `ρ2 = 0.498`, `median_tv` on 430 deck swaps up `0.0092 → 0.0170` (`+84 %`, with `deck_out` still early at `L2 = 0.088`). Re-run `schema13_deck_swap.py` periodically to track `deck_out` growth.
- **Schema 12 + `parity4-staging` (SUPERSEDED 2026-12-08, archived in `sts2notes` history):**
  - Function-preserving **zero-init from S11** (`4×256×8`, `W_in` +12 columns: `current_x_bonus`, `is_curse`, `unplayable`, `skills`, `status_count`, `poison_lethal`, `second_boss_id`, etc.; `0` logit diff in NumPy and `3.24e-5` in `schema12_actor.dll` on 39 unedited `parity4` observations).
  - **HL-Gauss critic (`59` bins over `[-2, 14]`, `value_loss_coef ≈ 0.06104`)** with analytic warm-start from S11 (`< 1.2e-5` max diff).
  - **5 GPU-only auxiliary heads (~0 % CPU cost):** `end_of_combat_hp`, `incoming_damage_next_2` (`t+1, t+2`), `floors_remaining`, `clear_next_boss`, `win_run`.
  - **Combat effects & parity fixes:** `Test Subject` revive, `Decimillipede` Reattach (`lethal=0`), `Queen`+`Amalgam`, `Wither`/`Burn`, `HitCount`/`CalculatedHits` (`Dagger Spray`/`Finisher`/`Flechettes`/`Dismantle`), `Leg Sweep`/`Malaise`/`Wraith Form`/`Vital Spark`/`Enrage`/`Burst`+`After Image`/`Shadow Step`, `Knife Trap`, `Envenom`, `Thorns` multi-hit, `v0.114 public_odds`, `Retain` hand-cap, and `REROLL`/`SACRIFICE`.
- **Larger Transformer (`6×256×8` via zero-init of 2 extra residual layers):**
  - Expected throughput impact: ~`-20 %` to `-25 %` (`dec/s`), justified only if Schema 12 (`4×256×8` + HL-Gauss + 5 aux) clearly hits a capacity ceiling.
  - Can be zero-init expanded (`W_out = 0` on the 2 added layers) directly from a trained Schema 12 checkpoint with zero restart loss.
- **Layer looping (adaptive depth):** Ruled out on ~12 MB model size in 9800X3D's 96 MB L3 cache and incompatible with 4-lane AVX-512 batching; use PIMC v2 for adaptive compute instead.

### C. Critic, Replay, Exploration & Schedule Tuning
- **Archetype / Co-Adaptation Unlock — Poison-only → Shiv / Discard / "play what you're offered" (Trigger: if warm-started S13 plateaus while still ignoring Shiv/Discard cards, relics, and Ancients):**
  - Warm-started from 700M Poison-heavy decisions, Poison cards/relics/Ancients reinforce each other while multi-card archetypes (`Accuracy`, `Phantom Blades`, `Expertise`, `Reflex`, `Tactician`, `Kunai`/`Shuriken`/`Wrist Blade`) stay trapped near `0 %` pick rate.
  - **Fast surgical option (hours, not days of scratch training):** Targeted **Act 1 `card_reward`-only exploration** (e.g., `temperature = 1.5` or `5 %` random legal pick on Act 1 card rewards only, with exact behavior `logp`, keeping combat/shop/rest/Act 2–3 100 % sharp) so the already-strong combat engine + `deck_out` can discover winning Shiv/Discard builds.
  - **Alternative options:** Astra's paired branching experiment (#3) on rejected cards, or a fresh Schema 13 run from scratch (only if surgical exploration still hits a warm-start bias ceiling).
- **Elite Pathing & Act 2 `Decimillipede` Replay (Trigger: if Act 1–2 elites remain at `~1.2 / ~0.8` after 24–48h of S13 + Act 3 boss+elite save-replay):**
  - Empirical `v5222` **Elite vs Hard-Pool Hallway** deltas (elites also grant a relic `delta_v ≈ +0.07`, `27.1 %` vs `8.7 %` rare-card odds across 3 offers, extra gold, and route flexibility):
    - **Act 1:** `+4 pp` death / `+11 HP` (`6.9 %` / `20.9 HP` vs `~3 %` / `~10 HP`) — massively `+EV` over 40+ remaining floors, yet bot only takes `~1.2` elites due to 700M on-policy habit.
    - **Act 2:** `+9 pp` death / `+13 HP` (`13.7 %` / `27.4 HP` vs `~4–5 %` / `~14–15 HP`) — **65 % of deaths are `Decimillipede` (`25.6 %`)**; `Infested Prism` & `Entomancer` are already near/above `+EV`.
    - **Act 3:** Mostly `Mecha Knight` (`34.6 %` death, `38.7 HP`), now actively trained by `--replay-fraction 0.10 --replay-save-backed --replay-min-act 3` (`7c9dad0`).
  - **Next knobs if needed:**
    1. Lower `--replay-min-act 3 → 2` to crush `Decimillipede` (`25.6 % → ~10 %`) so Act 2 elites flip clearly `+EV`.
    2. **Temporary Act 1 elite-clear bonus** (frozen S13 `v227`–`v6878` took the elite at `2/18` sampled Act 1 forks with an immediate alternative). Start from a saved checkpoint and pay `+0.02` (one floor reward) once per defeated Act 1 elite in ordinary runs. An early relic may make the next elite worth taking.
       - **Measure exploration** by how often actors choose the elite at eligible Act 1 forks, grouped by HP before the choice. Compare Act 1 and Act 2 clear rates across **all starts** on the same frozen eval seeds.
       - **Escalate or remove** based on route choices. Try `+0.04` only if elite choices stay flat across several hundred comparable forks. Once elite choices rise and Act 2 clear holds up, return the bonus to `0.0` (via `+0.02` if raised) and check whether the policy keeps the routes and clear rate under the original reward.
- **Horizon `512` & Minibatch `512` (LIVE 2026-12-08, `70dd36e`):** `12,288` decisions/gen (`48` Adam steps/gen), ~`3.0–3.4 GiB` VRAM, ~`1,600–1,660 dec/s`, paired with cross-shard uncensored aux backfill (`floors_remaining`, `clear_next_boss`, `win_run`) and AlphaDefect reward balance `(0.02, 0.05, 4.0, 0.0)` + `step_limit = -1.0`.
- **Save-backed Act 3 boss+elite PER (LIVE 2026-12-09, `70dd36e` / `7c9dad0`):** `--replay-fraction 0.10 --replay-save-backed --replay-min-act 3` (Boss 1 continues into Boss 2 on the same host state; also captures Act 3 elites/encounters with death or `≥ 35 HP` loss).

### D. Repository, Hygiene & Astra Max Review Follow-Ups
- **Astra Max review of `ad65cc2` + `70dd36e` (0 P0, 3 P1, 4 P2 — cleanups to schedule):**
  - **P1 #1:** Inherit saved `HORIZON` / `MINIBATCH` on `--continue` when `PUBLIC_HORIZON` / `PUBLIC_MINIBATCH` are unset (`pipeline_state.py:13`, `ppo_timed.py:657`).
  - **P1 #2:** Mask/drop host-fault transitions whose successor observation is unavailable instead of marking the preceding transition `done=True` (`ppo_actor.py:499`).
  - **P1 #3:** Fix `cli.py --evaluate` 12-actor duplicate-seed receipts (`cli.py:133`; frozen `evaluate.py` unaffected).
  - **P2s:** Check `logits` stride >= `max_choices` in `schema13_actor.c:15`; read `--protocol` before model import in `convert_s12_to_s13.py:11`; guard `gpu=None` RNG state on CPU→GPU resume (`ppo_timed.py:412`); align `pimc_v2.py` transition reward scale with AlphaDefect `(0.02, 0.05, 4.0, 0.0)`.
- **C# host rule parity (Astra Max audit, Paket 2 complete).** The Release host covers treasure reward order, Slippery Bridge, Lasting Candy, Winged Boots, Miniature Tent, shop potion pricing, modified star costs, potion targeting and locks, and card selection and rest-site validation.
- **Remaining audit items implemented in parity4 staging.** Fake Merchant uses the native relic inventory and Foul Potion encounter. Driftwood exposes the native card reward reroll. Pael's Wing exposes the sacrifice and awards a relic every second sacrifice.

---

## 2. Already Tested & Ruled Out (Do Not Re-Explore Without New Evidence)

- **One-shot `preview_mix` jump (`0.03 → 1.0`) + doubling `macro_entropy` (`0.02 → 0.04`) (2026-12-08):** Caused immediate OOD policy collapse (`34.5 → 30.0` fl, `10792` EMA dropped to `30.83` fl / `0` wins). Solved permanently in Schema 13 by folding `preview_mix` into 47 independent 256-dim rows (`0.0` diff at `v0`) while keeping `macro_entropy = 0.02`.
- **AlphaDefect lower floor/act rewards combined with `-1.0` death and `0.0` `step_limit` (2026-12-08):** Made expected Act 2/3 return negative and triggered textbook macro-loop reward hacking (`86 %` macro decisions, `11.7 %` 3,000-step timeouts). Solved permanently by `Death = 0.0` (matching AlphaDefect) + `step_limit = -1.0` (`terminal=True`).
- **Synchronous prefix-restore optimization (`schema11-restore-trial`):** Only saved **+1.7 %** (`38.31 s → 37.65 s`); replaying 500–700 prefix commands in C# is the irreducible cost.
- **Async background worker / prefetch host for Encounter-PER (Astra Max analysis):** Ruled out on Helmer (`9800X3D` 8c/16t): CPU already runs **74 % mean / 98 % spikes**, 24 dotnet hosts use ~9.1 GiB RAM near the 12 GiB segment rotation limit, and adding 1–3 gen off-policy lag breaks `ppo_learner.py`'s strict 1-step behavior-parity contract for `< 5 %` net speed gain.
- **5 % Encounter-PER (`--replay-fraction 0.05`) at 300M+ decisions:** Cost **~14.5 %** wall-clock throughput (`1,850 → 1,581 dec/s`) for only **1.21 %** of decisions (single-combat only, no deckbuilding credit assignment). Disabled in favor of zero-overhead `seed_replay` (`0.10`, ~12–14 % of decisions).
