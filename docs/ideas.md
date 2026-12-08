# Future Ideas & Backlog (`STS2ML`)

> **Status: Backlog and experiment history.** For the active training setup and live flags, see [`AGENTS.md`](../AGENTS.md).

---

## 1. Candidate Tracks to Explore (with Triggers)

### A. Inference & Search (PIMC / Expert Iteration)
- **PIMC v2 designspec (2026-12-08, Astra Max):** Fullständig arkitektur- och implementationsspec sparad i [`docs/pimc_v2_design.md`](pimc_v2_design.md) (Fas 1 MVP: batchad native C-DLL `<= 4`, deterministisk TT-beam + Sequential Halving, 0-fusk världssampler + permutationstest; Fas 2: profilstyrd restore-/deltaoptimering + SQLite ExIt-shards med 59-bins HL-Gauss-blandning).
- **Save-backed PIMC roots (`parity4` klar):** `pimc_eval.py` uses `write_continue_save` and `load_save` (warm median **2.3–2.4 ms**, RAM leak fixed in `982ef76`). The `parity4` staging host performs seeded Fisher–Yates on the actual draw pile (`fd3bd42`).
- **Training with PIMC / Expert Iteration:** Run offline CPU PIMC v2 (Phase 2, ~4k–7k labeled elite/boss roots/hour on 6 workers) → distill `KL(pi_pimc || π)` + 59-bin HL-Gauss mixture back into Schema 12.

### B. Model Architecture & Representation
- **Schema 13 (DESIGN IN PROGRESS 2026-12-08, Astra Max spec → `docs/schema13_design.md`):**
  - Function-preserving **zero-init residual upgrade from Schema 12** (no training from scratch; preserves 100 % of the 700M-decision policy at `v0`), directly targeting the two architectural bottlenecks proven by Astra Max's audit on `v9119`:
    1. **Deck-conditioned candidate scoring (solving the `0.0045` TV deck-blindness):** Keeps the legacy `mean + 1 query` deck summary intact and adds a zero-init residual cross-attention / deck-token path so macro candidates (`card_reward`, `shop`, `smith`, `card_select`, `map_select`) can attend directly over individual deck cards (like AlphaDefect's entity-record transformer) rather than playing a static tier list.
    2. **Breaking `tanh` context saturation (`60.4 %` > `|0.99|`, 47/256 frozen dims):** Adds a zero-init residual skip path (with LayerNorm) bypassing the `tanh` bottleneck so gradients flow freely without changing `v0` outputs.
    3. **Clean warm-start discipline & P2 macro context:** Compact map/upcoming-elites/boss context for `card_reward`/`shop`/`rest_site`, fixing large-subset `0.015 × candidate_index` prior domination, and strict `O(1)` parameter scales (no `-1573` biases, no frozen `0.0` scalar gates).
- **Schema 12 + `parity4-staging` (LIVE 2026-12-08):**
  - Function-preserving **zero-init from S11** (`4×256×8`, `W_in` +12 columns: `current_x_bonus`, `is_curse`, `unplayable`, `skills`, `status_count`, `poison_lethal`, `second_boss_id`, etc.; `0` logit diff in NumPy and `3.24e-5` in `schema12_actor.dll` on 39 unedited `parity4` observations).
  - **HL-Gauss critic (`59` bins over `[-2, 14]`, `value_loss_coef ≈ 0.06104`)** with analytic warm-start from S11 (`< 1.2e-5` max diff).
  - **5 GPU-only auxiliary heads (~0 % CPU cost):** `end_of_combat_hp`, `incoming_damage_next_2` (`t+1, t+2`), `floors_remaining`, `clear_next_boss`, `win_run`.
  - **Combat effects & parity fixes:** `Test Subject` revive, `Decimillipede` Reattach (`lethal=0`), `Queen`+`Amalgam`, `Wither`/`Burn`, `HitCount`/`CalculatedHits` (`Dagger Spray`/`Finisher`/`Flechettes`/`Dismantle`), `Leg Sweep`/`Malaise`/`Wraith Form`/`Vital Spark`/`Enrage`/`Burst`+`After Image`/`Shadow Step`, `Knife Trap`, `Envenom`, `Thorns` multi-hit, `v0.114 public_odds`, `Retain` hand-cap, and `REROLL`/`SACRIFICE`.
- **Larger Transformer (`6×256×8` via zero-init of 2 extra residual layers):**
  - Expected throughput impact: ~`-20 %` to `-25 %` (`dec/s`), justified only if Schema 12 (`4×256×8` + HL-Gauss + 5 aux) clearly hits a capacity ceiling.
  - Can be zero-init expanded (`W_out = 0` on the 2 added layers) directly from a trained Schema 12 checkpoint with zero restart loss.
- **Layer looping (adaptive depth):** Ruled out on ~12 MB model size in 9800X3D's 96 MB L3 cache and incompatible with 4-lane AVX-512 batching; use PIMC v2 for adaptive compute instead.

### C. Critic, Replay & Schedule Tuning
- **Horizon `128 → 256` (`6 144` decisions/gen):** Optional late-stage polishing knob for Schema 12 (lower gradient variance + denser aux labels at 0 % CPU cost).
- **Act 3 seed replay and learning rate (2026-12-07 / 2026-12-08):**
  - Kept `--lr 0.000025` with `--seed-replay-min-act 3` through Act 3 breakthrough (`800–1000+` full A10 wins, `30.7 %` A3b, `9.4 %` A3b1); lowered `map_select` entropy to `0.02` (`044eb6d`).
- **Save-backed Act 3 boss PER (BUILT & REVIEWED, `5e45a4b` / `257627c` / `982ef76`, off by default):** Uses `write_continue_save` + `load_save` (warm median **2.3–2.4 ms**, `< 1 %` wall time). Ready on `parity4` if Act 3 bosses ever stall; can pair with fresh `shuffle_seed` (AlphaDefect-style Practice Episodes).

### D. Repository & Hygiene
- **C# host rule parity (Astra Max audit, Paket 2 complete).** The Release host covers treasure reward order, Slippery Bridge, Lasting Candy, Winged Boots, Miniature Tent, shop potion pricing, modified star costs, potion targeting and locks, and card selection and rest-site validation.
- **Remaining audit items implemented in parity4 staging.** Fake Merchant uses the native relic inventory and Foul Potion encounter. Driftwood exposes the native card reward reroll. Pael's Wing exposes the sacrifice and awards a relic every second sacrifice.

---

## 2. Already Tested & Ruled Out (Do Not Re-Explore Without New Evidence)

- **Synchronous prefix-restore optimization (`schema11-restore-trial`):** Only saved **+1.7 %** (`38.31 s → 37.65 s`); replaying 500–700 prefix commands in C# is the irreducible cost.
- **Async background worker / prefetch host for Encounter-PER (Astra Max analysis):** Ruled out on Helmer (`9800X3D` 8c/16t): CPU already runs **74 % mean / 98 % spikes**, 24 dotnet hosts use ~9.1 GiB RAM near the 12 GiB segment rotation limit, and adding 1–3 gen off-policy lag breaks `ppo_learner.py`'s strict 1-step behavior-parity contract for `< 5 %` net speed gain.
- **5 % Encounter-PER (`--replay-fraction 0.05`) at 300M+ decisions:** Cost **~14.5 %** wall-clock throughput (`1,850 → 1,581 dec/s`) for only **1.21 %** of decisions (single-combat only, no deckbuilding credit assignment). Disabled in favor of zero-overhead `seed_replay` (`0.10`, ~12–14 % of decisions).
