# STS2ML project status

**Schema 16 main · 2 January 2027**

Schema 16 live training runs directly from the Git repository via [scripts/s16_supervisor.py](scripts/s16_supervisor.py) (`experiments/silent_online/public_ppo/s16_live/`) with a single lightweight external watchdog ([scripts/s16_watchdog.py](scripts/s16_watchdog.py)). The previous multi-layer `%TEMP%` lease/relay/cycle/guard/backup stack is retired. Schema 15 remains stopped (`artifacts/public-ppo-schema15-v114-main/STOP`).

## Active training settings

- **Recovery:** The independent watchdog targets Codex (Astra). Check the live root's `watchdog_health.json` for the active PID, destination and last observed progress. The handoff at v11833 used a queued T3 delivery test without restarting training.
- **Evaluation:** The [current native qualification](experiments/silent_online/public_ppo/s16_live/parity-346c704e.json) covers execution `346c704e` using v11840 and 528 distinct public decisions from the first Block 1 seed, 20 passes at width 8. This was a CPU parity check, excluded from game totals. The previous qualification remains with the v11776 runtime.

- **Model & schedule:** Schema 16 (`4 × 256 × 768`, BF16 native actor + ROCm learner), 98,304 rows/update (6 practice lanes, 18 fresh lanes), 8,192 effective rows, 512 micro rows, 2 epochs, 24 optimizer steps/update, Adam & NorMuon LR `0.000125`, macro λ `0.98`, combat λ `0.95`, Gap10 (`gap-v10`), passive collector disabled.
- **Public win head (from v11393):** Macro entropy bonus `0.025`, combat entropy `0.01`, trainable public win head with binary cross-entropy weight `0.25` (gradients into actor, fresh resolved decisions only). Saved atomically alongside every signed checkpoint (`win-v<N>.pt` + `win-v<N>.json`).
- **Milestones:** Standard 192-seed × 3-arm Block 1 evaluation + Karta route export runs automatically on CPU at each 512-update milestone (`v11776`, `v12288`, ...) and updates `STS2ML-s16-live-main/notes-index.json` for `STS2Notes` (`http://127.0.0.1:8845/sts2notes`). Latest published standard evaluation is `v11264`.

## Pending approved items

- **Gap11 activation (approved, pending):** Activate after the `v11776` evaluation (and optional observer off/on check if still desired), using the 126 verified fights from `artifacts/gap11-v10240/README.md` (excluding 8 incomplete replays and 8 post-fight HP adjustments).
- **Observer comparison (pending):** Target the first safe window after the `v11776` evaluation (keeping Gap10 fixed on both sides) if still requested.

## Historical notes

- Schema 15 scratch training (`SCRATCH-01` through `SCRATCH-05`, v0 → v8704) is stopped and preserved as the immutable Schema 16 origin. See [docs/experiments/README.md](docs/experiments/README.md), [docs/roadmap.md](docs/roadmap.md), and [docs/windows-workstation.md](docs/windows-workstation.md).
- Separate non-main work: [KICK-02 comparison](docs/evidence/kick02/README.md) (`artifacts/helmer-kick02-256-512-20261223/status.json`, `artifacts/helmer-kick02-eval512-20261223/status.json`).
