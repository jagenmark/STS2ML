# KICK-02 · Entropy ablation after v128

## Protocol

Use the full [KICK-01](../kick01/README.md) v128 checkpoint, SHA-256 `3827e87766be58b53496d9548198e462a9923cdff461f367d9cf8231aa1900c5`. Keep the parent intact. Set combat and macro entropy bonuses to zero from v129. Preserve entropy diagnostics, T=0.5 sampling and PPO, optimizer, controller, EMA, curriculum, RNG, stream prefixes, bank, teacher and all other training settings. The parent completed 126 policy updates and two critic warmups. Update 127 at v129 has β = 0.30/127. Update 128 at v130 has β = 0. No inference or labels from v130.

The isolated branch uses `artifacts/s15-kick01-noent/online`. Retain the full restart set, raw and EMA at v128, v130, v192 and v256, the original v0 panel and lock, training journals, evaluation games and receipts. Budget about 2.2 GiB including host logs. Preserve the existing memory, disk and retry guards. The branch stops at v256 regardless of results. No other GPU run overlaps it. Use the CPU environment from the project root for the supervisor and offline report.

```powershell
.venv/cpu/Scripts/python.exe scripts/schema15_kick_watch.py --no-entropy
.venv/cpu/Scripts/python.exe scripts/schema15_kick_report.py
```

## Measurements

- Compare raw and EMA on the same 192 Block 1 seeds at the fork and both v256 endpoints. The final panel stays sealed. Count actual elite encounters, runs encountering at least one elite, smiths per rest decision, card skips per reward decision and wins per Act 3 entry.
- Group fresh training completions by completed update, v129–256 with two equal halves and a final 32-update window. Exclude practice and seed replay. Return is the undiscounted sum of actual environment rewards. Reconstruct from terminal progress for the parent and for episodes crossing the resume boundary. The fresh reset pays zero on floor one. Each subsequent floor pays 0.02, act advances pay 0.10 and 0.50, the first final boss pays 1.50, victory pays 4 and a step limit costs 1. Verify reconstruction against all complete reward traces in the branch.
- Measure natural-log entropy and forward KL on the identical multi-choice v0 panel at T=0.5. Keep online raw observations and CPU replay for raw and EMA separate. Cumulative KL sums the final full-menu update-start to update-end KL for each of the 128 updates on its own sampled choice panel, weighted by domain choice counts within each update. Also report behavior-reference and sampled approximate sums. Endpoint KL from v128 or v0 on a single fixed panel is a separate measurement.
- The supervisor writes `comparison.json` in the branch root. Confidence intervals use seed pairing. Training episodes come from evolving policies and can span updates. The experiment has one training continuation per condition.

## Launch verification

Native parity passed on 10,000 rows with zero mask errors. CPU restore verified the raw, EMA, optimizer and controller hashes, all 24 streams and bank generation 128. At v129 the teacher covered 58,930 combat and 7,052 macro choices with no failures. The same 111 fresh episodes produced 38 wins in both arms. Entropy probe gradients were zero in both domains. The v130 publication recorded zero bonuses and no teacher labels.
