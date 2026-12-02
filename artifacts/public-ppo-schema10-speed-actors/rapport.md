# Sprint 3 på Helmer

Sprintpaketet gav **1 981 → 2 669 beslut/s inklusive checkpoint** över samtliga mätningar (+34,7 %). Aktörstiden sjönk från **1,562 till 1,158 s/gen**. Körningarna utan hostfel gav **2 242 → 2 669 beslut/s** och **1,382 → 1,158 s/gen**. Snabbaste efterkörningen nådde 2 721 beslut/s och 1,134 s/gen. Snittet ligger strax under 2 700 beslut/s och aktörstiden över målet på cirka 0,95 s/gen. [Mätdata och SHA-256](summary.json)

## Växlad mätning 12 × 2

A kör `d121a0b` och B kör hela aktörspaketet. Båda använder samma ombyggda v0.114.0-host, RX 9070 XT, FP32 och ett stegs överlapp. Varje körning startade från en verifierad kopia av v1755. Efter två uppvärmningsgenerationer följde tio varma generationer om 3 072 beslut inklusive checkpointen vid v1767. RAM och RSS är samplade toppar för processträdet. VRAM är learnerns topp enligt Torch-allokatorn. B=2-andelen räknas per inferensrad inklusive bootstrap. [Mätkod](benchmark.py)

| Körning | Varma beslut/s | Aktör s/gen | Learner s/gen | B=2 | Privat RAM / RSS, GiB | VRAM allokerad / reserverad, GiB | `host_error` varma / totalt |
|---|---:|---:|---:|---:|---:|---:|---:|
| [A5](A5/train/metrics-1755-9fa3e8b472314c24afa593d9cb30b16e.jsonl) | 2 196 | 1,411 | 0,924 | 0,0 % | 6,21 / 7,20 | 0,35 / 0,42 | 0 / 0 |
| [B6](B6/train/metrics-1755-2d842936360043878729a8148c6865d7.jsonl) | 2 658 | 1,163 | 0,942 | 20,2 % | 5,89 / 7,44 | 0,35 / 0,42 | 0 / 0 |
| [A6](A6/train/metrics-1755-4ad18716c626448486c793b166e9b2ea.jsonl) | 1 607 | 1,923 | 0,898 | 0,0 % | 6,21 / 7,17 | 0,34 / 0,40 | 1 / 1 |
| [B7](B7/train/metrics-1755-fe0ac9966d5d43e69eb01a0d9f37c9c8.jsonl) | 2 721 | 1,134 | 0,902 | 19,7 % | 5,96 / 7,52 | 0,36 / 0,43 | 0 / 0 |
| [A7](A7/train/metrics-1755-835a45c3a5e84203a04454423447137a.jsonl) | 2 290 | 1,353 | 0,928 | 0,0 % | 6,18 / 7,17 | 0,34 / 0,40 | 0 / 0 |
| [B8](B8/train/metrics-1755-94fb249104874ad695046ebb4554e126.jsonl) | 2 630 | 1,176 | 0,893 | 19,5 % | 5,89 / 7,45 | 0,35 / 0,42 | 0 / 0 |

Slutserien fick en stridstimeout i A6 vid generation 1764. Den ingår i genomströmningen. Med tre körningar per arm får en stridstimeout stort genomslag på samlad takt. Urvalet av felfria körningar visar normal variation och ger ingen uppskattning av felfrekvensen. Checkpointens fyra ursprungsfiler hade samma SHA-256 efter körningarna. [A6](A6/train/episodes-1755-4ad18716c626448486c793b166e9b2ea.jsonl)

## Aktörsprofil

Fyra varma generationer i en separat mätning per arm. Tiderna summeras över parallella lanes och normaliseras per lane och generation. C#-mätningen täcker samma host och ingår delvis i den uppmätta väntetiden på IPC. [Delprofil](profile-summary.json) · [Pythoninstrumentering](lane_profile.py) · [Hostinstrumentering](instrument_host.py)

| Fas, ms per lane och generation | A | B |
|---|---:|---:|
| NumPy-inferens | 363,1 | — |
| C-inferens | — | 94,3 |
| Anrop och resultathantering runt DLL:en | — | 5,3 |
| Pythonkodning totalt | 288,3 | 211,4 |
| C# spelsteg | 164,9 | 156,2 |
| C# observationsbygge | 79,9 | 75,9 |
| C# serialisering och skrivning | 90,5 | 71,0 |

B körde DLL:en i obligatoriskt läge med statiskt länkad, enkeltrådad OpenBLAS 0.3.29. Modellen arbetar på packade rader direkt och återanvänder scratch och postembeddingar per aktör och viktgeneration. B=2 används när båda lanes står i kön. En ensam färdig lane skickas direkt som B=1. En ren ombyggnad gav samma DLL-hash. NumPy-fallback gav bitidentiska resultat med den ordinarie NumPy-vägen i B=1 och B=2. [Byggskript](../../experiments/silent_online/public_ppo/build-schema10-actor.ps1) · [Ombyggnadens SHA-256](dll-rebuild.json) · [Fallback](fallback-parity.json)

## Avbrott, paritet och tester

- `remove_card → skip_select` återgår till en butik med oförändrad kortlek, guld och tillgänglig kortborttagning. Ett nytt försök tar bort rätt antal kort och drar rätt belopp. `SMITH → skip_select` lämnar kortleken och lägereldens val intakta. Ett nytt försök uppgraderar exakt ett kort och går sedan till kartan. [Regressionstester](../../experiments/silent_online/public_ppo/patch-v0114/test_skip_select.py) · [Äldre host](host-old-regression.log) · [Ombyggd host](host-tests.log)
- Sparade observationer matchade byte för byte för bräde, kandidater, kandidatordning, referenser och prior, med samma fulla SHA-256. Den fasta återspelningen från v1755 matchade 3 072 beslut, inklusive handlingar, kommandon, cuts och slutliga RNG-tillstånd. Största absolutfel i bootstrap var 2,47 × 10⁻⁶. [Encoderhashar](encoder-after.json) · [Återspelning](replay-parity.json)
- Största absolutfel mot ROCm PyTorch FP32 med TF32 av var 9,54 × 10⁻⁶ för giltiga logits, logp och båda värdehuvudena i B=1 och blandad B=2. Masken matchade exakt. [Numerisk paritet](numeric-parity.json) · [Verifieringskod](parity.py)
- 18 schema 10-tester, 18 pipelinetester, fem hosttester, 159 repotester, 24 riktade motorfall och fyra native-sviter passerade. [Teststatus](test-status.json) · [Pipeline](pipeline-tests.log) · [Motor v0.114.0](live-engine-v114.json) · [Motor v0.111.0](live-engine-v111.json)
