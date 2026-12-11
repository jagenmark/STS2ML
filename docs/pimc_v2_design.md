# PIMC v2 — Arkitektur- & Implementationsspec (Astra Max, 2026-12-08)

Den körbara offlinepiloten för Schema 13 använder den utvärderade Act 3-budgeten och tränar enbart stridspolicyn. [Körinstruktioner och målformat](pimc_expert_iteration.md)

## Aktuell CPU-körning i Schema 13

I `pimc_v2.py` tar varje ledig simulator nästa kandidat och värld direkt. Resultaten återförs i ursprunglig ordning. Mellansteg med ett enda lagligt stridsval hoppar över inferens. Löv värderas fortfarande. Använd `--no-stream-lanes` för att isolera skillnaden mellan köerna.

Sökningen använder gamma 1,0 för den aktuella huvudmodellen och 0,995 för Schema 11–12 och huvudmodellens checkpoints före v11801. Ange `--gamma 0.995` för äldre kopior av Schema 13 utanför huvudkatalogen. Det gäller även `pimc_fight_probe.py` och `pimc_expert.py init`.

Standardutvärderingen samplar från policyn. Med `--greedy` väljer båda armarna högsta logit utanför sökningen. Kontrollera `step_limit` i resultaten eftersom deterministiska val kan fastna. `--switch-se 1` drar av ett standardfel från medelvinsten över parade världar med samma horisont innan draget får bytas. Det är en experimentell tumregel. Standardvärdet 0 behåller det fasta byteskravet. Ett påbörjat stridsprov behöver samma budget vid återstart. Äldre prov utan sparad budget lämnas i sin egen katalog.

Följande korta CPU-test använder en fryst kopia av vikterna. Välj ett nytt filnamn per försök och jämför samma seeds.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/pimc_v2.py --checkpoint $checkpoint --output $output --seeds 6 --workers 1 --lanes 2 --greedy --acts 1 3 --rooms Elite Boss --boss-per-round --max-roots-per-seed 4 --reserve-act3-bosses 1
```

## Ursprunglig specifikation för Schema 12

> **Status:** Godkänd designspec för framtida CPU-implementation (Fas 1 MVP → Fas 2 ExIt) ovanpå `parity4` och Schema 12 (`schema12_actor.dll`).

## 1. Sökning och lövvärde
- **Läge 1 — Deterministisk in-turn beam:** Expandera lagliga instans- och målbundna handlingar på klonen. En kant är deterministisk först när även reliker, powers, fiendereaktioner och dödseffekter är godkända. Drag, slumpmål, kortgenerering och turövergång bildar gräns (då går rotkandidaterna till Läge 2).
- **Transposition table (TT):** Nycklas på `(root, remaining_depth, canonical_rule_bytes)` med byte-likhet vid hashträff. Måste uttryckligen täcka ordningsberoende räknare (`Pen Nib`, `Kunai`, `Shuriken`, `Ornamental Fan`, `After Image`, `Burst`, `Finisher`, `Phantom Blades`, `Choke`, m.fl.). **Dela motorövergång separat från nätvärde** eftersom Schema 11/12 kodar senaste 16 kommandona.
- **Läge 2 — Sequential Halving:** Samma nya världsfrön per omgång för alla kvarvarande rotkandidater; kasta nedre halvan efter medelretur. Fryst greedy-policy efter rotaktionen på publik observation. Horisont: 2–3 rundövergångar, första makrobeslut eller terminal. Retur: `G = Σ γᵗ rₜ + γᵈ V(löv)` (`γ = 0.995`, terminal bootstrap `0`), med `Episode.observe` + `REWARD_WEIGHTS` och Schema 12:s 59-bins HL-Gauss `E[V]` (combat-huvud i strid, macro-huvud vid makrolöv).

## 2. Adaptiv trigger och budget
- Trigger: `combat_play`, `>= 2` lagliga handlingar, Act 2–3: **Boss när `p1 < 0.90`**, **Elite när `p1 − p2 < 0.25`** (övriga beslut: `0 ms` passthrough).
- **192-seed parad eval (4 CPU-arbetare, mål ≤ 15 min):** 1 rot/strid, max 3/seed; beam `4×4` (nodtak 24); Sequential Halving `4×2 + 2×4 = 16` rollouter; horisont 2 rundor / 48 beslut.
- **Offline ExIt (10 000 unika rötter först):** max 1 rot/runda stratifierat per akt/rum; beam `8×8` (nodtak 96); Sequential Halving `8×4 + 4×8 + 2×16 = 96` rollouter; horisont 3 rundor / 80 beslut.

## 3. Flaskhalsar & prestanda
1. **Batchning (första fartlyftet):** Ersätt seriell `(kandidat, värld)`-loop med delad kö över 4–6 simulatorlanes som skickar `1..dll.max_batch` (normalt `4`) rader i varje native AVX-512 C-DLL-anrop, enkeltrådad BLAS, 1 packat viktset per inferensarbetare.
2. **Profilstyrd Fas 2:** Mät separata p50/p95 för `load_save`, prefix, världssampling, motorsteg, JSON/IPC, featurekodning och DLL på `parity4`. Om restore dominerar → slå ihop `load_save → prefix → validering → värld` i ett host-anrop; om JSON dominerar → publik stridsdelta med verifierad byte-identitet.

## 4. Körbart 0-fusk-kontrakt
1. **Rot:** Verifiera publik observation, ordnade `(kind, args)` och minneskontext; sökfrö från `(experiment_salt, public_root_digest, world_index)`.
2. **Dragpåse:** Kanonisera faktiska kortinstanser efter full publik variant **före** Fisher–Yates och fortsätt från förbrukad shuffle-ström.
3. **Övrig slump:** Liten opt-in-sampler i evalklonen för `run`, `player`, `monster`, `encounter` och `Rng.Chaotic` (bevarar redan visad intent; nya framtida intents/kort/potions rullas fristående per värld).
4. **Acceptanstest:** Håll publik rot och sökfrö fasta, permutera verklig dold påse och byt verkliga framtida RNG-tillstånd → kräv identiska världstrajektorier, sökpoäng och rotval.

## 5. Expert Iteration (ExIt)-format (SQLite-shards per arbetare)
- `obs`: Schema 12 `board:bytes`, packade `choices` + offsets, `prior:f32[A]`, legal mask, ordnade `(kind, args)`.
- `pi_pimc`: `f32[A]` från 8 nya gemensamma världar på finalisterna via `softmax(log π₀ + Q / 0.15)` + separat `searched_mask`.
- `v_pimc`: `mean:f32`, `hl:f32[59]` (head=`combat`) från ytterligare 8 oberoende världar viktade med `pi_pimc`, blandade med `Net12.gauss_labels(G)` per retur.
- Destillera `KL(pi_pimc || π_student)` + cross-entropy mot `hl`, reservera hela 192-seed-panelen för eval utan sökning.

## 6. Byggordning för Sol High
- **Fas 1 (MVP):** Checkpointstyrd `configure_runtime`, trigger, batchad kö (`batch <= 4`), Sequential Halving, gemensam belöning, rotlokal bevisad TT-beam, och opt-in C#-världssampler i evalklonen + acceptanstest → kör 192-seed parad eval.
- **Fas 2 (Bredd & ExIt):** Utöka TT/samplerprofilerna, profilstyrd restore-/deltaoptimering, samla 10 000 ExIt-rötter → destillera i Schema 12 → mät ren policy utan sökning.

## Fas 1 – lokal kalibrering

```powershell
py -3.14 -B experiments/silent_online/public_ppo/pimc_v2.py --seeds 8 --workers 4 --priority below_normal --output artifacts/public-ppo-pimc-v2-staging/pimc-v2-calibration-8.json
```

Kommandot använder den isolerade Release-klonen och Schema 12-konverteringens EMA. Bygg vid behov CPU-aktorn i klonen med `build-schema10-actor.ps1 -Schema 12 -Target COOPERLAKE -Prepack -ReuseOpenBLAS -Output artifacts/public-ppo-pimc-v2-staging/schema12_actor.dll`. `--checkpoint` väljer observationsschema och arkitektur. `--actor-dll` väljer en kompatibel, separat CPU-DLL.

Beamprofilerna omfattar fasta grundkort för block och icke-dödlig skada när motorns aktiva hooks är granskade för dessa övergångar. Tabellen återanvänder motorresultat för utbytbara kortinstanser när resterande hand, regelstatus och följden av spelade varianter är lika. Nätet värderar varje faktisk kommandohistorik. Rötter med känd dragordning hoppas över tills samplern kan bevara den kunskapen.

Rapporten innehåller profiler för sökanropen och en 192-parsprognos från den uppmätta arbetartiden. Prognosen antar oförändrad genomsnittskostnad per par och samma antal arbetare.

Prefixkontrollen jämför spelobservationen och det samplade policyvalet till och med den första interventionen. PIMC-läget utelämnar Schema 12:s träningsmått för inkommande skada och slut-HP från evalprotokollet.
