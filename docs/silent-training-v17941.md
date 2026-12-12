# Hur mycket lär sig Silent av träningsbesluten?

Huvudmåttet är vinst på nya A10-seeds, med och utan sökning redovisade var för sig. För att skilja bättre inlärning från snabbare simulering behöver vi också följa vinster per miljon beslut och per timme från samma startvikter. Ett enda träningsförlopp kan inte identifiera vilken arkitektur som orsakat skillnaderna.

## Vad räknas i STS2ML?

[Mätfilen](evidence/silent-training-v17941.json) räknar varje publicerad generation en gång. Schema 11 slutade på 515 386 368 beslut, Schema 12 på 28 707 840. Schema 13 hade 246 669 312 egna beslut fram till v17941. Av dem kom 228 630 549 från nya spel, 15 324 701 från omspelade seeds och 2 714 062 från enskilda övningsstrider. Dessa summor beskriver den valda träningshistoriken. Övergivna grenar och alla äldre scheman ingår inte.

| EMA med sampling | Miljoner beslut i schemat | Miljoner med tidigare scheman 11–12 | Akt 1 klar | Akt 2 klar | Första bossen i akt 3 klar | Vinst |
|---|---:|---:|---:|---:|---:|---:|
| S11 v167700 | 515,2 | 515,2 | 163 | 81 | 15 | 1 |
| S12 v9119 | 28,0 | 543,4 | 160 | 89 | 15 | 2 |
| S13 v13674 | 168,0 | 712,1 | 148 | 96 | 42 | 12 |
| S13 v16265 | 205,5 | 749,6 | 152 | 110 | 48 | 18 |
| S13 v16916 | 221,5 | 765,6 | 146 | 93 | 45 | 16 |
| S13 v17304 | 231,0 | 775,1 | 156 | 100 | 53 | 22 |

Varje rad gäller 192 utvärderingsspel. I detta urval syns den största förändringen sent i spelet. Andelen spel som klarar första akten har inte ökat. Samma seedpanel har använts flera gånger och regler, motor, belöning och observationer har ändrats under perioden.

Mellan v17719 och v17941 registrerades 5 455 872 beslut. Av 9 770 avslutade nya spel vann modellen 853 (8,73 %), 76,11 % klarade akt 1, 52,75 % klarade akt 2 och tre nådde stegtaket. Isolerad replay stod för 63 755 beslut (1,17 %). Urvalssannolikheten vid episodstart är 12 %. En övningsstrid har ofta betydligt färre beslut än ett helt spel.

## Jämförelse med AlphaDefect

Jag sammanställde de [publicerade tränings- och utvärderingsloggarna](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/main/data) i fönster på ±12,5 miljoner beslut. Träningsresultat viktas med antal avslutade spel och utvärdering med antal testspel. Antalet beslut i hela spel uppskattas via kumulativa `run_steps`. Spel som korsar ett fönster kan flytta beslut mellan fönster.

| AlphaDefect Silent | Uppskattade beslut i hela spel | Träningsvinster | Löpande utvärdering | Testspel |
|---|---:|---:|---:|---:|
| 250 miljoner | 128,7 milj. | 0,58 % | 2,34 % | 4 992 |
| 400 miljoner | 205,6 milj. | 7,86 % | 13,91 % | 4 608 |
| 450 miljoner | 231,2 milj. | 10,76 % | 18,56 % | 4 224 |
| 775 miljoner | 397,2 milj. | 38,62 % | 51,35 % | 4 224 |
| 1 300 miljoner | 664,7 milj. | 53,46 % | 65,42 % | 3 840 |

Två perspektiv behövs. Räknar vi även tidigare scheman är avståndet stort. Räknar vi nya spel i enbart Schema 13 ligger STS2ML:s senaste träningsresultat mellan AlphaDefects fönster vid 400 och 450 miljoner. Det senare perspektivet utelämnar både STS2ML:s förträning och en stor del av AlphaDefects stridsträning. Ingen av jämförelserna bevisar samma inlärningseffektivitet.

AlphaDefect använder v0.111.0 för Silent medan våra körningar här använder v0.114.0. Deras löpande mätning av råvikter med greedy skiljer sig från vår äldre mätning av EMA med sampling. Slutresultatet 71,3 % med greedy gäller en vald EMA-checkpoint, 74,0 % med sökning. [Metod och resultat i originalartikeln](https://arxiv.org/pdf/2611.31076#page=9) och [författarnas resultat inklusive nya seeds](https://github.com/hmty-CHEN/AlphaDefect-Public#results).

## Vad som är värt att testa

1. **Separera policy och spelregel.** Kör sampling, greedy och båda blandningarna på samma seeds. Räkna död, stegtak och båda bossarna separat. Kontrollera menyloopar innan greedy används för modellval.
2. **Träna på verifierade skillnader mellan drag.** Jämför först med modellens förstaval och ny slump. Spela därefter striden till slut för att kontrollera modellens egen värdering. Testa lärsignalen med samma PPO-batcher och utvärdera sedan den sökfria spelaren på nya seeds.
3. **Välj ett separat försök för optimeraren.** Silent i AlphaDefect kombinerar Adam och Muon. En rättvis jämförelse börjar med samma nät, identisk data, mätning av verklig ändring i handlingsfördelningen samt kostnad per uppdatering. Jämför sedan träningsgrenar vid lika mycket data och lika mycket tid. Loggarnas KL och andel klippta sannolikhetskvoter mäts vid olika tillfällen.
4. **Jämför EMA i antal beslut.** [AlphaDefects uppdatering](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/main/game-v0.111.0/python/sts2rl/train.py#L1298-L1310) sker en gång per generation. STS2ML:s 48 Adam-steg ger en halveringstid på cirka 14,4 generationer vid 0,999. Längre utjämning kan minska uppdateringsbrus men också halka efter en policy som förbättras. En extra EMA behöver inga nya träningsspel. Kostnaden ligger i viktkopior, utvärderingsspel och extra arbete per uppdatering.

## Reproduktion

```powershell
py -3.14 -B scripts/silent_training_audit.py --download --out artifacts/silent-training-v17941.json
```

[Skriptet](../scripts/silent_training_audit.py) söker i de lokala träningskatalogerna, kontrollerar att alla generationer finns, verifierar de två publika filernas SHA-256 och avbryter om källdata har ändrats. Det gör inga ändringar i träningen.
