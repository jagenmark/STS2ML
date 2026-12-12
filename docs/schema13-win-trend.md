# Hur förändrades Silent från v20058 till v20570?

## Resultatet i huvudträningen

Vid v20570 fanns det stöd för en nedgång i hur ofta Silent vann nya spel i träningen. Under de senaste 256 generationerna vann den 859 av 11 663 spel. Under de föregående 256 vann den 1 000 av 10 985. Båda perioderna omfattar 6 291 456 träningsbeslut. Skillnaden blir −1,74 procentenheter. Den kan ses med flera fönsterbredder.

| Generationer per period | Första perioden | Andra perioden | Skillnad, procentenheter | 95 % intervall, block om 32 |
|---:|---:|---:|---:|---:|
| 256 | 9,10 % | 7,37 % | −1,74 | −2,85 till −0,60 |
| 512 | 9,38 % | 8,21 % | −1,17 | −2,15 till −0,09 |
| 1 024 | 9,47 % | 8,78 % | −0,69 | −1,29 till −0,09 |

Varje rad jämför två angränsande perioder. De senare perioderna slutar alla med uppdatering v20569. Storlekarna överlappar varandra och är valda efter att kurvan väckte uppmärksamhet. Intervallen beskriver variationen vid just dessa gränser. De tar ingen hänsyn till att gränserna valdes i efterhand eller till hur en oberoende träningskörning skulle utvecklas.

[Granskningen](evidence/decision-win-trend-v20570.json) bygger på uppdateringarna v17111–20569. Den räknar 148 888 unika nya spel från våning ett och utesluter 21 212 stridsövningar och 8 857 seed-repriser. Spelet hör till den generation där det avslutades. Spelets första och sista beslut kan ha tagits med olika vikter. Varje generation omfattar 24 576 beslut och 48 optimeringssteg, med gamma 1 och inlärningstakt 0,00005.

### Stämmer dashboarden?

Alla 181 jämförbara punkter i ögonblicksbilden stämde med råloggarna. Dashboarden räknar de senaste 500 nya spelen med terminalt utfall, varav 42 var vinster vid v20570. Ett spel som når 3 000 beslut utan att bli klart ingår som en förlust i tabellen ovan. Sådana spel minskade från åtta till två i 256-fönstret. Om de tas bort blir skillnaden fortfarande −1,74 procentenheter. Samma sak gäller när vi håller fördelningen av startkartor konstant.

| Startkarta | v20058–20313 | v20314–20569 |
|---|---:|---:|
| Overgrowth | 514 / 5 423 | 441 / 5 844 |
| Underdocks | 486 / 5 562 | 418 / 5 819 |

### Var försvann vinsterna?

För varje steg jämförs andelen som klarar det bland dem som kom dit. De två sista trösklarna för bossrummen baseras på lokal våning 15 och 16 i akt 3, precis som i dashboarden. En spelare som dör vid ingången till rummet kan ha nått våningen utan att ha fått något stridsbeslut.

| Steg | Förra 256 | Senaste 256 | Bidrag till ändrad vinstandel, procentenheter |
|---|---:|---:|---:|
| Klara akt 1 | 8 468 / 10 985 | 8 813 / 11 663 | −0,16 |
| Klara akt 2 | 5 687 / 8 468 | 5 645 / 8 813 | −0,39 |
| Nå första bossen i akt 3 | 4 568 / 5 687 | 4 295 / 5 645 | −0,44 |
| Nå andra bossen | 2 861 / 4 568 | 2 574 / 4 295 | −0,36 |
| Vinna därifrån | 1 000 / 2 861 | 859 / 2 574 | −0,38 |

Produkten av de fem andelarna är vinstandelen. Bidraget är den genomsnittliga ändringen när ett steg i taget byts från föregående period till den senaste, över samtliga 120 ordningsföljder. Fördelningen är beskrivande. En sämre lek i akt 1 kan ge utslag först i akt 3. I de två 512-fönstren står sista steget för −1,13 procentenheter, medan en större del av skillnaden i 1 024-fönstren uppstår före bossrummen. Vilket steg som ser viktigast ut beror alltså på jämförelseperioden.

För 256-fönstren gick andelen nya träningsbeslut från 92,62 till 92,87 %. Inga återställningar av stridsövningar misslyckades. Stridspolicyns genomsnittliga entropi steg från 0,608 till 0,632. Den ungefärliga KL-divergensen sjönk från 0,00343 till 0,00286 på uppdateringarna med extra diagnostik. Den högsta gradientnormen var 100,6 vid v20170, före [klippning till 0,5](../experiments/silent_online/public_ppo/ppo_learner.py). Ett sådant värde visar inte hur stort steget i vikterna blev.

## Reproduktion

[win_trend.py](../experiments/silent_online/public_ppo/win_trend.py) kontrollerar att alla uppdateringar och avslut stämmer överens, skiljer nya spel från repriser och sparar kontrollsummor för de loggprefix som lästs. Den beräknar percentilintervall med 20 000 omdragningar av hela block om 16 respektive 32 generationer, oberoende inom varje period. Antalet spel i de valda blocken används som nämnare vid varje omdragning.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20570.json" --stop 20570 --dashboard "$lab/screen.json"
py -3.14 -B -m pytest "$p/test_win_trend.py" -q
```

Utelämna `--dashboard` om ögonblicksbilden saknas. Själva periodjämförelsen kräver bara loggarna och samma generationsgräns.
