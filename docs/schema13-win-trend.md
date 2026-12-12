# Hur förändrades Silent efter v20058?

## Resultatet i huvudträningen

Vid v20570 fanns det stöd för en nedgång i hur ofta Silent vann nya spel i träningen. Under de senaste 256 generationerna vann den 859 av 11 663 spel. Under de föregående 256 vann den 1 000 av 10 985. Båda perioderna omfattar 6 291 456 träningsbeslut. Skillnaden blir −1,74 procentenheter. Den kan ses med flera fönsterbredder.

| Generationer per period | Första perioden | Andra perioden | Skillnad, procentenheter | 95 % intervall, block om 32 |
|---:|---:|---:|---:|---:|
| 256 | 9,10 % | 7,37 % | −1,74 | −2,85 till −0,60 |
| 512 | 9,38 % | 8,21 % | −1,17 | −2,15 till −0,09 |
| 1 024 | 9,47 % | 8,78 % | −0,69 | −1,29 till −0,09 |

Varje rad jämför två angränsande perioder. De senare perioderna slutar alla med uppdatering v20569. Storlekarna överlappar varandra och är valda efter att kurvan väckte uppmärksamhet. Intervallen beskriver variationen vid just dessa gränser. De tar ingen hänsyn till att gränserna valdes i efterhand eller till hur en oberoende träningskörning skulle utvecklas.

[Granskningen](evidence/decision-win-trend-v20570.json) bygger på uppdateringarna v17111–20569. Den räknar 148 888 unika nya spel från våning ett och utesluter 21 212 stridsövningar och 8 857 seed-repriser. Spelet hör till den generation där det avslutades. Spelets första och sista beslut kan ha tagits med olika vikter. Varje generation omfattar 24 576 beslut och 48 optimeringssteg, med gamma 1 och inlärningstakt 0,00005.

### Fortsatte nedgången efter v20570?

[Nästa 256 uppdateringar](evidence/decision-win-trend-v20826.json) låg helt utanför den första mätningen. Vinstandelen sjönk ytterligare 0,72 procentenheter. Med 32 generationer per block var intervallet −1,10 till −0,32 procentenheter. Bland de 9 932 nya spel som avslutades före bytet från sex till åtta aktörer vid v20787 var 655 vinster, 6,60 %. Tappet fanns därmed redan före bytet.

| Uppdateringar | Nya vinster / spel | Andel | Våningar per nytt spel | Beslut per nytt spel | Belöning per uppdatering |
|---|---:|---:|---:|---:|---:|
| v20058–20313 | 1 000 / 10 985 | 9,10 % | 35,13 | 530,6 | 83,61 |
| v20314–20569 | 859 / 11 663 | 7,37 % | 34,02 | 501,0 | 80,06 |
| v20570–20825 | 777 / 11 695 | 6,64 % | 33,36 | 496,1 | 77,30 |

Belöningen i sista kolumnen gäller hela träningsbatchen inklusive replay. Varje uppdatering har kontrollerats mot summan av sina fyra belöningskomponenter och stegtaksavdragen. Även det måttet gick alltså ned. Stegtaken i nya spel var åtta, två och fyra. Den genomsnittliga stridsentropin var 0,608, 0,632 och 0,633.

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

## Vilket test skiljer spelstyrka från träningskurvan?

Jag valde två äldre och två nyare råmodeller som tränades med samma regel för lägereldar. Inom varje par ligger vikterna 256 uppdateringar isär. Fröintervallen är separata för de två paren och ligger utanför den återkommande panelen för EMA.

| Tidigare vikter | Senare vikter | Index i TIME1129_EVAL |
|---|---|---|
| v20096 | v20352 | 91000–92023 |
| v20224 | v20480 | 92024–93047 |

Båda spelarna i ett par använder samma startfrö, spelmotor, kodning, sannolikhetsstyrda val och slumpserie per beslutsnummer. När spelarna väljer olika kan även kommande erbjudanden och strider skilja sig. Alla utfall ingår, även stegtak. Ett värdfel gör jämförelsen ogiltig. Inga sökråd används.

[Kontrollen av frysta modeller](../experiments/silent_online/public_ppo/frozen_win_audit.py) verifierar varje fil mot både den uppdatering som sparade den och den efterföljande utrullning som använde den. Vid en generations fördröjning innebär v20096 att uppdatering 20095 sparade filen och att den användes som beteendepolicy vid uppdatering 20097. Granskningen kontrollerar även att båda sidor använder samma motor, aktörskod och regler.

Det primära måttet är skillnaden i vinstandel, med lika vikt för paren. Ett par av spel på samma frö följs åt vid omdragning. I det sammanslagna intervallet bevaras även antalet frön per modellpar. Osäkerheten gäller nya spel med just dessa fyra modeller. Den omfattar inte variation mellan nya träningsförsök. För varje modell sparas utfallet i fröordning som siffrorna 0–5, där 0 betyder förlust i akt 1, 1 i akt 2, 2 före bossrummen i akt 3, 3 i första bossrummet, 4 i sista och 5 helvinst.

### När fick spelaren faktiskt göra ett drag?

I frysta spel loggas också den första spelbara turen mot varje boss. För index 91043 med v20096 avslutades tur 11 mot Aeonglass med 4 HP. När spelaren valde Test Subject på kartan gick spelet direkt till förlust på lokal våning 16 med 0 HP. Spelaren bar Royal Poison som kostar HP när en strid börjar. Omspel gav samma utfall efter 704 beslut. Det räknas som att ha nått sista bossrummet men ger ingen observation av en spelbar tur där.

I resultaten för `bosses` jämförs ingångs-HP och drycker endast om båda spelarna fått ett stridsbeslut på samma frö mot samma öppningsfiende. Dessa siffror beskriver ett urval av överlevare. Att ha samma fiende innebär inte samma hand, lek eller reliker.

### Samma spelare efter motorbytet

Med v19903, EMA och bindande uppgradering gav fast14 och fast17 samma slutposter i 192 av 192 spel. Vinst, stegantal, våning och alla registrerade handlingsantal stämde. För frö 72 ändrades summan av den högsta sannolikheten vid beslut utanför strid från 72,284307 till 72,282794. Även några källfiler ändrades mellan körningarna. Resultatet visar samma spelutfall i denna panel. Det bevisar inte numerisk likhet för alla möjliga tillstånd.

### Vilken roll har kortbelöningar?

[draft_shift.py](../experiments/silent_online/public_ppo/draft_shift.py) låter varje modell se de identiska kortbelöningarna som sparades från nio EMA-utvärderingar. I arkiven görs ett urval av menyer per akt, vilket ger andra vikter än i en hel spelomgång. När samma index i utvärderingspanelen återkommer i flera arkiv följs de menyerna åt i osäkerhetsberäkningen.

[draft_trial.py](../experiments/silent_online/public_ppo/draft_trial.py) jämför EMA v20630 med samma spelare där bara `card_reward` poängsätts med EMA v19903. Båda använder samma publika indata, ordning på alternativen och antal slumpdragningar per beslut. V20630 styr hela striden, kartan, butiken, uppgraderingarna och övriga beslut. Ett ändrat kortval kan påverka hela resten av spelet. De 192 fröna användes också när vi upptäckte skillnaden, vilket gör detta till en första kontroll av hypotesen.

### Vad ändrades i kortvalen?

Av 774 sparade belöningar hade 80 olika förstahandsval med de två EMA-modellerna. Den genomsnittliga sannolikheten att avstå steg med 8,22 procentenheter. Om vi behåller en enda kopia av varje identisk kodad meny blir ökningen 8,13 procentenheter på 769 menyer. De 176 fröna ger ett uppskattat 95-procentsintervall på +6,86 till +9,66 procentenheter när alla observationer på samma frö följs åt vid omdragningen. Vid omkörning av de 86 egna menyerna per EMA stämde den högsta sannolikheten exakt med arkivet i alla 172 fallen.

| Samma erbjudanden till båda | Menyer | EMA v19903 avstår | EMA v20630 avstår |
|---|---:|---:|---:|
| Akt 1 | 261 | 23,0 % | 32,9 % |
| Akt 2 | 261 | 36,5 % | 42,4 % |
| Akt 3 | 252 | 38,7 % | 47,6 % |
| Totalt | 774 | 32,7 % | 40,9 % |

I [den fullständiga jämförelsen](evidence/decision-draft-shift-v20630.json) har Piercing Wail störst nedgång bland kort som fanns i minst 20 menyer. När båda modellerna såg samma 63 erbjudanden föll den genomsnittliga sannolikheten att välja kortet från 20,6 till 3,5 %. I de två ordinarie EMA-utvärderingarna valdes kortet vid 43 av 209 respektive 8 av 220 erbjudanden. Vid första bossen i akt 3 hade de överlevande spelarna i snitt 29,8 respektive 27,8 kort i leken. Både vilka spel som överlevt och vilka erbjudanden de fått kan skilja sig där.

De två råmodellparen uppvisar olika rörelser på samma menyer. Mellan v20096 och v20352 sjönk sannolikheten att avstå med 1,80 procentenheter. Mellan v20224 och v20480 steg den med 9,17. Därför räcker det inte att peka på den senare modellens mindre lekar för att förklara hela svackan.

### Vad hände när bara kortvalen byttes?

[De 192 parade spelen](evidence/decision-matched-ema-v20630.json) ger ett direkt test av att byta ut policyn för kortbelöningar. Kontrollens frön, våningar, beslut, akter och utfall stämde mot den ordinarie EMA-utvärderingen för samtliga spel. I ett separat kontrollprov med samma vikter på båda sidor stämde också samtliga registrerade fält i fyra spel, inklusive 49 kortmenyer.

| Spelare | Klara akt 1 | Klara akt 2 | Nå boss 1 | Nå boss 2 | Vinster |
|---|---:|---:|---:|---:|---:|
| EMA v19903 | 145 | 88 | 74 | 51 | 23 |
| EMA v20630 | 140 | 86 | 62 | 38 | 15 |
| EMA v20630 med kortval från v19903 | 140 | 89 | 58 | 36 | 16 |

Alla tre använder bindande uppgradering. V19903 vann ursprungligen 19 spel med den äldre menyn. När samma regel används som i v20630 blir skillnaden 23 mot 15, med 14 förlorade och 6 nya vinster för den nyare modellen. Det parade intervallet för ändringen är −8,85 till +0,52 procentenheter. Av de 42 spel där båda modellerna faktiskt fick agera mot samma första boss i akt 3 hade de i genomsnitt 70,2 respektive 70,7 HP vid första stridsvalet. De klarade bossen 32 respektive 29 gånger.

När vi enbart bytte kortval sjönk antalet avstådda belöningar från 1 024 av 2 576 till 788 av 2 575. Sex förluster vändes till vinster och fem vinster till förluster. Netto blev det +0,52 procentenheter, med ett parat 95-procentsintervall på −2,60 till +4,17. Testet visar en tydlig ändring i hur ofta kort tas. Det är för litet för att avgöra om den äldre kortpolicyn skulle höja vinstandelen med några procentenheter.

## Reproduktion

[win_trend.py](../experiments/silent_online/public_ppo/win_trend.py) kontrollerar att alla uppdateringar och avslut stämmer överens, skiljer nya spel från repriser och sparar kontrollsummor för de loggprefix som lästs. Den beräknar percentilintervall med 20 000 omdragningar av hela block om 16 respektive 32 generationer, oberoende inom varje period. Antalet spel i de valda blocken används som nämnare vid varje omdragning.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20570.json" --stop 20570 --dashboard "$lab/screen.json"
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20826.json" --start 19926 --stop 20826 --widths 256
py -3.14 -B -m pytest "$p/test_win_trend.py" -q
```

Utelämna `--dashboard` om ögonblicksbilden saknas. Själva periodjämförelsen kräver bara loggarna och samma generationsgräns.

### Upprepa modelljämförelsen på CPU

Kör fallen i en separat PowerShell-process. Låt det schemalagda EMA-jobbet och andra helfartsmätningar ha datorn för sig själva. Modellfilerna kopierades till en privat katalog innan gallringen. Utvärderaren använder samma frysta kopia av aktörskoden i alla fallen. Katalogen `matched-v20570-src` innehåller en kontrollsumma för varje fil i `frozen-manifest.json`. Skripten för själva analysen finns i repot. Exemplen läser de befintliga privata resultaten om de redan finns.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$src = 'artifacts/schema13-pilots/matched-v20570-src'
$rt = 'artifacts/public-ppo-schema13-v114-fast17'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_ACTOR_LANES = '2'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path $rt).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:PYTHONPATH = (Resolve-Path $src).Path
$env:DOTNET_TieredCompilation = '0'
foreach ($name in 'draft_shift.py','draft_trial.py') {
    if (-not (Test-Path "$lab/$name")) {
        Copy-Item -LiteralPath "$p/$name" -Destination "$lab/$name"
    }
}
py -3.14 -B "$lab/draft_shift.py" "$lab/recheck-draft.json" "$lab/checkpoints"
py -3.14 -B "$lab/draft_trial.py" "$lab/draft-20630" "$lab/checkpoints/v20630.npz" "$lab/checkpoints/v19903.npz" --runtime $rt --dll $dll
```

[decision_panel.py](../experiments/silent_online/public_ppo/decision_panel.py) kör kontrollen av motorbytet på index 0–191 och råvikterna på delgrupper om 128. Följande exempel återskapar kontrollen och ett delprov. Hela körningen växlade ordningen på äldre och senare vikter mellan delgrupperna. I varje modellpar höjs startindex med 128 mellan delgrupperna, totalt åtta per modell. På maskinen fanns även en lokal spärr som vid en begärd paus i huvudträningen lät det pågående blocket gå klart och sedan avslutade provet. Den ändrade inga spelbeslut.

```powershell
py -3.14 -B "$src/decision_panel.py" "$lab/motor-v19903" "$lab/checkpoints/v19903.npz" --runtime $rt --dll $dll --weights ema --first 0 --seeds 192 --block 8 --modes sample
py -3.14 -B "$src/decision_panel.py" "$lab/pair-20096-91000" "$lab/checkpoints/v20096.npz" --runtime $rt --dll $dll --weights raw --first 91000 --seeds 128 --block 16 --modes sample
py -3.14 -B "$p/frozen_win_audit.py" "$lab/recheck-matched.json" "$lab"
```

Granskningen behöver även de ursprungliga 192 resultaten med v19903 och bindande uppgradering i `artifacts/schema13-pilots/migration-19926/smith`. Med `--per-pair 0` granskas endast motorkontrollen och de två EMA-jämförelserna.
