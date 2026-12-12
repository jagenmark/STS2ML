# När stegtaket ligger i en strid

Efter [ändringen av lägereldarna](schema13-campfire.md) registrerade vi sju avslut vid 3 000 beslut på 196 uppdateringar. Alla sju inträffade under elitstrider i akt 3. I **ett separat, äldre spel** kunde vi spela om läget där Silent förlorade sin sista attack. Samma spelare, v20122, klarade striden på sex beslut med Neutralize först och nådde stegtaket efter 2 374 beslut med turavslut först.

Vi har varken ändrat stegtaket, belöningen eller vilka drag modellen får göra i strid. PIMC-försöken nedan kördes separat på CPU.

## Vad vi såg i huvudträningen

[Loggarna från v20122 till och med v20317](evidence/decision-training-v20122-v20318.json) omfattar 4 816 896 beslut. Sex av 8 536 avslutade nya spel från våning ett nådde taket, cirka 0,07 %. Den sjunde händelsen var en seed-replay som redovisas separat. Ingen var i en uppgraderingsmeny.

| Version | Våning | Källa | Upprepad följd sist i spelet | Antal varv |
|---|---:|---|---|---:|
| v20163 | 43 | Nytt spel | Spela kort, avsluta tur | 770 |
| v20168 | 45 | Seed-replay | Ingen kort följd identifierad | – |
| v20170 | 42 | Nytt spel | Ingen kort följd identifierad | – |
| v20197 | 46 | Nytt spel | Avsluta tur, spela kort | 389 |
| v20209 | 43 | Nytt spel | Spela kort | 1 357 |
| v20275 | 40 | Nytt spel | Ingen kort följd identifierad | – |
| v20309 | 42 | Nytt spel | Avsluta tur, spela kort | 552 |

Kontrollen jämför hela kommandot med argument under minst tre varv med en period på högst åtta kommandon. Samma handindex kan syfta på olika kort. Kommandona säger heller inget säkert om hur mycket skada spelaren gör. Vi vet varken fiende eller kortnamn i dessa sju fall.

De fyra följderna omfattar 4 779 kommandon. Som storleksjämförelse motsvarar till och med samtliga 21 000 beslut i de sju spelen 0,44 % av periodens träningsvolym. Spel räknas vid avslut och kan ha börjat tidigare. Siffran säger därför lite om möjlig tidsvinst. Från första utskick till sista avslutade uppdatering gav perioden 3 030 beslut/s, varav 2 567 i strid. Även replay ingår. Uppstart och föregående motorbyte ligger utanför intervallet.

[Äldre slutposter](evidence/decision-stall-receipts.json) ger ett spår. I 3 207 uppdateringar från v17111 till och med v20317 nåddes gränsen i 167 nya spel, 15 seed-replay och tre isolerade övningsstrider. De tre sistnämnda hade samma fiendegrupp, Flail Knight, Magi Knight och Spectral Knight. Urvalet av övningsstrider är snedfördelat mot svåra lägen. Vi kan inte härleda de sju senare fiendegrupperna ur de tre övningarna.

## En sparad strid mot riddarna

Ett nytt spel med seed `TIME1129_TRAIN_0649126` nådde taket på våning 40 i v18885. Från v18884 fanns två sparade lägen med samma kartsparning, reliker och inledande kartval. [Återspelningen](../experiments/silent_online/public_ppo/check_combat_stall.py) läste in sparningen i träningsmotorn och spelade 555 registrerade kommandon, varav 418 kortspel, ett kortval och 136 turavslut. Varje kommando måste motsvara exakt en tillåten handling, inklusive mål. Vid båda ändpunkterna stämde digest för spelbräde, val och modellminne samt den kodade indata som policyn använder. Sparfilen användes bara av den privata motorn.

1. Vid inträdet hade spelaren fattat 574 beslut. Flail Knight hade 108 HP, Spectral Knight 97 och Magi Knight 89.
2. Stridens 53:e beslut kom på tur 11, efter 626 beslut i spelet. Silent hade 45 HP och 205 block. Spectral Knight hade 16 HP. De tre valen var Neutralize+ mot den sista fienden, Mazaleth’s Gift och Avsluta turen.
3. Neutralize+ kostade noll energi, gjorde åtta skada och hade Ethereal. I den sparade följden avslutade modellen turen. Antalet förbrukade kort gick från 25 till 26. Kvar fanns Blur, Deflect och Dodge and Roll.
4. Nästa sparning var på tur 137, efter totalt 1 129 beslut. Silent hade 45 HP och 3 633 block. Spectral Knight hade fortfarande 16 HP. Slutposten visar 3 000 beslut. Den exakta följden mellan den sista sparningen och slutet saknas.

### Om man ändrar ett enda drag

Vi återställde samma läge på tur 11 för varje prov. Efter det angivna första valet valde en fryst EMA-modell sitt mest sannolika lagliga drag varje gång. Antalet beslut inkluderar det första. Kolumnerna visar vad [v18816](evidence/decision-stall-v18816.json) och [v20122](evidence/decision-stall-v20122.json) gjorde på varsin kopia av samma sparning. Vi saknar råvikterna som användes när det ursprungliga spelet spelades.

| Första val | EMA v18816 | EMA v20122 |
|---|---|---|
| Avsluta turen | Tak efter 2 374 beslut, fiende på 16 HP | Tak efter 2 374 beslut, fiende på 16 HP |
| Neutralize+ | Tak efter 2 374 beslut, fiende på 8 HP | Seger efter 6 beslut utan dryck |
| Mazaleth’s Gift | Tak efter 2 374 beslut, fiende på 16 HP | Seger efter 7 beslut med en dryck förbrukad |

Silent hade 45 HP i samtliga sex utfall. Med v20122 och turavslut först hade spelaren 16 303 block på tur 605. En separat kontroll tvingade hela den lagliga följden **Neutralize+ → avsluta turen → Neutralize+**. Båda fick kortbelöningen på tre beslut. En stridsseger avgör inte om hela spelet vinns.

### Vad policyn och värdefunktionen lärde sig

| EMA | Sannolikhet för turavslut på tur 11 | Värde direkt efter turavslut |
|---|---:|---:|
| v18816 | 47,61 % | +4,851 |
| v19072 | 21,49 % | +4,835 |
| v19771 | 2,40 % | +3,734 |
| v20122 | 1,35 % | +4,316 |

Med v20122 undvek policyn nästan alltid turavslutet. Den värderade ändå läget efteråt högt. Värdet är uppskattad framtida belöning i PPO:s enheter. I den uppmätta fortsättningen efter turavslut fick spelaren varken ny våning eller seger och nådde taket med −1,00 i återstående belöning vid gamma 1. Det är en observerad fortsättning med deterministiskt spel. Förväntad avkastning under slumpmässiga handlingar är en annan storhet. Ett enskilt fall räcker inte för att bedöma värdefunktionens kalibrering.

## Hade PIMC hjälpt?

[Provet](../experiments/silent_online/public_ppo/check_stall_search.py) använde den privata lärarens urval och kontroll, därefter ett separat test av alla tre öppningsdrag. För det senare användes åtta andra simuleringar per drag och horisont med samma åtta slumputfall för jämförda drag. Alla kommer från samma läge.

* [Med v18816](evidence/pimc-stall-v18816.json) föreslog läraren Mazaleth’s Gift framför Neutralize+. Fyra bekräftande simuleringar gav en genomsnittlig fördel på +0,104 i sökpoäng och +0,098 efter avdrag för ett standardfel. Ingen av de tre öppningarna avslutade striden på ens åtta turer i kontrollprovet. Att byta första drag löste inte problemet med den äldre policyn.
* [Med v20122](evidence/pimc-stall-v20122.json) var förstavalet så säkert att läraren avstod enligt befintlig regel för eliter. Om vi ändå tvingade fram sökning över en tur fick turavslut högst poäng, 4,325 mot 4,275 för Neutralize+. Alla hade 45 HP. Med två turer klarade Neutralize+ och drycken striden i åtta av åtta simuleringar vardera, mot noll med turavslut. Sökningen gav fortfarande högst poäng åt drycken.

För den äldre modellen är nästa test om sökning över flera av spelarens egna beslut kan hitta båda attackerna. För den nyare behövs ett mått på hur ofta värdehuvudet överskattar förlorade lägen. Ett lågt antal attackkort är ingen säker grund för att avbryta ett spel. Gift, färdigheter och andra effekter kan fortfarande avgöra striden.

## Ny diagnostik vid stegtaket

[Träningsaktören](../experiments/silent_online/public_ppo/ppo_actor.py) kan nu i slutloggen spara ursprunglig fiendegrupp när den finns, kvarvarande fiender med HP och block, tur, spelarens HP, block och aktiva effekter. Om de fyra aktiva korthögarna är kompletta sparas också kortantal, antal attacker och högst 16 olika kortnamn med antal. Varken dold ordning, slumpvärden eller nya nätverksindata behövs. Utökningen börjar gälla först i aktörer som startats efter kodändringen.

[Ett jämförande CPU-test](evidence/decision-step-limit-combat-smoke.json) använde de två första träningsfröna och ett lokalt tak på 12 beslut i en separat process. För varje version av loggen användes samma råvikter från v20122 och två spelmotorer. Alla 33 arrayer i aktörens träningsfil var byteidentiska. Båda slutraderna hade −1,00 i belöning och noll i nästa värde för båda kritikerna. Under [testet](../experiments/silent_online/public_ppo/check_step_limit_receipt.py) ändrades inga filer eller gränser i huvudträningen.

## Återskapa kontrollerna

Kommandona körs i en egen PowerShell-process från projektroten. Använd en ny rapportkatalog. De privata sparningarna, kontrollpunkterna och motorerna måste finnas lokalt. Underlaget hör till version `c3fc249` av kontrollerna med `pimc_v2.py` från `d6228c5`. Rapporterna innehåller SHA-256 för indatakällor och kod. Sökrapportens fält `audit` avser den ursprungliga JSON-filen med Windows-radslut. Vid jämförelse efter en Git-utcheckning kan radsluten behöva återställas i minnet.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$out = "$lab/stall-recheck"
New-Item -ItemType Directory -Path $out -ErrorAction Stop
$i = "$lab/variants-v19072/inputs"
$f = (Get-ChildItem -LiteralPath $i -Filter 'root-18884-entry-c2da*.z').FullName
$g = (Get-ChildItem -LiteralPath $i -Filter 'root-18884-current-a55f7*.z').FullName
$old = "$lab/feedback-v18560/checkpoints/v18816.npz"
$ck = "$lab/cap-combat-v20122/v20122.npz"

$env:PUBLIC_MODEL_SCHEMA = '13'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_PREFIGHT_HEAD = '1'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_ACTOR_LANES = '4'
$env:DOTNET_TieredCompilation = '0'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast16').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll').Path

py -3.14 -B "$p/decision_training.py" "$out/period.json" 20122 20318
py -3.14 -B "$p/check_step_limit_receipt.py" "$out/smoke.json" $ck
py -3.14 -B "$p/check_combat_stall.py" "$out/stall-v18816.json" $f $g $old --decision 53 --line 0 1 1 --all-first --question
py -3.14 -B "$p/check_combat_stall.py" "$out/stall-v20122.json" $f $g $ck --decision 53 --line 0 1 1 --all-first --question --compare $old "$lab/variants-v19072/v19072.npz" "$lab/check-teacher-fast15/v19771.npz"

$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/pimc-restore-fast16-cards').Path
Remove-Item Env:PUBLIC_SCHEMA13_DLL -ErrorAction SilentlyContinue
py -3.14 -B "$p/check_stall_search.py" "$out/search-v18816.json" "$out/stall-v18816.json" $old --runtime $env:PUBLIC_PATCH_RUNTIME
py -3.14 -B "$p/check_stall_search.py" "$out/search-v20122.json" "$out/stall-v20122.json" $ck --runtime $env:PUBLIC_PATCH_RUNTIME
```

`--decision` räknar från ett efter inträdet. `--line` anger index i respektive laglig meny, med start från noll. `--question` sparar en lokal komprimerad fil med motorläget. Behåll dessa filer i försökskatalogen. Sökprovet kontrollerar att fråga, kontrollpunkt, handlingsmeny och första sannolikhetsfördelning stämmer innan det räknar ut några råd. Inga råd publiceras till träningen.
