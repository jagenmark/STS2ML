# Från PIMC till stridspolicyn i Schema 13

[Uppföljningen med större minibatcher](pimc-feedback-scale.md) jämför fyra sökbudgetar, testar hur fort råden når tränaren och följer ett par förslag under 48 Adam-steg.

## Kan vi återanvända träningslägen?

Ja. En träningsaktör kan lämna sin befintliga sparfil från kartan, kommandona fram till beslutet och det offentliga minnet till en separat sökprocess. Det behövs ingen extra spelomgång för att skapa ett sökläge. [Underlaget](evidence/pimc-feedback-v17920.json) omfattar åtta sparade generationsgränser från v17331 till v17920, 151 lägen vid stridsstart och 135 mitt i en strid. Urvalet överrepresenterar stridsstarter och långa strider.

Den vanliga fast5-motorn klarade 275 av 286 återställningar. När kartan återskapades återställde `EnterAct` sannolikheterna för frågeteckenrum till grundvärden. Sex möten, sammanlagt elva beslut, gav fel rum. Samtliga fångades före sökningen. [Korrigeringen](../experiments/silent_online/public_ppo/patch-v0114/headless-pimc-map-odds.patch) återläser de fyra sparade värdena före första kartvalet. Den nya motorn klarade alla 286, både med fullständigt startläge och vid kompakt återställning.

Kontrollen jämför aktörens indata byte för byte, inklusive handlingsordning och tidigare handlingsvikter. Två hjälpfält för förlorade HP och slut-HP saknas i sökmotorn och utelämnas före omkodning. Även efter det måste modellens indata vara identiska. Sökningen kontrollerar sedan det verkliga återskapade brädet innan den varierar dold information. Sparfilen och den verkliga dragordningen skickas aldrig som träningsmål.

## Vad gav sökningen?

Den frysta EMA-policyn v17920 sökte med [den befintliga PIMC-motorn](../experiments/silent_online/public_ppo/pimc_v2.py). Ett sökförslag jämförs alltid med modellens förstaval. Alla drag inom ett par använder samma slumpvärld.

| Beslut | Antal |
|---|---:|
| Frysta stridslägen | 286 |
| Uppfyllde sökvillkoren | 205 |
| Utmanaren låg minst 0,005 före i de första två världarna | 65 |
| Tappade ledningen på fyra nya världar | 20 |
| Behöll ledningen men nådde inte marginalen | 21 |
| Godkända träningsförslag | 24 |
| Fortsatt positiv medelskillnad på ytterligare fyra världar | 23 |

Första steget provar upp till fyra drag. Det bästa alternativet till förstavalet låses före bekräftelsen. Medelvärdet minus ett skattat standardfel över fyra nya parade skillnader måste nå 0,005. Det är en försiktighetsregel. Med fyra världar utgör den inget signifikanstest. Värdet efter två turer innehåller modellens egen prognos. Den sista kontrollen på fyra världar användes endast för mätning.

**Kostnad för läraren.** När första steget inte räcker kan sökningen stanna där. Annars behöver bara det låsta paret prövas igen. I en separat omkörning av alla 286 lägen sjönk antalet simulerade kombinationer av drag och slumpvärld från 3 544 till 2 104, en minskning med 40,6 %. De 24 komprimerade träningsfilerna var byteidentiska. [Rapportverktyget](../experiments/silent_online/public_ppo/expert_report.py) jämför också bortvalsorsak för varje läge och alla använda värden, inklusive kontrollvärldarna. Räkningen avser urvalet fram till godkännande. Kontrollvärldar, efterföljande strider och återställning tillkommer. Belastningen på datorn varierade, så tidsvinsten är okänd. Vanlig PIMC som väljer ett drag åt spelaren använder sin egen sökbudget.

### Kontroll som spelar klart striden

Varje godkänt förslag spelades mot ursprungsdraget på 16 nya parade världar per läge. Båda sidor fortsatte med samma frysta greedy-policy. Utfallet mäts i motorn. Ingen prognos från värdehuvudet används som facit. De 24 lägena kom från olika spel.

| Mått | Ursprungligt drag | Sökförslag |
|---|---:|---:|
| Överlevde striden | 356/384 | 359/384 |
| Återstående HP, död ger noll | 36,16 | 37,28 |
| Förbrukade drycker | 131 | 130 |

Sju parade utfall räddades och fyra förlorades. Skillnaden i överlevnad var +0,78 procentenheter. Ett 95-procentigt bootstrapintervall över de 24 startlägena är −1,04 till +2,86 procentenheter. HP-skillnaden var +1,12 med intervallet +0,10 till +2,39. Utan det enda läget vid sista bossen var överlevnadsskillnaden noll och HP-skillnaden +0,99 med intervallet −0,04 till +2,29. Det går inte att översätta resultaten till vinstprocent för hela spel. De beskriver de utvalda fallen.

**Aeonglass, läge 206.** Med 16 HP, två energi, 14 block och en inkommande attack på 34 hade modellen bara Defend och Survivor+ på hand. Den gav Survivor+ 86,97 %. Det kastade bort Defend och lämnade en ny Wither från Withering Presence på hand. Spelaren gick in i nästa tur med 3 HP. Defend följt av Survivor+ gav 34 block och kastade Wither. På alla 16 världar behöll spelaren 16 HP. Sex av fortsättningarna vann mot tre för ursprungsdraget. Detta är ett konkret exempel på varför enskilda kortvärden kan missa ett bra drag.

## Hur träningsförsöket fungerar

* `PUBLIC_PIMC_FEEDBACK=shadow` låter en privat körning samla och kontrollera förslag med en egen CPU-process. `train` använder även dem i förlusten. Utan variabeln startas ingen sökprocess. Huvudkatalogen är spärrad för försöket.
* En aktör väljer en bana och ett slumpat startindex med en separat slumptalsgenerator. Den lämnar högst ett vanligt stridsbeslut per generation. Sökprocessen har en plats per aktör, tar nyare data först och förkastar förslag äldre än tre generationer. Var fjärde generation läser den in en ny EMA. En kontrollsumma binder svaret till vikterna.
* En ring med 64 filer kan lämna svar till tränaren. Dubbletter, främmande vikter, felaktig ordning, ogiltiga sannolikheter och för gamla svar sorteras bort. Högst 16 svar per generation används i högst fyra generationer. Både startläge och lärarvikter måste vara högst 32 generationer gamla. En omstart börjar med tom buffert.
* För det godkända paret beräknas skillnaden mellan logiterna för förslaget och förstavalet. Målet är lärarens logitdifferens plus en enhet. När eleven uppnått den nivån är gradienten noll. Vikten ökar linjärt med marginalen upp till 0,05 och minskar linjärt till noll när det totala variationsavståndet mellan policyerna når 0,25. Det är försöksparametrar som ännu inte är optimerade.
* Tränaren kör ett separat litet framåtpass för sökparen vid den första minibatchen i varje epok. Parförlusten summeras och delas med ordinarie minibatchstorlek. När den är noll lämnas beräkningsgrafen för PPO orörd. Endast de två logiterna får direkt gradient från parförlusten. Delade nätvikter kan även påverka andra beslut. Antal PPO-beslut och Adam-steg är oförändrat.
* Köerna får tappa exempel under belastning. Ingen aktör väntar på att PIMC ska bli färdig. Sökmotorn går på låg prioritet och använder en bana. Den ursprungliga gränsen var 6 GiB ledigt fysiskt minne. [Senare prov](pimc-confirmation.md) ledde till en extra kontroll av hur mycket minne Windows fortfarande tillåter programmet att reservera.

## Flyttar råden policyn?

[Det parade CPU-försöket](evidence/pimc-feedback-training-v17920.json) startade från en kopia av v17920 med råvikter, EMA, Adam och förhandsprognosen för strider. Den nya värden fast7 och aktören tokens4 användes. Fyra banor gav 32 × 512 = 16 384 beslut och 256 Adam-steg. För varje generation med råd gjordes även en lokal kontrolluppdatering från samma vikter, minibatchordning, optimerare, EMA och slumptillstånd. Endast varianten med råd fortsatte samla data. Den första generationen utan råd gav exakt samma tillstånd.

Av 32 mottagna lägen uppfyllde 25 sökvillkoren och sex par passerade båda urvalen. De användes fyra gånger var. I 22 av de 24 jämförelserna ökade logitdifferensen för förslaget relativt förstavalet mer, eller minskade mindre, än med vanlig PPO. Medianen för skillnaden mellan uppdateringarna var +0,0324. Två gånger stängdes påverkan av helt när policyn avvek för mycket. Vid båda tillfällena var nätvikter, EMA, Adam, förhandsprognos och dess optimerare exakt lika efter uppdateringen. Äldsta använda underlag var sju generationer gammalt.

En tidigare prototyp lade råden i samma framåtpass som andra hjälpmål. Det ändrade hur hjälpmålen fördelades mellan minibatcherna även när parvikten var noll. Största uppmätta avvikelsen i logitdifferens var då 0,00121. Den separata beräkningen eliminerade den här mekanismen.

De 24 jämförelserna gäller sex olika råd och delvis samma uppdateringar. De är beroende av varandra. Den här piloten har 128 exempel per minibatch och åtta Adam-steg per generation. Huvudträningen har 1 024 respektive 48. En ensam sökrad får där en åttondel så stor koefficient i sin minibatch. För att avgöra om detta hjälper den sökfria spelaren behövs en jämförelse vid rätt skala på spel som hållits utanför insamlingen.

## Vad händer vid omstart?

[Processkontrollen](../experiments/silent_online/public_ppo/check_feedback_resume.py) startade de riktiga PPO-processerna på CPU med fyra banor, överlappande utrullning, delat minne, en aktiv förhandsprognos och sparfilsbaserad encounter replay. De här körningarna startade på nytt från v17920:s EMA. Det separata försöket ovan återanvände även de äldre optimerarvikterna.

| Generationer före + efter omstart | PPO-beslut | Adam-steg | Förhandsprognoser | Erbjudna lägen | Godkända råd |
|---|---:|---:|---:|---:|---:|
| 5 + 4 | 4 608 | 72 | 108 | 9 | 0 |
| 12 + 12 | 12 288 | 192 | 278 | 23 | 0 |

Vid båda omstarterna avvisades ett försök att byta från träning till enbart observation. Med rätt protokoll återställdes alla banor och utrullningens ett steg äldre beteendepolicy. Under det längre försöket hann sökprocessen läsa 19 förslag. Tre ersattes, sex klarade inte sökvillkoren och tio gick till sökning. Inget passerade bekräftelsen. Minnespauser förekom. En fungerande anslutning garanterar alltså ingen viss mängd användbara träningsmål.

En tredje kontroll delade en ordinär två generationer gammal CPU-körning i tre grenar med samma pågående spel, optimerare och vikter. Till de två sökgrenarna skickades även brädet från Aeonglass-exemplet. Det var en tidigare utvald fråga. En ny PIMC-sökning på respektive grens aktuella EMA måste själv hitta och bekräfta svaret. Testverktyget väntade på detta före aktörernas start. Vid vanlig träning väntar PPO aldrig på ett svar.

* **Kontroll och observation.** Under följande 2 048 beslut var de fyra modellfilerna byteidentiska mellan ordinarie PPO och `shadow`, liksom optimerarfilen vid slutet. Slumptillstånd, spel och tillgängliga replayposter stämde överens när klocktider utelämnades. De 94 seed replay-posterna låg i olika ordning. Seed replay var avstängt här och är 5 % i huvudträningen. Där kan ankomstordning påverka vilket spel samma slumptal väljer.
* **Inlärning.** Båda sökgrenarna fick samma förslag. I `train` användes det i fyra generationer. Vid första uppdateringen var beteendepolicy, belöning, minibatchordning och antal uppdateringar lika med `shadow`. Parfelet var 0,3221. Modellvikterna skilde sig direkt. [Kontrollsummor och körningsdata](evidence/pimc-feedback-training-v17920.json) finns under `three_arm`.

En privat kopia med samma träningsprotokoll kan aktivera `PUBLIC_PIMC_FEEDBACK=shadow` eller `train` med `PUBLIC_PIMC_FEEDBACK_FROM` satt till exakt den kopierade gränsen. Utelämna övergångsvariabeln vid senare fortsättningar och behåll det valda läget. Samtidigt motorbyte eller menybyte accepteras inte. En redan aktiverad `commit_smith` kan behållas, eftersom den bara ändrar kortvalet vid lägereldar. Huvudkatalogen är spärrad.

## Hur snabbt blir underlagen gamla?

[Kontrollen av frysta handlingspar](evidence/pimc-freshness-v17920.json) använder de 24 råden från den första sökningen. Varje modell ser exakt samma bräde och handlingslista. Tabellen visar hur många par som klarar avståndsgränsen och fortfarande har ett ouppnått logitmål. Åldersgränsen är tillfälligt utelämnad i just den beräkningen.

| Generationer efter v17920 | Råmodell | EMA |
|---|---:|---:|
| 0 | 21 | 24 |
| 21 | 19 | 24 |
| 128 | 11 | 18 |
| 384 | 10 | 12 |

Redan vid samma version kan råmodellen avvika från sin EMA. Vid 128 och 384 generationer skulle dessutom alla råd i panelen ha fallit för åldersgränsen. Detta är ett litet urval med en enda lärare. Resultatet visar varför köålder och faktisk förändring i handlingsfördelningen är olika saker. Det fastställer ingen optimal livslängd.

### Är draget fortfarande bättre än dagens förstaval?

Jag spelade om samma 24 par med tre frysta EMA-versioner på fast7 med tokens4 och 16 nya gemensamma världar per läge, index 26–41. För varje version valdes dess aktuella förstaval innan något utfall sågs. Ett tredje drag fick en egen fortsättning när det behövdes. Identiska val delade utfall. De gamla handlingsparens utfall stämde exakt i en separat omkörning utan tredjedraget.

| Fortsättning | Förstaval lika med gamla förslaget | Annat tredje drag | Räddade / förlorade mot aktuellt val | HP mot ursprungligt val | HP mot aktuellt val | Extra drycker totalt |
|---|---:|---:|---:|---:|---:|---:|
| v17920 | 0 | 0 | 6 / 2 | +0,93 | +0,93 | −2 |
| v17941 | 1 | 1 | 7 / 2 | +1,09 | +1,13 | +10 |
| v18304 | 3 | 7 | 9 / 3 | +0,49 | −0,02 | +18 |

Varje rad omfattar 384 parade fortsättningar av samma 24 lägen. Studierna är beroende av varandra. Den sista radens HP-skillnad mot aktuellt val har ett 95-procentigt bootstrapintervall över lägen från −0,61 till +0,54 HP. Överlevnadsskillnaden är +1,56 procentenheter med intervall +0,26 till +3,13. Endast fyra lägen gav en positiv nettoskillnad i överlevnad. Analysen gäller strider och saknar utfall i efterföljande rum.

För träningsråd som ska lagras länge är det mer relevant att pröva förslaget mot modellens nya förstaval. Om den redan spelar draget behöver den kanske inget råd. Om den har en ny idé kan det ursprungliga paret vara missvisande. Den nuvarande begränsningen till 32 generationer gäller fortfarande.

## Reproduktion

Bygg en fristående motor om den saknas. Kommandona förutsätter driftsmiljön för Schema 13 samt bevarade träningsgränser. Huvudkörningens rensning vid v18583 tog bort äldre tillfälliga mellanvikter. Spara vikter och träningsgränser separat före nya försök. Ange `--checkpoints` för att läsa en annan viktkatalog i CPU- och uppföljningsförsöken. Välj nya tomma kataloger för en ny mätning.

```powershell
$p = 'experiments/silent_online/public_ppo'
$base = 'artifacts/schema13-pilots/recheck-17920'
$ck = 'artifacts/public-ppo-schema13-v114-main/train/v17920.npz'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens3.dll'
$fast = 'artifacts/pimc-restore-fast5'
$map = 'artifacts/pimc-restore-fast5-map'
if (!(Test-Path $map)) {
  & "$p/patch-v0114/stage-throughput.ps1" -Mode Pimc -Name pimc-restore-fast5-map -CompactRestore -TurnWake -RestoreMapOdds -Schema13Actor $dll
}
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast5').Path
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:DOTNET_TieredCompilation = '0'
py -3.14 -B "$p/check_expert_stream.py" "$base/inputs2" 17920 17792 17719 17664 17536 17535 17408 17331
py -3.14 -B "$p/expert_search.py" "$base/restore-fast5" "$base/inputs2" $ck --restore-only --runtime $fast
py -3.14 -B "$p/expert_search.py" "$base/restore-map" "$base/inputs2" $ck --restore-only --runtime $map
py -3.14 -B "$p/expert_search.py" "$base/tested-map" "$base/inputs2" $ck --verify --runtime $map
py -3.14 -B "$p/expert_search.py" "$base/pruned-map" "$base/inputs2" $ck --verify --prune --runtime $map
py -3.14 -B "$p/expert_outcomes.py" "$base/outcomes16" "$base/tested-map" "$base/inputs2" $ck --runtime $map --worlds 16
py -3.14 -B "$p/expert_report.py" $base "$base/report.json"
```

[Det separata CPU-försöket](../experiments/silent_online/public_ppo/expert_pilot.py) använder fyra banor och fortsätter från en kopia av råvikter, EMA och Adam. För varje generation med sökförslag kör det om samma PPO-uppdatering utan förslagen från samma starttillstånd. Endast grenen med förslag går vidare. Det mäter en lokal ändring i policyn. En jämförelse av två oberoende träningsförlopp kräver ett eget försök.

```powershell
py -3.14 -B -u "$p/expert_pilot.py" "artifacts/schema13-pilots/feedback-check" --version 17920 --generations 32
py -3.14 -B -u "$p/check_feedback_resume.py" "artifacts/schema13-pilots/feedback-resume" --version 17920
py -3.14 -B -u "$p/check_feedback_resume.py" "$base/longer" --version 17920 --segments 12 12
$case = (Get-Content "$base/tested-map/result-0206.json" -Raw | ConvertFrom-Json).source
py -3.14 -B -u "$p/check_feedback_resume.py" "$base/branches" --version 17920 --segments 2 4 --shadow-control --fixture "$base/inputs2/$case"
py -3.14 -B "$p/expert_report.py" "artifacts/schema13-pilots/feedback-check" "$base/training.json" --resume "artifacts/schema13-pilots/feedback-resume" --second-resume "$base/longer" --shadow "$base/branches"
foreach ($v in @(17920,17941,18304)) {
  py -3.14 -B "$p/expert_outcomes.py" "$base/current-$v" "$base/tested-map" "$base/inputs2" "artifacts/public-ppo-schema13-v114-main/train/v$v.npz" --runtime artifacts/pimc-restore-fast7 --worlds 16 --reassess "$base/outcomes16"
}
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast7').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens4.dll').Path
py -3.14 -B "$p/expert_freshness.py" $base "$base/freshness.json" 17920 17941 18048 18063 18176 18304 18354 --outcomes 17920 17941 18304
```
