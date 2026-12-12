# Hur länge är ett råd från PIMC bra?

**I ett av tre valda lägen försvann nästan hela vinsten med rådet.** Den senare spelaren började fortfarande med Footwork men använde oftare sin dryck senare under striden. I ett annat läge hittade sökningen en ny väg till samma bräde. I det tredje gav båda sökinställningarna ibland samma skadliga råd.

Det här är tre fallstudier av en privat lärare. Ingen av dem ingår i huvudträningen. De visar varför vi bör kontrollera vad eleven faktiskt gör efter sitt förstaval innan vi återanvänder ett gammalt råd.

## Samma lägen med två spelare

Varje rad jämför ett tidigare valt drag med den aktuella EMA-modellens förstaval. Båda sidor fortsätter med samma modell från och med nästa beslut. HP är kvarvarande HP vid stridsslut, med noll vid död. Det sista måttet är en parad medelskillnad.

| Fiender | EMA | Förstaval | Tidigare råd | Överlevde med förstaval / 128 | Överlevde med råd / 128 | Skillnad i HP |
|---|---:|---|---|---:|---:|---:|
| Två Chomper | [v19456](evidence/pimc-repeat-power-v19456.json) | Footwork | Power Potion | 87 | 106 | +2,87 |
| Två Chomper | [v19771](evidence/pimc-repeat-power-v19771.json) | Footwork | Power Potion | 104 | 107 | +0,37 |
| Fyra Scroll of Biting | [v18816](evidence/pimc-repeat-scroll-v18816.json) | Assassinate | Snakebite | 96 | 128 | +15,51 |
| Fyra Scroll of Biting | [v19771](evidence/pimc-repeat-scroll-v19771.json) | Assassinate | Snakebite | 110 | 125 | +9,03 |
| Vantom | [v19328](evidence/pimc-repeat-vantom-v19328.json) | Strike | Avsluta turen | 128 | 119 | −7,02 |
| Vantom | [v19771](evidence/pimc-repeat-vantom-v19771.json) | Strike | Avsluta turen | 128 | 116 | −7,09 |

För Chomper gick vinsten med att dricka omedelbart från 22 räddade och tre förlorade strider till fyra räddade och en förlorad. Det ger +14,84 respektive +2,34 procentenheter. De parade 95-procentiga bootstrapintervallen var +7,81 till +21,88 och −0,78 till +6,25. Båda gäller just det här läget. Power Potion var spelarens enda dryck vid start. Med Footwork först användes en dryck i 72 av 128 strider med v19456 och i alla 128 med v19771. Den nya modellen valde fortfarande Footwork med nästan 98 procents sannolikhet.

För Vantom bytte modellen vilken kopia av Strike som fick högst sannolikhet. De båda kopiorna gav identisk sammanlagd HP och överlevnad inom respektive version. Båda versionerna dog ibland när de i stället avslutade turen.

## När återkommer rådet?

Vi jämför två sätt att välja en utmanare. **4 × 2** provar upp till fyra drag i två slumpvärldar, **6 × 1** upp till sex drag i en värld. Båda bekräftar sin utmanare i ytterligare fyra världar. Tabellen visar vad som godkändes i 32 nya sökningar per inställning på varje läge. När inget råd godkänns behåller spelaren sitt förstaval.

| Läge | Modell | 4 × 2 | 6 × 1 |
|---|---:|---|---|
| Chomper | v19456 | Power Potion 29 | Power Potion 25 |
| Chomper | v19771 | Power Potion 3 | Power Potion 2 |
| Scroll of Biting | v18816 | Inget | Defend 21 |
| Scroll of Biting | v19771 | Assassinate mot mål 2 en gång | Survivor 23 |
| Vantom | v19328 | Avsluta turen 13 | Avsluta turen 14 |
| Vantom | v19771 | Avsluta turen 6 | Avsluta turen 6 |

Den vanliga fasta slumpen avvisade både Power Potion och turavslutet med v19771. Den hade alltså missat att läraren fortfarande ger samma skadliga råd mot Vantom i sex av 32 försök med vardera inställningen. En stor marginal vid en enda sökning räcker inte för att avgöra om ett råd håller.

## Samma kort i olika ordning

Vid v18816 kom Snakebite på åttonde plats och hittades först i [försöket med åtta drag](pimc-candidates.md). Sex kandidater räckte för att hitta Defend, som överlevde 126 av 128 gånger. Vid v19771 hade Snakebite halkat ned till nionde plats. Sannolikheten var 0,00019 %. Ändå hittade den bredare av de båda lärarna ofta Survivor.

Vi [följde den första turen](evidence/pimc-sequence-scroll-v19771.json) efter tre olika första drag med v19771. För varje öppning blev det samma följd av kommandon i alla 128 världar. Här står siffran efter @ för motorns målindex.

| Första drag | Fortsättning fram till turavslut | Överlevde / 128 | Summa HP |
|---|---|---:|---:|
| Snakebite@3 | Assassinate@3 → Survivor → kasta kort → Accelerant | 125 | 3 079 |
| Survivor | Kasta kort → Assassinate@3 → Snakebite@3 → Accelerant | 125 | 3 071 |
| Assassinate@3 | Backflip → Accelerant → Survivor → kasta kort → Defend | 110 | 1 923 |

Efter Snakebite och Survivor var det synliga brädet identiskt i alla 128 par. När vi delade upp den faktiska nätverksindatan var den enda skillnaden den kodade historiken. Medelskillnaden i värdering efter en tur var +0,00164 till Snakebites fördel. Spelaren överlevde i exakt samma 125 världar och hade lika många HP kvar i 127 av 128 par. En identisk offentlig observation garanterar varken samma dolda tillstånd eller att historiken alltid kan tas bort. Efter Assassinate först var det synliga brädet annorlunda i alla par.

Det finns ett mer användbart mål här än att tvinga fram just Snakebite som första kort. Läraren kan testa om eleven får med både Snakebite och Assassinate på rätt mål innan turen är slut. Vi behöver fler sådana lägen för att bedöma när flera öppningar ska få samma vikt.

Med Survivor som råd 23 av 32 gånger och samma förstaval övriga gånger blir den beräknade vinsten i detta läge +8,42 procentenheter i överlevnad och +6,45 HP. Med fyra kandidater fick vi ett enda råd om att byta mål för Assassinate. Det draget överlevde 111 gånger med totalt 1 667 HP.

## Hur vi gjorde omprovet

Vi valde tre svåra lägen innan vi mätte v19771. Två var kända framgångar och ett var ett känt bakslag. Urvalet ger ingen skattning av hur vanliga de är. De ursprungliga upprepningarna med 32 försök lades till som kontroll efter provet med v19771.

[Omprovet](../experiments/silent_online/public_ppo/expert_horizon.py) använder EMA som både lärare och fortsättningspolicy. Råmodellen lämnar sitt förstaval som en extra jämförelse. Alla modeller får det sparade lägets offentliga observation och ursprungliga lista över lagliga drag. Vi ändrar inga vikter.

1. Vi återskapar den vanliga lärarsökningen en gång med dess fasta slumptal. Resultatet sparas separat som referens. Det ursprungliga rådet kom från respektive äldre försök. För Snakebite användes åtta kandidater. För Vantom användes ursprungligen bekräftelsevärldar 4–7. Båda lärarna i omprovet bekräftar med världar 2–5.
2. Sedan kör vi båda lärarinställningarna 32 gånger. De får samma slump i varje par. Varje nytt par får egna världar. Läraren väljer högst en utmanare och jämför den med sitt nuvarande förstaval.
3. Vi låser samtliga godkända drag, den gamla jämförelsen och de båda modellernas förstaval. Därefter spelar vi till stridsslut på 128 andra världar per läge. Samma 128 världar används för både gamla och nya vikter. Ingen av de världar som sökningen använde för att välja eller bekräfta ett råd ingår i dessa 128.
4. För att beräkna den genomsnittliga effekten av att följa råden multiplicerar vi varje godkänt drags observerade fördel mot den aktuella EMA-modellens förstaval med hur ofta läraren faktiskt rekommenderade draget. Vi väger in alla 32 försök, även de gånger läraren avstod. Samma 128 utfall per drag används i hela beräkningen. De bildar därför inga ytterligare oberoende spel.

[Kontrollen av kortföljder](../experiments/silent_online/public_ppo/check_expert_sequence.py) spelar om utvalda drag i samma världar och följer motorns kommandon fram till nästa tur. Vi jämför det offentliga brädet och de faktiska indata som skickades till nätet. Det omfattar även lagliga handlingar och deras förhandsvikter. Vi håller den kodade historiken separat. En terminal gren kan sakna ett sista nätanrop. En sådan gren får aldrig återanvända föregående indata. Värderingen består av summan av belöningar och, för dessa pågående strider, nätets värde vid mättillfället. Försöket använder gamma 1.

## Slutsats för träningen

Behåll tills vidare fyra kandidater och två världar i den privata läraren. Sex kandidater och en värld är ett intressant alternativ i [de tidigare panelerna](pimc-confirmation.md), särskilt när ett kort med flera möjliga mål tar upp mycket av urvalet. För att välja metod för träning behöver vi fortfarande mäta helvinster med samma tid till förfogande. Inget i de tre exemplen mäter vad eleven lär sig.

Nästa kontroll bör mäta skillnaden mellan vad eleven gör om den får välja själv och vad den gör efter lärarens förslag. Det skulle fånga att Power Potion ibland dricks lite senare och att flera öppningar kan nå samma bräde. Gör det först på ett stickprov utanför träningen. Undvik att skapa fler råd som alla kommer från samma läge bara för att ett enda fall ser lovande ut.

## Hur vi kontrollerade motorbytena

De sex omproven använde fast15-cards. Med originalvikterna stämde alla 896 tidigare följda stridsgrenar från de tre lägena. Vi jämförde både stridsutfallen och värderingarna vid två och fyra turer mot de äldre, sparade försöken. I den nya kontrollen ingår även öppningar som saknades i det äldre materialet.

Vi spelade sedan upp panelen för v19584 med [fast15-cards](evidence/pimc-parity-fast15-v19584.json) mot fast12-cards och därefter med [fast16-cards](evidence/pimc-parity-fast16-v19584.json) mot fast15-cards. Den sista körningen använde också den nya observationskodaren. Alla 34 resultatfiler var byte för byte identiska i alla tre körningarna. Av frågorna uppfyllde 20 från 14 spel kriterierna. De gav 80 beslut över fyra sökvarianter och 192 stridsutfall att jämföra. Kontrollen mäter likhet i den här panelen. Den ger ingen uppmätt hastighetsvinst eller garanti för andra lägen.

Lägereldsregeln från v19926 ändrar bara en meny utanför strid. [Läraren](../experiments/silent_online/public_ppo/expert_service.py) och [försöksverktygen](../experiments/silent_online/public_ppo/expert_search.py) godtar därför både det gamla upplägget och enbart `commit_smith`. Vid ett nytt försök med bindande uppgradering finns `policy_options.commit_smith` i försöksprotokollet. Det är viktigt i synnerhet när vi fortsätter från en strid till slutet av ett helt spel. För att spela med den aktuella menyn använder man `PUBLIC_COMMIT_SMITH=1`. Det ska stå i en annan resultatkatalog än de gamla kontrollerna.

Vi kontrollerade även [sökningen med den aktuella menyn](evidence/pimc-smith-scroll-v19771.json) och [första turen](evidence/pimc-smith-sequence-v19771.json) på fast16-cards. De första åtta sökningarna och referensen för vardera inställningen stämde mot fast15-cards med den äldre menyn. För de tre öppningarna på v19771 mot Scroll of Biting stämde samtliga 48 stridsutfall och 48 första turer, inklusive kortföljd, värdering och kontrollsummor för modellens indata. Omprovet använde de första 16 av de 128 världarna. Det är en teknisk kontroll och tillför inga oberoende spel.

## Reproduktion

Använd en ny PowerShell-process med tomma experimentflaggor. Katalogerna nedan förutsätter att de sparade frågorna, vikterna och försöksresultaten finns lokalt. Välj ett nytt mål om källkod eller motor har ändrats. Med samma version kan ett avbrutet försök fortsätta efter varje avslutat par sökningar eller varje grupp av åtta världar. De ursprungliga frågorna är äldre än bytet av lägereldsmeny vid v19926.

```powershell
$lab = 'artifacts/schema13-pilots'
$p = "$lab/check-teacher-fast15-recheck-src"
$env:PYTHONPATH = $p
$src = "$lab/confirm-depth"
$prev = "$lab/variants-v19328"
$new = "$lab/recheck-teacher"
$rt15 = 'artifacts/pimc-restore-fast15-cards'
$follow = "$lab/check-teacher-fast15/v19771.npz"
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:DOTNET_TieredCompilation = '0'
$env:PUBLIC_COMMIT_SMITH = '0'
foreach ($model in 'original', 'v19771') {
  $extra = @('--runtime', $rt15, '--min-gib', '6.4', '--worlds', '128', '--repeat-search', '32')
  if ($model -eq 'v19771') { $extra += @('--continuation', $follow) }
  py -3.14 -B "$p/expert_horizon.py" "$new/power-$model" "$src/trial-19456" "$src/inputs-19456" "$src/v19456.npz" --index 9 @extra
  py -3.14 -B "$p/expert_horizon.py" "$new/scroll-$model" "$lab/feedback-v18816/search" "$lab/feedback-v18816/inputs" "$lab/feedback-v18560/checkpoints/v18816.npz" --index 3 --arm wide @extra
  py -3.14 -B "$p/expert_horizon.py" "$new/vantom-$model" "$prev/new" "$prev/inputs" "$prev/v19328.npz" --index 69 @extra
}
py -3.14 -B "$p/check_expert_sequence.py" "$new/sequence" "$new/scroll-v19771" "$lab/feedback-v18816/search" "$lab/feedback-v18816/inputs" "$follow" --runtime $rt15 --actions 9 4 3 --min-gib 6.4
```

Varje resultat innehåller kontrollsummor för de lokala försöksfilerna. Git kan ändra radsluten i kopiorna. De enskilda lärarsökningarna finns också bevarade för [Chomper v19456](evidence/pimc-draws-power-v19456.json), [Chomper v19771](evidence/pimc-draws-power-v19771.json), [Scroll v18816](evidence/pimc-draws-scroll-v18816.json), [Scroll v19771](evidence/pimc-draws-scroll-v19771.json), [Vantom v19328](evidence/pimc-draws-vantom-v19328.json) och [Vantom v19771](evidence/pimc-draws-vantom-v19771.json). Första posten i varje serie är referensen.

Använd följande kontroll med de matchande källfilerna för respektive motor. Byt `$p` till den aktuella källkatalogen inför varje körning. De lokala ögonblicksbilderna från försöket ligger i `check-teacher-fast15-src` och `check-teacher-fast16-src` under `$lab`.

```powershell
$reference = "$src/trial-19584"
foreach ($id in 15,16) {
  $p = "$lab/check-teacher-fast$id-src"
  $env:PYTHONPATH = $p
  $rt = "artifacts/pimc-restore-fast$id-cards"
  $result = "$new/fast$id-19584"
  py -3.14 -B "$p/expert_budget.py" $result "$src/inputs-19584" "$src/v19584.npz" --runtime $rt --worlds 16 --depths --min-gib 6.4
  py -3.14 -B "$p/expert_budget_report.py" $result "$new/parity-fast$id.json" --check-common $reference
  $reference = $result
}
```

För att kontrollera att den nya menyn kan användas upprepar vi en mindre del av försöket med en kopia av fast16-koden som innehåller stödet för `commit_smith`.

```powershell
$p = "$lab/check-teacher-fast16-smith-src"
$env:PYTHONPATH = $p
$env:PUBLIC_COMMIT_SMITH = '1'
$rt16 = 'artifacts/pimc-restore-fast16-cards'
$scroll = "$lab/feedback-v18816"
py -3.14 -B "$p/expert_horizon.py" "$new/smith-scroll" "$scroll/search" "$scroll/inputs" "$lab/feedback-v18560/checkpoints/v18816.npz" --index 3 --arm wide --continuation $follow --runtime $rt16 --worlds 16 --repeat-search 8 --min-gib 6.4
py -3.14 -B "$p/check_expert_sequence.py" "$new/smith-sequence" "$new/smith-scroll" "$scroll/search" "$scroll/inputs" "$follow" --runtime $rt16 --actions 9 4 3 --min-gib 6.4
```
