# Hinner en PIMC-lärare med Schema 13?

Det går att lämna stridsbeslut till en separat CPU-process och få tillbaka förslag innan de hinner bli gamla. Nästa fråga är hur mycket dessa få exempel kan flytta en modell som ser 24 576 nya beslut per generation. [Det första försöket](pimc-feedback-v17920.md) beskriver inlärningsmålet, omstartskontrollerna och hur länge ett gammalt handlingspar förblir relevant.

## Förslag, bekräftelse och utvärdering

[Budgetprovet](../experiments/silent_online/public_ppo/expert_budget.py) använder sökmotorns ordinarie `StageBudget`, `Panel.select` och `Panel.simulate`. En position får samma modell, handlingsordning, förstaval och gemensamma slumpvärldar i alla försök. Identiska simuleringar delas mellan försöken men varje metod belastas med de simuleringar den hade behövt på egen hand. Beslutsantal är ett mått på sökarbete. Det är ingen tidmätning.

1. Högst fyra eller åtta drag prövas på en eller två världar. Vid successiv gallring överlever färre drag i varje omgång. Sista bossen behåller alltid fyra drag på två världar i förslagssteget.
2. En utmanare måste slå modellens förstaval med minst 0,005 i genomsnitt. Bara detta par går vidare. Båda dragen prövas på fyra nya världar med index 4–7. För att få ge ett råd måste medelvärdet minus ett skattat standardfel vara minst 0,005. Detta är ett urvalsvillkor, ingen konfidensgräns. I det separata köprovet med en enda metod räcker index 2–5 för att undvika överlapp.
3. När någon metod avviker från modellens val spelas varje unikt drag till stridens slut på 16 nya parade världar med en separat slumpreferens. Fortsättningspolicyn väljer högsta logit. Döda spelare får noll HP. Identiska drag ger exakt noll skillnad utan extra simulering. Utfallet avgör aldrig vilket drag som får läras ut.

[Rapportverktyget](../experiments/silent_online/public_ppo/expert_budget_report.py) använder 20 000 bootstrapurval av hela ursprungsspel. På så sätt följer alla världar och flera beslut ur samma spel med varandra. Medelvärden gäller varje sökbart läge, inklusive oförändrade val. Startlägen och långa strider är överrepresenterade eftersom materialet hämtades från sparade träningsgränser.

## Jämförelse med v18583

[Data per läge](evidence/pimc-proposals-v18583.json) kommer från 262 offentliga stridsbeslut ur nio sparade gränser från v17941 till v18560. En ytterligare återställning misslyckades vid insamlingen och ingår inte. I fast9-cards med tokens4 kördes samtliga 262 utan omförsök eller motorfel. För de 245 gemensamma fallen i en tidigare, ofullständig körning med fast8-cards var val, kostnader och utfall identiska. 197 lägen ur 117 ursprungsspel gick vidare till sökning. Dessa omfattar 152 vanliga strider, 5 eliter och 40 bosslägen. Ett enda läge var vid sista bossen.

| Förslagssteg | Simulerade beslut inkl. bekräftelse | Godkända råd | Andra slutval än fyra × två | Räddade / förlorade strider | HP per läge | Extra drycker totalt |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 2 | 18 195 | 23 | 0 | 1 / 0 | +0,350 | −21 |
| 4 × 1 | 11 639 | 23 | 1 | 1 / 0 | +0,328 | −5 |
| 8 × 1 | 18 815 | 28 | 18 | 2 / 1 | +0,260 | +33 |
| 8 × 1 → 4 × 1 → 2 × 2 | 34 609 | 30 | 16 | 2 / 1 | +0,357 | +14 |

De sista tre kolumnerna jämför med modellens förstaval. HP-skillnaden för 4 × 2 har ett 95-procentigt intervall från +0,161 till +0,575. En enda räddad strid räcker inte för en säker bedömning av överlevnad. Tabellen gäller den träningsinriktade sökningen med separat bekräftelse. Spelande PIMC har en annan budget och en annan uppgift.

**Stegtaket.** En fortsättning i läge 245 startade vid beslut 2 911 och tog slut innan striden var avgjord. Båda spelreglerna behåller den verkliga gränsen på 3 000 beslut. Bara i utfallsmätningen spelades grenen om från samma läge med samma första drag, värld och fortsättningspolicy på en kopia med nollställt stegräkneverk. Tabellen inkluderar stridsutfallet från kopian. När hela läget tas bort förblir siffrorna för 4 × 2 och 4 × 1 oförändrade i antal räddade och förlorade strider samt summerad HP och dryckesanvändning. För de bredare sökningarna återstår en räddad och en förlorad strid.

### När modellen vill använda en dryck

Vid läge 224 ville v18583 använda Duplicator mot två Bowlbugs. Den korta sökningen valde Dexterity Potion. Den längre valde Neutralize mot Bowlbug (Rock). På 16 oberoende fortsättningar gav Neutralize 910 HP summerat efter striden mot 843 för Dexterity Potion och 714 för Duplicator. Motsvarande antal använda drycker var 16, 32 och 32.

Detta motiverade en [efterhandsanalys](evidence/pimc-guard-v18583.json). Låt förslagssteget använda två världar om modellens förstaval är en dryck eller läget gäller sista bossen. Använd annars en. På dessa lägen gav det 12 148 i stället för 18 195 simulerade beslut, 33,2 % färre, med samma slutval i samtliga 197 lägen. Regeln är vald efter att resultaten var kända. Den ändrar varken modellens poäng för drycker eller vad den får göra.

### Kontroll på senare spel med v18816

[Ett nytt prov](evidence/pimc-proposals-v18816.json) använde EMA v18816 och fast10-cards. Alla 122 frågor från v18583, v18688, v18702 och v18816 återställdes på första försöket. 85 uppfyllde sökvillkoren. De kom från 52 spel. Inget av dessa spel fanns i den tidigare panelen. Det fanns 66 vanliga strider, sju elitlägen och tolv bosslägen, två vid sista bossen. Inga fortsättningar bröts av stegtaket.

| Förslag | Simulerade beslut | Råd | Avvikande slutval mot 4 × 2 | Räddade / förlorade mot modellen | Extra HP per läge | Extra drycker totalt |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 2 | 7 856 | 14 | 0 | 0 / 0 | +0,438 | +55 |
| 4 × 1 | 4 674 | 14 | 1 | 0 / 0 | +0,602 | +71 |
| [4 × 1 med undantagen ovan](evidence/pimc-guard-v18816.json) | 4 988 | 14 | 1 | 0 / 0 | +0,602 | +71 |
| 8 × 1 | 8 428 | 21 | 12 | 7 / 0 | +0,915 | +117 |
| 8 × 1 → 4 × 1 → 2 × 2 | 15 126 | 23 | 13 | 7 / 0 | +0,876 | +122 |

De sju räddade striderna kom från två lägen. I läge 3 var de fyra första handlingarna Assassinate mot var och en av fyra Scroll of Biting. Snakebite mot mål 3 låg åtta med 0,0094 % sannolikhet. Det räddade fem av de 16 fortsättningarna jämfört med Assassinate. I läge 73 mot Soul Fysh låg Glowwater Potion sjua. Drycken räddade två fortsättningar jämfört med Dodge and Roll. Det motiverar ett försök med fler olika kort inom en given sökbudget. Dessa två lägen är exempel som inspirerade försöket och bör hållas isär från ny utvärdering.

Den enda skillnaden mellan de två korta metoderna och 4 × 2 kom i läge 5 mot Living Shield och Turret Operator. Modellen föredrog Strike, 4 × 2 valde turavslut och 4 × 1 använde Regen Potion. Alla överlevde i alla 16 världar. Drycken gav 14 extra HP i genomsnitt och kostade en dryck. Den längre sökningen vid dryck som förstaval minskade sökarbetet med 36,5 % jämfört med 4 × 2. Den påverkade inte detta beslut eftersom modellens förstaval var Strike.

I [jämförelsen av hur sökplatserna fördelas](pimc-candidates.md) prövas även ett alternativ som lägger mer av budgeten på olika kort och mindre på att prova samma kort mot flera mål.

## Leverans under verklig tidspress

[Köprovet](../experiments/silent_online/public_ppo/expert_cadence.py) använde den inspelade tidslinjen från v18702–18744 med 43 generationer, 1 056 768 PPO-beslut och 388,73 sekunder. Detta motsvarar 2 719 beslut/s inklusive uppstart. Tidpunkterna för aktörernas frågor fördelades över varje uppmätt utrullning med den vanliga slumpade startpositionen. Ett läge per aktör och generation är ett övre inflöde. Riktiga aktörer lyckas inte alltid hitta ett giltigt läge.

* Läraren körde på CPU med låg prioritet, en bana, fast9-cards, tokens4 och 4 × 2. Den laddade om samma frysta v18583-EMA var fjärde generation. Frågorna var 258 arkiverade bräden i blandad ordning. Endast testkön fick en ny tidsstämpel. De verkliga PPO-aktörerna och GPU-tränaren deltog inte i testet.
* [Mätningen](evidence/pimc-cadence-v18583.json) registrerade alla 258 erbjudanden. Nio väntande frågor ersattes av nyare. 61 passade inte för sökning. 139 klarade inte första omgången. Vid bekräftelsen bytte 15 tecken och 11 hade för låg marginal. 23 råd nådde mottagaren, som kunde använda minst ett i 34 av 43 generationer. Som mest var de sex generationer gamla, med en tillåten ålder på 32.
* Det blev tre minnespauser och ett misslyckat försök att skriva en statusrad. Ingen viktmarkör förlorades. Ett tidigare försök med samma frågor och klocka fick 18 råd men ett filfel vid överlämning. Därefter fick en låst markör två omedelbara nya skrivförsök utan väntetid. Bakgrundsbelastningen varierade. Skillnaden i antal svar kan inte tillskrivas ändringen.
* Återanvändning i högst fyra generationer gav 86 lästillfällen. Det är i snitt två par per generation, ungefär 0,008 % så många som ordinarie PPO-rader. Ett par kan få noll gradient om det redan är uppfyllt eller modellen har ändrats mycket. Testet mäter inte den verkliga kostnaden på huvudträningens GPU eller en ändring i vinstchans.

## En PPO-generation med 24 576 beslut

[Kontroll och behandling](evidence/pimc-update-v18583.json) började med samma v18583, EMA, Adam och förhandsprognos. En privat CPU-körning gav sex filer med totalt 24 576 nya beslut, 18 643 i strid och 492 etiketter för förhandsprognosen. Båda försöken använde identiska filer, fördelar, belöningar och minibatchordning. Varje försök hade två epoker och 48 Adam-steg. Kontrollen använde enbart PPO med ordinarie hjälpmål. Det andra försöket använde dessutom två råd på steg 1 och 25. Vi valde den första avläsningen med medianantalet råd bland avläsningarna med minst ett svar. Det var vid v18707 på den återspelade klockan, med v18583 som fryst lärare.

| Läge | Råd | Sannolikhet före | Efter PPO | Efter PPO och råd | Ändring i logitdifferens mot kontrollen |
|---|---|---:|---:|---:|---:|
| 97, Thieving Hopper | Strength Potion framför Deadly Poison | 3,640 % | 2,517 % | 2,740 % | +0,086 |
| 177, tre slajmfiender | Strike mot Leaf Slime (S) i stället för Twig Slime (S) | 0,177 % | 0,133 % | 0,175 % | +0,284 |

Sannolikheterna gäller den tränade råmodellen. Lärarens EMA kan ha ett annat förstaval redan före uppdateringen. Vid steg 24 var skillnaden i logitdifferens −0,073 respektive +0,221. Efter 48 steg låg båda förslagen högre än i kontrollen, men båda hade lägre sannolikhet än före uppdateringen. Inget av dem var förstaval i någon uppdatering. I de 21 andra lägena var medianen av den absoluta ändringen i logitdifferens 0,040 efter steg 48. Inget av deras förstaval skilde sig vid slutet.

I läge 97 föredrog råmodellen redan före uppdateringen Assassinate. Lärarens EMA föredrog Deadly Poison. En fördel för Strength Potion jämfört med Deadly Poison säger därför inget säkert om hur drycken står sig mot elevens eget bästa drag. I läge 177 föredrog båda i stället Twig Slime. Där räckte ett målbyte för att behålla ytterligare 79 HP summerat över 16 fortsättningar, med samma antal drycker.

Av samtliga 23 sparade lägen hade råmodellen från början samma förstaval som lärarens EMA i 17, det föreslagna draget i ett och ett annat drag i fem. Efter uppdateringen var fördelningen 18, ett och fyra i båda försöken. Den privata träningsgrenen loggar numera dessa andelar som `expert_top_original`, `expert_top_proposed` och `expert_top_other` före respektive paruppdatering. `expert_active_other` räknar andelen av samtliga parexponeringar där modellen föredrar ett tredje drag samtidigt som parförlusten är positiv. De här mätvärdena påverkar inte urval, vikt eller gradient.

Mätningen visar effekten av att lägga till två råd samtidigt i just denna uppdatering. Det går inte att separera deras effekter på delade vikter. Testet använde färska starter utan replay eller fördröjda vikter, med träning på CPU. Vinstchans, effekten av upprepad träning, responstid på GPU och avkastning per träningstimme återstår att mäta.

## När en dryck räddar HP men kanske behövs senare

[Fortsättningsprovet](../experiments/silent_online/public_ppo/expert_continuation.py) kontrollerar att varje tidigare strid kan återskapas med samma överlevnad, HP, använda drycker och antal motorkommandon. Efter den första striden samplas drag från samma frysta EMA. Alla grenar får en gemensam ny slumptalsföljd för policyvalen från den tidpunkten. Efter olika antal val kan ett visst slumptal användas i olika situationer. Varje körning behåller det ursprungliga taket på 3 000 beslut. Verifierad seger kräver att båda sista bossarna mötts.

| Utgångsläge och första handling | Vinster av 16 | Stegtak |
|---|---:|---:|
| [v18816, läge 5](evidence/pimc-continuation-v18816-5.json), Strike | 13 | 0 |
| Samma läge, avsluta turen | 14 | 0 |
| Samma läge, Regen Potion | 10 | 0 |
| [v18583, läge 97](evidence/pimc-continuation-v18583-97.json), Deadly Poison | 0 | 3 |
| Samma läge, Strength Potion | 1 | 2 |

När modellen använde Regen Potion direkt vann den en gång där turavslut förlorade och förlorade fem gånger där turavslut vann. Efter turavslut användes en Regen Potion i alla 16 fortsättningarna, varav tolv på våning 48–49. Strength Potion ökade slut-HP i den första striden med 21 summerat över 16 par, till priset av 17 ytterligare använda drycker. Underlaget räcker inte för att avgöra om något av bytena lönar sig generellt.

Detta är utvalda fall. Varje grupp om 16 världar börjar i ett enda sparat spel. PIMC varierar bland annat dold dragordning och slumptalsföljder. Tidigare genererade rum och kartor kan fortfarande vara gemensamma. Resultaten lämnas utanför träningen och används för att identifiera risker vid urval av råd. En uppföljning bör mäta skillnaden på nya spel även när kortsiktig HP ser bättre ut.

## Reproduktion

Kommandona förutsätter sparade indata. Tillfälliga mellanvikter och träningsgränser i huvudkatalogen kan rensas vid nästa EMA-utvärdering. De lokala sökproven behåller i stället frågorna under `inputs2` respektive `inputs`. Använd ett nytt arbetsnamn för nya försök. Huvudträningen behöver ingen ändring. Den separata PPO-kontrollen använder enbart CPU och råvikter, EMA och Adam från samma v18583.

```powershell
$p = 'experiments/silent_online/public_ppo'
$train = 'artifacts/public-ppo-schema13-v114-main/train'
$clock = (Get-ChildItem "$train/metrics-18702-*.jsonl").FullName
$lab = 'artifacts/schema13-pilots'
$old = "$lab/feedback-v18560"
$new = "$lab/feedback-v18816"
$ck = "$old/checkpoints"
$out = "$lab/recheck-search-18583"
$host9 = 'artifacts/pimc-restore-fast9-cards'
$host10 = 'artifacts/pimc-restore-fast10-cards'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/expert_budget.py" "$out/base" "$old/inputs2" "$ck/v18583.npz" --runtime $host9 --worlds 16 --min-gib 6.4
py -3.14 -B "$p/expert_budget_report.py" "$out/base" "$out/base.json"
py -3.14 -B "$p/expert_guard.py" "$out/base" "$old/inputs2" "$out/guard.json"
py -3.14 -B "$p/expert_budget.py" "$out/new" "$new/inputs" "$ck/v18816.npz" --runtime $host10 --worlds 16 --min-gib 6.4
py -3.14 -B "$p/expert_budget_report.py" "$out/new" "$out/new.json"
py -3.14 -B "$p/expert_guard.py" "$out/new" "$new/inputs" "$out/guard-new.json" --exclude "$out/base" "$old/inputs2"
py -3.14 -B "$p/expert_continuation.py" "$out/regen" "$out/new" "$new/inputs" "$ck/v18816.npz" --runtime $host10 --index 5
py -3.14 -B "$p/expert_continuation.py" "$out/strength" "$out/base" "$old/inputs2" "$ck/v18583.npz" --runtime $host10 --index 97
py -3.14 -B "$p/expert_cadence.py" "$out/clock" "$old/inputs2" "$ck/v18583.npz" $clock --runtime $host9 --generations 43 --save-fixtures
py -3.14 -B "$p/expert_update.py" capture "$out/update" --checkpoints $ck
foreach ($arm in 'control','treatment') {
  .venv/cpu/Scripts/python.exe -B "$p/expert_update.py" $arm "$out/update" --checkpoints $ck --cadence "$out/clock"
}
py -3.14 -B "$p/expert_update.py" report "$out/update" --cadence "$out/clock"
```

Köprovet är beroende av faktisk schemaläggning och minneslast. För två matchade uppdateringar ska båda grenarna läsa samma klockprov och exakt samma sex lokala utrullningsfiler. Källfiler, vikter och modellens optimerartillstånd kontrolleras med SHA-256. Den privata CPU-varianten använder 64 rader per delberäkning och räknar om aktiveringar under bakåtpasset. Den gemensamma förlusten, gradientklippningen, Adam och EMA uppdateras fortfarande en gång per minibatch om 1 024 beslut.
