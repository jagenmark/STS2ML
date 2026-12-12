# När ska vi lita på ett sökråd?

I [jämförelsen av möjliga drag](pimc-candidates.md) fick vi ett konkret motexempel. Alla sju sökmetoder föreslog att avsluta turen mot Vantom. Med 128 nya fortsättningar gav turavslut nio fler dödsfall än modellens Strike. Längre simuleringar gav den tydligaste signalen om att förslaget var svagt. Här testar vi om det är värt att förlänga enbart den del som kontrollerar ett redan valt drag.

## Försöket

[Försökskoden](../experiments/silent_online/public_ppo/expert_budget.py) använder sökmotorns befintliga `StageBudget` och `Panel`. Det första steget jämför som mest sex drag med en gemensam slumpvärld. Alla grenar använder samma frysta EMA och låser samma utmanare. Referensen med fyra drag på två världar ingår separat. Vid sista bossen använder samtliga den ursprungliga budgeten.

* **Två turer** använder lärarens nuvarande kontroll på fyra nya världar med index 2–5.
* **Fyra turer** spelar samma drag, med samma fortsättningspolicy och samma fyra världar. Varje simulering fortsätter upp till fyra turer. Gränsen på 48 beslut per simulering gäller i båda fallen.
* **Båda** kräver att samma par klarar båda kontrollerna. Kostnaden för fyra turer räknas bara när tvåturstestet godkände paret. Den längre simuleringen startar från samma ursprungsläge. Inget delresultat från det korta testet används för att ändra draget.

Skillnaden i värde mellan utmanaren och modellens förstaval måste vara minst 0,005 i genomsnitt efter avdrag för ett skattat standardfel. De två kontrollerna är beroende eftersom de använder samma världar. I utvärderingen spelar vi till stridens slut på 16 andra världar. Endast första handlingen skiljer sig. Överlevnad, kvarvarande HP och dryckesförbrukning mäts separat. Alla steg räknas som om metoderna körts var för sig. Kostnaden beräknas i simulerade beslut, inklusive urval och kontroll men exklusive utvärderingen. Inget av resultaten i det här försöket används som träningsmål.

## Lägen som gav upphov till frågan

För [v19328](evidence/pimc-depth-v19328.json) kontrollerade vi alla 97 återställda frågor. I de 76 sökbara lägena stämde hela fördelningen av handlingssannolikheter och alla 152 första urval för 4 × 2 och 6 × 1 med den tidigare panelen. Vi fick också exakt samma 592 gemensamma stridsutfall. När vi bytte vilka världar som användes för bekräftelsen ändrades bara ett av besluten för 6 × 1, i läge 19. Alla 26 par från de två köproven fick nu exakt samma marginal som i den privata läraren.

| Förslag | Kontroll | Simulerade beslut | Råd | Räddade / förlorade strider | Extra HP totalt | Extra drycker totalt |
|---|---|---:|---:|---:|---:|---:|
| 4 × 2 | Två turer | 6 249 | 13 | 0 / 2 | +96 | +17 |
| 6 × 1 | Två turer | 5 895 | 17 | 2 / 2 | +310 | +39 |
| 6 × 1 | Fyra turer | 7 528 | 12 | 2 / 0 | +316 | −7 |
| 6 × 1 | Båda | 7 780 | 11 | 2 / 0 | +322 | −7 |

De sista tre kolumnerna jämför med modellens förstaval. Längre kontroll ändrade sju beslut jämfört med 6 × 1 och två turer. I det kända Vantom-läget sjönk marginalen från +0,0094 till −0,0029. Den längre kontrollen släppte fortfarande igenom Noxious Fumes mot två Myte och Duplicator mot Globe Head. Båda extra överlevda striderna jämfört med den kortare kontrollen kom från Vantom. Den extra kostnaden var 27,7 %.

## Nya spel

I [andra provet](evidence/pimc-depth-v19456.json) användes 34 stridsstarter och 33 pågående strider från v19374 och v19456 med EMA v19456. De 35 ursprungsspelen var skilda från samtliga tidigare 323 spel i de fyra panelerna från v18583, v18816, v19072 och v19328. Av 67 lägen gick 49 vidare till sökning. Dessa kom från 28 spel och omfattade 36 vanliga strider, tre elitlägen och tio bosslägen. Inga försök saknades eller nådde stegtaket.

| Förslag | Kontroll | Simulerade beslut | Råd | Räddade / förlorade strider | Extra HP totalt | Extra drycker totalt |
|---|---|---:|---:|---:|---:|---:|
| 4 × 2 | Två turer | 5 082 | 12 | 3 / 0 | +479 | −34 |
| 6 × 1 | Två turer | 3 896 | 10 | 3 / 0 | +424 | −29 |
| 6 × 1 | Fyra turer | 5 055 | 7 | 3 / 0 | +456 | −29 |
| 6 × 1 | Båda | 5 221 | 7 | 3 / 0 | +456 | −29 |

Fyra turers kontroll kostade 29,7 % fler simulerade beslut än två turer med samma första urval. Tre råd föll bort. Mot två Corpse Slug sparade modellen totalt 42 HP genom att hålla fast vid Neutralize. Mot Devoted Sculptor gick tio HP förlorade och mot Aeonglass blev utfallet oförändrat. Netto blev det +0,041 HP per sökbart läge med parat 95-procentigt intervall −0,037 till +0,164 vid omsampling av hela spel. Antalet överlevda strider och förbrukade drycker var oförändrat.

Referensen 4 × 2 gav här sammanlagt 23 fler HP och använde fem färre drycker än 6 × 1 med fyra turers kontroll i de 784 parade uppföljningarna. Den krävde 27 ytterligare simulerade beslut över hela provet. Med så små skillnader och så få ändrade val behåller vi 4 × 2 med två turer som grundinställning. Både fyra turer och dubbla kontroller finns enbart i mätverktyget.

### Ytterligare 19 spel

[Provet vid v19584](evidence/pimc-depth-v19584.json) innehöll 17 stridsstarter och 17 pågående strider. Inget av spelen fanns i de fem tidigare panelerna. Av de 34 frågorna gick 20 från 14 spel vidare till sökning. Elva var vanliga strider, en gällde en elit och åtta kom från bossar, däribland ett läge vid sista bossen. Alla försök lyckades och alla uppföljningar nådde stridsslut.

| Förslag | Kontroll | Simulerade beslut | Råd | Räddade / förlorade strider | Extra HP totalt | Extra drycker totalt |
|---|---|---:|---:|---:|---:|---:|
| 4 × 2 | Två turer | 2 046 | 5 | 0 / 0 | +263 | −5 |
| 6 × 1 | Två turer | 1 722 | 4 | 0 / 0 | +264 | −5 |
| 6 × 1 | Fyra turer | 2 306 | 3 | 0 / 0 | +201 | −5 |
| 6 × 1 | Båda | 2 180 | 2 | 0 / 0 | +216 | −5 |

Fyra turer ändrade tre av valen jämfört med två turer för 6 × 1. I det första elitläget försvann ett råd som sparade totalt 50 HP. Skillnaden på hela panelen var −0,197 HP per uppföljning med parat 95-procentigt intervall −0,599 till +0,011 vid omsampling av hela spel.

Över de **båda nya panelerna** blev den längre kontrollen 31,0 % dyrare för 6 × 1. Den ändrade inga överlevnadsutfall och kostade totalt 31 HP i 1 104 parade uppföljningar. 6 × 1 med kort kontroll krävde 5 618 simulerade beslut mot 7 128 för 4 × 2, en besparing på 21,2 %. Den gav sammanlagt 54 färre HP och kostade fem fler drycker. Båda metoderna vann tre extra strider, alla i samma läge. Vi kan därför testa den billigare metoden i en separat körning men har för lite stöd för att ersätta grundinställningen. Siffrorna avser sökarbete. Motorstart, hantering av kön och PPO ligger utanför detta mått.

## När modellen ger nästan all sannolikhet till fel drag

Vid v19456 i läge 9 hade Silent 22 HP mot två Chomper i akt 2. EMA-modellen lade 98,54 % på Footwork och 0,62 % på Power Potion. Råmodellen lade 99,10 % respektive 0,32 % på samma drag. Samtliga fyra sökmetoder föreslog drycken.

I [128 nya parade fortsättningar](evidence/pimc-horizon-v19456-9.json) överlevde modellen 106 gånger med Power Potion och 87 med Footwork. Drycken räddade 22 strider och förlorade tre. Skillnaden blev +14,84 procentenheter med parat 95-procentigt intervall +7,81 till +21,88. Det intervallet gäller endast nya slumpvärldar från detta specifika läge. Vi såg +2,87 HP per strid och 56 extra förbrukade drycker totalt. Med Footwork först använde modellen ofta drycken senare under striden.

När vi [spelade vidare de ursprungliga 16 paren](evidence/pimc-continuation-v19456-9.json) till slutet vann ingen av grenarna ett helt spel. Inget spel avbröts vid stegtaket. Summan av slutvåningarna var 441 med drycken och 438 med Footwork. Det finns stöd för en lokal taktisk fördel. Hur den påverkar chansen att klara hela spelet är öppet.

Det här är ett skäl att lämna plats för stickprov på vanliga strider också när förstavalet har hög sannolikhet. En absolut gräns vid 90 % för sådana strider hade tagit bort det enda läget där sökningen ändrade överlevnaden i de två nya panelerna. Vi har inte ändrat reglerna för bossar.

## Hinner råden fram?

Vi använde 66 av de 67 frågorna från v19456-panelen, sex per generation, och samma frysta EMA v19456. Tidpunkterna hämtades från v19376–19386 i huvudkörningen. De elva generationerna inklusive den sista uppdateringen tog tillsammans 90,05 sekunder enligt den sparade tidsplanen. [Köprovet](../experiments/silent_online/public_ppo/expert_cadence.py) kör en riktig lågprioriterad CPU-process i en privat katalog. Klockan för uppdateringarna är inspelad och vikterna konstanta. Provet mäter om råd hunnit fram vid avläsningen. En eventuell inverkan på träningshastigheten behöver mätas separat.

* [Med en gemensam statusfil](evidence/pimc-cadence-v19456-6x1.json) misslyckades två statusuppdateringar. Överlämning av vikter rapporterade noll fel. Sökprocessen registrerade 66 frågor, varav tre hann ersättas.
* [Med separata statusfiler](evidence/pimc-cadence-v19456-6x1-snapshots.json) publicerades 65 statusrapporter utan rapporterade skrivfel. Sökprocessen registrerade 65 frågor, varav fyra hann ersättas. [StatusWriter](../experiments/silent_online/public_ppo/expert_service.py) ger varje ny rapport ett eget namn och behåller de två senaste fullständiga filerna. En äldre låst fil tas bort vid ett senare försök.
* **Båda försöken** levererade samma nio unika råd med identiska kontrollsummor för de komprimerade paren. Råd var tillgängliga vid nio av elva avläsningar, med totalt 28 användningar och en maximal ålder på sju generationer. Alla nio återgav sina sökmarginaler exakt i panelen. Inga råd avvisades på grund av ålder eller felaktig identitet.

Medianförseningen var under en millisekund i båda fallen men den största förseningen steg från 0,04 till 1,96 sekunder i det andra försöket. Vi kan inte dra någon slutsats om orsaken från de här två körningarna. Den nya statusfilen löser läslås på Windows utan att införa en väntan för träningen. Fler samtidiga läsare, resurstryck och andra ankomsttider kan fortfarande ändra vilka frågor som hinner behandlas.

## Skydd vid samtidig träning

Efter köproven inträffade en omstart i huvudkörningen när Windows hade gott om fysiskt minne men lite utrymme för nya minnesåtaganden. [Läraren](../experiments/silent_online/public_ppo/expert_service.py) och [de separata mätverktygen](../experiments/silent_online/public_ppo/decision_panel.py) använder nu samma kontroll. Läraren stänger sin motor när ledigt RAM eller återstående utrymme för reserverat minne går under 6 GiB. Efter en paus behöver båda gränserna klaras vid två avläsningar med två sekunders mellanrum. `memory_pauses_ram` och `memory_pauses_commit` räknar vilken gräns som startade pausen. Huvudträningen har egna minnesgränser.

### Smälta reliker från Toy Box

En relik som har smält kan ha kvar en räknare som saknas i den vanliga sparfilen. Spelets synliga tal kan dessutom vara resten efter division med tre. [Överlämningen](../experiments/silent_online/public_ppo/expert_stream.py) använder därför den interna räknaren vid kartläget, i samma ordning och format som [den ordinarie återställningen](../experiments/silent_online/public_ppo/rollout.py). Värden för dessa sju reliktyper får bara skickas till en PIMC-motor med `melted_turn_counters=1`. En äldre motor hoppar över den berörda frågan och rapporterar `unsupported_counter`. Sparfil, råa räknare och kommandon ingår aldrig i ett träningspar.

Vid beslut 389 och 650 i det sparade spelet 5350012 var Ornamental Fan smält och räknaren 1. I det tidigare försöket återkom 0 efter återläsning. Med fast15-cards motsvarade båda de konverterade filerna motorns egna kontrollpunkter. Två återläsningar per läge, med sex respektive ett kommando efter kartläget, gav identiska offentliga observationer i alla fyra fallen. Fast12-cards avvisades i båda fallen innan återläsning. Den här kontrollen gäller överlämningen. Sökresultaten ovan kommer fortfarande från fast12-cards.

## Håller råden när spelaren förändras?

I [omprovet med EMA v19771](pimc-transfer.md) återvände vi till två kända förbättringar och ett bakslag. Överlevnadsvinsten med omedelbar Power Potion mot Chomper sjönk från 19 till tre strider av 128. Den senare spelaren började fortfarande med Footwork. Nu använde den en dryck även i dessa 128 fortsättningar. Mot Scroll of Biting hittade sökningen två vägar till samma synliga läge.

## Reproduktion

De lokala försöken använde fast12-cards för sökning. Frågorna vid v19456 och v19584 togs fram med fast12 och tokens7. För v19328 beskrivs insamlingen och dess två köprov i [jämförelsen av möjliga drag](pimc-candidates.md). Använd en separat katalog för varje ny mätning. Jämförelse med gamla körningar kräver att deras sparade frågor och vikter finns kvar. Kontrollsummor avser originalfilerna i försökskatalogerna innan Git eventuellt ändrar radsluten.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$src = "$lab/confirm-depth"
$prev = "$lab/variants-v19328"
$new = "$lab/recheck-depth"
$rt = 'artifacts/pimc-restore-fast12-cards'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:DOTNET_TieredCompilation = '0'
py -3.14 -B "$p/expert_budget.py" "$new/trial-19328" "$prev/inputs" "$prev/v19328.npz" --runtime $rt --worlds 16 --depths
py -3.14 -B "$p/expert_budget_report.py" "$new/trial-19328" "$new/checked-19328.json" --check-first-pass "$prev/new" --check-cadence "$prev/clock-4x2" "$prev/clock-6x1"
foreach ($v in 19456,19584) {
  py -3.14 -B "$p/expert_budget.py" "$new/trial-$v" "$src/inputs-$v" "$src/v$v.npz" --runtime $rt --worlds 16 --depths
  py -3.14 -B "$p/expert_budget_report.py" "$new/trial-$v" "$new/depth-$v.json"
}
py -3.14 -B "$p/expert_horizon.py" "$new/horizon-9" "$new/trial-19456" "$src/inputs-19456" "$src/v19456.npz" --runtime $rt --index 9 --worlds 128
py -3.14 -B "$p/expert_continuation.py" "$new/full-9" "$new/trial-19456" "$src/inputs-19456" "$src/v19456.npz" --runtime $rt --index 9
py -3.14 -B "$p/expert_cadence.py" "$new/clock" "$src/inputs-19456" "$src/v19456.npz" "$src/clock-19376-19386.jsonl" --generations 11 --runtime $rt --proposal 6x1 --save-fixtures
py -3.14 -B "$p/expert_budget_report.py" "$new/trial-19456" "$new/checked-19456.json" --check-cadence "$new/clock"
```
