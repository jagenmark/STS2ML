# Vilka drag behöver PIMC hinna pröva?

Träningens sökprocess har två uppgifter. Den ska hitta ett bättre drag än EMA-modellens förstaval och kunna upprepa fördelen i nya slumpvärldar. Ett sällsynt drag som aldrig får en första simulering kan inte ta sig vidare till bekräftelsen. Två [tidigare exempel](pimc-feedback-scale.md) var Snakebite mot Scroll of Biting och Glowwater Potion mot Soul Fysh.

## Försök med samma antal platser

[Förslagssteget](../experiments/silent_online/public_ppo/expert_budget.py) kan jämföra den vanliga rangordningen med ett alternativ i en separat mätning. Båda behåller modellens förstaval. I alternativet summeras sannolikheterna för samma offentliga kortvariant över mål och kopior. Två kort med olika kostnad, uppgradering, förtrollning eller något annat synligt fält utöver index förblir olika varianter. Samma princip används för drycker. För varje grupp går det högst rankade draget först. Om det finns platser kvar fylls de i modellens vanliga ordning.

Detta bestämmer bara vilka drag som får en simulering. Spelmotorn utför varje drag separat. Varken logiterna, dryckesmaskerna, lagliga handlingar eller ordinarie spelande PIMC ändras. Vid andra bossen i akt 3 får alla metoder identiska fyra drag på två världar. Övriga jämförelser gäller fyra, sex eller åtta drag på en värld, plus referensen fyra drag på två världar. Varje låst utmanare får samma bekräftelse på fyra nya världar. De 16 följande världarna används endast för uppföljning. [Mätmetoden](pimc-feedback-scale.md) anger hur stegtaket, delade simuleringar och beroenden inom ett spel hanteras.

## Två kända missar vid v18816

I [omprovet med fast11-cards](evidence/pimc-variants-v18816.json) stämde alla 122 ingångslägen, de 255 jämförbara sökbesluten och 704 stridsutfall exakt med fast10-cards. De 255 besluten är de tre gemensamma metoderna 4 × 1, 4 × 2 och 8 × 1 i 85 sökbara lägen. Omprovet ändrar bara vilka ytterligare metoder som får pröva drag.

* **Läge 3.** Snakebite mot mål 3 gick från åttonde till tredje plats i förslagsordningen. Med fyra platser sparade det fem liv av 16 och 236 HP summerat över alla världar jämfört med Assassinate mot samma mål. I detta läge krävde det 145 simulerade beslut mot 189 för 8 × 1.
* **Läge 73.** Glowwater Potion gick från sjunde till sjätte plats. Här krävdes därför sex platser även efter grupperingen. Det gav två fler överlevda strider av 16 och kostade totalt 14 fler drycker än modellens förstaval.

På hela detta material behövde grupperad 6 × 1 totalt 7 189 simulerade beslut mot 8 428 för vanlig 8 × 1. Båda räddade sju strider i de två exemplen, men den grupperade metoden förbrukade 21 fler drycker på hela materialet. Dessa spel gav upphov till idén. De är därför en kontroll av hur den fungerar, med separata spel för bedömning av nyttan.

## Nya spel vid v19072

[Underlaget](evidence/pimc-variants-v19072.json) kommer från träningsgränserna v18884, v18944 och v19072. Det fanns 55 lägen från stridsstarter och 52 mitt i strider. De härrörde från 56 olika spel. Inget av spelen fanns i de två tidigare panelerna på 262 respektive 122 lägen. EMA v19072 med fast11-cards klarade samtliga 107 frågor utan omförsök. Av dem gick 84 lägen från 46 spel vidare till sökning. Dessa omfattade 70 vanliga strider, tre elitlägen och elva bosslägen, två vid sista bossen. Inga fortsättningar bröts av stegtaket.

| Förslagssteg | Simulerade beslut | Råd | Ändrade slutval mot 4 × 2 | Extra HP per läge | Extra drycker totalt |
|---|---:|---:|---:|---:|---:|
| 4 × 2 | 7 441 | 15 | 0 | +0,371 | +73 |
| 4 × 1 | 4 751 | 14 | 4 | +0,376 | +59 |
| 4 × 1, olika varianter | 4 825 | 14 | 6 | +0,467 | +53 |
| 6 × 1 | 6 633 | 18 | 9 | +0,510 | +81 |
| 6 × 1, olika varianter | 6 655 | 20 | 10 | +0,464 | +89 |
| 8 × 1 | 7 912 | 17 | 8 | +0,424 | +71 |
| 8 × 1, olika varianter | 7 806 | 19 | 10 | +0,378 | +79 |

HP och drycker jämförs med modellens förstaval. Alla metoder räddade en strid och förlorade tre jämfört med modellen i 84 × 16 parade utfall. Alla fyra skillnaderna kom från samma bossläge. Med fyra platser gav grupperingen 35,2 % mindre sökarbete än 4 × 2, men 1,6 % mer än vanliga 4 × 1. Dessa andelar gäller antalet simulerade beslut inklusive bekräftelsen. De säger inget om total väggtid.

### Vad ändrades med fyra platser?

Grupperingen bytte ut minst ett prövat drag i 38 av 84 lägen. Två av de slutliga valen ändrades jämfört med vanlig 4 × 1.

* I läge 69 mot tre Exoskeleton behöll den grupperade sökningen modellens Strike mot mål 2. Den andra sökningen bytte till Strike mot mål 0. Att behålla det första valet gav 37 ytterligare HP summerat över 16 världar.
* I läge 78 mot Twig Slime och Flyconid hittade den grupperade sökningen Neutralize mot Flyconid. Ursprungligt förstaval var Pounce mot Twig Slime. Skillnaden blev 85 HP och sex färre drycker summerat över 16 världar.

Det motsvarar i genomsnitt +0,091 HP per sökbart läge med ett parat 95-procentigt intervall från 0 till +0,245 vid omsampling av hela ursprungsspel. Vid sex och åtta platser blev det i stället fyra ändrade slutval per bredd och −0,046 HP per läge. Att ändra urvalet kan tränga undan ett bättre mål för samma kort. Med så få förändrade beslut är inget alternativ en tydlig vinnare.

## Ett tredje prov på v19328

I [den nya panelen](evidence/pimc-variants-v19328.json) kom 49 lägen från stridsstarter och 48 från pågående strider. De hämtades från v19142, v19200 och v19328. Inget av de 53 spelen fanns i de tre tidigare panelerna. Alla 97 frågor gick att återställa på första försöket. Vi använde EMA v19328 och fast12-cards. I 76 lägen från 45 spel blev det sökning. Dessa omfattade 63 vanliga strider, två elitlägen och elva bosslägen inklusive ett vid sista bossen. Inga fortsättningar bröts av stegtaket.

| Förslagssteg | Simulerade beslut | Råd | Ändrade slutval mot 4 × 2 | Räddade / förlorade strider | Extra HP per läge | Extra drycker totalt |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 2 | 6 278 | 13 | 0 | 0 / 2 | +0,079 | +17 |
| 4 × 1 | 4 069 | 12 | 1 | 0 / 2 | +0,041 | +17 |
| 4 × 1, olika varianter | 4 450 | 14 | 3 | 0 / 2 | +0,026 | +28 |
| 6 × 1 | 5 920 | 18 | 7 | 2 / 2 | +0,249 | +34 |
| 6 × 1, olika varianter | 6 083 | 20 | 10 | 2 / 3 | +0,273 | +65 |
| 8 × 1 | 7 500 | 21 | 11 | 2 / 3 | +0,335 | +79 |
| 8 × 1, olika varianter | 7 558 | 24 | 14 | 3 / 5 | +0,214 | +122 |

De tre sista kolumnerna jämför med EMA-modellens förstaval i 76 × 16 parade utfall. I det här provet använde metoden med flest bekräftade råd också flest extra drycker. Antalet råd räcker därför inte för att välja metod.

### Sex drag på en värld

På de tre panelerna från v18816, v19072 och v19328 behövde vanlig 6 × 1 sammanlagt 19 341 simulerade beslut och gav 55 råd. För 4 × 2 var siffrorna 21 575 och 42. Det är 10,4 % färre simulerade beslut. Metoden med sex drag lämnade i genomsnitt 0,268, 0,139 respektive 0,170 extra HP per läge, med 21, 8 respektive 17 fler använda drycker. De tre parade 95-procentiga intervallen för HP omfattar alla noll. På v19328 var intervallet −0,062 till +0,457. Skillnaden i överlevnad var sammanlagt sju strider fördelade på endast tre lägen. Panelerna användes för att välja vilken metod vi skulle gå vidare med.

[Den privata läraren](../experiments/silent_online/public_ppo/expert_service.py) kan nu startas med `PUBLIC_PIMC_TEACHER_PROPOSAL=6x1` tillsammans med `PUBLIC_PIMC_FEEDBACK=shadow` eller `train` i ett separat försök. Grundinställningen är fortfarande `4x2`. Ingen av dessa inställningar har aktiverats i huvudträningen. Läraren använder sökmotorns `StageBudget` med oförändrad budget för sista bossen. Den provar högst sex drag på värld 0 eller fyra på världarna 0–1. Sedan fryser den utmanaren och prövar samma par på världarna 2–5. Filerna och valet av metod kontrolleras vid omstart. Utan den extra inställningen gäller samma protokoll som tidigare.

### Hur många råd når eleven i tid?

Den privata processen fick samma 96 av panelens 97 frågor i samma ordning, med EMA v19328 och fast12-cards. Tidslinjen från v19142–19157 motsvarar 393 216 beslut på 137,90 sekunder. Träningskön spelades upp i realtid med ett erbjudande per aktör och generation. Den använde endast egna filer. Läraren laddade om samma frysta modell var fjärde generation. Proven kördes i följd under varierande bakgrundsbelastning.

| Första steg | Mottagna frågor | Ersatta i kön | Olika råd hos eleven | Användningar | Avläsningar med råd | Högsta ålder |
|---|---:|---:|---:|---:|---:|---:|
| [4 × 2](evidence/pimc-cadence-v19328-4x2.json) | 95 | 4 | 10 | 37 | 16 / 16 | 6 generationer |
| [6 × 1](evidence/pimc-cadence-v19328-6x1.json) | 96 | 1 | 16 | 54 | 16 / 16 | 7 generationer |

Ett råd kan användas högst fyra gånger. Åldern räknas från den äldre av frågans och lärarens generation. Alla avlästa råd var giltiga. I [efterkontrollen](evidence/pimc-variants-v19328.json) matchade sannolikheterna för alla handlingar, ursprungsdrag, låst utmanare och första uppmätta värdeskillnad exakt i alla 10 respektive 16 fall. Alla dessa par klarade även panelens bekräftelse. Grupperna med bekräftelsevärldar 2–5 och 4–7 har två världar gemensamt och är därför inte oberoende prov. Kontrollen avser enbart par som faktiskt användes. Ett förslag som försvann före läsningen är inte med.

Första provet fick en minnespaus. Tidpunkten för de simulerade händelserna avvek som mest med 2,11 respektive 1,18 sekunder och i median med mindre än en millisekund i båda fallen. Det här visar att en sökprocess kan hålla igång ett flöde av nya råd vid de uppmätta intervallen. Det räcker inte för att avgöra hur många fler råd en viss metod ger per sekund i drift, hur GPU-träningen påverkas eller om råden förbättrar spelstyrkan.

Två respektive en statusuppdatering misslyckades. Ingen överlämning av vikter rapporterade fel. Efter provet infördes en kort väntan vid läslås enbart för sökprocessens statusfil. I ett separat Windows-prov gick det att byta ut filen efter att läsaren släppt den vid det första omförsöket. Den ordinarie träningsprocessen gör fortfarande sina skrivförsök utan väntan.

I [omprovet med ny statusrapportering och en längre kontroll av råden](pimc-confirmation.md) testade vi även två nya paneler och följde upp ett avgörande dryckesval från v19456.

## Hinner råden fram vid den nya takten från v20492?

Vi spelade upp de första 16 uppdateringarnas tidpunkter från fast17, v20492–20507. Samma 393 216 beslut som i föregående prov tog nu 119,20 sekunder från första utskick till sista GPU-uppdatering. En privat CPU-process fick de tidigare 96 frågorna i samma ordning med frysta EMA-vikter från v19328 och PIMC-motorn fast16-cards. Bara tidslinjen kommer från den nya huvudträningen. Läraren fick samma inställning för lägereldar som huvudträningen. Inga råd skickades till den riktiga eleven.

| Förslag | Mottagna frågor | Ersatta | Olika råd hos eleven | Användningar | Avläsningar med råd | Högsta ålder |
|---|---:|---:|---:|---:|---:|---:|
| [4 × 2](evidence/pimc-cadence-v20492-4x2.json) | 96 | 3 | 13 | 42 | 16 / 16 | 7 generationer |
| [6 × 1](evidence/pimc-cadence-v20492-6x1.json) | 88 | 20 | 12 | 35 | 10 / 16 | 6 generationer |

Antalet mottagna frågor omfattar även sådana som senare ersattes i kön. I andra provet pausade läraren två gånger på grund av lite ledigt systemminne. Det första hade inga minnespauser. Variationen i belastning innebär att skillnaden i leveranstakt inte kan tillskrivas sökbudgeten. Ingen överlämning av vikter rapporterade fel.

I [efterkontrollen](evidence/pimc-cadence-verified-v20492.json) stämde alla mottagna par med [den tidigare djupstudien](evidence/pimc-depth-v19328.json) för samma läge, viktfil och sökbudget. Vi verifierade sannolikheterna för samtliga drag, förstaval, utmanare, första värdeskillnad och marginalen från samma fyra kontrollvärldar. Alla 13 respektive 12 råd fick därefter varsin jämförelse med förstavalet på de 16 tidigare sparade fortsättningarna per läge. Vi räknade varje råd en gång även när eleven fick det flera gånger.

* 4 × 2 hade två färre överlevda strider, 96 mer HP totalt och 17 fler använda drycker.
* 6 × 1 räddade två strider och förlorade två. Det blev 256 mer HP totalt och 40 fler använda drycker.
* Båda skickade vidare det skadliga turavslutet mot Vantom, läge 69. Där uppstod båda extra förlusterna i respektive prov.

Kön kunde leverera råd även vid den nya takten. Utfallet visar samtidigt risken med att låta en kort sökning styra inlärningen. Uppföljningarna är tidigare simuleringar från samma lägen. De mäter varken effekten av att träna på råden eller hur en föränderlig lärare påverkar vinstchansen.

### Kontrollera leveranserna

Kör följande i en separat PowerShell-process. Låt det första försöket avslutas innan nästa startar. Välj ett nytt `$out` för varje omkörning. Leveranstider och vilka frågor som hinner fram kan variera.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$here = "$lab/variants-v19328"
$out = "$lab/recheck-clock-v20492"
$clock = (Get-ChildItem 'artifacts/public-ppo-schema13-v114-main/train' -Filter 'metrics-20492-*.jsonl').FullName
$rt = 'artifacts/pimc-restore-fast16-cards'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_COMMIT_SMITH = '1'
foreach ($mode in '4x2','6x1') {
  py -3.14 -B "$p/expert_cadence.py" "$out/clock-$mode" "$here/inputs" "$here/v19328.npz" $clock --runtime $rt --save-fixtures --generations 16 --proposal $mode
}
py -3.14 -B "$p/expert_budget_report.py" "$lab/confirm-depth/trial-19328" "$out/check.json" --check-cadence "$out/clock-4x2" "$out/clock-6x1" --cadence-runtime $rt
```

Utan `--cadence-runtime` krävs samma motor och aktör som i referensförsöket. Den uttryckliga flaggan kontrollerar i stället den angivna motorn, dess manifest och aktör mot leveransprovet. Den kräver också gemensamma kontrollvärldar, exakta marginaler och fullföljda strider. Den sparade efterkontrollen innehåller de nya leveransraderna och identiteten för den redan arkiverade djupstudien.

## Vilket drag håller hela striden?

[Horisontprovet](../experiments/silent_online/public_ppo/expert_horizon.py) låser PIMC-rådet och EMA-modellens förstaval. Om råmodellen från samma checkpoint väljer ett tredje drag ingår även det. Nya slumptalsfrön används för detta prov. De får inte finnas i förslaget, bekräftelsen eller de 16 tidigare uppföljningarna. Inom varje nytt förlopp får alla drag samma startvärld. Alla grenar följer sedan samma giriga EMA-policy. Resultaten gäller enbart valet av första handling.

Två och fyra turer avser gränsen för att lämna över till värdefunktionen. Sökningen slutar också vid stridens slut eller efter 48 beslut. Poängen inkluderar belöningar och modellens skattade återstående värde. Den kan påverkas av bland annat kvarvarande drycker. Den är varken HP eller sannolikheten att överleva. En separat simulering spelar hela striden. En oavslutad sådan avbryter mätningen. Intervallen nedan bygger på 20 000 parade omsamplingar av slumpvärldar vid samma läge. De fångar inte variation mellan olika spellägen eller systematiska fel i spelets simulering.

### Soul Fysh, v19072

Alla sju metoder föreslog Strike framför Backstab. I de första 16 förloppen överlevde Strike åtta gånger och Backstab tio. Det var därför vi valde att granska just denna strid.

I [256 nya parade förlopp](evidence/pimc-horizon-v19072-0.json) överlevde Strike 167 gånger och Backstab 169. Strike räddade 27 strider och förlorade 29 där Backstab vann. Skillnaden var −0,78 procentenheter med intervall −6,25 till +5,08. När död räknas som noll HP gav Strike +0,78 HP i genomsnitt med intervall −0,42 till +1,98. Skillnaden i dryckesanvändning var en enda dryck totalt.

Sökpoängen gynnade Strike med +0,012 efter två turer och +0,040 efter fyra. I båda fallen låg medelskillnadens intervall över noll. Sökningens positiva värdeskillnad innebär här ingen säker förändring i överlevnad. För att avgöra om den värderar resten av spelet korrekt krävs uppföljning även efter bossen.

### Thieving Hopper, v18583

I [128 nya förlopp](evidence/pimc-horizon-v18583-97.json) överlevde alla tre inledningar varje gång. Strength Potion gav i snitt +0,52 HP jämfört med både Deadly Poison och Assassinate, med intervall +0,23 till +0,87. Modellen använde sammanlagt 128 drycker när den inledde med Strength Potion och en enda efter respektive kortöppning. Sökpoängen gynnade drycken med +0,049 efter två turer och +0,029 efter fyra. Hur drycken påverkar återstående spel kan inte avgöras från denna strid ensam.

### Fyra Scroll of Biting, v18816

I [128 nya förlopp](evidence/pimc-horizon-v18816-3.json) överlevde Snakebite mot mål 3 samtliga strider. Assassinate mot samma mål överlevde 96. Skillnaden var +25,0 procentenheter med intervall +18,0 till +32,8. Snakebite lämnade mer HP i samtliga 128 par, i snitt +15,51 HP. Modellen hade inga drycker. Sökpoängen gynnade Snakebite med +0,047 efter två turer och +0,071 efter fyra.

I [de första 16 världarna spelade till slutet](evidence/pimc-continuation-v18816-3.json) nådde Snakebite första bossen i akt 3 alla 16 gånger och Assassinate elva. Båda grenarna förlorade alla 16 spel. Ingen nådde stegtaket. Den stora taktiska förbättringen i den här handen räckte alltså inte till en enda extra helvinst i det begränsade provet.

I [omprovet med EMA v19200](evidence/pimc-horizon-v18816-3-at-v19200.json) ändrade vi bara vilken modell som värderar och spelar vidare från respektive första handling. Sökförslaget från v18816 förblev låst. Samma 128 startvärldar användes igen. Världarna är därmed parade över både handling och modellversion.

| Fortsättningspolicy | Snakebite, överlevda | Assassinate, överlevda | HP-vinst per par | Snakebites sannolikhet mot mål 3 |
|---|---:|---:|---:|---:|
| EMA v18816 | 128 | 96 | +15,51 | 0,0094 % |
| EMA v19200 | 128 | 126 | +11,75 | 0,0015 % |

Den nyare modellen hanterade följderna av Assassinate bättre, men gav ännu mindre sannolikhet till Snakebite mot mål 3. Även med den nyare modellen lämnade Snakebite mer HP i vart och ett av de 128 paren. Ingen helvinst har tillgodoräknats för detta. Resultatet visar en kvarstående miss i en specifik hand. Det säger inte hur ofta den uppträder.

Med [sex platser i vanlig ordning](evidence/pimc-horizon-v18816-3-six.json) kom Snakebite inte med. I stället vann Defend mot Assassinate. Med v18816 överlevde Defend 126 av 128 strider och lämnade i snitt 9,26 extra HP. Detta omprov använde fast12-cards. Kontrollgrenen med Assassinate återskapade varje enskilt utfall och varje kort värdering från det tidigare provet i fast11-cards. Med samma modell och världar gav Snakebite i genomsnitt ytterligare 6,25 HP jämfört med Defend, med mer HP i alla 128 paren. Detta specifika fall hade redan påverkat idén om gruppering.

### Glowwater Potion mot Soul Fysh, v18816

[Drycken jämfört med Dodge and Roll](evidence/pimc-horizon-v18816-73.json) gav 128 mot 123 överlevda strider, +3,86 HP per förlopp och 118 fler använda drycker totalt. [Med v19200 som fortsättningspolicy](evidence/pimc-horizon-v18816-73-at-v19200.json) blev det 128 mot 124 överlevda, +3,54 HP och 121 fler drycker. Båda modellerna gav drycken plats sju.

I [de 16 ursprungliga världarna](evidence/pimc-continuation-v18816-73.json) vann Glowwater Potion nio hela spel och Dodge and Roll tio. Fyra vinster tillkom och fem försvann. Inget spel nådde stegtaket. Med så få spel går det inte att avgöra om drycken i genomsnitt borde användas direkt.

### Fem lägen där överlevnaden skilde sig på v19328

Alla fem lägen där någon av de sju metoderna gav en annan överlevnad än modellen under de första 16 förloppen spelades om på 128 nya världar vardera. Fyra olika spel ligger bakom dessa lägen. Överlevnad anges som råd respektive modell. HP är skillnaden per par med noll för den som dör. Drycker är skillnaden i antalet användningar summerat över 128 par.

| Läge | Råd | Modellens drag | Överlevda | HP | Drycker |
|---|---|---|---:|---:|---:|
| [12, två Myte](evidence/pimc-horizon-v19328-12.json) | Noxious Fumes | Backstab mot mål 1 | 128 / 122 | +7,27 | −68 |
| [51, Globe Head](evidence/pimc-horizon-v19328-51.json) | Duplicator | Leg Sweep | 128 / 126 | +7,23 | +92 |
| [69, Vantom](evidence/pimc-horizon-v19328-69.json) | Avsluta turen | Strike | 119 / 128 | −7,02 | 0 |
| [58, Knowledge Demon, tur 1](evidence/pimc-horizon-v19328-58.json) | Attack Potion | Deadly Poison | 113 / 113 | −0,10 | +112 |
| [8, Knowledge Demon, tur 4](evidence/pimc-horizon-v19328-8.json) | Attack Potion | Slice | 124 / 119 | +2,05 | +118 |

Modellen satte 0,64 % på Noxious Fumes som första drag och 83,19 % på Backstab mot mål 1. Sökningen med sex drag hittade Noxious Fumes och Duplicator. Ingen av de två första metoderna med fyra drag hittade dessa råd. Överlevnadsvinsten för Duplicator var liten och låg inom mätosäkerheten.

Alla sju metoderna föreslog turavslut mot Vantom. Den korta värderingen hade positiv marginal i panelens fyra bekräftelsevärldar, men i de nya 128 världarna blev medelskillnaden efter två turer −0,041, med intervall −0,112 till +0,019. Efter fyra turer blev den −0,095 med intervall −0,161 till −0,039. Råmodellen och EMA-modellen valde olika kopior av Strike. Båda kopiorna gav samma antal överlevda strider och samma summa HP.

De två lägena mot Knowledge Demon delar kartinträde och de tidigare handlingarna fram till tur 1. På tur 4 fanns drycken fortfarande kvar. Båda lägena gav ett positivt modellvärde för drycken även efter fyra turer. På tur 1 saknades ändå en synlig fördel i HP eller överlevnad vid stridens slut. På tur 4 bytte skillnaden i överlevnad tecken jämfört med det första lilla provet. Att använda drycken på tur 1 och vänta med den till tur 4 har inte jämförts direkt från ett och samma startläge.

### Val av mål för Strike, v18583

I [läget med tre slajmfiender](evidence/pimc-horizon-v18583-177.json) överlevde båda målvalen samtliga 128 strider utan drycker. Att slå mot Leaf Slime (S) i stället för Twig Slime (S) lämnade mer HP i 121 fall, mindre i fyra och lika mycket i tre. Det gav i snitt +3,96 HP med intervall +3,60 till +4,34. Detta var det andra rådet i [den privata PPO-uppdateringen](pimc-feedback-scale.md).

## Slår rådet elevens eget drag?

[Kontrollen mot eleven](../experiments/silent_online/public_ppo/expert_student.py) använder förstavalet hos råvikterna vid samma checkpoint som EMA-läraren. Den gäller alla godkända råd från metoden 4 × 2. När eleven har en egen favorit finns tre olika drag att jämföra. Vi låser rådet och prövar då även elevens val på exakt samma fyra bekräftelsevärldar. Lärarens gamla marginal måste återskapas. Den nya marginalen beräknas mot elevens drag utan ny sökning bland utmanarna.

| Lärare | Råd | Eleven föredrar EMA-valet | Föredrar redan rådet | Föredrar ett tredje drag | Rådet godkänt även mot tredje draget |
|---|---:|---:|---:|---:|---:|
| [v18583](evidence/pimc-student-v18583.json) | 23 | 16 | 2 | 5 | 3 av 5 |
| [v18816](evidence/pimc-student-v18816.json) | 14 | 13 | 0 | 1 | 0 av 1 |
| [v19072](evidence/pimc-student-v19072.json) | 15 | 13 | 0 | 2 | 2 av 2 |

Antalen på v18583 skiljer sig från [tidsprovet](pimc-feedback-scale.md) där eleven föredrog EMA-valet i 17 lägen och redan följde rådet i ett. Båda råkade ha 23 råd, men bara 19 lägen var gemensamma. I tidsprovet användes bekräftelsevärldarna 2–5 och vissa frågor ersattes i kön. I metodjämförelsen användes världarna 4–7.

Kostnaden för de åtta extra kontrollerna var 32 nya simuleringar med 262 beslut utöver den ordinarie bekräftelsen, om dess data återanvänds. Mätprogrammet spelar dessutom om originalparet för att kontrollera resultaten. I den separata utvärderingen på 16 världar måste de sparade utfallen för båda gamla drag stämma innan ett tredje drag får jämföras. Endast första handlingen skiljer sig. Alla fortsättningar i striden använder samma EMA-policy.

* Två råd fick för liten marginal. Ett fick negativ medelskillnad. Om eleven fick behålla sitt val i just dessa tre lägen blev nettoskillnaden noll i överlevnad, HP och antal drycker vid samtliga tre versioner.
* I v19072, läge 69, klarade rådet kontrollen även mot elevens val. Det kostade ändå 37 HP summerat över 16 fortsättningar jämfört med elevens val.
* Dessa 52 råd kommer från utvalda lägen. Deras nettoeffekt per strid är inte ett mått på vinstfrekvens efter träning. En parförlust flyttar två logiter relativt varandra och tvingar inte modellen att välja ett visst drag.

Utifrån detta behåller vi mätningen av elevens favorit. Ingen ny spärr införs på grund av tredjevalet.

## Hur långt räcker målet för ett råd?

För ett bekräftat par låter vi `d` vara modellens logit för rådet minus logiten för lärarens förstaval. [Parförlusten](../experiments/silent_online/public_ppo/expert_learning.py) minskar så länge elevens `d` ligger under EMA-lärarens `d + 1`. Om eleven når den nivån slutar just detta råd att ge gradient. PPO, andra råd och tidigare Adam-moment kan fortfarande flytta båda handlingarna åt båda hållen.

| Råd från | Bekräftade | Positivt mål för logitdifferensen | Aktiv gradient vid start | Aktiv trots negativt mål |
|---|---:|---:|---:|---:|
| v18583 | 23 | 5 | 20 | 15 |
| v18816 | 14 | 5 | 14 | 9 |
| v19072 | 15 | 3 | 13 | 10 |
| Totalt | 52 | 13 | 47 | 34 |

Av de 52 ursprungliga råden var 39 mål negativa. Medianen för målet var −1,40. Ett negativt mål innebär att parförlusten kan bli noll medan eleven fortfarande föredrar lärarens ursprungsdrag. Bland de 47 par som skulle ha gett gradient i den frysta råmodellen gällde det 34. Beräkningen använder den sparade EMA-läraren och råmodellen vid samma checkpoint, utan fördröjning.

För Strike mot Leaf Slime (S) var målet −4,75. Vid denna nivå har rådet bara omkring 0,86 % av sannolikheten för det ursprungliga målvalet. Vid båda exponeringarna i PPO-provet låg elevens differens mer än en enhet under målet. Förlustens lutning hade då redan nått sitt tak. Ett mål på noll ger i de två fallen samma gradient. För Strength Potion var målet redan positivt, +0,30.

### Vad händer om vi höjer negativa mål till noll?

I [försöket med första Adam-steget](evidence/pimc-objective-v18583.json) fick varje kombination av råd samma råvikter, Adam-moment och PPO-gradient från den första minibatchen på 1 024 beslut i [det större försöket](pimc-feedback-scale.md). Vi mätte de 25 olika ordnade kombinationerna från 34 avläsningar i tidsprovet. Tomma avläsningar ingår enbart i kontrollen. Varje kombination testades en gång med det tidigare målet och en gång med alla negativa mål höjda till noll, vilket motsvarar lika sannolikheter för de två handlingarna. Övriga åtgärder inklusive gradienttaket för varje råd förblev oförändrade.

[Verktyget](../experiments/silent_online/public_ppo/expert_objective.py) tar ut PPO-gradienten före klippning i en separat CPU-process. För varje jämförelse återställs vikterna och Adam. Pargradienten adderas innan nätets totala gradientnorm begränsas till 0,5. Kontrollen utan råd återgav exakt första stegets sannolikheter och logitdifferenser för alla 23 lägen. I den ursprungliga behandlingen var största avvikelsen 0,00000015 i sannolikhet och 0,000002 i logitdifferens efter avrundning uppåt. Addition av gradienterna i separata bakåtpass kan ändra avrundningen. Alla förstaval stämde.

* I 12 av de 25 kombinationerna ändrades minst en direkt pargradient. Det gällde sju olika råd i 18 av 68 förekomster. För övriga par kunde delade parametrar fortfarande ge en indirekt effekt.
* I samtliga 18 direkt påverkade fall ökade logitdifferensen mer med det högre målet. Medianen för denna extra förskjutning var +0,00475. Det motsvarar ungefär +0,48 % i relativa odds för rådet mot det ursprungliga draget, inte procentenheter i vinstchans.
* Inget förstaval ändrades mellan de två målen, vare sig på råd som användes i respektive steg eller på övriga mätta lägen. Samma 23 lägen och samma PPO-gradient återkommer i olika kombinationer. De 68 observationerna är därför beroende.

Detta motiverar inte en ändring i huvudträningen. Att höja målet ensamt har begränsad effekt när ett sällsynt drag redan får största tillåtna lutning. Längre träningsförsök behöver kontrollera såväl avkastning på nya spel som risken att förstärka råd som inte håller.

## Reproduktion

Underlaget består av lokala kopior av tidigare sparade gränser och vikter. Samtliga utdata ska ligga i egna mappar. Lägg till `--min-gib` med önskad mängd ledigt systemminne i GiB för motorproven. En ny körning med samma argument fortsätter vid nästa avslutade block om källfiler, vikter och inställningar är identiska.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots'
$src = "$lab/variants-v19072"
$old = "$lab/feedback-v18560"
$prior = "$lab/feedback-v18816"
$ck = "$old/checkpoints"
$run = "$lab/recheck-variants-19072"
$rt = 'artifacts/pimc-restore-fast11-cards'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast10').Path
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens5.dll').Path
$env:DOTNET_TieredCompilation = '0'
py -3.14 -B "$p/check_expert_stream.py" "$run/inputs" 18884 18944 19072 --boundaries $src
py -3.14 -B "$p/expert_budget.py" "$run/new" "$run/inputs" "$src/v19072.npz" --runtime $rt --worlds 16 --variants
py -3.14 -B "$p/expert_budget_report.py" "$run/new" "$run/new.json"
py -3.14 -B "$p/expert_budget.py" "$run/base" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --worlds 16 --variants
py -3.14 -B "$p/expert_budget_report.py" "$run/base" "$run/base.json" --check-common "$prior/search"
py -3.14 -B "$p/expert_horizon.py" "$run/soul" "$run/new" "$run/inputs" "$src/v19072.npz" --runtime $rt --index 0 --worlds 256
py -3.14 -B "$p/expert_horizon.py" "$run/hopper" "$old/search-18583-final" "$old/inputs2" "$ck/v18583.npz" --runtime $rt --index 97 --worlds 128
py -3.14 -B "$p/expert_horizon.py" "$run/slimes" "$old/search-18583-final" "$old/inputs2" "$ck/v18583.npz" --runtime $rt --index 177 --worlds 128
foreach ($i in 3,73) {
  py -3.14 -B "$p/expert_horizon.py" "$run/wide-$i" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --index $i --arm wide --worlds 128
  py -3.14 -B "$p/expert_horizon.py" "$run/follow-$i" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --index $i --arm wide --worlds 128 --continuation "$src/v19200.npz"
  py -3.14 -B "$p/expert_continuation.py" "$run/end-$i" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt --index $i
}
py -3.14 -B "$p/expert_student.py" "$run/raw-18583" "$old/search-18583-final" "$old/inputs2" "$ck/v18583.npz" --runtime $rt
py -3.14 -B "$p/expert_student.py" "$run/raw-18816" "$prior/search" "$prior/inputs" "$ck/v18816.npz" --runtime $rt
py -3.14 -B "$p/expert_student.py" "$run/raw-19072" "$run/new" "$run/inputs" "$src/v19072.npz" --runtime $rt
$pinned = "$lab/confirm-depth-src"
.venv/cpu/Scripts/python.exe -B "$pinned/expert_objective.py" "$old/update-18583-c" "$run/objective.json" --cadence "$old/cadence-b" --checkpoints $ck
```

Motorn för att ta fram frågor använde fast10 och tokens5. Sökningen använder den separata DLL-filen i fast11-cards. De äldre panelerna och deras återställningar beskrivs i [föregående prov](pimc-feedback-scale.md). Verktygen stoppar om en jämförd observation, aktionslista eller viktfil inte matchar.

För Adam-provet används den arkiverade källkoden i `confirm-depth-src`. Samtliga sju filers kontrollsummor samt själva programmet stämmer med [rapporten för v18583](evidence/pimc-objective-v18583.json). Senare ändringar i värd och träningsprocess innebär att den gamla mätningen avsiktligt stoppas om den startas med blandade kodversioner.

För v19328 används i stället fast11 med tokens6 för insamlingen och fast12-cards för sökningen. Följande kommandon bygger vidare på variablerna i föregående exempel. En ny körning av köprovet får egna ankomsttider och kan tappa andra frågor vid belastning. Kontrollera därför bara förslagssteget för varje mottaget råd. Flaggan `--check-cadence` jämför det steget exakt och redovisar separat om rådet också klarade panelens andra urval av bekräftelsevärldar.

```powershell
$here = "$lab/variants-v19328"
$out = "$lab/recheck-variants-19328"
$rt12 = 'artifacts/pimc-restore-fast12-cards'
$clock = (Get-ChildItem 'artifacts/public-ppo-schema13-v114-main/train' -Filter 'metrics-19142-*.jsonl').FullName
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast11').Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens6.dll').Path
py -3.14 -B "$p/check_expert_stream.py" "$out/inputs" 19142 19200 19328 --boundaries $here
py -3.14 -B "$p/expert_budget.py" "$out/new" "$out/inputs" "$here/v19328.npz" --runtime $rt12 --worlds 16 --variants
foreach ($mode in '4x2','6x1') {
  py -3.14 -B "$p/expert_cadence.py" "$out/clock-$mode" "$out/inputs" "$here/v19328.npz" $clock --runtime $rt12 --save-fixtures --generations 16 --proposal $mode
}
py -3.14 -B "$p/expert_budget_report.py" "$out/new" "$out/new.json" --check-cadence "$out/clock-4x2" "$out/clock-6x1"
$arms = @{ '8' = 'wide'; '12' = 'six'; '51' = 'six'; '58' = 'variants8'; '69' = 'standard' }
foreach ($i in $arms.Keys) {
  py -3.14 -B "$p/expert_horizon.py" "$out/fight-$i" "$out/new" "$out/inputs" "$here/v19328.npz" --runtime $rt12 --index $i --arm $arms[$i] --worlds 128
}
py -3.14 -B "$p/expert_horizon.py" "$out/defend" "$run/base" "$prior/inputs" "$ck/v18816.npz" --runtime $rt12 --index 3 --arm six --worlds 128
```
