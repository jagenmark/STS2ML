# Schema 13 på Ryzen 7 9800X3D och Radeon RX 9070 XT

Här finns mätningar och reproduktion för den lokala körningen med Silent på A10 och spelversion 0.114.0. [AGENTS.md](../AGENTS.md) anger vilken konfiguration som kör just nu. [Mätunderlaget](evidence/throughput-v19142.json) innehåller aggregerade resultat. Originalfiler, testvärdar och försöksvikter ligger lokalt under `artifacts/`.

## Vad begränsar träningen?

I överlappsläget samlar aktörerna in nästa omgång medan GPU:n uppdaterar modellen. Därför mäter vi hur länge respektive sida väntar på den andra. De båda tiderna ska inte summeras. En större inferensbatch på CPU är bara värdefull om den ger bättre total tid eller frigör användbart minne.

Varje rad mäter de första tolv hela intervallen efter uppstart. Varje intervall omfattar 24 576 beslut, 48 uppdateringar och en generations eftersläpning. Tiderna för aktörer och uppdatering är medianer i sekunder. Antalet avslutade spel per timme räknar bara nya, normalt avslutade spel. Upprepad träning på sparade strider och avbrott vid stegtaket räknas bort där. Kolumnen längst till höger omfattar hela det aktuella segmentet mellan första utskick och sista färdiga uppdatering, inklusive kallstart inom segmentet. Pauser mellan olika segment ingår inte.

| Start | Beslut/s | Stridsbeslut/s | Avslutade spel/h | Aktörer | Uppdatering | Hela segmentet, beslut/s |
|---|---:|---:|---:|---:|---:|---:|
| v17331 | 2 021 | 1 722 | 13 126 | 12,11 | 8,86 | 1 897 |
| v17535 | 2 280 | 1 926 | 15 200 | 10,78 | 9,07 | 2 192 |
| v17719 | 2 507 | 2 122 | 17 013 | 9,96 | 5,68 | 2 449 |
| v17941 | 2 828 | 2 395 | 18 881 | 8,72 | 4,96 | 2 764 |
| v18063 | 2 643 | 2 210 | 16 231 | 9,24 | 5,21 | 2 495 |
| v18354 | 2 668 | 2 191 | 16 154 | 9,13 | 5,09 | 2 571 |
| v18482 | 2 566 | 1 817 | 13 689 | 9,46 | 5,64 | 2 584 |
| v18583 | 2 755 | 2 098 | 14 829 | 8,85 | 5,78 | 2 554 |
| v18702 | 3 080 | 2 522 | 18 388 | 7,92 | 5,23 | 2 644 |
| v18884 | 3 092 | 2 605 | 18 496 | 7,87 | 5,01 | 2 617 |
| v19142 | 3 205 | 2 710 | 20 813 | 7,70 | 5,08 | 2 651 |
| v19374 | 3 178 | 2 658 | 19 943 | 7,72 | 5,17 | 2 751 |
| v19678 | 2 987 | 2 514 | 18 049 | 8,27 | 5,09 | 2 870 |
| v19771 | 3 164 | 2 694 | 19 273 | 7,69 | 4,90 | 2 845 |
| v19903 | 2 865 | 2 233 | 15 840 | 8,44 | 5,06 | 2 450 |
| v19926 | 2 852 | 2 437 | 18 276 | 8,60 | 5,01 | 2 886 |
| v20122 | 3 349 | 2 852 | 21 298 | 7,40 | 4,84 | 3 135 |
| v20492 | 3 761 | 3 195 | 24 793 | 6,47 | 5,23 | 3 463* |

\* Värdet för v20492 avser de första 32 uppdateringarna till och med v20523. I den föregående körningen vid v20122 till och med v20491 nådde 8 nya spel stegtaket och 16 413 avslutades normalt. Det finns även långa strider mot eliter i akt 3 sedan lägereldsändringen.

Jämförelserna över tid innehåller förändringar i policy, spellängd, menyer och annan CPU-belastning. Vid v18354–18481 nådde 40 av 4 838 nya spel stegtaket, jämfört med 7 av 12 544 dessförinnan. Många lätta SMITH-beslut kunde öka råhastigheten samtidigt som färre strider spelades. Se [analysen av lägereldarna](schema13-campfire.md). Från v19926 binder ett separat beslut i huvudträningen SMITH till att välja en uppgradering när en sådan erbjuds. De senare mätningarna använder den regeln. Frysta äldre prov behåller sin ursprungliga inställning. Belöning, inlärningstakt och replayandel är oförändrade i dessa prestandaprov.

Resursprovet på tre minuter från v18884 gav 3 108 beslut/s med 20 intervall där GPU:n alltid väntade på aktörerna. Under samma slags prov från v19142 startade två separata CPU-tester efter två minuter. Hela det senare provet gav 3 033 beslut/s. Det kan inte jämföras direkt med ett obelastat prov. De tolv första intervallen i tabellen låg före de extra jobben.

Resursprovet vid v19771 gav 3 146 beslut/s. I 20 av 21 jämförbara överlapp var aktörerna sist. Uppdateringen var sist en gång, vid insamling av diagnostik. GPU-sidan väntade totalt 55,49 sekunder på aktörerna och aktörerna 0,12 sekunder på uppdateringen. CPU-tiden motsvarade i snitt 6,58 logiska kärnor för aktörerna, 3,16 för spelmotorerna och 0,80 för inlärningen.

Resursprovet vid v20122 gav 3 327 beslut/s varav 2 833 stridsbeslut/s. I alla 22 jämförbara överlapp var aktörerna sist. Deras mediantid var 7,42 s och uppdateringens 4,85 s. GPU-sidan väntade totalt 50,79 s på aktörerna. Första omstartsförsöket vid v20122 avbröts innan någon ny generation skapades. En engångsvariabel för SMITH låg kvar med tomt värde i PowerShell. Efter att den tagits bort helt startade körningen på samma gräns med samma regel. Samtliga 24 värdar och sex aktörer kontrollerades i drift.

Resursprovet vid v20492 gav 3 711 beslut/s och 3 147 stridsbeslut/s. Under 24 jämförbara överlapp var aktörerna sist 23 gånger och uppdateringen en gång. Aktörernas mediantid var 6,58 s, uppdateringens 5,22 s. Väntan summerade till 30,86 s på uppdateringssidan och 0,80 s på aktörssidan. I alla uppdateringar användes 48 optimeringssteg, med en generations eftersläpning. Noll avvikelser vid återställning. Vid omstarten var det endast kontrollsummorna för värden och körtidsmanifestet som byttes i protokollet.

Resursprovet vid v20787 omfattade 25 varma intervall från v20790 till v20816 under en separat CPU-utvärdering. Utfallet var 3 728 beslut/s och 3 164 stridsbeslut/s. Aktörerna blev klara sist 23 gånger och uppdateringen två gånger. Medianerna var 6,53 s och 4,90 s. Uppdateringssidan väntade totalt 37,66 s och aktörerna 1,56 s. Alla följde samma protokoll som före omstarten. I drift finns alltså ingen tydlig skillnad mot det lugnare kortprovet vid v20492. För effekten av att byta antal aktörer används de parade försöken nedan.

Över hela perioden v16974–20818 inklusive pauser och omstarter gav 94 494 720 beslut en takt på 2 132 beslut/s. Det var 2 491 under själva träningssegmenten, inklusive uppvärmning. Pauserna mellan segmenten omfattade 6 401 s. I den kortare perioden v20122–20818 blev motsvarande takt 2 320 respektive 3 227 beslut/s med 2 074 s paus. Den praktiska vinsten måste även täcka den tid som lagts på mätning.

Mellan utskick för v19374 och färdig uppdatering v19770 producerades 9 756 672 beslut på 3 536 sekunder. Det ger **2 759 beslut/s** inklusive en minnesomstart, 2 317 stridsbeslut/s, 16 852 avslutade nya spel och åtta vid stegtaket. Det tog 60,76 s mellan färdiga uppdateringar vid omstarten, varav 23,74 s innan nästa utskick och 37,02 s för den kalla uppdateringen. Under v16974–19770 blev takten 2 146 beslut/s inklusive byten, mätpauser och omstarter, eller 2 324 under segmenten. Båda inkluderar uppvärmning. Pausen för isolerade halvfartsprov vid v19771 ligger efter detta intervall.

## Var tiden och minnet försvann

- Delat Windows-minne och förlustfri packning av FP32-data tog bort nästan all skrivning av aktörernas träningsdata till disk. I separata 180-sekundersprov föll den logiska skrivtakten för aktörerna från 211 till under 1 MB/s. Den sammanlagda skrivtakten för datorns diskar sjönk från 186 till cirka 6–7 MB/s. Kontrollsummor och filreserv finns kvar.
- Från v20122 går de packade dokumenten direkt till det delade minnet. Läsaren verifierar både huvudet och dokumenten med CRC. I en separat mätning med 1 536 inspelade beslut upprepade till 4 096 tog publiceringen 164,26 ms före ändringen och 38,59 ms efter. Inläsningen tog 120,03 respektive 76,93 ms. Det var medianerna av 48 varma prov med separata processer för Python 3.14 och 3.11. Alla 52 prov inklusive uppvärmning gav samma resultat. En del av arbetet pågår parallellt, så tiderna kan inte direkt räknas om till sekunder per generation.
- Uppdateringen läser kompakta fält direkt till sidlåst RAM. Den packade FP32-vägen för gfx1201 använder parallella delsummeringar av viktgradienter. I ett isolerat test med 48 uppdateringar sjönk mediantiden från 3,708 till 2,943 sekunder. Testet använde 1 536 inspelade beslut upprepade till ordinarie volym och syntetiska hjälpmål. ROCm får avrundningsskillnader mellan upprepningar. GPU-testet bevisar inte bitidentisk träning.
- I ett separat försök tog inferens för fyra observationer drygt 3 ms med direkt HIP och cirka 2,3 ms med en inspelad graf. Enstaka observationer var dyrare där än på CPU. Aktörerna använder därför fortfarande CPU. Ett GPU-jobb åt gången gäller.
- Halvfart behåller samma inlärningsinställningar. Vid låg tillgång på systemminne kan överlappningen mellan insamling och uppdatering pausas. Kontrollera `memory_deferred_rollout`, `shared_shards`, `shard_bytes` och rapporterad minnesmarginal i en verklig arbetsperiod.

## Frysta jämförelser av spelmotorer

Det första testprogrammet för motorjämförelsen laddade fast5 i båda fallen. Den äldre skillnaden på ungefär en procent kan endast tillskrivas de övriga ändringarna tillsammans. Den siffran används inte som en mätning av motorbytet.

[Det nya testprogrammet](../experiments/silent_online/public_ppo/bench_schema13_actors.py) bygger en separat hjälpprocess per motor och kontrollerar laddade DLL-filer i varje process. Kontrollerna per spelbana omfattar observationens hash, handling, loggsannolikhet, båda värdena, belöning, nästa värde, terminalflagga och episodsteg.

- Vänd ordning med tre versioner, 84 480 beslut per version, gav 2 966 beslut/s för fast7, 3 058 för fast9 och 3 069 för fast10. Samtliga uppmätta intervall stämde. Två avvikelser under uppvärmning ledde till ett separat prov av fördröjt kartinträde. Fast10 väntar på inträdet innan första valet exporteras.
- A–B–B–A från v18884 med 118 272 beslut per version gav 3 076 respektive 3 114 beslut/s. Fast11 och tokens6 sänkte kombinerade CPU-cykler med 5,2 % men skillnaden i väggtid var osäker. Ett parat omstickprov över sju olika startgrupper gav −1,4 till +4,4 % i beslut/s. Alla kontroller stämde.
- Fast11 och senare gör deltagarnumret i The Trial deterministiskt med samma separata slumptal som PIMC. Två av 15 788 svar i äldre inspelningar ändrades enbart i detta nummer. Det synliga numret kan påverka en modells val. Övriga svar stämde.
- Nästa jämförelse omfattade fyra varianter med 118 272 beslut vardera. Vid 6 × 4 gav fast11 med tokens6 3 213 beslut/s och fast12 med tokens7 3 217. Kombinerade CPU-cykler föll med 2,49 % med parat intervall 1,79–3,32 %. Skillnaden i väggtid var osäker. Med samma 24 banor gav 4 × 6 och 3 × 8 ungefär 13 respektive 28 % färre beslut/s. Att samla mycket arbete hos samma Python-process blev dyrare.
- Vid v19771 gav ett nytt A–B–B–A med tokens7, 118 272 beslut per variant, 2 995 beslut/s för fast12 och 3 070 för fast14. Snabbare ordning av kort, återbruk av publika rader och utelämnad progresskrivning i den lokala testvärden ingår tillsammans. Ökningen var 2,48 % med parat intervall 0,28–4,23 %. Kombinerad CPU-kostnad föll 2,31 %. Alla nio fälten stämde även under uppvärmning. De sju grupperna av startlägen är få och omgivande belastning kan variera.

- Vid v20122 användes frysta spel med uppgraderingsregeln från v19926 och ett nytt urval av startlägen. I turordningen A–B–C–C–B–A gav fast14 och v3 3 131 beslut/s, fast16 och v4 3 375 och den nya kombinationen med `DOTNET_ReadyToRun=0` 3 427. Varje variant omfattade 118 272 uppmätta beslut. Här kördes alla med samma lägre Windows-prioritet. Vinsten mot första varianten var 9,47 % med parat intervall 3,52–15,98 %. Tillägget för enbart ReadyToRun gav osäkra 1,54 % i hastighet men 3,23 % färre CPU-cykler. Att kompilera mer kod på plats kostade i detta kortprov cirka 1,8 sekunder extra vid start. Med punktestimatet för varm hastighet motsvarar det cirka 16 vanliga generationer mot B. Två kallstarter per variant räcker bara för en grov uppskattning.
- I nästa A–B–B–A användes normal processprioritet, fulla 1 024 steg per bana och 147 456 beslut per variant. Jämförelsen inkluderar snabbare C#-anrop, v4 för aktörens kodning, ändrad hantering av träningsdata och ReadyToRun. Vi mäter den del av detta som aktörstestet faktiskt kör. Gamla och nya uppsättningen gav 3 277 och 3 472 beslut/s. Det är +5,95 % med ett osäkert intervall −0,87 till +10,92 %. Åtgången av CPU-cykler sjönk 8,89 % med intervall 7,28–10,19 %. Bara tre olika grupper av startlägen upprepades två gånger. Resultat från alla nio fälten stämde både här och i kortprovet, även under uppvärmning. Den aktiva träningskörningen omfattar dessutom vikter, uppdatering och replay.
- Separat prov av schemaläggning med åtta andra grupper per alternativ och 67 584 beslut per variant. En fast logisk kärna per inferenstråd gav i genomsnitt 1,32 mot 1,08 rader per anrop men 10,12 % lägre takt. Förslag på kärna och prioritetshöjning gav −4,28 % respektive −3,20 % i punktestimat. Inget ändrat standardval.

### Sparning utan väntan på en temporär fil

Vid v20492 fick såväl träning som den isolerade sökmotorn möjlighet att lämna över sparningen direkt från processen i C#. `-InlineSave` använder samma JSON-text från spelet. Den vanliga lagringen med zlib och Base64 samt återläsningen är oförändrade. Texten är en privat sparfil som aldrig läggs i modellens observation. På tidigare värdar används fortfarande en fil. Det görs också för PIMC-verktyg som samlar in lägen med filnamn.

I ett separat belastat prov togs fyra sparningar i vart och ett av 162 kartlägen med växlande ordning. Medianen gick från 21,44 till 1,56 ms per sparning. Direktöverföring var snabbare i 161 av 162 lägen. I 140 var alla fyra sparningarna byteidentiska. De återstående skilde sig bara i fälten för klockslag och speltid. Så täta upprepade skrivningar vid samtidig träning ger inte ett representativt genomsnitt för en vanlig spelomgång.

Två prov med ny ordning och nya spel vid v20492 mätte den sammanlagda effekten. Samtliga varianter körde med normal prioritet, tokens7 och ReadyToRun avstängt. Den frysta modellen var EMA från v19926 med uppgraderingsregeln på. Alla nio jämförda fält stämde för alla beslut inklusive uppvärmning. Tabellen visar endast de uppmätta intervallen.

| Variant | 352 steg per bana, 118 272 beslut per variant | 1 024 steg per bana, 196 608 beslut per variant |
|---|---:|---:|
| fast16, temporär fil | 3 577 beslut/s | 3 531 beslut/s |
| fast17, direktanrop i strid, temporär fil | 3 575 beslut/s | – |
| fast17, direktanrop och direkt sparning | 4 160 beslut/s | 4 032 beslut/s |
| fast17, dessutom kompilerad JSON-kodning | 4 218 beslut/s | 4 112 beslut/s |

- Körordningen var A–B–C–D–D–C–B–A och C–D–A–A–D–C. För de korta blocken var vinsten från B till C 16,38 % med parat intervall 13,49–20,85 %. Direktanropen i B minskade värdens CPU-cykler 2,07 % men gav praktiskt taget oförändrad genomströmning i detta test.
- Vid full batch ökade genomströmningen från A till D med 16,47 % med intervall 11,70–21,16 %. Den sammanlagda CPU-kostnaden per beslut sjönk 2,97 %. Skillnaden i väggtid är större eftersom en väntande spelbana kan försena hela omgången. Det fanns sju respektive fyra olika grupper av startlägen. Intervallen bygger på omdragningar av grupper med båda körordningarna sammanhållna.
- Från C till D var den uppskattade förbättringen 1,38 % och 1,98 %. Sammanvägt över alla elva grupper blev den 1,75 %, med intervall −0,06 till +3,18 % vid separat omdragning inom varje längd. Den är osäker som enskild vinst. Vi använder D eftersom resultaten pekade åt samma håll i båda ordningarna i båda proven och datainnehållet stämde. Den valfria kodaren `_response_canonical_v1` återanvänder fältnamnens sorteringsordning efter kontroll av hela nyckelsekvensen. Den läser om samtliga värden och beräknar fortfarande SHA-256 över hela svaret. Vid okänd representation används tidigare kodning.

### Fördelning av samma 24 spelbanor

Vid v20787 jämförde vi frysta vikter från v20630 och fast17 på normal Windows-prioritet. Samma startordning kördes även baklänges. I det kortare provet, 118 272 beslut per variant, gav sex aktörer med fyra banor 4 079 beslut/s. Ny rollkodning med samma fördelning gav 4 071, åtta aktörer med tre banor gav 4 331 och tolv med två banor gav 4 132. De två sista använde den nya rollkodningen. Tolv aktörer krävde 19 % fler CPU-cykler per beslut än referensen.

För att skilja effekterna åt upprepades försöket med 1 024 beslut per bana, en ny startgrupp och 196 608 uppmätta beslut per variant. Åtta aktörer ökade takten från 4 158 till 4 453 beslut/s med ursprunglig rollkodning (+7,1 %, parat intervall 4,7–9,4 %). Med den nya rollkodningen blev det 4 549 (+9,4 % från referensen, 8,1–10,6 %). Den kombinationen förbrukade 10,1 % fler CPU-cykler per beslut. Alla nio jämförda fält stämde även under uppvärmning. Intervallen bygger på omstickprov av fyra startgrupper med körordningarna sammanhållna. De få grupperna begränsar hur säkert resultatet går att generalisera.

Rollkodaren återskapar fälten för rollräkningen ur den synliga observationen. Den validerar även vissa uppmaningar att välja kort och använder offentlig stridshistorik för Knowledge Demon och Decimillipede. Vid osäkerhet används den fullständiga beräkningen. Testerna av den separata versionen jämförde 2 289 frysta beslut och 29 028 ändrade fall.

I ett separat GPU-prov gav uppslag med `torch.nn.functional.embedding` samma utdata i första framåtpasset som `index_select`. Medianen för 48 FP32-steg gick från 3,732 till 3,570 s över fyra upprepningar. En specialskriven summering i grupper om 64 gav 3,537 s. Gradienter summerades i annan ordning och de sista vikterna var inte bitidentiska. Skillnaden i den sammanlagda viktuppdateringen låg inom spridningen mellan upprepningar av referensen. Precis som tidigare använde testet 1 536 inspelade beslut upprepade till ordinarie volym och syntetiska hjälpmål.

### Träning med aktörer och GPU samtidigt

Vi fortsatte från samma checkpoint v20787 i sex egna kataloger med separata kopior av optimerare, modell, protokoll och pågående spel. Huvudträningen stod stilla under jämförelsen. Ordningen var A, B, C, C, B, A. Varje försök körde tio uppdateringar och bidrog med åtta varma intervall, totalt 393 216 tidsatta beslut per alternativ. Alla 60 uppdateringar hade 48 optimeringssteg, en generations eftersläpning och noll återställningsfel. Protokollet ändrades aldrig.

| Försök | Aktörer × banor | GPU-uppslag | Beslut/s | Stridsbeslut/s | Högsta privata RAM |
|---|---:|---|---:|---:|---:|
| A | 6 × 4 | index_select | 3 701 | 3 132 | 8,17 GiB |
| B | 6 × 4 | embedding | 3 833 | 3 244 | 8,02 GiB |
| C | 8 × 3 | embedding | 4 100 | 3 478 | 8,48 GiB |

B och C med samma GPU-kod isolerar fördelningen av banorna. C gav 7,0 % fler beslut och 7,2 % fler stridsbeslut per sekund. Ett parat omstickprov av de åtta versionsintervallen med båda körordningarna sammanhållna gav 5,8–8,1 % respektive 6,1–8,3 %. När två intervall med stegtak i en eller flera kopior uteslöts ur samtliga armar återstod 6,4 % respektive 6,6 %. Tre spel nådde stegtaket, ett i A och två i C. De var i elitstrider i akt 3.

C överträffade A med 10,8 % på hela datamängden. I jämförelsen B mot A ökade uppdateringstiden med 2,8 % samtidigt som aktörerna blev snabbare. GPU-ändringens isolerade vinst går därför inte att räkna som en säker förbättring i drift. Vi behåller den enkla uppslagsvarianten i den snabbaste uppmätta kombinationen. Varje försök använde den tidigare rollkodaren v1. Den nya rollkodaren v3 har mätts separat i de frysta proven och ingår i huvudträningen från v20787.

Vid alla 48 överlapp var aktörerna sist. Intervallen är korta, omstickprovet kan inte fånga alla variationer i bakgrundslast och det finns bara två körningar per alternativ. Redan i de första två körningarna skilde antalet stridsbeslut med sex av 24 576, före den första optimeringen och med samma modell och minibatchordning. Antalet återspelade beslut skilde också. Den delade uppsättningen strider för replay påverkas av när banorna begär nästa spel. Därför används kopiorna för tid och resursbehov. Exakta utdata jämförs på frysta banor.

## Halvfart och systemminne

På halvfart fördelas 24 spelbanor på sex aktörer. Tre av aktörerna får samla data samtidigt. Spelmotorerna behåller sina tillstånd mellan omgångarna och frigör oanvänt minne inför pausen. När uppdateringen har kvitterat filerna kan föregående omgångs delade minne stängas. Vid små marginaler i tillgängligt RAM eller Windows återstående utrymme för minnesåtaganden kan nästa insamling skjutas upp. Den använder fortfarande rätt policyversion.

I två frysta försök med totalt 491 520 beslut gav de olika varianterna samma förlopp. Med sex samtidiga aktörer och vanliga inställningar tog insamlingen 7,86 s och aktörerna inklusive spelmotorer nådde i snitt högst 4 165 MiB privat minne. Med tre samtidiga, mer återhållsam minneshantering och tömning av ledigt minne tog den 11,38 s och nådde 2 979 MiB. Motorernas vila gick från 2 348 till 845 MiB. Två aktörer tog 15,87 s och sparade ytterligare 175 MiB. Valet av tre ger utrymme för tillfälliga störningar.

I korta försök med en verklig GPU-uppdatering, 24 banor och tre generationer per variant låg den reglerade takten kvar kring **675 beslut/s**. Här mättes hela processträdet varannan sekund. I fallet med alla ändringar sjönk medianen för privat minne från 6,13 till 4,43 GiB och högsta observerade värdet från 7,05 till 6,09 GiB. Medianminskningen av tillgängligt fysiskt RAM på datorn under jobben var 7,21 respektive 5,23 GiB. Windows totala minnesåtagande och processernas privata minne mäter olika saker. Arbetsbördan utanför träningen kan också påverka båda systemmåtten. Försöket med färsk Adam från samma frysta nät jämför kostnad, utan garanti för identiska träningsförlopp eller framtida toppvärden.

Vid halvfart kan även ledig GPU-cache och sidlåst värdminne lämnas tillbaka efter uppdateringen. Vid helfart gäller detta bara under minnespress. I ett separat tiogenerationsprov med tvingad gräns tog fem sådana åtgärder 36–51 ms vardera. Det går att ha ledigt VRAM samtidigt som Windows närmar sig gränsen för minnesåtaganden. Vanliga vaktgränser ligger kvar. Inga ändringar av växlingsfil, operativsystem eller andra program behövs.

## PIMC

Standardbudgeten spelar 4 kandidater i 2 världar följt av 2 kandidater i 4 nya världar. Policyns eget drag följer alltid med som referens. När finalisterna ligger nära varandra tillkommer fler världar och på bossar ibland en längre horisont. Ett test med samma offentliga indata jämför hela det serialiserade sökresultatet, inklusive delpoäng, världar och beslut.

### Ändringar som bevarar sökbudgeten

- En ensam arbetare med Schema 13 kan köra inferens direkt på respektive söktråd. Flera arbetare behåller ordinarie batchning. Identiska offentliga prefix kan återanvända sina val. Varje simulerad värld utför fortfarande kommandona. Tvingade drag slipper inferens, medan värderingen vid sökgränsen finns kvar.
- Den isolerade motorn återläser oddsen för okända rum efter aktinträdet. Den inväntar också slutet på kartinträdet, första turens automatiska kortspel och dödsförlopp. Prov med Fairy in a Bottle och Lizard Tail finns i de separata motorrapporterna.
- Från fast11 till fast12 sjönk den sammanlagda CPU-kostnaden med 4,7 % på 48 sparade rötter från 45 spel i två ordningar. Samtliga 96 par gav samma sökresultat. Tiden per sökning gick från 0,762 till 0,727 s men det parade 95-procentsintervallet för tidsändringen gick från −10,9 till +2,2 %.

- Vid återställning av sparade rum bevarar fast15 det interna turvärdet även för smälta reliker från Toy Box. Förut återställdes Ornamental Fan med 0 i stället för 1 vid två sökningar i spel 5350012, på steg 389 och 650. Dessa lägen fungerar nu både för PIMC och för träningens privata klon. Informationen är privat och används enbart för att återställa spelmotorn.
- Med 96 söklägen från 75 spel vid v18063, två ordningar och tre banor, gav fast16 och v4 exakt samma 192 resultat som fast15 och v3. Vanlig start med ReadyToRun gav 629 till 589 ms i medel per sökning. Tiden minskade 6,30 % med intervall 1,81–10,45 %. Med ReadyToRun avstängt i den nya processen sjönk den sammanlagda CPU-kostnaden 8,55 %. Båda varianterna provades mot samma äldre version i olika tidsfönster.
- Att byta från fast16 till fast17 med nya sparningen och JSON-kodningen i samma panel gav 642 till 639 ms. Alla 192 sökresultat, 4 700 grenar och 54 566 steg per variant stämde. Det parade intervallet för tidsändringen var −4,40 till +3,83 %. Det mäter en sökning med färdig rot. Att tidigare spara inför rummet ingår inte i den tiden.
- Separata försök med ytterligare värderingscache, kombinerad bearbetning av blad, digest och dubbla körningar gav ingen säker helhetsvinst. Försöken finns i `leaf12`, `value12`, `digest12` och `dual12` i mätunderlaget.

### Lägre väntetid för en enskild sökning

Med `--workers 1 --lanes 4 --lane-processes 4` fördelas hela simuleringar på fyra Python-processer med egna spelmotorer. Världar, policyval och sammanvägning är samma som med en process. Läget är avsett för direkt inferens på en observation i taget. Ordinarie processantal är fortfarande ett. Om flera spel körs samtidigt bör man jämföra hur många kompletta spel per timme maskinen hinner med.

På samma 96 lägen, två ordningar, var alla 192 sökresultat och 54 566 simulerade steg identiska i den integrerade versionen. Fyra processer sänkte medeltiden från 551 till 373 ms med ett parat 95-procentsintervall för minskningen på 28,85–35,62 %. Den 95:e percentilen föll från 1 051 till 712 ms. Sammanlagd CPU-kostnad steg 3,64 % och medianen för privat minne steg från 641 till 1 106 MiB. En tidigare prototyp med två processer och två banor vardera minskade medeltiden med 19,4 % och krävde ytterligare cirka 293 MiB. Både starttid och maskinens övriga CPU-arbete påverkar vad som lönar sig.

#### Kort svarstid på en ledig dator

Med huvudträningen pausad körde vi fast17 med kortåteranvändning på 96 frysta lägen från 75 spel vid v18063, i båda ordningarna. Det är en egen mätning med mycket lägre bakgrundslast än ovan. Tiderna omfattar en varm sökning. Alla tre alternativen gav samma 192 resultat, 4 700 simuleringar och 54 566 motorsteg. Varje sökning fick oförändrad budget och alla kontrollsummor för val, värden och söksteg stämde.

| Banor | Python-processer för sökning | Medel | 95:e percentilen | Privat RAM, median | CPU-cykler mot 4/4 |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 154 ms | 245 ms | 999 MiB | referens |
| 8 | 4 | 119 ms | 194 ms | 1 510 MiB | +19,4 % |
| 8 | 8 | 110 ms | 177 ms | 1 794 MiB | +26,7 % |

För snabb respons i ett enskilt spel på en ledig maskin ger `--workers 1 --lanes 8 --lane-processes 8` 28,5 % kortare tid än fyra banor i fyra processer (parat 95-procentsintervall 27,3–29,7 %). Åtta banor i fyra processer vinner 22,7 % (21,4–24,1 %). Fler banor startar fler samtidiga grenar innan tidigare grenar hunnit dela sina resultat. Antalet återanvända drag föll från 10 153 till 8 793 vid åtta processer. När huvudträningen pågår är total CPU-tid och ledigt RAM viktiga för valet. De här resultaten gäller enskilda sökningar. Ett spel kan också spendera mycket tid utanför strid.

En separat cache för oförändrade delar av spelbordet fick 19 067 träffar på 57 207 uppslag i 289 frysta lägen. Samtliga kontrollerade rader var identiska. I ett parat prov på 96 lägen i två ordningar ändrades tiden per sökning med −0,9 % (−3,9 till +2,3 %). Cachen infördes inte.

### Parade spel med gemensamt förlopp

Med `--share-unchanged` i det parade testet spelas först sökvarianten. Policyns val och förlopp sparas fram till första ändrade draget. Byter sökningen aldrig drag kan hela spelkvittot användas för policyn också. Vid ett byte spelas referensen separat och det gemensamma förloppet kontrolleras. Det här läget kan därför inte användas som oberoende determinismtest för de spel som delas.

I 64 spel från v19374 med startindex 5350000 var samtliga kvitton och sökresultat lika i båda lägena. 41 spel kunde delas och i 23 ändrades minst ett drag. Den totala tiden för båda varianterna av spelet minskade med 17,19 % med intervall 12,06–22,77 % och CPU-kostnaden med 12,57 %. Tiden för själva sökningen hade en osäker ändring på −4,82 % med intervall −13,56 till +4,92 %. Ingen återställning misslyckades och inga omförsök behövdes.

### Valbar återställning av långa grenar

För att prova den experimentella motorn, bygg en separat PIMC-kopia med `-TurnSnapshot`, peka `--runtime` på den och sätt `STS2_PIMC_TURN_SNAPSHOT=1` i testprocessen. Ingen aktivering sker i huvudträningen eller i den ordinarie sökmotorn. Den första laddningen spelar hela förloppet. Först från tio tidigare handlingar kan samma värd försöka återställa spelobjekten på plats, när den är i en stabil spelartur i samma strid. Vid avvikelse eller en okänd representation används den fullständiga vägen.

Testet med fyra verkliga banor på samtliga 17 långa rötter i panelen gav 34 identiska sökpar. Av 808 återställningar gick 544 direkt. Återställningstiden föll 36,4 % och sammanlagd CPU-kostnad 9,2 %. Tiden för hela sökningen ändrades med −5,4 % med ett intervall från −13,8 till +3,1 %. I försöket med gränsen fem gav 5–9 handlingar ingen säker tidsvinst. Bara 17 av 289 rötter hade minst tio handlingar. Den stora lokala skillnaden ger därför en liten effekt utslagen över hela panelen.

Koden är knuten till just den här spelversionen. Privat ordning, slumptalsströmmar, kortregistrering och publika svar kontrolleras. Det finns en kvarstående risk att spelmotorn lagrar muterbart tillstånd utanför de kontrollerade objekten. Aktivera bara för isolerade mätningar. För kontrollprovet används `test_pimc_prefix.py` med `PUBLIC_PATCH_RUNTIME` pekande på specialbygget.

### Valbara regler som kan ändra drag

- `--nonfinal-schedule 8x1,4x1,2x2` behåller ordinarie budget på akt 3:s andra boss. På övriga rötter används den angivna fördelningen utan extra simulering vid liten marginal. Skälet är att en tidigare körning där även slutbossen fick lägre budget förlorade nio strider och vann tre på den bossen jämfört med standard.
- På en ny uppsättning med 224 spel från v18354 fanns 309 användbara lägen. Övriga spel kan sakna ett tillåtet söktillfälle. Policyn fick inga dolda kort som indata. Åtta nya, parade världar per ändrat drag gav 23 extra segrar och 25 förluster i strider för det kortare schemat. Skillnaden i andel klarade strider över samtliga lägen var −0,081 procentenheter, med parat intervall −0,712 till +0,539. I en lång strid krävdes en högre säkerhetsgräns för att få slutförda resultat.
- `--nonfinal-stop-gain 0.001` avstår från fler simuleringar om samtliga kvarvarande alternativ i var och en av minst två gemensamma världar har gett högst 0,001 mer i modellvärde än policyns drag. Det gäller även tidigare världar för de kvarvarande alternativen. Detta är en heuristik. Oförutsedda kortdrag kan fortfarande ändra vilket alternativ som var bäst.
- På 256 lägen för utveckling sparades 35,0 % av de simulerade besluten med fyra ändrade drag. På 289 andra lägen från 148 spel sparades 24,8 % och fem drag ändrades. Vid 64 nya spelvärldar per ändring gav 319 av 320 par samma stridsutfall och ett en förlust. I ett läge kostade det drygt fyra HP i snitt. Ett separat tidsprov med 96 lägen, två omgångar och tre sökbanor gav 0,866 till 0,685 s, en minskning med 20,9 % med intervall 13,9–28,0 %. Hela spelets vinstsannolikhet går inte att läsa ut ur dessa stridsprov.

De två regelförsöken kan mätas med [pimc_budget_probe.py](../experiments/silent_online/public_ppo/pimc_budget_probe.py) för strider och [pimc_paired_budget.py](../experiments/silent_online/public_ppo/pimc_paired_budget.py) för kompletta spel. Båda använder separata resultatkataloger. Ett påbörjat spelpar får inte blandas med resultat från en annan kodversion eller modell.


### Vinst och kostnad för hela spel

Testet från v18884 använde 516 gemensamma startvärden och fyra fullständiga spel per startvärde. Ett uppnått stegtak räknas som utebliven vinst. De kortare schemana påverkar aldrig sista bossen. Intervallen bygger på 8 192 parade omdragningar på spelnivå.

| Variant | Vinster | Stegtak | Sökningar | Byten | Ändrad vinst mot standard i procentenheter | Kostnad per sökning mot standard | Tid per spel mot standard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Policy | 52 | 1 | 0 | 0 | −1,36 | – | – |
| Standard | 59 | 2 | 748 | 244 | – | – | – |
| 12×1, 6×1, 3×1, 2×2 | 58 | 0 | 751 | 363 | −0,19 | −1,24 % | +1,77 % |
| 8×1, 4×1, 2×2 | 58 | 1 | 745 | 350 | −0,19 | −19,85 % | −6,90 % |

Standardsökningen tillförde 15 vinster och förlorade 8 jämfört med enbart policy. Intervallet för skillnaden i vinst var −0,39 till +3,30 procentenheter. Den bredare varianten gav 9 tillkommande och 10 förlorade vinster jämfört med standard, den smalare 8 och 9. Deras intervall var −1,94 till +1,55 respektive −1,74 till +1,36 procentenheter. För 8×1 minskade söktiden från 874 till 700 ms med ett intervall för minskningen på 15,78–23,77 %. Speltiden minskade med 3,17–10,58 % i motsvarande intervall. Inget av dessa test räcker för att godkänna en maximal förlust på en halv procentenhet. Båda alternativen förblir valbara. Inga klonfel eller omförsök registrerades. Dessa tidsprov gjordes under samtidig träning, med bakgrundslast som varierade.

## Upprepa mätningarna

Använd en ny utdatakatalog per försök. Kör bara ett GPU-jobb åt gången. I exemplen är `$p` katalogen `experiments/silent_online/public_ppo`. Variablerna `$metrics`, `$ema`, `$output` och `$pimc` avser en slutförd mätfil, frysta vikter, en separat utdatakatalog och en isolerad PIMC-värd.

### Aktiv träning och frysta spelbanor

```powershell
py -3.14 -B "$p/ppo_throughput.py" --episodes --intervals 12 $metrics
py -3.14 -B "$p/ppo_throughput.py" --episodes $metrics
```

För att räkna in pauser används flera på varandra följande mätfiler i samma anrop, utan `--intervals`. För en enskild jämförelse mellan två motorer används en separat, redan pausad körning vid en ren checkpoint. Verktyget läser STOP och ändrar aldrig träningsläget.

```powershell
$src = "artifacts/throughput-v20122"
$dll = "artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll"
$env:PUBLIC_COMMIT_SMITH = "1"
Remove-Item -LiteralPath Env:PUBLIC_COMMIT_SMITH_FROM -ErrorAction SilentlyContinue
py -3.14 -B "$p/bench_schema13_actors.py" "$src/../throughput-v19926/v19926.npz" $output `
    --variant before artifacts/public-ppo-schema13-v114-fast16 $dll v4 --source before "$src/base20" `
    --variant inline artifacts/public-ppo-schema13-v114-fast17 $dll v4 --source inline "$src/base20" `
    --variant all artifacts/public-ppo-schema13-v114-fast17 $dll v4 --source all "$src/candidate20" `
    --no-ready-to-run before --no-ready-to-run inline --no-ready-to-run all `
    --order inline all before before all inline --commit-smith `
    --actors 6 --lanes 4 --steps 1024 --windows 4 --ordinal 34987 --trace --available-gib 6 `
    --paused-run artifacts/public-ppo-schema13-v114-main
```

Den separata topologijämförelsen använder den frysta arbetskopian i `artifacts/throughput-v19142/topo_src`. Där grupperas högst fyra förfrågningar per inferensanrop även när en aktör hanterar fler spelbanor. Mätning av processminne efter den korta insamlingen anger inte toppminne under en fullständig PPO-uppdatering.

### PIMC

Vid aktuella prov används `PUBLIC_COMMIT_SMITH=1`. När de historiska resultatfilerna från före v19926 ska återskapas, använd samma frysta kod och de då gällande policyinställningarna. Ingen av de tidigare reglerna för SMITH var aktiv i budgetproven vid v18884 och v19374.

```powershell
$env:PUBLIC_COMMIT_SMITH = "1"
py -3.14 -B "$p/pimc_budget_probe.py" $ema "$output/fights" --runtime $pimc `
    --nonfinal-stop-gain 0.001 --seeds 224 --worlds 8 --lanes 4 --available-gib 5
py -3.14 -B "$p/pimc_paired_budget.py" $ema "$output/games" --runtime $pimc `
    --schedule 12x1,6x1,3x1,2x2 --schedule 8x1,4x1,2x2 `
    --first 5200000 --seeds 516 --lanes 4 --available-gib 4.95
```

För att återskapa det äldre 516-spelsprovet med samma källfiler används dess kodkopia i `artifacts/throughput-v18884/paired_src`, EMA från v18884 och `artifacts/pimc-restore-fast10-cards`. Övriga tester kan ha ett annat värdbygge. Mätningen av uppdateringstider på GPU kan inte köras under huvudträningen.
