# Granskning av Silent PPO, Schema 13, 12 december 2026

Granskningen utgår från huvudkörningen vid `efcd36f`, med elitbonusen avstängd från v17111. Parallella lokala ändringar kring PIMC, återställning och native-inferens ingår inte i bedömningen av vad den startade processen kör. Mätningarna använder den befintliga Schema 13-DLL:en på CPU. Ingen ny spelserie eller träning ingår.

## Vad som faktiskt följde med från prototypen

Den 29 november kl. 11.49 svensk tid skrev agenten i det första genomströmningstestet in följande formel. Det syns i körhistoriken för 3×128-experimentet och i den lokala T3-kontrollpunkten `61285e8` från kl. 12.18. Originalet ligger i `experiments/silent_online/numeric.py` i den kontrollpunkten. En enkel lärare använde samma grundpoäng plus egna tillägg. Lärarens extrapoäng för bland annat Strike försvann när PPO tog över. Grundpoängen behölls. De syns i `public_ppo` i T3-kontrollpunkten `54b277b` den 30 november och i ordinarie Git-historik från `946a58a` den 1 december.

```text
logit = nätets poäng + typvikt − 0,015 × plats i listan (från 0)
typvikt = +1,20 för play_card, −1,20 för end_turn, −0,15 för use_potion, annars 0
```

I experimenttråden nämnde agenten en fast handlingsprior och att den räknades med i den loggade sannolikheten. Vid förlängningen instruerade en annan agent experimentet att behålla den. Jag hittade ingen användarinstruktion som angav dessa värden eller något godkännande av dem specifikt. Jag hittade heller ingen motivering till storleken. [Schema 13-designen](schema13_design.md#L103) identifierade senare platsavdraget och sköt ändringen till ett separat beteendetest. Kravet på oförändrade policyutdata vid migrering har därmed bevarat även de gamla preferenserna.

[Kodning](../experiments/silent_online/public_ppo/numeric.py#L198) · [CPU-aktör](../experiments/silent_online/public_ppo/schema10_actor.c#L611) · [PPO-nätets poäng](../experiments/silent_online/public_ppo/schema12_torch.py#L117)

Vikterna läggs till före softmax under både insamling och uppdatering. Inget tyder på att just dessa vikter skapar ett fel i PPO-kvoten. Vid samma nätpoäng och bortsett från platsen blir oddskvoten för ett kort relativt turavslut exp(2,4) ≈ 11. Modellen kan lära en kompensation. En fryst modell som plötsligt tappar tillägget mäter känslighet, inte styrka efter omträning.

## 1. Tid som försvinner vid lägereldar

I fyra EMA-paneler med samma 192 seeds räknade vi varje par av närliggande kommandon där modellen väljer SMITH och sedan skip_select. Vi räknar första avbrottet per besök som legitimt. Varje ytterligare par vid samma besök kostar två beslut. [Motortestet](../experiments/silent_online/public_ppo/patch-v0114/test_skip_select.py#L56) kontrollerar att alternativen och leken är kvar efter avbrottet.

| EMA | Seeds med upprepning | Flest avbrott vid ett besök | Beslut i upprepade par / alla beslut | Andel |
|---|---:|---:|---:|---:|
| v16265 | 65 | 7 858 | 57 880 / 155 339 | 37,26 % |
| v16421 | 27 | 2 189 | 8 448 / 105 212 | 8,03 % |
| v16698 | 28 | 720 | 6 094 / 104 351 | 5,84 % |
| v16916 | 8 | 281 | 1 036 / 96 016 | 1,08 % |

Det värsta fallet var TIME1129_EVAL_0000174 vid v16265, våning 15 i akten. Vid v16916 var det TIME1129_EVAL_0000160, våning 14. Beslutsandelarna gäller de loggade utvärderingarna. De mäter varken träningens tidsåtgång eller andelen bortkastad GPU-tid. Orsaken till beteendet är öppen.

**Åtgärd.** Logga upprepningar och unika tillstånd även under träning. Utvärdera ett gemensamt val för vila och respektive möjlig uppgradering i en separat gren. Kontrollera särskilt andra lägereldsalternativ och lägen där en avbruten meny ändrar spelvärlden. Behåll möjligheten att avbryta tills likvärdighet är testad. Ett straff eller en tvingad uppgradering skulle ändra spelet.

## 2. Hur mycket påverkar plats och handlingstyp?

På en v16916-runda med 358 stridslägen med minst två val bytte 31 förstaval när typvikterna togs bort, 5 när bara platsavdraget togs bort och 37 när båda togs bort. I sista testet gick 27 från att spela kort till turavslut. Varje test använder samma frysta lägen. Ingen fortsättning simuleras.

I [makrologgarna](../experiments/silent_online/public_ppo/eval_macro_choices.py#L68) finns även sannolikheter för de faktiskt erbjudna alternativen. Genom att multiplicera pⱼ med exp(0,015 × j) kan vi uppskatta hur rangordningen skulle se ut utan platsavdraget. Vi räknar ett byte bara om en annan kandidat säkert går om den ursprungliga ettan inom skriptets avrundningsmarginal. Det går inte alltid att återvinna exakt vem som vinner när mycket små sannolikheter avrundats till noll.

| Val i de fyra panelerna | Bytt förstaval | Loggade beslut med fler än ett val |
|---|---:|---:|
| Kortbelöning | 15 | 11 135 |
| Vägval | 5 | 9 681 |
| Butik | 24 | 6 632 |
| Korturval med minst 64 alternativ | 13 | 50 |

Största observerade meny hade 1 001 alternativ. På v16421, seed 29, våning 1, kunde modellen välja bland 1 001 uppgraderingsalternativ. Platsavdraget mellan det första och sista var 15 logits. Vid fler än 1 024 kombinationer växlar [rollout](../experiments/silent_online/public_ppo/rollout.py) till stegvisa inkludera/uteslut-val. Den kapar inte listan vid 1 024. Panelernas seeds återanvänds och deras steg är korrelerade.

**Separat ordningseffekt.** Vi vände ordningen i 335 sparade belöningsmenyer med flera kort, kodade om varje läge och jämförde samma fysiska kort efter omordning. Förstavalet ändrades i 14 fall. Utan platsavdraget blev det 13. När korten dessutom behöll sina ursprungliga index blev det noll. Siffrorna anger ändrade val av kortinstans eller annat alternativ, även när två instanser kan ha samma effekt. [Index är ett synligt numeriskt fält](../experiments/silent_online/public_ppo/schema10_features.py#L58). Att bara ta bort avdraget löser därför inte ordningskänsligheten.

**Åtgärd.** Gör separata test av typvikter, platsavdrag och kortens index vid belöningar. Behåll index i bindningen som skickar kommandot. Testa omkastade erbjudanden med samma utfallsmål. Ta inte bort ordning globalt där plats, granne eller spelordning har betydelse. Mät helvinster och större korturval efter anpassning med samma träningstid.

## 3. Två luckor i kartinformationen

* **Redan vid vägval.** [Ruttkodningen](../experiments/silent_online/public_ppo/schema10_features.py#L412) sammanfattar nåbara rum, avstånd och vissa min/max-värden. I ett kontrollerat exempel byttes ett frågetecken på rad 2, kolumn 6 med en vanlig strid på rad 8, kolumn 6. Minsta antal synliga vanliga strider på vägar fram till första eliten ändrades från 2 till 3 för den högra grenen. Hela indata inklusive alternativ och fasta vikter var byte för byte identiska. Det är ett konstruerat motexempel på en sparad karta. Vi har inte visat hur ofta båda kartvarianterna genereras. Måttet utesluter vägar utan elit.
* **Efter vägval.** [Rollout.features](../experiments/silent_online/public_ppo/rollout.py) begär kartlayout bara i map_select. Den fanns i 340 av 340 sparade kartlägen, i noll av 344 kortbelöningar och noll av 340 butiker. Modellen ser bland annat akt, våning, aktuell lek, historik och boss. Den saknar den konkreta fortsättningen när den ska köpa eller välja kort. [Pre-fight-huvudet](../experiments/silent_online/public_ppo/online_prefight.py) tränar på valda Monster- och Elite-rum. Det delar representation med policyn. Prognosen matas inte direkt tillbaka som en vägpoäng.

**Åtgärd.** Beräkna antal garanterade strider, möjliga belöningsrum, butiker och vilor före första eliten per väg samt om eliten kan undvikas. Skilj på möjliga och tvingade fortsättningar. Återanvänd samma offentliga ruttinformation vid draft, shop och vila. Inga framtida slumputfall eller verkliga dolda möten får ingå.

## 4. Lagliga handlingar och automatiska beslut

* Den [pinnade klienten](../artifacts/public-ppo-source-9fa35b1986a8e689bbd4b1040bb30c621738a9be/src/sts2rl/native.py#L135) erbjuder drycker i strid. Rollout lägger till dem i butik. I de fyra arkiven fanns 6 kartlägen och 5 kortbelöningar med minst en dryck markerad som användbar utan något use_potion-val. Ett exempel är Fruit Juice med fulla platser på v16916, seed 70, våning 2. Kontrollera mot motorn om kommandot kan genomföras säkert i respektive fas, inklusive att den pågående belöningen är kvar.
* [C#-värden](../artifacts/public-ppo-schema13-v114-parity4-ram/src/Sts2Headless/RunSimulator.cs#L2402) försöker ta guld, reliker och drycker automatiskt. Kortbelöningar köas separat. Policyn får inget eget val för att byta ut en dryck vid fulla platser här. Hur många bra drycker som faktiskt förloras kräver motortelemetri.
* Butiksmasken för att kasta drycker vid ledig plats är separat och avsiktlig. Redan betalda reliker filtreras för att undvika dubbla köp. Giftmasken kräver ett särskilt experimentläge och var avstängd i den granskade körningen. Dolda powers och okänd dragordning filtreras för att undvika informationsläckage. Kontrollera andra belöningsalternativ än REROLL och SACRIFICE vid patchbyte.
* [Den extra läsningen av leken](../experiments/silent_online/public_ppo/schema13_features.py#L12) täcker fem makrofaser. Händelser och val av kortpaket saknar denna extra väg. De har fortfarande den gemensamma lekrepresentationen. Ingen uppmätt styrkeförlust för detta.

## 5. Belöning och hjälpmål

I v17111–17145 motsvarade summan 2 930,46 exakt golv, aktbonusar, vinster och ett steggränsstraff inom loggprecision. Alla 930 icke-terminala avbrott rapporterade bootstrap skild från noll. Ingen extra elitbonus förekom. [Belöningskonstanterna](../experiments/silent_online/public_ppo/pipeline_state.py#L19) ger +0,02 per våning, +0,10 och +0,50 för akt 1 och 2, +1,50 för första bossen i akt 3, +4 för helvinst, 0 vid död och −1 vid steggränsen.

Detta kan ge målkonflikter. Om två strategier i övrigt är lika skulle 10 procentenheter högre sannolikhet att klara första slutbossen ge +0,15, vilket väger upp 3 procentenheter lägre helvinstchans, −0,12. Det visar vad målfunktionen tillåter. Det visar inte att modellen har valt en sådan strategi.

**Asymmetrisk träning på övningsstrider.** [Episoden](../experiments/silent_online/public_ppo/ppo_actor.py#L164) avbryts vanligen efter överlevd encounter replay. Båda Act 3-bossstarterna är undantagna. Av 148 övriga avslut var 94 överlevda avbrott och 54 terminala förluster. [Hjälpmålen](../experiments/silent_online/public_ppo/schema12_aux.py#L46) för helvinst får bara kända utfall vid förlust i den gruppen. Överlevnad registreras korrekt som okänt utfall. Själva urvalet blir ensidigt. Alla encounter-replays tillsammans stod för 8 149 av 860 160 beslut, och 14 återställningsfel rapporterades.

Testa att maskera helvinst och återstående våningar på de lokala övningsstriderna, behåll stridsmålen och PPO-bootstrap. Mät motsvarande effekt av att över generationsgränser bara fylla tillbaka ett makrobeslut per våning. Använd inte vinsthuvudet som kalibrerad prognos utan separat test.

## 6. Utvärdering och PIMC

* [EMA-skriptet](../artifacts/public-ppo-schema10-v114-main/ema-eval/evaluate.py#L212) provar om oavslutade rundor med gränser på 30 000, 100 000 och 300 000 steg. Huvudträningen och PIMC använder 3 000. Totalt 11 av 768 EMA-körningar passerade 3 000. Ingen av dem vann. Våningsstatistik och beslutstid påverkas ändå. Spara alltid resultat vid samma gräns och märk längre diagnoskörningar separat.
* [CLI](../experiments/silent_online/public_ppo/cli.py#L21) väljer råa vikter som standard. Dashboardens EMA och [PIMC v2](../experiments/silent_online/public_ppo/pimc_v2.py) använder EMA. Ange checkpoint, vikttyp, aktlista, gamma, runtime, seedpanel, stegtak och valmetod uttryckligen vid jämförelser. Kontrollpunkten i PIMC:s standardargument vid granskningen var en äldre Schema 12-start.
* PIMC:s grundinställningar prioriterar bossar och eliter i akt 2–3. Fasta poäng påverkar både trösklarna för sökning och vilka kandidater som går vidare. Första omgången tar normalt fyra alternativ och ser till att basvalet ingår. Fortsättningar väljer högsta poäng även när policyn utanför sökningen samplar. [Den separata stridsproben](../experiments/silent_online/public_ppo/pimc_fight_probe.py#L17) väljer första nådda Act 1-eliten respektive första nådda Act 3-bossen. Den besvarar inte frågan om värdet av sökning vid den andra bossen.

## Reproduktion

Kör från projektroten på Helmer med de befintliga lokala arkiven, CPU-aktören och Python 3.14.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/audit_schema13.py
```

[Mätkod](../experiments/silent_online/public_ppo/audit_schema13.py) · [Sparade resultat](evidence/schema13-policy-audit-2026-12-12.json)

Skriptet läser versionsbundna EMA-vikter, kartor och menyloggar, första 35 generationerna från v17111 samt den SHA256-kontrollerade lokala v16916-filen med 500 beslut. De sparade kortbelöningarna för omordning utgör ett mindre urval än de loggade sannolikheterna. Alla test av omordning och borttagna vikter gäller fasta tillstånd. Effekter på vinstfrekvens kräver parade speltester och därefter separata träningsförsök.
