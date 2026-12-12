# Hur ofta fastnar Silent vid lägerelden?

## Huvudträningen

[Granskningen av träningsloggarna](evidence/decision-training-v18482.json) räknar varje nytt spel från våning ett en gång. Replay, även seed replay, är utesluten. Ett spel hör till den generation där det avslutades. Stegtaket är 3 000 beslut. Andelen beslut utanför strid mäts över alla träningsrader, även replay.

| Versioner | Nya avslutade spel | Stegtak | Över 1 500 beslut | Beslut utanför strid |
|---|---:|---:|---:|---:|
| 17719–17940 | 9 770 | 3 | 5 | 15,4 % |
| 17941–18062 | 5 181 | 2 | 4 | 15,7 % |
| 18063–18353 | 12 544 | 7 | 13 | 15,9 % |
| 18354–18481 | 4 838 | 40 | 124 | 26,5 % |
| 18482–18582 | 3 792 | 33 | 124 | 26,7 % |
| 18583–18701 | 4 859 | 22 | 63 | 20,4 % |
| 18702–18883 | 7 566 | 9 | 23 | 16,7 % |
| 18884–19141 | 11 185 | 9 | 13 | 15,6 % |
| 19142–19373 | 10 189 | 4 | 9 | 15,5 % |
| 19374–19393 | 861 | 0 | 1 | 16,4 % |

Under de sista 32 generationerna före v18482 blev det 23 stegtak på 1 119 spel. Det går inte att avgöra i vilken meny varje träningsspel slutade enbart från dessa kvitton. Vissa långa spel är långa av andra skäl.

[Mätningen från v18482](evidence/decision-training-v18702.json) använder två hela segment och de första 20 generationerna från v18702. Med uppstart av utrullningen och sista uppdateringen inräknade var takten i det sista fönstret 2 845 beslut/s, varav 2 329 stridsbeslut/s. De 823 spel som avslutades utan stegtak motsvarar 17 147 per timme om takten skulle hålla.

I [de första 20 generationerna med fast10 från v18884](evidence/decision-training-v18884.json) blev motsvarande siffror 2 831 beslut/s, 2 391 stridsbeslut/s och 832 vanliga avslut på 833 nya spel. Ett spel nådde stegtaket. Dessa två 20-generationsfönster ligger före omstarten av de privata motortesterna. Korta fönster påverkas lätt av vilka spel som råkar pågå.

[Rapporten från v19142](evidence/decision-training-v19142.json) täcker två hela segment följda av de första 20 generationerna med fast11 från v19142. De 20 generationerna gav 2 902 beslut/s inklusive uppstart, varav 2 452 stridsbeslut/s. Alla 888 nya spel slutade normalt. De privata CPU-proven återupptogs under slutet av detta fönster. Dessa mätningar beskriver arbetslasten och räcker inte för att jämföra motorernas prestanda isolerat.

[Det kompletta segmentet från v19142](evidence/decision-training-v19374.json) hade fyra stegtak på 10 189 nya spel, jämfört med 40 på 4 838 vid v18354–18481. I [de första 20 generationerna från v19374](evidence/decision-training-v19374-steady.json) användes fast12 med tokens7. Då hann 861 nya spel avslutas, inget vid stegtaket. Det längsta spelet krävde 2 796 beslut. Kvittona räcker inte för att avgöra vad som hände i det spelet.

I det senare fönstret gick det 169,51 sekunder mellan första utrullningen och sista uppdateringen. Det motsvarar 2 900 beslut/s, varav 2 425 i strid. Under de 18 kompletta överlappande intervallen i samma fönster var takten 3 181 beslut/s, varav 2 660 i strid. GPU-tränaren blev klar före aktörerna vid alla 18 tillfällen och väntade sammanlagt 41,88 sekunder. PIMC-läraren var avstängd i detta fönster.

Mellan de två hela segmenten med start vid v18063 och v18354 steg beslutstakten från 2 495 till 2 571 per sekund. Stridsbeslut sjönk från 2 098 till 1 889 per sekund. Fullföljda nya spel per timme sjönk från 15 743 till 14 115. Tiderna omfattar första utrullningen till sista avslutade uppdateringen inom varje segment. Modell, motor och övrig last varierade. Här finns inget kontrollerat stöd för att motorbytet orsakade looparna.

## Sparade lägen med känd loop

[Omspelen](evidence/decision-training-smith-v18482.json) utgår från två sparade träningsgränser, v18432 och v18482. Vi valde alla pågående vanliga spel med minst fem identiska option–avbryt-par i följd sist i kommandologgen vid en lägereld. En pågående kortmeny fick också räknas. Varje försök använde motsvarande råvikter från föregående generation och episodens sparade slumptillstånd. En separat CPU-bana följde högst 128 nya beslut i menyn. Den återskapar inte efterföljande PPO-uppdateringar.

* I sju av tolv lägen var spelaren fortfarande kvar efter 128 beslut. De övriga fem lämnade menyn genom ett annat val. Totalt observerades 1 074 beslut.
* Med `PUBLIC_COMMIT_SMITH=1` lämnade alla tolv menyn efter ett eller två beslut. Totalt 22 beslut. När omspel började före valet av tjänst var sannolikheten för SMITH exakt lika i båda fallen.
* Av de tolv ursprungliga spelen i träningen nådde ett stegtaket, två vanns och nio förlorades normalt. Det visar att ett mått baserat på enbart stegtak missar många upprepningar. De simulerade alternativen i detta stickprov spelades bara tills menyn var klar.

## Sparade EMA-utvärderingar

Här räknar vi kommandon i varje enskilt rums besökshistorik. En omedelbar upprepning innebär Uppgradera → Avbryt → Uppgradera utan mellanliggande val. Vi tillskriver varje sådan följd två extra beslut. Nästa Uppgradera kan påbörja ett nytt par. Mätningen säger ingenting om vad modellen skulle ha gjort vid en annan meny.

| EMA | Spel med avbrott av 192 | Avbrott | Direkt återöppning | Två beslut per återöppning / samtliga beslut |
|---|---:|---:|---:|---:|
| v16916 | 22 | 549 | 541 | 1 082 / 96 016 |
| v17304 | 7 | 15 | 11 | 22 / 101 754 |
| v18583 | 85 | 6 347 | 6 275 | 12 550 / 114 328 |

v18583 vann 26 av 192 spel med sampling. Två nådde stegtaket. Efter 71 avbrott bytte modellen till ett annat val och ett sista avbrott saknade efterföljande beslut. Avbrotten vid kortborttagning var 54 och ingår inte i lägereldssiffran. De två äldre utvärderingarna saknar fullständig protokollfil. Historikens storleksordning går att kontrollera, men det går inte att isolera effekten av modellvikter.

## Tre spelregler

* Den ursprungliga menyn tillåter alltid de avbrott som motorn erbjuder.
* `PUBLIC_COMMIT_SMITH=1` behåller första menyn och kräver sedan ett kort när motorn väntar på exakt ett giltigt kort för en vald uppgradering.
* `PUBLIC_RETRY_SMITH=1` tillåter även det första avbrottet. Om samma tjänst öppnas på nytt direkt försvinner avbrottet i den andra kortmenyn. En annan handling emellan bryter följden. Varianten är avsedd för separata försök.

Inget läge sätter en gräns för antalet aktiviteter vid lägerelden. [Motortester](../experiments/silent_online/public_ppo/test_direct_smith.py) täcker även Miniature Tent. Samma kortmeny används för alla giltiga uppgraderingar. Ingen belöning, sannolikhetsvikt eller dryckesregel ändras.

## Oberoende kontroll på v18304

Två banor spelade index 70000–70191 i block om åtta med samma EMA, fast7, tokens4 och fryst kod. Båda körningarna blev klara även om viktfilen senare rensades. [Originalmenyn](evidence/decision-panel-v18304.json) och [bindande uppgradering](evidence/decision-smith-v18304.json) använder samma kodfiler för utrullning, aktör och kodning. Endast regeln för uppgradering varierades. Alla stegtak räknas som förluster.

| Spelregel | Vinster | Nådde sista bossen | Stegtak vid lägereld / butik | Beslut per spel |
|---|---:|---:|---:|---:|
| Sampling, original | 27 | 59 | 0 / 0 | 541,3 |
| Sampling, bindande | 24 | 53 | 0 / 0 | 522,4 |
| Greedy, original | 12 | 30 | 82 / 1 | 1 589,8 |
| Greedy, bindande | 28 | 70 | 0 / 1 | 587,2 |

Vid greedy tillkom 16 vinster och ingen tidigare vinst försvann. Alla nya vinster kom från spel som tidigare nådde gränsen. Skillnaden är +8,33 procentenheter, parat 95-procentigt bootstrapintervall +4,69 till +12,50. Butiksloopen blev kvar på index 70189. Vid sampling tillkom tre vinster och sex försvann. Skillnaden är −1,56 procentenheter med intervall −4,69 till +1,56. I 77 samplade spel ändrades slutlig vinst, våning, avslutstyp eller antal beslut.

Detta mäter en ändrad meny med frysta vikter. Träningens vinsttakt efter att modellen fått lära om går inte att läsa ut. [Det tidigare provet på v17920](schema13-decisions-v17920.md) ändrade samtidigt kortborttagning i butiken och hade olika källkodsversioner i de två försöken. Det utgör en separat kontroll.

## Två menyingrepp på v18583

Alla 192 spel med [originalmenyn](evidence/decision-panel-v18583.json) fick exakt samma vinst, våning, avslutstyp och antal beslut som den sparade EMA-utvärderingen. De andra två försöken använde samma fast7, tokens4, frysta vikter, aktörskod, index 0–191 och sampling. Båda behöll möjligheten att utföra flera tjänster när spelet tillåter det.

| Meny | Vunna spel | Sista bossen | Stegtak | Val av vila | Öppnade uppgraderingar | Avbrutna | Beslut per spel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 26 | 64 | 2 | 698 | 7 058 | 6 347 | 595,5 |
| [Bindande uppgradering](evidence/decision-smith-v18583.json) | 19 | 64 | 0 | 646 | 772 | 0 | 529,6 |
| [Ett avbrott tillåtet](evidence/decision-retry-v18583.json) | 17 | 62 | 0 | 672 | 898 | 157 | 539,4 |

Val av vila och uppgradering räknas i den första lägereldsmenyn. Antalet avbrott är `skip_select` i kortmenyer med syftet `smith`. Alla 6 347 sådana val i originalet följde på en vald lägereldsuppgradering. Att räkna alla bekräftade kortval med syftet `smith` skulle ge 772 i originalet, vilket även inkluderar andra uppgraderingar. Skillnaden mellan 7 058 och 6 347 öppningar är inte heller ett mått på färdiga uppgraderingar. Spel 87 nådde gränsen direkt efter ett öppnande och spel 160 vid ett avbrott.

* Bindande uppgradering gav två nya vinster och nio tappade. Skillnaden var −3,65 procentenheter. Det parade bootstrapintervallet på 95 % var −7,29 till −0,52. Ett exakt dubbelsidigt teckentest över de elva avvikande paren gav p = 0,065. Med så få olika utfall kan metoderna hamna på varsin sida om 5 %.
* Ett tillåtet avbrott gav en ny vinst och tio tappade. Skillnaden var −4,69 procentenheter, intervall −8,33 till −1,56 och exakt p = 0,012. Jämfört direkt med bindande uppgradering fick den fem nya vinster och sju tappade, exakt p = 0,774. Jämförelserna är explorativa och har ingen korrigering för flera försök.

När en spelare slipper ett menyval kan efterföljande slumpdrag hamna på andra beslut. Skillnaden i vinster kan alltså inte tillskrivas ett visst kortval. Båda varianterna minskade ändå antalet viloval och tog bort båda avbrotten vid stegtaket. Med den nuvarande policyn rekommenderar jag att behålla originalmenyn för sampling. En eventuell förändring av träningen behöver ett separat träningsförsök.

## När modellen ångrar sig

I den sparade EMA-utvärderingen på v18583 fanns avbrott vid 151 lägereldsbesök i 85 spel. Efter avbrott valde modellen vila 70 gånger och grävde efter en relik en gång. Det är ett konkret skäl att undvika lösningar som förutsätter att ett valt SMITH alltid betyder att spelaren verkligen vill uppgradera.

Schema 13 ser de senaste 16 kommandona. När modellen växlar mellan samma två menyer är hela den historiken efter åtta varv fylld av samma mönster. [Kontrollen med frysta vikter](../experiments/silent_online/public_ppo/campfire_cycle.py) kräver två ytterligare fullständiga varv med samma kodade indata, motorobservation, handlingsordning och sannolikheter. Därefter dras återkommande val med exakt samma slumptalsgenerator i samma ordning tills modellen kommer ur loopen eller når stegtaket. Det första riktiga valet skickas till motorn. Om det öppnar uppgraderingsmenyn igen verifieras kortmenyn innan det redan dragna kortet väljs.

Ett överhoppat par kostar fortfarande två virtuella beslut. Testet gäller sampling med en fryst modell. En PPO-aktör som helt utelämnade de två raderna skulle förändra träningsfördelningen, tidshorisonten och vilka fördelar som beräknas för tidigare handlingar. Detta försök är därför avskilt från träningen.

## En kosmetisk siffra ändrar utfallet

I [första kontrollen av genvägen](evidence/decision-cycle-v18583.json) hoppade motorn över 11 558 av 114 347 beslut i 23 av de 192 spelen. Alla 23 slutade med samma utfall, stegantal, våningar och bossresultat som kontrollen. Ett annat spel, nummer 70, förlorades efter 623 beslut i stället för att vinnas efter 604. Det hade inga överhoppade beslut. Kontrollprogrammet stoppade med fel och behöll rapporten.

Fyra nya körningar av nummer 70 i fast7 vann efter 604 beslut. Modellens indata skilde sig vid steg 462 och 463, räknat från noll, även mellan körningar med originalmenyn. I The Trial fyller spelet i ett deltagarnummer från en separat slumpkälla. Numret är kosmetiskt men finns i alternativens `vars`. [Provet](evidence/decision-trial-v18583.json) varierade enbart deltagarnumret i modellens indata och behöll timing för samtliga slumpdragningar.

* Modellen accepterade uppdraget för samtliga 898 nummer. Vid andra frågan varierade sannolikheten för Guilty mellan 8,90 och 16,16 %. Slumpdragningen låg på 14,78 %. Nummer 101–152 gav Guilty, 153–998 gav Innocent.
* Med nummer 152 blev det förlust efter 623 beslut och med nummer 153 vinst efter 604 beslut. Båda resultaten upprepades med och utan genvägen. Detta räcker för att återskapa skillnaden. Numret från den ursprungliga förlusten saknas.
* [Byggflaggan](../experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1) `-SeedTrial` för träning använder samma separata slumptalsföljd som PIMC. För de tre provade fröna gav båda motorerna 678, 188 respektive 651 i två processer med upprepade omstarter. Med 678 var kontrollsummorna över spelobservationer, modellindata, sannolikheter och val identiska för alla fyra upprepningar av spel 70.

Detta gör experimentet reproducerbart på den punkten. Modellen ser fortfarande ett irrelevant tal. En separat ändring av observationsschemat kan utelämna just detta fält efter kontroll av gamla vikter. Behåll andra dynamiska värden som påverkar valet.

## Samma 192 spel med ett reproducerbart deltagarnummer

[Kontrollen med fast deltagarnummer per frö](evidence/decision-trial-control-v18583.json) gav samma sparade rader per spel som originalmenyn med fast7. [Omprovet av genvägen](evidence/decision-trial-cycle-v18583.json) matchade kontrollens samtliga nio jämförda fält i 192 av 192 spel, även spel 70. Båda fick 26 vinster, två stegtak och 114 328 räknade beslut. Genvägen användes i 23 spel och behövde skicka 102 770 beslut till motorn. Det är 11 558 färre, eller 10,1 % av alla beslut.

Detta är en kontroll av utfall och beslutsräkning i fryst utvärdering. Den visar varken 10,1 % kortare väggtid eller ett sätt att utelämna samma träningsrader utan effekt på PPO. Huvudträningen använder sedan v19142 ett reproducerbart deltagarnummer i fast11. Den använder fortfarande originalmenyn utan genvägen.

## Reproduktion

[Omspelsverktyget](../experiments/silent_online/public_ppo/check_smith_boundary.py) kräver originalgränserna samt beteendevikterna v18431 och v18481. Dessa tillfälliga filer har rensats ur huvudkatalogen efter utvärderingen v18583. Omspelsrapporten bevarar kontrollsummor, sannolikheter och faktiska val per fall. [Loggverktyget](../experiments/silent_online/public_ppo/decision_training.py) kan användas direkt med den sparade rapporten.

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18482.json 17719 17941 18063 18354 18482 18514 --snapshots docs/evidence/decision-training-smith-v18482.json --ema 16916 17304 18583
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18702.json 18482 18583 18702 18722 --ema 18583
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18884.json 18884 18904
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v19142.json 18702 18884 19142 19162
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v19374.json 19142 19374 19394
$metrics = (Get-ChildItem 'artifacts/public-ppo-schema13-v114-main/train' -Filter 'metrics-19374-*.jsonl').FullName
py -3.14 -B "$p/ppo_throughput.py" $metrics --intervals 18 --episodes
```

För nya parade körningar med [beslutspanelen](../experiments/silent_online/public_ppo/decision_panel.py) anger man samma checkpoint och ändrar enbart menyflaggan. Om källan ligger i huvudkatalogen behåller panelen en egen verifierad viktfil för återstart. [Rapportverktyget](../experiments/silent_online/public_ppo/decision_report.py) stoppar jämförelser med olika kod, blockstorlek eller policyinställningar utöver menyvalen. Historiska försök med olika källkod kan granskas med `--allow-source-change`. Då sparas alla avvikande kontrollsummor i resultatet.

Exempel för ett nytt prov i en separat PowerShell-process med bevarade vikter och två CPU-banor. Använd samma källfiler från första till sista blocket. Efter avbrott kan samma kommando läsa färdiga block och fortsätta.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/recheck-18583'
$ck = 'artifacts/schema13-pilots/feedback-v18560/checkpoints/v18583.npz'
$rt = 'artifacts/public-ppo-schema13-v114-fast7'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens4.dll'
foreach ($arm in 'control','smith','retry') {
  $env:PUBLIC_COMMIT_SMITH = [int]($arm -eq 'smith')
  $env:PUBLIC_RETRY_SMITH = [int]($arm -eq 'retry')
  py -3.14 -B "$p/decision_panel.py" "$lab/$arm" $ck --first 0 --seeds 192 --block 8 --modes sample --runtime $rt --dll $dll
}
$env:PUBLIC_RETRY_SMITH = '0'
foreach ($arm in 'smith','retry') {
  py -3.14 -B "$p/decision_report.py" "$lab/$arm" --compare "$lab/control"
}
py -3.14 -B "$p/campfire_cycle.py" "$lab/cycle" "$lab/control" $ck --runtime $rt --dll $dll
```

Bygg en separat motor för [provet av deltagarnumret](../experiments/silent_online/public_ppo/check_trial_number.py). Använd ett ledigt namn. För ett parat test av genvägen med samma motor, kör blocket ovan med ny arbetskatalog och `$rt` satt till den nya motorn.

```powershell
pwsh -NoProfile -File "$p/patch-v0114/stage-throughput.ps1" -Mode Training -Name s13-trial-recheck -SettleMapEntry -SeedTrial
$rt = 'artifacts/s13-trial-recheck'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path $rt).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
py -3.14 -B -m pytest "$p/test_seeded_trial.py" -q
py -3.14 -B "$p/check_trial_number.py" $ck "$lab/trial.json" --runtime $rt --dll $dll --index 70 --numbers 152 153
py -3.14 -B "$p/decision_panel.py" "$lab/trial-control" $ck --first 0 --seeds 192 --block 8 --modes sample --runtime $rt --dll $dll
py -3.14 -B "$p/decision_report.py" "$lab/trial-control" --evidence "$lab/trial-control.json"
py -3.14 -B "$p/campfire_cycle.py" "$lab/trial-cycle" "$lab/trial-control" $ck --runtime $rt --dll $dll
```
