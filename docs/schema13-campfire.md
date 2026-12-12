# Hur ofta fastnar Silent vid lägerelden?

## Huvudträningen

[Granskningen av träningsloggarna](evidence/decision-training-v18482.json) räknar varje nytt spel från våning ett en gång. Replay, även seed replay, är utesluten. Ett spel hör till den generation där det avslutades. Stegtaket är 3 000 beslut. Andelen beslut utanför strid mäts över alla träningsrader, även replay.

| Versioner | Nya avslutade spel | Stegtak | Över 1 500 beslut | Beslut utanför strid |
|---|---:|---:|---:|---:|
| 17719–17940 | 9 770 | 3 | 5 | 15,4 % |
| 17941–18062 | 5 181 | 2 | 4 | 15,7 % |
| 18063–18353 | 12 544 | 7 | 13 | 15,9 % |
| 18354–18481 | 4 838 | 40 | 124 | 26,5 % |
| 18482–18513 | 1 185 | 9 | 44 | 28,1 % |

Under de sista 32 generationerna före v18482 blev det 23 stegtak på 1 119 spel. Det går inte att avgöra i vilken meny varje träningsspel slutade enbart från dessa kvitton. Vissa långa spel är långa av andra skäl.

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

## Reproduktion

[Omspelsverktyget](../experiments/silent_online/public_ppo/check_smith_boundary.py) kräver originalgränserna samt beteendevikterna v18431 och v18481. Dessa tillfälliga filer har rensats ur huvudkatalogen efter utvärderingen v18583. Omspelsrapporten bevarar kontrollsummor, sannolikheter och faktiska val per fall. [Loggverktyget](../experiments/silent_online/public_ppo/decision_training.py) kan användas direkt med den sparade rapporten.

```powershell
$p = 'experiments/silent_online/public_ppo'
py -3.14 -B "$p/decision_training.py" docs/evidence/decision-training-v18482.json 17719 17941 18063 18354 18482 18514 --snapshots docs/evidence/decision-training-smith-v18482.json --ema 16916 17304 18583
```
