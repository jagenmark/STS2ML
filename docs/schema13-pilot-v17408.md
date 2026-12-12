# Schema 13 från v17408

**Beslut.** Behåll huvudkörningen oförändrad. Testa först borttagna vikter
per handlingstyp under längre träning. Behåll lägereldens två steg vid
nästa försök med uppgraderingar. Använd den kompakta HP-prognosen om
prognoserna går vidare till ett längre test.

[Resultat per seed, kontrollsummor och beteendemått](evidence/schema13-pilot-v17408.json)
innehåller även resultatet från den separata PIMC-analysen. Varje post i
`outcomes` anger helvinst, våning och antal beslut i den ordningen.

## Två extra vinster på 48 nya seeds

Efter den första panelen valdes `kind` ut för ett nytt prov med samma
slutvikter på 48 oanvända seeds. I denna variant försvinner +1,2 för att
spela kort, −1,2 för turavslut och −0,15 för dryck. Positionsavdraget
finns kvar. Det rör sig om tillägg till modellens poäng före softmax.

| Variant | Akt 1 klar | Akt 2 klar | Helvinster | Medelvåning |
|---|---:|---:|---:|---:|
| Kontroll | 34 | 26 | 1 | 35,25 |
| Utan typvikter | 33 | 22 | 3 | 32,69 |

Båda vann samma spel en gång. Varianten vann ytterligare två, medan
kontrollen saknade egna unika vinster. Med bara två par där vinnaren
skiljer sig ger ett exakt tvåsidigt McNemar-test p = 0,50. Skillnaden
kan bero på slump. På 358 sparade stridslägen steg den genomsnittliga
sannolikheten att avsluta turen från 17,44 till 23,25 procent direkt
när vikterna togs bort. Följ särskilt tidiga dödsfall i nästa försök.

## Första panelen

Varje rad har samma 12 seeds. Dryckesvarianten jämförs med kontrollen
på samma särskilda motor. De två sista varianterna tillkom efter att vi
sett beteendeförändringarna och är explorativa.

| Ändring | Akt 1 klar | Akt 2 klar | Helvinster | Medelvåning |
|---|---:|---:|---:|---:|
| Kontroll | 10 | 9 | 2 | 40,58 |
| Kartinformation | 10 | 7 | 1 | 35,83 |
| Kartinformation och vägkombinationer | 11 | 7 | 1 | 38,00 |
| Handens skadepotential | 12 | 8 | 1 | 41,58 |
| HP-prognos i egna token | 9 | 5 | 0 | 31,58 |
| Kortbelöningar utan ordning | 10 | 8 | 1 | 38,83 |
| Utan positionsavdrag | 10 | 9 | 1 | 39,25 |
| Utan typvikter | 11 | 9 | 3 | 42,42 |
| Kontroll på dryckesmotorn | 10 | 9 | 2 | 40,58 |
| Utökade dryckesval | 10 | 8 | 2 | 38,50 |
| Alla uppgraderingar i första menyn | 9 | 5 | 0 | 32,00 |
| Utökad lek | 11 | 9 | 0 | 42,08 |
| Kompakt HP-prognos | 11 | 9 | 0 | 41,92 |
| Lås giltig uppgradering i andra steget | 10 | 9 | 2 | 40,58 |

Samtliga 264 spel nådde spelslut inom 3 000 beslut. Den första panelen
och de 48 nya paren redovisas separat eftersom den första styrde urvalet.

## Vad ändrar modellen direkt?

På sparade lägen jämfördes råvikterna först före träning, sedan efter
varje variants egna uppdateringar mot den uppdaterade kontrollen.
Sannolikheterna nedan är medelvärden över menyer före träning. De anger
hur stor sannolikhetsmassa modellen gav valet, oavsett vad den samplade.

* **Lägereld.** När alla kort blev egna val sjönk sannolikheten för vila
  från 12,96 till 0,79 procent i tio menyer. Flera uppgraderingar delar
  då på samma softmax som vila. Med `PUBLIC_COMMIT_SMITH=1` var hela
  fördelningen identisk i samtliga tio menyer. Först efter valet SMITH
  döljs avbryt vid ett giltigt obligatoriskt val av ett kort. Motortester
  täcker Miniature Tent i båda ordningarna. Den lilla spelpanelen säger
  inget säkert om hur ofta en loop annars skulle ha uppstått.
* **Strid.** En separat HP-prognos per handling ändrade förstavalet i
  125 av 358 lägen och ökade sannolikheten för dryck från 0,82 till
  7,96 procent. Med `PUBLIC_TURN_HP_FRACTION=1` placeras slut-HP som
  andel i handlingens befintliga observation med markering av osäkerhet.
  Då ändrades 23 förstaval och dryck fick 1,82 procent. Handens
  skadepotential ändrade fem förstaval. Liten avvikelse säger inget om
  prognosens träffsäkerhet. Validera dynamiska kort och reliker mot motorn.
* **Karta och ordning.** Ny kartinformation ändrade 12 av 135 förstaval,
  med vägkombinationer 10 av 135. Indexfria kortbelöningar ändrade 13
  av 344. Att enbart ta bort positionsavdraget ändrade 4 av 1 199 val.
  Det behövs permutationstester för att mäta kvarvarande ordningsberoende.

## Sökning och replay på äldre bosslägen

På [v8727](pimc-heldout-v8727.md) användes 1 801 träningslägen och 202
separata valideringslägen från 27 spel. En linjär modell med L2-straff
skattade nyttan av sökning från bland annat modellens sannolikheter,
värdeprognoser och tur. Den fick välja 101 av 202 lägen. Kortsiktig
förbättring per tillgängligt läge blev 0,01443 mot 0,01142 för slumpen.
Skillnaden var +0,00301 med ett 95-procentigt intervall från −0,00287
till +0,00878 vid bootstrap per seed. Entropi och liten skillnad mellan
de två bästa valen gav lägre punktestimat än slumpen. Urvalet gjordes i
efterhand på en redan avgränsad grupp. Lika många sökningar kan ta olika
lång tid. Mät helvinster vid lika söktid på aktuella vikter före införande.

För replay uppskattades hur en ändring av sista policylagret på 450
träningslägen skulle påverka andra seeds. Tre urval jämfördes med 64
slumpurval vid lika stor ändring av loggodds. Varken hög första sökvinst,
stor bekräftad skillnad eller gradienter som stämde överens mellan seeds
gav en säker förbättring. Faktisk PPO-träning med ändrad replaymix återstår.

## Metod och upprepning

Alla varianter utgick från samma vikter och Adam-tillstånd. Varje variant
fick 2 × 4 × 128 nya beslut, minibatch 128, två epoker och 16 Adam-steg
med LR 0,00005 och gamma 1. Ingen replay, överlappning eller elitbonus.
Vi kontrollerade minibatchordning och kedjan av kontrollsummor. Utvärderingen
samplade från råvikter utan sökning på seedindex 30000–30011 och sedan
40000–40047. EMA med decay 0,999 hade efter 16 steg behållit drygt
98 procent av startvärdet. Den här korta anpassningen prövar framför allt
om ändringarna fungerar med redan inlärda vikter. Varje variant har bara
en träningskörning. Testa flera startvikter och lika träningstid före beslut.

Kör från projektroten med CPython 3.14, CPU-miljön för Torch, de arkiverade
lägena, motorerna `public-ppo-schema13-v114-fast` och `potion-choices-s13-lab`
samt `public-ppo-schema13-policy-lab/schema13_deck8.dll`. Huvudkörningens
motor uppdaterades separat under försöket. Piloten behöll sina motorer.
Eftersom CPU-belastningen varierade går det inte att jämföra genomströmning
utifrån dessa tider.

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/schema13-pilots/v17408-b'
py -3.14 "$p/policy_pilot.py" $run --version 17408
py -3.14 "$p/policy_pilot.py" $run --arms fraction commit
py -3.14 "$p/policy_pilot.py" $run --confirm
py -3.14 "$p/policy_pilot.py" $run --report
py -3.14 "$p/policy_shift.py" $run
py -3.14 "$p/policy_shift.py" $run --post
.venv/cpu/Scripts/python.exe scripts/pimc_transfer_pilot.py
```

Använd en ny katalog för varje nytt försök. För att fortsätta ett avbrutet
försök med samma kod, kör om kommandot utan `--version`. Redan klara paneler
och beräknade beslutsfördelningar återanvänds.
