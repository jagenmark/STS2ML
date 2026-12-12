# Schema 13 efter v17664

Huvudkörningen behöll sina inställningar. [Mätdata](evidence/schema13-followup-v17664.json)
innehåller seedutfall som [vinst, våning, beslut], hashvärden, kartprovet,
motorkontroller och två körningar av Fairy-testet.

## Vad som fungerade

* **Lägerelden.** Samma råvikter med och utan `commit_smith` gav samma
  helvinster och slutvåningar på alla 64 seeds. Det enda avvikande kvittot
  var seed 50032 med 616 mot 640 beslut. Äldre EMA-fall v16265/174 och
  v16916/160 fick 675 och 714 beslut. Båda förlorade. Första menyn behöll
  samma indata vid alla 22 besök. Vid 5 av 15 uppgraderingar hade den
  gamla andra menyn samplat avbryt på samma slumptal. Återställning mitt i
  kortvalet och Miniature Tent testades separat. En [frivillig övergång](../experiments/silent_online/public_ppo/direct_smith.md)
  finns för en specifik checkpoint. Ingen övergång i huvudkörningen är gjord.
* **Kartan.** Flytta ett framtida vanligt monster genom att byta plats
  med ett frågetecken. Behåll valen, grafen och antalet rum. Välj första
  exemplet per meny där den relativa minimikostnaden i monster på väg
  till första eliten ändras medan originalkodningen förblir identisk.
  Alla 71 sådana kartpar fick olika indata med de nya vägkombinationerna.
  Efter träning bytte modellen förstaval i fem av dem. Urvalet konstruerades
  för att hitta informationsförlust. Det mäter varken förekomst på slumpkartor
  eller korrekta vägval.

## Träning och spel

Varje arm startade från v17664 inklusive Adam, fick 16 × 512 nya beslut
och 128 Adam-steg, minibatch 128, gamma 1, LR 0,00005 och två epoker. Ingen
replay, överlappning eller elitbonus. En CPU-körning per arm. Samplade råvikter
utan sökning på index 50000–50063. Samtliga spel nådde spelslut. Piloten
använde samma testmotor och DLL som [första studien](schema13-pilot-v17408.md).
Andra prestandatester ändrade datorns belastning under tiden. Jämför
träningsbeslut, undvik slutsatser om hastighet.

| Variant | Akt 1 | Akt 2 | Vinster | Nya vinster / tappade | Exakt parat p |
|---|---:|---:|---:|---:|---:|
| Kontroll | 40 | 27 | 8 | – | – |
| Utan typvikter | 41 | 23 | 6 | 4 / 6 | 0,754 |
| Karta med vägkombinationer | 45 | 26 | 2 | 1 / 7 | 0,070 |

Det exakta tvåsidiga testet använder de seedpar där utfallet skilde sig.
Percentilbootstrap i mätfilen täcker bara seedvariation, med få avvikande
par. Ingen ny variant motiverar byte i huvudkörningen. Vid kartträning
avbröts filbytet av training.json efter femtonde generationen. En full
omkörning från början hade identiska vikthashar i fyra generationer.
Från femte generationen skiljer de sig även med samma minibatchordning.
Orsaken är inte fastställd. Endast den kompletta körningen utvärderades.

## Kontroll mot motorn

På v17535, v17536 och v17664 jämfördes prognoser före och efter ändringar
för Ripple Basin, Fairy, Backflip med Cloak Clasp, Assassinate och aktiv
Pen Nib. Exakt direkt skada förbättrades från 100 till 109 av 112 fall.
Exakt spelar-HP efter ett kort och turavslut gick från 672 till 684 av 693.

Separata sparade lägen från v17331, v17408 och v17719 gav 113 bräden.
Tre ytterligare låg i en kortmeny. Återställningen kräver samma
observationshash för varje alternativ. Det är en kontroll av synlig
information. Händelser under nästa turstart kan ingå i facit.

| Val | Prognos / val | Exakt slut-HP / jämförbara | Exakt sparad HP / jämförbara |
|---|---:|---:|---:|
| Turavslut | 113/113 | 99/107 | referens |
| Kort | 661/746 | 583/635 | 603/635 |
| Dryck | 54/137 | 48/50 | 50/50 |

På 63 bräden hade minst två jämförbara handlingar olika faktiskt slut-HP.
På 62 gav varje delat förstaval högsta observerade HP bland jämförbara
val. På det sista kunde en delad placering kosta 3 HP. På åtta bräden
fanns ett bättre observerat val utan prognos. HP är en lokal konsekvens.
Att spara en dryck eller bygga upp gift kan vara viktigare för helvinsten.

För handen stämde direkt HP på 108/112 mål och HP efter beräknad giftfas
på 90/109. Nästa observerade tillstånd kan även inkludera exempelvis
Thorns och Mercury Hourglass. 50 mål med dubbletter av samma fiende-ID
uteslöts. Åtta lethal-signaler bekräftades och tre kunde inte avgöras.
Det här uppskattar träffsäkerhet för de prövade kortföljderna. Fullständig
sökning efter alternativa avslut saknas.

## Fairy in a Bottle

Dashboarden lägger till drycken på ett makroläge och läser förändringen i
EMA-modellens makrovärde. Ett fullt bälte får en extra plats i båda fallen.
På v17304 var Fairy högst av 69 med +0,307 över 256 lägen. I det specifika
Aeonglass-läget från v17535 gav samma EMA 1,256 med drycken och 0,126 utan.
Mätfilens värdepar har ordningen med och utan. Dessa tal är prognoser för
framtida belöning. Modellens inlärda värde och den separata HP-beräkningen
har olika mål.

Två serier med nio separata fast3-hjälpprocesser per serie visade dessutom
ett motorproblem på just detta sparade läge. I samtliga sex helt nya
processer gav första direkta turavslutet game_over med 0 HP och drycken
kvar. De tolv efterföljande återställningarna i dessa processer gav 21 HP.
Med en annan spelad gren före första mätningen gav samtliga 18 försök
21 HP. En enkel reset gav blandade utfall. Identisk publik observation
räcker alltså inte för att intyga identiskt utfall här. Omfattningen i
vanliga spel och andra motorbyggen är okänd. Kontrollera återupplivningar
mot motorns slutliga tillstånd före användning som träningsfacit.

## Nästa arkitekturförsök

1. **Låt sökningen träna en liten korrigering av stridspolicyn.**
   [Offlinepiloten](pimc_expert_iteration.md) gav på v8727 14/192 vinster
   för EMA, 16 med sökning och 10 för eleven. Eleven nådde akt 3-bossen
   70 gånger mot 76 för EMA. Den tränades på bossar men ändrade även tidiga
   strider. Denna enda pilot visar ingen säker effekt. Börja med en liten
   separat utgång med nollställda slutvikter på handlingens befintliga dolda
   representation. Behåll en fryst EMA per insamlingsomgång. Låt PPO fortsätta
   samla egna beslut. Håll sökdata i en separat buffert med modellversion,
   giltig meny och parade utfall. Träna bara på jämförda alternativ, kontrollera
   vinnaren i nya världar och begränsa förändringar i övriga strider. Reservera
   några prövningar åt val som policyn sällan gör. Varva in nya motståndare.
   [Valideringen på nya världar](pimc-heldout-v8727.md) visar varför det behövs.
2. **Lär ut konsekvenser per handling.** Lägg ett hjälphuvud endast i
   träningen på den befintliga kombinationen av handling, kort, mål och
   bräde. Förutsäg sparad HP relativt turavslut samt osäkerhet från
   kontrollerade grenar. Använd separata etiketter för fortsatt spel.
   Träna på skillnaden mellan att avsluta nu och att kunna spela klart handen.
   Nya mål får inte bli fasta poängbonusar. Hjälphuvudet kan tas bort vid spel.
3. **Värdera vägar separat.** Träna vägval på lägereld, butik, risk och
   tillgängliga resurser per sammanhängande väg. Använd den befintliga
   förstridsmodellen som lärare, med verklig fiende endast vid träning.
   En liten modell ska förutsäga risk och kvarvarande HP från den publika
   kartan, leken och dryckerna. Anslut den som ett initialt nollställt
   tillägg till kartvalet. Mät även val av kort inför olika vägar.

Jämför efter varje omgång grundpolicy och elev, båda med och utan identisk
söktid. Kräv även en vanlig PPO-kontroll med lika total träningstid inklusive
insamlingskostnad. Spara nya seedpaneler för sluttest och upprepa från
flera vikter. En förbättring i första omgången räcker inte för att visa
att bättre priors ger en bättre lärare i nästa.

## Upprepning på CPU

Följ miljön i första studien för pilotmotorn. Kommandona för de separata
motorkontrollerna använder fast3 och tokens2. Kör i en ren miljö utan
andra aktiverade policyexperiment.

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/schema13-pilots/v17664-repeat'
py -3.14 "$p/policy_pilot.py" $run --version 17664 --generations 16 --seeds 64 --followup
py -3.14 "$p/policy_shift.py" $run
py -3.14 "$p/policy_shift.py" $run --post
py -3.14 "$p/check_route_sensitivity.py" $run
py -3.14 "$p/check_commit_smith.py" $run
$env:PYTHONPATH = "$p;$p/patch-v0114"
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path artifacts/public-ppo-schema13-v114-fast3).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path artifacts/public-ppo-schema13-fp32/schema13_tokens2.dll).Path
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:DOTNET_TieredCompilation = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
py -3.14 "$p/check_combat_branches.py" 17664 17536 17535 17408 17331 17719
py -3.14 "$p/check_fairy_restore.py"
$env:PUBLIC_COMMIT_SMITH = '1'
py -3.14 "$p/check_commit_smith.py"
Remove-Item Env:PUBLIC_COMMIT_SMITH
```
