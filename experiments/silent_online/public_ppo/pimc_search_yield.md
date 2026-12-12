# Var lönar det sig att söka?

Kör från projektroten. Verktyget läser en enda fryst katalog från
`pimc_fight_probe.py` och skriver JSON till standardutmatningen.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/pimc_search_yield.py artifacts/pimc-fight-probe-v16265
py -3.14 -B -m pytest experiments/silent_online/public_ppo/test_pimc_search_yield.py -q
```

## Snabbare mätning på en vald strid

Följande exempel väljer första eliten i akt 1. Sätt `$ema` till en fryst
Schema 13-checkpoint och `$out` till en ny katalog. Policyn använder regeln
för uppgraderingar som infördes i huvudträningen vid v19926.

```powershell
$p = "experiments/silent_online/public_ppo"
$env:PUBLIC_COMMIT_SMITH = "1"
Remove-Item -LiteralPath Env:PUBLIC_COMMIT_SMITH_FROM -ErrorAction SilentlyContinue
py -3.14 -B "$p/pimc_fight_probe.py" $out $ema --targets elite --pairs 4 --seeds 5 `
    --lanes 2 --lane-processes 2 --share-unchanged
py -3.14 -B "$p/pimc_search_yield.py" $out
```

`--lanes` anger antalet spelmotorer för sökningen. `--lane-processes` anger
hur många Python-processer som delar på dem. Fler processer kan sänka
väntetiden per sökning och kräver mer systemminne. Standard är en process.

`--share-unchanged` spelar sökvarianten först och återanvänder resultatet
när inget drag ändrades, även om spelet aldrig nådde den valda striden.
Vid första ändrade drag spelas referensen självständigt och kontrolleras
fram till ändringen. Fältet `shared_episodes` anger hur många hela spel som
återanvändes. Utelämna flaggan för att kontrollera att två självständiga
körningar faktiskt reproducerar varandra. Välj en ny katalog om du ändrar
inställning, kod, modell eller spelmotor. Den isolerade motorn kan anges
med `--runtime`.

På EMA från v20630 med `pimc-restore-fast17-cards` gav två banor med en
process och separata omspel samma fem par, 16 sökresultat och sex byten
som två processer med delning. Två av de fem paren delade hela förloppet.
Det lilla provet kontrollerar att alternativen går att kombinera.

## Resultat på det äldre v16265-materialet

| Första valda striden | Parade seeds | Nådde striden | Sökte | Ändrade drag i minst ett läge | Helvinster utan / med sökning | Vunna / förlorade par | Sökrötter | Nettovinster per 100 sökrötter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Akt 1, elit | 62 | 50 | 50 | 30 | 6 / 9 | 4 / 1 | 199 | +1,51 |
| Akt 3, första bossen | 112 | 50 | 49 | 41 | 11 / 12 | 2 / 1 | 193 | +0,52 |

Helvinster avser alla som nådde respektive mål. För eliter ändrade
sökningen aldrig den omedelbara överlevnaden. För första bossen räddade den
tre strider och förlorade två som grundmodellen överlevde. Fem respektive
tre parade rundor bytte slututfall. Det räcker inte för en säker rangordning.
De simultana 95-procentsintervallen för ändrad helvinstchans var
−15,87 till +26,29 respektive −16,68 till +20,24 procentenheter. Alla nio
enskilda möten har också intervall som omfattar noll.

Två bosspar, index 75 och 77, misslyckades före interventionen. Om de
bidragit med varsin förlust respektive varsin vinst blir effekten över
samtliga 114 försök −0,88 till +2,63 procentenheter. Det är en
känslighetsanalys för saknade utfall. Den säger inget om urvalsosäkerheten.
För eliter fanns 62 parade försök och inga registrerade misslyckanden.
Insamlingen stannade vid 50 nådda strider per grupp. Övriga index utan
kvitto räknas varken som förlust eller misslyckat försök.

## Tolkning och nästa försök

- Varje par räknas en gång inom sitt mål. Inträdesbild, fiende, våning,
  HP och seed ska stämma. Alla nådda strider ingår, även vid utebliven
  sökning, oförändrat drag eller steggräns. Steggräns ger noll helvinster.
  Ofullständiga strider utesluts endast från stridsmåtten. HP-skillnad
  beräknas bland gemensamma överlevare och har därför ett selekterat urval.
- Kostnaden i det äldre materialet är antalet framgångsrikt utvärderade
  beslut med sökning. Rötterna kan ha olika djup och kostnad. De sparade
  sekunderna inkluderar båda hela rundorna och omförsök. Därför lämnas
  nettovinster per sökminut tomt. Nyare kvitton med `profile.search_ms`
  mäter lyckade sökningar på det sista försöket. Värdet exkluderar bland
  annat uppstart, misslyckade sökningar och tidigare omförsök.
- Det äldre manifestet saknar fullständig budget och kodversion. Den
  historiska koden i `1ffa356` valde första eliten eller första bossen
  i respektive akt. Etappstatistiken i kvittona placerar samtliga 193
  bosssökningar hos den första bossen. Enskilda sökrötter finns endast
  i nyare kvitton. Jämför inte detta direkt med nya sökbudgetar.
- Nettot är sannolikheten för vinst endast med sökning minus sannolikheten
  för vinst endast utan sökning. Vi tar exakta binomialgränser
  (Clopper–Pearson) för båda händelserna och kombinerar motstående gränser.
  Svansnivån är 0,05 delat med fyra gånger antalet rader, här två grupper
  plus nio fiendekombinationer. Det ger konservativ samtidig täckning under
  antagandet om oberoende seeds inom varje rad. Samma seed kan ingå i båda
  grupperna. Rader ska därför aldrig summeras. Intervallen per 100 rötter
  skalar osäkerheten vid observerad kostnad och täcker inte variation i
  framtida söktid.
- Använd detta som hypotesunderlag. För nya, tidigare orörda paneler kan
  man förbestämma en gräns med exempelvis `--before-index 96`. Då läser
  verktyget bara utfall för index under 96. Lås mål och budget före ett
  nytt försök på separata seeds. Den här äldre panelen är redan granskad.
  Lägg aldrig utvärderingssparningar eller seeds i träningsreplay.
  Ett positivt sökresultat visar inte att mer replay hjälper. Det kräver
  en egen träningsjämförelse med matchad tidsbudget och oberoende utvärdering.
