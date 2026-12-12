# Schema 13 efter policygranskningen

Målet är högre vinstfrekvens för Silent A10 per timme träning. Utvärdera även
den färdiga spelaren med en fast tidsbudget per spel. Håll sökning och ren
policy isär. En jämn fördelning av kortval ger i sig inga poäng.

[CPU-försöken från v17408](schema13-pilot-v17408.md) omfattar 14 varianter,
264 utvärderingsspel och en separat analys av sökning och replay.

[Uppföljningen från v17664](schema13-followup-v17664.md) omfattar längre
träning, kartpar, lägereldar och separata motorkontroller av HP och skada.

## Kan spelaren lära sig av PIMC?

Den privata läraren får ett sparat stridsläge och jämför modellens förstaval
med en utmanare. På fyra nya slumpvärldar måste fördelen finnas kvar innan
läraren får skicka ett handlingspar till PPO. Spelet fortsätter under tiden.
Om inget råd är klart körs en vanlig uppdatering.

| Fråga | Vad vi vet |
|---|---|
| [Hur mäter vi inlärning?](silent-training-v17941.md) | Följ nya spel, återspelade seeds och övningsstrider separat. Jämför vinstfrekvens vid samma antal beslut och samma träningstid. |
| [Hur kopplas läraren till PPO?](pimc-feedback-v17920.md) | I den första privata träningsgrenen gav sex råd 24 exponeringar. Två stängdes av när elevens fördelning avvek för mycket. |
| [Räcker signalen i en hel generation?](pimc-feedback-scale.md) | Med 24 576 träningsbeslut stärktes båda råden relativt kontrollen efter 48 Adam-steg. Eleven föredrog fortfarande andra drag. |
| [Vilka drag hinner sökningen pröva?](pimc-candidates.md) | Flera mål för samma kort kan fylla hela urvalet. Bredare sökning hjälper i vissa strider och kostar ibland fler drycker. |
| [När håller råden på ny slump?](pimc-confirmation.md) | En längre kontroll fångade ett känt dåligt råd. Den räddade inga ytterligare strider i de två nya panelerna. |
| [Håller rådet när spelaren lär sig mer?](pimc-transfer.md) | En senare spelare drack ofta samma dryck efter sitt första kort. I en annan strid nådde två öppningar samma synliga läge i alla 128 omspel. |

De här försöken motiverar ett längre parat träningsprov. Starta båda
grenarna från samma råvikter, EMA och Adam. Låt endast den ena träna på
råd. Mät även sökprocessens kostnad i tid och minne. Utvärdera båda
spelarna utan sökning på samma nya seeds. Helvinst är det primära
utfallet. Sparade söklägen är diagnostik och ska inte styra modellvalet.

En gemensam start är ingen garanti för identiska träningsdata.
[Båda replayköerna](../experiments/silent_online/public_ppo/encounter_replay.py)
påverkas av i vilken ordning aktörerna lämnar sina resultat. För att isolera
effekten av ett råd på en uppdatering kan man använda samma sex sparade
filer i [CPU-provet](../experiments/silent_online/public_ppo/expert_update.py).
För hela träningsförlopp behövs upprepade försök och en separat utvärdering
på samma spel. Läget `shadow` mäter kostnaden för sökningen utan att ge
modellen extra gradienter.

Håll [valet av spelregel](schema13-decisions-v17920.md) fast under
jämförelsen. [Menylooparna vid lägereldar](schema13-campfire.md) visar
varför en ändrad regel också kan påverka vinstfrekvensen vid frysta vikter.
I [en sparad elitstrid](schema13-combat-stall.md) räckte ett drag för
att ändra utfallet med v20122. En äldre modell behövde också hjälp på
nästa tur. Där värderade sökningen ett dryckesval högt trots att
fortsättningen nådde 3 000 beslut.

## Vad som har ändrats

* Från v19926 används [bindande uppgradering](schema13-campfire.md)
  i huvudträningen. Sätt `PUBLIC_COMMIT_SMITH=1` även vid jämförbar
  utvärdering. Den första menyn är oförändrad. Efter SMITH måste spelaren
  välja ett giltigt kort när spelet begär precis ett kort. Miniature Tent
  tillåter ytterligare tjänster enligt motorn.
* [Hjälpmålen](../experiments/silent_online/public_ppo/schema12_aux.py)
  för våningar, nästa boss och helvinst är maskerade vid isolerad övning
  på vanliga fiender och eliter. Bossövningar behåller det observerade
  bossutfallet. Akt 3-bossarna spelas till slut. I v17408 hade de tre
  isolerade elitstriderna 17, 47 och 19 beslut. Inget av dessa beslut fick
  de tre målen. Samtliga 97 beslut från akt 3-bossförsöket fick dem.
  PPO, bootstrap, belöning och urval av replay är oförändrade.
* Vid död kan motorn rapportera slutet före sin HP-callback. Schema 13
  fyller bara i saknad slut-HP med noll vid förlust med 0 HP och bekräftad
  stridsmarkör. Kontrollen görs före beräkningen av observationens hash.
  Överlevnad, pågående återupplivning och rapporterade värden lämnas orörda.
* [Utvärderingen](schema13-evaluation.md) loggar villkor, fördelar seeds
  utan överlapp och använder samma gräns på 3 000 beslut för standardpanelen.
  Långa diagnoser hålls isär. PIMC kan riktas mot en viss fiende.

## Isolerade försök

Sätt flaggorna före processtart. Varje försök använder en egen katalog.
Träningens protokoll låser aktiva val vid återstart. Samma inställningar
behövs för jämförbar utvärdering. Äldre vikter kan läsas men beteendet kan
ändras direkt. Ingen av flaggorna nedan är aktiverad i huvudkörningen.

| Miljövariabel med värde 1 | Innehåll |
|---|---|
| `PUBLIC_MAP_CONTEXT` | Rutter före första eliten på kartan och vid makroval |
| `PUBLIC_ROUTE_OPTIONS` | Kräver kartflaggan. Vilka kombinationer av butik och lägereld går att nå, och hur många synliga monster krävs som minst för varje kombination? |
| `PUBLIC_UNORDERED_REWARDS` | Tar bort kortbelöningens synliga index, historikindex och platsavdrag. Motorn får rätt kortindex. |
| `PUBLIC_NO_POSITION_PRIOR` | Tar bort avdraget på 0,015 per menyplats |
| `PUBLIC_NO_TYPE_PRIOR` | Tar bort de fasta tilläggen för spela kort, avsluta tur och använda dryck |
| `PUBLIC_HAND_DAMAGE` | [Separat skadebudget per fiende](../experiments/silent_online/public_ppo/check_hand_damage_host.md). Två möjliga avslut kan förbruka samma kort. |
| `PUBLIC_END_TURN_PROJECTION` | [Prognos per val följt av turavslut](../experiments/silent_online/public_ppo/end_turn_projection.md). Osäkerhet markeras och okänd HP hålls skild från noll. |
| `PUBLIC_EXTENDED_DECK` | Extra läsning av leken vid händelser och kortpaket. Kräver ny DLL vid native-inferens. |
| `PUBLIC_POTION_CHOICES` | [Användning utanför strid och byte vid fullt bälte](../experiments/silent_online/public_ppo/potion_choices.md). Använd separat värd. Direkta gåvor från event och reliker ingår inte. Butiksmasken kvarstår. |
| `PUBLIC_DIRECT_SMITH` | Direkt kortval vid uppgradering. Bygger om menyn efter varje handling, även med Miniature Tent. |

### Kontroller på frysta lägen

Kör i ett nytt PowerShell-fönster från projektroten. Använd en separat
DLL och bygg aldrig om en inläst DLL. Byggsteget behövs bara första gången.

```powershell
$p = 'experiments/silent_online/public_ppo'
$env:PYTHONPATH = $p
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path artifacts/public-ppo-schema13-v114-fast).Path
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path artifacts/public-ppo-schema13-fp32/schema13_tokens.dll).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PUBLIC_UNORDERED_REWARDS = '1'
py -3.14 "$p/check_policy_options.py" offers
py -3.14 "$p/check_policy_options.py" routes

$dll = 'artifacts/public-ppo-schema13-policy-lab/schema13_deck8.dll'
if (-not (Test-Path -LiteralPath $dll)) {
    & "$p/build-schema10-actor.ps1" -Schema 13 -Target SKYLAKEX -Prepack -TokenPanels -ReuseOpenBLAS -Output $dll
}
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:PUBLIC_MAP_CONTEXT = '1'
$env:PUBLIC_ROUTE_OPTIONS = '1'
$env:PUBLIC_HAND_DAMAGE = '1'
$env:PUBLIC_END_TURN_PROJECTION = '1'
$env:PUBLIC_EXTENDED_DECK = '1'
$env:PUBLIC_NO_TYPE_PRIOR = '1'
$env:PUBLIC_NO_POSITION_PRIOR = '1'
.venv/cpu/Scripts/python.exe "$p/check_policy_options.py" parity
```

* I [den ursprungliga granskningen](schema13-policy-audit.md) bytte
  förstavalet plats med ett annat alternativ i 14 av 335 omvända menyer.
  Nu ändrades inget förstaval. Största totala variationsavstånd var
  0,00000096 avrundat uppåt. Kontrollera även vinst efter fortsatt träning.
* I [kartanalysen](../experiments/silent_online/public_ppo/map_context.md)
  fanns sju destinationer där lägereld och butik krävde olika vägar och
  56 där båda krävde fler synliga monster än lägsta möjliga antal.
* NumPy, CPU-Torch och den nya DLL-filen gav samma förstaval på 500
  arkiverade lägen och två syntetiska menyer. Största absoluta avvikelse
  i logiter och de två värdena var 0,000042. Endast kartmenyer i denna
  serie har en sparad karta. Motortester täcker övriga makrofaser separat.

## Nästa försök i prioriterad ordning

1. **Mät värdet av att hålla en väg öppen.** Jämför först dagens spelare,
   kartintervall och därefter kartintervall med möjliga kombinationer.
   Vid en kamp före en vägdelning kan en dryck rädda HP som senare gör en
   elitväg spelbar. Förgrena samma offentliga läge med och utan drycken.
   I varje gren spelar policyn dels fritt, dels med samma i förväg bestämda
   väg när den är laglig. Subtrahera dryckens effekt vid låst väg från
   effekten vid fritt val. Det isolerar hur mycket av vinsten som hänger
   ihop med möjligheten att ändra väg. Logga otillgängliga vägar separat.
   Para framtida slump per offentlig beslutspunkt där det går. Låt aldrig
   policyn se exakt framtida rum, dragordning eller den andra grenen.
2. **Lär modellen vilka prognoser som brukar slå fel.** Mät fel mot motorn
   på separata seeds för dynamiska kostnader, drag, reliker och flera mål.
   Träna ett hjälphuvud att förutsäga felintervall för kvarvarande HP.
   Vid v16698 var medelfelet för överlevande 7,58 HP mot referensens
   7,54 i [683 strider](../artifacts/prefight-check-v16698/report.json).
   Testa hur väl modellen förutser låg kvarvarande HP och död. Sök när
   rimliga fel kan ändra bästa val. Utvärdera beräkningskostnaden.
3. **Välj replay efter inlärning som generaliserar.** Låt parade försök
   välja kandidater. Träna sedan en kort gren och mät om förbättringen
   överförs till andra lekar mot samma fiende utan sökning. Behåll även
   kontrollfiender och en panel av hela spel. [Det tidiga stickprovet](../experiments/silent_online/public_ppo/pimc_search_yield.md)
   räcker inte för att välja elit framför boss. [Testet med nya världar](pimc-heldout-v8727.md)
   gav ingen säker fördel av att kontrollera enbart instabila vinnare.
4. **Separera fasta vikter från vad nätet redan har lärt sig.** Utgå från
   samma checkpoint. Testa först indexfria belöningar, därefter varje fast
   vikt för sig. Mät omedelbar ändring av beslutsfördelningen och upprepa
   efter lika lång träning. Lägg inte ihop alla nya signaler i första försöket.

Spela med identiska seedpar, samma patch och samma beslutsgräns. Följ
helvinster, skillnaden per par med intervall, beslut per sekund inklusive
omstarter, RAM-toppar och faktisk söktid. Replikera lovande ändringar från
flera startvikter. Håll en fast, oanvänd slutpanel utanför val av inställningar.

[SpireNet](https://github.com/YuuLuo/spirenet) anger samma SHA256 för sin
ursprungliga v0.114.0 som vår `lib/sts2.dll.original`. Deras separata
seedpaneler och greedy EMA utan sökning är en bra utgångspunkt. Kontrollera
även skillnader mellan värdarna. [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public)
rapporterar sitt huvudsakliga Silent-resultat på v0.111.0. En direkt
rangordning kräver gemensamma villkor och färska seeds.
