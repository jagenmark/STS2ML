# Handens skadepotential i Silent

Det här är ett fristående CPU-experiment för publika `combat_play`-beslut i
Schema 12/13. Det ändrar inga observationer. Kör från repots rot.

```powershell
py -3.14 -m pytest experiments/silent_online/public_ppo/test_hand_damage.py -q
py -3.14 experiments/silent_online/public_ppo/benchmark_hand_damage.py
```

Testerna använder en incheckad ögonblicksbild och syntetiska händer.
Mätningen kräver den lokala filen `artifacts/pimc-tuning-v16916/inputs.pkl`.
Den läser redan insamlade beslut och startar varken värdprocess eller modell.
Använd endast det betrodda lokala arkivet.

## Användning

```python
from hand_damage import estimate_hand

for idx, row in estimate_hand(state).items():
    print(idx, row.max_direct_preview, row.damage_needed, row.damage_gap,
          row.estimated_lethal, row.plays, row.warnings)
```

Använd den publika staten före kodning. Kortens `damage_by_target` måste finnas
kvar. En enskild bunden kandidat har bara sitt eget `damage_on_target`.
Mål med noll HP, återupplivning eller `targetable=False` utelämnas.

**Varje rad har hela budgeten.** Om två fiender har 6 HP och handen har ett
Strike för 6 kan båda raderna ge utslag. `Play(0, 0)` och `Play(0, 1)` är
ömsesidigt uteslutande. `Play(0, None)` anger en enda områdesattack som
träffar flera mål till samma kostnad. Även då kan övriga kort i de två
planerna konkurrera. Summera aldrig raderna för att avgöra om striden tar slut.

- `max_direct_preview` maximerar rå direkt skada inklusive överskott vid död.
  En gles 0/1-ryggsäck använder aktuell energi och stjärnor. Varje kort kan
  användas en gång, även vid nollkostnad. Stjärnkostnad −1 betyder ingen kostnad.
- `plays` visar den valda följden med handindex från ursprungsbeslutet.
  En andra sökning minimerar HP efter gift, sedan kvarvarande block om målet
  lever. Den föredrar enkla kort och sparar därefter resurser vid lika utfall.
  `preview_damage` gäller just den följden. Den kan vara noll vid död av gift.
- `direct_hp_loss + poison_hp_loss` är uppskattad HP-förlust fram till fiendens
  första handling. `passive_hp_loss` anger befintligt gift utan spelade kort.
  Lägg aldrig till den en gång till. Gift går förbi block.
- `damage_needed` är HP efter passivt gift plus befintligt block.
  `damage_gap` är HP efter planen och gift plus kvarvarande block före
  blockåterställning. Båda är noll vid respektive beräknad död.
  De är nominella behov i skadepoäng. Buffer, skadetak och andra effekter
  kan kräva fler träffar eller göra målet omöjligt att döda den här turen.
- `estimated_lethal` är en försiktig signal. Noll beräknat HP krävs. Okända
  relevanta krafter, vissa reliker, återupplivningsmekanik och osäkra kort
  i den valda följden spärrar signalen. `warnings` beskriver också bortvalda
  möjligheter. Exempelvis kan ett ignorerat X-kort finnas bredvid ett Strike
  som ensamt räcker. Varken sant eller falskt ger ett bevis.

## Avgränsning

Idén kommer från AlphaDefect-Public vid `51b6ccba61d181740a040be0d76874a8f72ad544`.
[EndTurn.cs, rad 258–305](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/EndTurn.cs#L258-L305)
beräknar separata resursoptimum.
[Creatures.cs](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Creatures.cs#L43)
placerar resultaten på fienden.
[Silent23.cs](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Characters/Silent23.cs#L120-L136)
bedömer gift efter en handling. Den lokala versionen använder v0.114-värdens
publika förhandsvisningar och `schema10_effects.damage_after` och `before_attack`,
som även används av Schema 12. Schema 13 delar observationsformatet.

- Vi använder träffskadan och `repeat` för rätt mål, inklusive explicit noll.
  Dismantle följer Vulnerable. Försvar som Buffer och Slippery förbrukas per
  träff. Hardened Shell använder visad återstående kvot nu och full kvot på
  fiendens tur. Vid saknad visad kvot spärras lethal.
- Passiv skada omfattar befintligt gift med aktuell Accelerant. Deadly Poison,
  Snakebite och Poisoned Stab kan öka giftet med publik `poisonpower`.
  Artifact kan stoppa appliceringen. Andra debuffer som förbrukar Artifact,
  extra spelningar, ny Accelerant, Envenom och andra passiva källor utelämnas.
- Assassinate får ligga först när det kan tillföra Vulnerable och varken
  Vigor eller aktiv Pen Nib konkurrerar om första attacken. Efterföljande
  träffar får då uppskattningsvis 1,5 gånger visad skada, avrundat nedåt.
  Aktiv Pen Nib räknas en gång. Senare aktivering, kombinationer med andra
  multiplikatorer och exakt avrundning efter dem återstår att modellera.
- I övrigt testar sökningen delmängder i handordning. Antalet tillstånd kan växa
  exponentiellt med antalet kort. Priser, spelbarhet och förhandsvisningar
  är frysta. `frozen_sequence` markerar flerkortsföljder. Med Vigor tillåts
  högst en attack eftersom senare skada saknar en separat förhandsvisning.
- X-kort, slumpmål, okända kostnader och saknade målprognoser hoppas över.
  Ogranskade attacker kan bidra med visad skada men spärrar lethal när de
  väljs. Kostnadsändringar, nya kort, drag, energiåtervinning, drycker,
  reaktioner, reliker och spelarens överlevnad simuleras inte fullständigt.
  Uppskattningen kan slå åt båda håll.

## Kontroll och fortsatt arbete

På v16916 fanns 380 beslut och 557 målrader. Alla 703 spelbara kombinationer
av attack och mål hade en unik prognos. 356 målrader valde minst ett kort.
81 nådde beräknat noll HP, 33 fick lethal-signalen och 19 av de 33 byggde
enbart på befintligt gift. Medianen av sju genomgångar på en CPU-tråd var
57 µs per beslut utan filinläsning. Urvalet innehåller få olika attacker.
Det mäter täckning och kostnad. Träffsäkerheten mot motorn återstår att mäta.

1. Jämför senare med en isolerad v0.114-värd på sparade stridslägen. Bind om
   handindex efter varje spel och följ samma fiende även när index ändras.
   Kontrollera spelbarhet, resurser, HP och block efter varje kort samt gift
   före fiendens handling. Separera avbrutna följder, återupplivning och
   slump. Mät falska positiva lethal-signaler och fel i HP per varningsgrupp.
   På små händer kan en uttömmande motorsökning också mäta missade möjligheter.
2. En separat beräkning av spelarens HP efter **en kandidat följd av turavslut**
   kan jämföra passivt gift före och efter kandidaten. Använd bara den faktiska
   kandidatens gemensamma måltillstånd och förbrukade försvar för att avgöra
   vilka fiender som hinner anfalla. Handens övriga kort spelas aldrig vid
   direkt turavslut. `damage_gap` kan användas som separat beslutsunderlag om
   man i stället överväger fortsatt spel.
3. Efter motorvalidering kan en isolerad ablation jämföra oförändrad baslinje,
   rå direkt potential och därefter gift, skadebehov och försiktig lethal.
   Håll övriga funktioner, startvikter, seedpar och tidsbudget lika. Följ
   vinstfrekvens, beräkningskostnad och missade avslut separat från HP-försöket.
