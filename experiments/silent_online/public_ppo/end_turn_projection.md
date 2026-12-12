# HP om turen avslutas direkt efter ett val

Fristående CPU-prototyp för Silent. Inga ändringar i kodning, schema eller träning.
Utgångspunkten är [AlphaDefects kandidatprognos](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Candidates.cs#L115-L162),
[fiendefas](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/EndTurn.cs)
och [Silent-effekter](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/engine/Sts2Headless/Engine/Obs/Characters/Silent23.cs).
Här används endast den lokala publika observationen och hela listan med lagliga handlingar.

```python
from end_turn_projection import project_end_turn

board = project_end_turn(state, actions)
print(board.end_now.final_hp)
for action, row in zip(actions, board.choices, strict=True):
    print(action.kind, row.status, row.immediate_hp, row.immediate_block,
          row.immediate_loss, row.final_hp, row.final_loss, row.hp_saved, row.uncertain)
```

- `immediate_*` avser läget direkt efter valet. För referensen gäller startläget.
- `final_*` inkluderar turavslut och fiendernas handlingar fram till nästa spelartur.
  Vid direkt seger (`combat_ended`) används omedelbar HP utan turavslut.
  Gift kan ge `won_during_turn` efter att t.ex. Burn redan orsakat skada.
- Båda förlusterna räknas från ursprunglig HP. Nettoläkning ger negativ förlust.
- En attack tar bort bonusen från aktiv Ripple Basin. Backflip räknar
  möjliga drag för Cloak Clasp från synliga högstorlekar med handtak på tio.
  Fairy in a Bottle ger 30 procent av max-HP avrundat nedåt vid sista
  förväntade dödliga träffen. Vid oklar fortsättning blir värdet okänt.
  Se [motorkontrollen](../../../docs/schema13-followup-v17664.md) för
  begränsningar vid återställning.
  `hp_saved` är slut-HP minus referensens slut-HP och kan vara negativt.
- `None` innebär att värdet saknas. Kontrollera med `is not None` så att noll behålls.
  `selection`, `random_target`, `end_unavailable`, `unsupported` och `missing_*` förklarar luckorna.
  Vid känd direkt seger kan slut-HP finnas även när referensen saknas.
- `uncertain` markerar bland annat okända krafter, reaktiva reliker, specialintentioner,
  villkorliga effekter och osäker ordningsföljd. När jämförelsen finns ingår även
  referensens osäkerhet. Även om flaggan är falsk är detta en uppskattning.
  Exempel på begränsningar är nya kort från drag, extra träffar från Echoing Slash,
  Thorns vid dödande flerslag, Regen ihop med handskada och uppståndelse.
  Den lokala beräkningen i `Effects.add_incoming` används för fiendefasen.
  Befintliga `player_hp_loss` har olika tidshorisonter och används inte som startvärde.

## Upprepa kontrollen från projektroten

```powershell
$env:PYTHONPATH = "src"
$env:OPENBLAS_NUM_THREADS = "1"
py -3.14 -m pytest -p no:cacheprovider experiments/silent_online/public_ppo/test_end_turn_projection.py -q
py -3.14 experiments/silent_online/public_ppo/check_end_turn_projection.py
```

Kontrollen använder den lokala betrodda filen `artifacts/pimc-tuning-v16916/inputs.pkl`.
På 380 bräden fick 1 462/1 650 kortval och 291/534 dryckesval ett slutvärde.
Av dessa var 1 382 respektive 251 osäkra. Referensen fanns på alla bräden.
Tidsmätningen avser CPU-tid per bräde för hela anropet efter uppvärmning, utan filinläsning.

På sparade övergångar stämde HP och block direkt efter 235 jämförbara val.
HP på nästa tur stämde efter 73 direkta turavslut samt 59 kortval och tre dryckesval
följda av turavslut. Sju ytterligare sådana kortval saknade prognos.
Detta är samma stickprov som användes för att justera Regen och Tainted. Övergångarna
överlappar och få drycker spelades. Resultatet visar inte träffsäkerhet på nya strider
eller på alternativ som aldrig valdes.

## Nästa kontroller i en isolerad miljö

1. Återställ samma frysta motorläge separat för varje lagligt val och för referensen.
   Läs av HP, block och nästa beslut direkt efter valet. Skicka endast `end_turn` om
   det är lagligt. Logga urvalsskärmar, död och seger separat. Mät HP före nästa
   turstart och belöningsläkning om motorn tillåter det. Annars särredovisa turstartseffekter.
2. På nya strider, redovisa täckning, absolut HP-fel, fel i `hp_saved` och felbedömd
   dödlighet per kort, dryck och osäkerhetsflagga. Kontrollera även att framtida
   observationer bara används för facit.
3. I en separat experimentkopia kan nya indatavärden för slut-HP, nettoförlust,
   sparad HP, giltighet och osäkerhet läggas till med egna fält. Jämför mot en
   kontroll med samma ingångar nollade. Behåll identisk startpunkt, träningsbudget,
   frön och belöning. Mät genomströmning och parade vinster på nya frön.
   Kör först när resurserna är lediga och håll huvudkörningen separat.
