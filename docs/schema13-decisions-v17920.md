# Spelstyrka och menyloopar i Silent A10

## Samma modell, fyra sätt att välja handling

Den första [panelen](evidence/decision-panel-v17920.json) använder v17920 EMA, v0.114.0, fast5 och tokens2. Varje rad i tabellen omfattar samma 192 seeds, index 60000–60191. Alla beslut använder modellens vanliga rangordning. Sampling drar ett utfall från fördelningen. Greedy tar det högst rankade valet, även när två alternativ är nästan lika. Inget läge använder PIMC. Varje beslut förbrukar ett slumptal även under greedy, så att samplade val i andra delar av spelet får samma slumptal vid samma beslutsindex.

| Val i strid | Val utanför strid | Akt 1 klar | Akt 2 klar | Nådde boss 1 i akt 3 | Nådde boss 2 | Vann | Stegtak |
|---|---|---:|---:|---:|---:|---:|---:|
| Sampling | Sampling | 144 | 101 | 90 | 60 | 18 | 0 |
| Greedy | Sampling | 165 | 122 | 101 | 67 | 24 | 1 |
| Sampling | Greedy | 159 | 113 | 89 | 58 | 18 | 13 |
| Greedy | Greedy | 162 | 119 | 95 | 66 | 29 | 13 |

Vid full greedy byttes 22 förluster mot vinster och 11 vinster mot förluster jämfört med sampling. Skillnaden var +5,73 procentenheter. Ett parat bootstrapintervall på 95 % sträcker sig från 0 till +11,46 procentenheter. Exakt tvåsidigt parat test ger p = 0,080. Räknat över de två sätten att välja utanför strid gav greedy i strid i genomsnitt +4,43 procentenheter, intervall +0,78 till +8,07. Analysen är utforskande och omfattar flera jämförelser.

Alla spel som nådde 3 000 beslut räknas som förluster. Träningens straff och båda kritikernas bootstrap är oförändrade. Äldre utvärderingar kunde använda andra stegtak.

## Vad händer om en vald tjänst kräver ett kort?

I [menyförsöket](evidence/decision-menu-v17920.json) har samma EMA, motor, DLL, seeds, två banor och åtta spel per block fått två frivilliga ändringar. De gäller enbart efter att modellen själv valt en uppgradering vid lägerelden eller att köpa kortborttagning i butik. Första menyn behålls. Först när värden väntar på precis ett kort och erbjuder minst ett giltigt kort tas möjligheten att backa ur just den tjänsten bort. Modellen får fortfarande välja vilket kort som helst bland de giltiga alternativen.

| Greedy v17920 | Vinster | Stegtak vid lägereld | Stegtak i butik | Beslut per spel |
|---|---:|---:|---:|---:|
| Ursprungliga menyer | 29 | 8 | 5 | 729,9 |
| Vald tjänst fullföljs | 32 | 0 | 0 | 569,2 |

Precis de 13 spelen som tidigare nådde stegtaket ändrade utfall, antal beslut eller slutvåning. Tre vanns, övriga tio slutade med en vanlig förlust. Skillnaden i vinstfrekvens är +1,56 procentenheter med p = 0,25. Effekten på menylooparna är tydligare än effekten på vinster. Ingen extra belöning, ändring i kortvikter eller gräns för antal aktiviteter vid en lägereld infördes. [Lägereldstesterna](../experiments/silent_online/public_ppo/test_direct_smith.py) täcker även Miniature Tent. [Butikstesterna](../experiments/silent_online/public_ppo/test_shop_removal.py) kontrollerar bland annat pris, giltiga kort, avbrutet köp och Dolly's Mirror.

Den tidigare [varianten med ett separat menyval per uppgraderingsbart kort](../experiments/silent_online/public_ppo/direct_smith.md) påverkar hur sannolikheten fördelas mellan vila och uppgradering på en fryst modell. Därför testades en ändring som bevarar första menyn.

### Ett separat problem i strid

I läget med greedy enbart i strid spelades Escape Plan 2 394 gånger i spel 60093. Under de sista 32 besluten ökade block från 16 345 till 16 561 med 3 energi, 25 HP och samma fiende på 11 HP. Det går alltså att fastna även när brädet ändras. Spelet nådde stegtaket. Inga stridsdrag har förbjudits. Upprepningen går att återskapa i originalblocket 60088–60095 med två banor. Ett omspel av bara detta seed gav en annan bana med den äldre DLL-filen. Vid jämförelser ska både motor och aktör låsas.

## Reproduktion

Använd nya utkataloger. [Utvärderingen](../experiments/silent_online/public_ppo/decision_panel.py) sparar kontrollsummor för varje konfiguration och kan återupptas efter varje block. [Rapportverktyget](../experiments/silent_online/public_ppo/decision_report.py) verifierar modell, motor, DLL och parade spel före en menyjämförelse.

```powershell
$p = 'experiments/silent_online/public_ppo'
$base = 'artifacts/schema13-pilots/recheck-17920'
$ck = 'artifacts/public-ppo-schema13-v114-main/train/v17920.npz'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_COMMIT_SMITH = '0'
$env:PUBLIC_COMMIT_REMOVAL = '0'
py -3.14 -B "$p/decision_panel.py" "$base/standard" $ck
py -3.14 -B "$p/decision_report.py" "$base/standard"
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_COMMIT_REMOVAL = '1'
py -3.14 -B "$p/decision_panel.py" "$base/menu" $ck --modes greedy
py -3.14 -B "$p/decision_report.py" "$base/menu" --compare "$base/standard"
Remove-Item Env:PUBLIC_COMMIT_SMITH, Env:PUBLIC_COMMIT_REMOVAL
```
