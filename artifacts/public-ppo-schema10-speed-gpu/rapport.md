# Sprint 2B på Helmer

Learnern gick från **1,550 till 0,946 s/gen** i det varma fönstret (−39 %). Samtliga tre efterkörningar underskred 1,0 s/gen i snitt. Samlad beslutstakt inklusive checkpoint blev **1 936 → 1 706 beslut/s** (−12 %). Två efterkörningar fick hostfel med långa aktörsstopp. [Samtliga mätvärden](summary.json)

## 12 × 2 från v1755

Varje körning använde en verifierad kopia av v1755, v0.114.0-hosten från Sprint 2A och RX 9070 XT. Mätfönstret innehöll två uppvärmningsgenerationer följda av tio varma generationer med FP32, 3 072 beslut/gen, batch 256, två epoker och ett stegs överlapp. Beslutstakten omfattar checkpointen vid v1767. RAM är samplad topp för processträdet. VRAM är learnerns topp enligt Torch-allokatorn. [Mätdata och SHA-256](summary.json) · [Mätkod](benchmark.py)

| Körning | Varma beslut/s | Aktör s/gen | Learner s/gen | Privat RAM / RSS, GiB | VRAM allokerad / reserverad, GiB | `host_error` varma / totalt |
|---|---:|---:|---:|---:|---:|---:|
| [A5 · 0b10a9d](A5/train/metrics-1755-396f2d1c83084edbb895028287feec50.jsonl) | 1 944 | 1,421 | 1,532 | 6,13 / 7,14 | 0,25 / 0,30 | 0 / 0 |
| [B6 · optimerad](B6/train/metrics-1755-4bb2ba78de814302beb432f5da578508.jsonl) | 2 168 | 1,425 | 0,945 | 6,19 / 7,19 | 0,35 / 0,45 | 0 / 0 |
| [A6 · 0b10a9d](A6/train/metrics-1755-01914f2f55d548938ad89c106eae14dc.jsonl) | 2 040 | 1,354 | 1,461 | 6,15 / 7,16 | 0,24 / 0,27 | 0 / 0 |
| [B7 · optimerad](B7/train/metrics-1755-af34508e89684643aed7ff11862fe973.jsonl) | 1 504 | 2,051 | 0,976 | 6,16 / 7,16 | 0,35 / 0,42 | 3 / 3 |
| [A7 · 0b10a9d](A7/train/metrics-1755-9768adca190c4b74903ff28e2b698024.jsonl) | 1 837 | 1,471 | 1,658 | 6,17 / 7,19 | 0,24 / 0,27 | 0 / 0 |
| [B8 · optimerad](B8/train/metrics-1755-3185f9bd390e42fdbb7941f99c28484d.jsonl) | 1 581 | 1,957 | 0,917 | 6,21 / 7,20 | 0,34 / 0,42 | 1 / 1 |

Stridstimeouterna gav aktörsbarriärer på 7,10 s i B7 och 6,70 s i B8. B7 fick även ett eventfel och ett misslyckat dryckesköp. Alla körningar ingår i den samlade takten. Tre korta körningar per arm räcker för att observera learnerns tidsvinst, medan sambandet mellan ändringarna och hostfelen är osäkert. Diagnostikgenerationen som avslutades vid v1760 tog 1,21–1,29 s i efterkörningarna. [Hostutfall B7](B7/train/episodes-1755-af34508e89684643aed7ff11862fe973.jsonl) · [Hostutfall B8](B8/train/episodes-1755-3185f9bd390e42fdbb7941f99c28484d.jsonl)

## Learnerprofil

Median av fyra varma återspelningar av samma sparade, laggade rollout 1757. GPU:n synkroniserades vid fasgränserna och körde utan samtidiga aktörer. H2D och kollatering i efterläget avser tiden minibatchens konsument väntade på data. Arbetstråden använde 194,5 ms för kollatering och packning och kopieringsströmmen använde 3,3 ms för H2D över 24 steg. Det arbetet överlappar forward och backward. [Fasdata före](replay-profile-before.json) · [Fasdata efter](replay-profile-after.json) · [Profilkod](replay.py)

| Fas | Före, ms/gen | Efter, ms/gen |
|---|---:|---:|
| `prepare()` och GAE | 45,8 | 42,4 |
| Kollatering och H2D på den kritiska vägen | 217,6 | 70,6 |
| Forward, loss och backward | 646,2 | 434,3 |
| Gradientklippning, Adam och EMA | 25,7 | 26,6 |
| Viktexport till NPZ | 23,2 | 17,2 |

Learnern packar minibatcharna i pinnat minne och använder asynkron H2D på en separat ström. Variabellängdsattention och de täta brädlagren arbetar på brädtokens i FP32. Gradientklippningen använder explicit `foreach=True` och delar en kontroll av ändliga värden med loss. Basen använde redan foreach för Adam och EMA. Fused Adam sparade cirka 7 ms/gen i optimizerfasen i ett separat försök, så Adam kör vidare med foreach. Råvikter och EMA exporteras med en gemensam D2H-kopia. Windows kör den dedikerade FP32-learnerprocessen med `ABOVE_NORMAL_PRIORITY_CLASS`. [Learner](../../experiments/silent_online/public_ppo/ppo_learner.py) · [Modell och EMA](../../experiments/silent_online/public_ppo/schema10_torch.py) · [Processstart](../../experiments/silent_online/public_ppo/ppo_timed.py) · [Fused Adam](replay-fused.json)

`torch.compile(dynamic=True)` avbröt vid första forward med `TritonMissing` efter 19,5 s inklusive processstart. Försöket gav noll varma uppdateringar. Träningen använder eager FP32. [Kompileringslogg](compile.log) · [Tidtagning](compile-timing.json)

## Numerik och återstart

Samma indata, råvikter, Adam, EMA och RNG återspelades fyra gånger per arm. Tabellen visar största absoluta avvikelsen över alla 16 jämförelsepar. Loss mäts per minibatch. Sista kolumnen avser L2-skillnaden relativt storleken på basens viktuppdatering. v1755 använde arkiverade beslutsdata med återspelningsmetadata. Rollout 1757 hade den faktiska beteendeversionen v1756. [V1755-bas](replay-parity-before.json) · [V1755-bas mot bas](replay-parity-control.json)

| Inmatning | Max råvikt | Max EMA | Max loss | Relativ L2 i viktsteget |
|---|---:|---:|---:|---:|
| [v1755](replay-parity-after.json) | 0,00016727298498153687 | 0,0000021830201148986816 | 0,000017744489014148712 | 0,263 % |
| [Rollout 1757](replay-profile-after.json) | 0,00013753771781921387 | 0,0000009834766387939453 | 0,0000030994415283203125 | 0,220 % |

Återstart från B7:s v1767 publicerade v1770 med 9 216 nya beslut, 72 Adam-steg per tensor och korrekta vikthashar, minibatchordningar och EMA-steg. 18 schema 10-tester, 17 pipeline- och learnertester, tre hosttester, 159 repo-tester, 24 riktade motorfall och fyra native-sviter passerade. [Återstart](restart.json) · [Teststatus](test-status.json) · [Schema 10](schema10-tests.log) · [Pipeline](pipeline-tests.log) · [Motor v0.114.0](live-engine-v114.json) · [Motor v0.111.0](live-engine-v111.json)
