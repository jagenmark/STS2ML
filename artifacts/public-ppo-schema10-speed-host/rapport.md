# Sprint 2A på Helmer

Aktörstiden sjönk från **1,93 till 1,40 s/gen** och den varma takten steg från **1 518 till 1 892 beslut/s**. Aktörerna blev snabbare än GPU-learnern i båda efterkörningarna. Målet på cirka 1,0–1,2 s/gen återstår. Basen fick åtta `host_error` över två körningar. Den nya hosten fick noll. [Mätvärden och SHA-256](summary.json)

| Körning | Varma beslut/s inkl. checkpoint | Aktör s/gen | Learner s/gen | `host_error` varma / totalt | Privat RAM, GiB | RSS, GiB |
|---|---:|---:|---:|---:|---:|---:|
| [A1 · 47e13d0](A1/train/metrics-1755-b050614753114c7b920240aa0491450a.jsonl) | 1 459 | 1,99 | 1,58 | 2 / 4 | 6,15 | 7,14 |
| [B1 · ny host](B1/train/metrics-1755-25637d84a4794713b6d680eb5ed96517.jsonl) | 1 895 | 1,40 | 1,57 | 0 / 0 | 6,16 | 7,18 |
| [A2 · 47e13d0](A2/train/metrics-1755-15cca142e0434199ae580dc5329888db.jsonl) | 1 582 | 1,87 | 1,41 | 2 / 4 | 6,15 | 7,15 |
| [B2 · ny host](B2/train/metrics-1755-e7d6ebdf4ece4c158d9f2751b6f3883a.jsonl) | 1 889 | 1,39 | 1,59 | 0 / 0 | 6,15 | 7,16 |

Alla mätningar körde schema 10, v0.114.0, FP32 och ett stegs överlapp på RX 9070 XT med 12 aktörer × 2 lanes. Varje körning började från samma kopierade `v1755` och körde två uppvärmningsgenerationer följda av tio varma generationer om 3 072 beslut. Takten omfattar viktexport och publicering vid `v1767`. RAM och RSS är samplade toppar för processträdet. Originalets fyra checkpointfiler matchade de tidigare SHA-256-värdena. [Mätkod](summarize.py)

## `select_cards`

Både `CombineStrikes` och `CombineDefends` i Amalgamator tog bort de valda korten och försökte sedan använda `NGame.Instance` för en skärmskakning. Den är null i headless. Patchen ersätter de två skakningarna, ljudanropen och animationspausen i respektive metod. Det ordinarie spelet utför fortfarande kortbytet och avslutar eventet. Båda valen reproducerade felet på basen och gav rätt slutlig kortlek på den ombyggda v0.114.0-runtimen. [Reproduktion](repro-base.log) · [Patch](../../experiments/silent_online/public_ppo/patch-v0114/headless-amalgamator.patch) · [Bygge](build-fast.log)

## Aktörsprofil

| Tid i ms per lane och generation | Före | Efter |
|---|---:|---:|
| **Host och IPC totalt** | **810** | **502** |
| ↳ C# spelsteg | 547 | 156 |
| ↳ C# observationsbygge | 76 | 79 |
| ↳ C# serialisering och skrivning till pipe | 86 | 91 |
| ↳ Python `json.loads` | 24 | 27 |
| ↳ Python digest | 48 | 67 |
| Python schema 10-kodning | 242 | 288 |
| NumPy-inferens | 260 | 360 |

Delprofilen kommer från fyra varma generationer per arm med instrumentering. Tiderna summeras över 24 parallella lanes och normaliseras per lane och generation. De beskriver därför andra intervall än väggtiden i huvudtabellen. Host och IPC inkluderar även kötiden vid läsning från pipen. Hostandelen av de uppmätta aktörskategorierna sjönk från cirka 62 % till 44 %. [Profilvärden per kommando](summary.json) · [C#-mätning](instrument.py) · [Python-mätning](lane_profile.py)

Hostens största vinst kommer från att invänta det pågående valet eller köpet vid lägereld, butik och event. Det ersätter de fasta 200 ms-pausarna vid lägereld och butik. UTF-8-skrivaren skickade i snitt 4,2 % färre byte per svar. En extra körning med samma uppdaterade host och `STS2_FULL_JSON=1` gav 1,41 s/gen och 1 902 beslut/s. Det fönstret räcker för att peka ut de borttagna väntetiderna som den stora vinsten. Transportens separata effekt på genomströmningen är osäker. Två mätningar per arm och nya banor efter de åtgärdade avbrotten begränsar jämförelsen. [Host- och transportpatch](../../experiments/silent_online/public_ppo/patch-v0114/headless-speed.patch) · [Extra körning med full JSON](full-json-ablation/train/metrics-1755-a9391de5104f4537bbb8319855b630ec.jsonl)

## Paritet och tester

Alla **28 liveobservationer** gav identiska schema 10-brädbytes, kandidatbytes, kandidaternas ordning, referenser och priorbytes. Testet jämförde också råa parsade efterlägen, full SHA-256, makrominne, historik och replay-fork. Det täcker strid, karta, event, lägereld, butik, Amalgamator och Survivor. 18 schema 10-tester inklusive ROCm, 17 pipeline-, encoder- och learnertester, tre nya hosttester, 159 repo-tester, 24 riktade motorfall och båda native-sviterna på v0.114.0 och v0.111.0 passerade. [Liveparitet](host-tests-final.log) · [Schema 10](schema10-tests.log) · [Pipeline](pipeline-encoder-learner.log) · [Repo](pytest.log) · [Motor v0.114.0](live-engine-v114.json) · [Motor v0.111.0](live-engine-v111.json) · [Native-observationer](native-v114.log) · [Native-event](native-events-v114.log)
