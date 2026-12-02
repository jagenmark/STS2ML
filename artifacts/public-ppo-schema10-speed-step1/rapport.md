# Fartsprint steg 1 på Helmer

**835 → 968 beslut/s inklusive sparning, +15,9 %.** Båda mätparen blev snabbare. Hosten och IPC tog störst del av den uppmätta aktörstiden efter ändringen.

## Före och efter

Helmer körde RX 9070 XT, FP32 och schema 10 med bredd 128, tolv aktörer och två lanes per aktör. Varje körning startade från en kopia av v1755. Av 13 generationer ströks den första, vilket gav 12 × 3 072 varma beslut per körning. De två slutliga paren kördes i ordningen **före → efter**, sedan **efter → före**. Genomströmningen är totalt antal varma beslut delat med total varm väggtid, inklusive viktexport varje generation och sparning av Adam, RNG och aktörstillstånd vid v1768.

| Mätvärde | Före, `2f155b5` | Efter, steg 1 |
|---|---:|---:|
| Varma beslut/s inklusive sparning | 835,0 | 967,7 |
| Aktörstid/gen, medel | 2,192 s | 1,896 s |
| Learnertid/gen inklusive viktexport, medel | 1,476 s | 1,268 s |
| VRAM-topp i learnern, allokerat / reserverat | 386 / 436 MiB | 251 / 308 MiB |
| RAM-topp i processträdet, privat / summerad RSS | 5,84 / 6,83 GiB | 6,03 / 7,04 GiB |

Det första slutliga paret gav +25,9 % och det omvända paret +6,7 %. Före låg körningarna på 801–872 beslut/s och efter på 930–1 009 beslut/s. De korta körningarna från samma sparpunkt ger en observerad spridning mellan paren. RAM samplades ungefär var 250 ms. Summerad RSS kan räkna delade sidor flera gånger. Rådata omfattar även två tidigare par. [Mätvärden och reducering](summary.json) · [A3](A3/train/metrics-1755.jsonl) · [B3](B3/train/metrics-1755.jsonl) · [B4](B4/train/metrics-1755.jsonl) · [A4](A4/train/metrics-1755.jsonl)

## Aktörsprofil efter ändringen

Fyra varma generationer, 12 288 beslut. Tiderna summeras över lanes och kategorierna överlappar inte. Hosten och IPC omfattar RPC-väntan, JSON-avkodning och observationshash. Kollation mäts separat från NumPy-modellen. Procenten avser de fyra uppmätta kategorierna. Aktörsbarriären tog i snitt 2,13 s/gen i den instrumenterade körningen.

| Del | ms per beslut | Andel |
|---|---:|---:|
| C#-host och IPC | 6,51 | 63,8 % |
| Python-kodning | 1,83 | 18,0 % |
| Ren NumPy-inferens | 1,67 | 16,4 % |
| Kollation till NumPy | 0,19 | 1,8 % |

[Aktörsprofil och anropsräkning](summary.json) · [En aktörs råprofil](profile/profile-actor00.jsonl) · [Profileringskod](actor_profile.py)

## Paritet och tester

- **Learner.** Full FP32-kontroll av beteendepolicyn före varje uppdatering. Efterkontroll och nollbelönings-GAE körs efter start eller återstart, vid publicerade sparpunkter och var 16:e färdig generation. Fälten utelämnas i övriga generationer. Samma v1755 och samma 3 072 sparade beslut gav bitidentiska råvikter, Adam, EMA och nästa permutation med full och gles diagnostik i CPU-testet. Träningens ROCm-väg klarade beteendepariteten. Bitdeterminismen gäller CPU-jämförelsen. [Learner-test](learner-tests.log) · [Schema 10-tester](schema10-tests.log)
- **Kodning.** 22 sparade v0.114.0-observationer och 38 kandidater gav identiska brädbytes, kandidatbytes, ordning, referenser och prior mot `2f155b5`. Fallen omfattar strid, makro och alla steg i ett verkligt sekventiellt kortval. [Kodningstest](encoder-tests.log) · [Sparade observationer](../../experiments/silent_online/public_ppo/test_speed_step1_observations.json.gz)
- **Host.** Ordinarie v0.114.0 byggdes med `build.ps1`. Alla 46 jämförda råa hostsvar var byteidentiska, varav 25 stridsobservationer. Provet omfattade 81 granskade kortmodeller i cachen och sju uttryckligen testade modeller på den tidigare vägen. Två exemplar av Calculated Gamble i samma lek gav rätt nyckelordsskillnad trots att ett redan hade Retain via Steady. [Bygglogg](build.log) · [Runtime-manifest](runtime-manifest.json) · [Hostparitet](host-parity.json)
- **Regressioner.** 18 schema 10-tester, 8 pipeline-tester, 159 pytest-fall, 24 riktade motorfall och båda native-sviterna passerade. Originalets fyra filer för v1755 har kvar sina tidigare SHA-256-värden. [Pipeline](pipeline-tests.log) · [Pytest](pytest.log) · [v0.114.0](live-engine.json) · [v0.111.0](live-engine-v0111.json) · [Native-observationer](native-observations.log) · [Native-events](native-events.log) · [Originalets SHA-256](original-integrity.json)
