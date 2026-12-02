# Fartsprint steg 2 på Helmer

**Ett stegs överlapp med FP32 gav 974 → 1 452 beslut/s inklusive checkpoint (+49,1 %).** Överlapp är standard för schema 10. BF16 är valbart och FP32 är standardprecision.

## Mätning från v1755

RX 9070 XT, schema 10 med bredd 128, tolv aktörer med två lanes vardera, horisont 128 och 24 Adam-steg per generation. Varje körning startade från en egen kopia av v1755. Mätordningen var A → B → C och sedan C → B → A. De första två generationerna uteslöts och tio varma generationer per körning ingick. Väggtiden omfattar viktexport och publicering av slutcheckpointen vid v1767. RAM är topp i processträdet, samplad ungefär var 250 ms.

| Varmt mätvärde | A · Synkron FP32, `19b87c9` | B · Överlapp FP32 | C · Överlapp BF16 |
|---|---:|---:|---:|
| Beslut/s inklusive checkpoint | 974 | 1 452 | 1 547 |
| Spann mellan körningarna, beslut/s | 973–975 | 1 423–1 482 | 1 445–1 664 |
| Aktörstid/gen | 1,84 s | 2,03 s | 1,93 s |
| Learnertid/gen, inklusive viktexport | 1,30 s | 1,50 s | 1,20 s |
| Samtidig aktör- och learnertid/gen | 0 s | 1,42 s | 1,14 s |
| VRAM-topp i learnern, allokerat / reserverat | 258 / 308 MiB | 279 / 312 MiB | 273 / 292 MiB |
| RAM-topp, privat / summerad RSS | 6,05 / 7,05 GiB | 6,12 / 7,11 GiB | 6,55 / 7,45 GiB |
| Approximativ KL, makro / strid | 0,0043 / 0,0116 | 0,0040 / 0,0138 | 0,0035 / 0,0134 |
| Klippandel, makro / strid | 5,20 % / 9,85 % | 5,18 % / 12,86 % | 4,45 % / 11,50 % |

KL och klippandel jämför FP32-policyn efter uppdateringen med logp från insamlingen och avser de varma generationer med full diagnostik. A:s domänuppdelning kommer från en separat instrumenterad kontroll med samma bascommit. A→B gav +52,3 % i första paret och +46,0 % i det omvända. C jämfört med B gav −2,5 % respektive +17,0 %. Två korta körningar per variant ger ett observerat spann. Policybanor och mixen av beslut kan skilja sig mellan varianterna. [Sammanställning och SHA för originalet](summary.json) · [A1](A1-py314/train/metrics-1755.jsonl) · [B1](B1-final/train/metrics-1755.jsonl) · [C1](C1/train/metrics-1755.jsonl) · [C2](C2/train/metrics-1755.jsonl) · [B2](B2/train/metrics-1755.jsonl) · [A2](A2/train/metrics-1755.jsonl) · [A:s KL och klippandel](A-KL/train/metrics-1755.jsonl) · [Mätkod](../public-ppo-schema10-speed-step1/benchmark.py) · [Reduceringskod](summarize.py)

## BF16 och verifiering

- **Isolerad learner på RX 9070 XT.** Samma v1755, 3 072 sparade beslut, Adam-tillstånd och minibatchordning. Medianen av fyra varma uppdateringar per precision var **1,220 s FP32 och 0,949 s BF16 (−22,2 %)**. Medelförlusten var 0,034263 respektive 0,033981. Relativ L2-skillnad var 6,9 % för första gradienten före klippning, 57,7 % över alla 24 gradienter och 17,7 % för den ackumulerade viktuppdateringen. Största absoluta skillnaden i en slutvikt var 0,00121. Den numeriska avvikelsen avgjorde standardvalet. [Precision och råtider](precision.json)
- **Paritet och återstart.** Serialiserad referens, överlapp och överlapp med mjukt STOP och återstart vid B=2 gav samma 12 288 ordnade beslutsnycklar, actions, kommandon, observationsdigest, beteendevärden, cuts, bootstrapvärden och minibatchordningar. Beteendeversionerna var `0, 0, 1, 2` i alla tre körningar. Råvikter och EMA var bitidentiska på deterministisk CPU FP32, liksom Adam-tensorer vid B=2 och B=4. Den äldre v1755-gränsen migrerades med ett uppvärmningssteg på W[1755]. [Paritetsresultat](parity.json) · [Verifieringslogg](parity-verify.log) · [Verifieringskod](verify_step2.py)
- **Regressioner.** Fel SHA, duplicerad aktörsshard, för kort shard och ett saknat steg över horisonten avvisades före optimizersteget. Cut mitt i strid gav hjälpmålet 7 och TD-målet 8,965. 18 schema 10-test, 8 Windows-pipelinetest, 9 encoder-/learnertest, 159 pytest-fall, 24 riktade motorfall och båda native-sviterna passerade. [Schema 10](schema10-tests.log) · [Pipeline](pipeline-tests-py314.log) · [Encoder](encoder-tests.log) · [Learner och negativa test](learner-tests.log) · [Pytest](pytest.log) · [Motor v0.114.0](live-engine.json) · [Motor v0.111.0](live-engine-v0111.json) · [Native-observationer](native-observations.log) · [Native-events](native-events.log)

`PUBLIC_LEARNER_BF16=1` aktiverar BF16 i de täta matrismultiplikationerna. `PUBLIC_ROLLOUT_MODE=serial-lag` kör det verifierade schemat seriellt. `PUBLIC_ROLLOUT_MODE=sync` väljer synkron insamling vid en ny körning eller från en äldre synkron gräns. [Träningspipeline](../../experiments/silent_online/public_ppo/ppo_timed.py) · [Modellens precisionsgräns](../../experiments/silent_online/public_ppo/schema10_torch.py)
