# HUM-01 public Silent A10 prefixes

## Full export follow-up, 2026-12-15

Use the full v0.114.0 gzip from the URL below, saved as v0.114.0.full.gz (557328535 bytes, SHA-256 758040c7586dad5b3c2c7a9f49659b5b0899b02e4603fbbeff4d29937acece7e). Run the same patch commands below. Disjoint mutations can commute. Preserve static enchantments and stop on unsupported properties, changing amounts or conflicting operations. Use each .joint.report.json quarantine list to exclude mismatched games from .joint.jsonl before any practice use.

- v0.114.0 yielded 20,961 rows from 2,860 games including 275 Act 3 elite or boss entries. Seven of 1,415 complete inventory audits disagreed.
- v0.115.0 yielded 3,722 rows from 520 games including 59 Act 3 elite or boss entries. One of 224 complete audits disagreed.
- v0.111.0 yielded 14,747 rows. One of 517 complete audits disagreed. Only this patch has exploratory player ratings.

These are gross counts before exclusions. No proof of late simulator parity. See [opening validation](human-practice.md). The remaining sections describe the historical prefix study and its original exclusions.

Local research only, 15 December 2026. No learner, simulator or main-run change.

## Inputs and reproduction

The [Spire Codex manifest](https://spire-codex.com/api/exports/runs/manifest)
provided anonymous versioned JSONL. The [sts2.fun FAQ](https://sts2.fun/faq)
database was still 759,783,329 bytes, dated October 5. No database was fetched.
No redistribution rights assumed. Raw files and outputs stay under ignored
`artifacts/human-decks`. A 100,000-byte format probe plus the two exports
used about 219.4 MiB plus small HTTP metadata. No credentials.

The original public requests were equivalent to these commands from that
artifact directory. URLs rotate. Reuse local files. A new snapshot needs
separate review and new digests. The 114 digest pins only the exact byte range.

```powershell
curl.exe -fsS --max-filesize 1000000 -o manifest.json https://spire-codex.com/api/exports/runs/manifest
curl.exe -fsS --max-filesize 115000000 -o v0.115.0.gz https://spire-codex.com/exports/runs-v0.115.0.jsonl.gz
curl.exe -fsS -r 0-119999999 --max-filesize 120000001 -o v0.114.0.gz https://spire-codex.com/exports/runs-v0.114.0.jsonl.gz
```

From repository root with Python 3.11+ and psutil on Windows, run
`py scripts/human_decks.py v0.114.0` once per desired patch, changing the
argument for each. The process uses one logical CPU at below-normal priority
and checks for 19 GiB free before writing each run. The older source is
`data/v0.111.0/silent-a10/sts2-fun-runs.jsonl.gz`. Run
`py -m unittest discover -s tests -p test_human_decks.py` for synthetic tests.

## Observed coverage

| Build | Source lines | Eligible runs | Wins | Abandons | Runs with rows | Act 1 | Act 2 | Act 3 | Rows | Complete inventory audits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.114.0 | 33,831 | 553 | 111 | 182 | 418 | 1,850 | 183 | 10 | 2,043 | 155 |
| v0.115.0 | 29,111 | 614 | 116 | 131 | 512 | 2,165 | 201 | 31 | 2,397 | 135 |
| v0.111.0 | 1,825 | 1,811 | 487 | 89 | 1,625 | 7,550 | 786 | 95 | 8,431 | 224 |

114 is a nonrandom prefix of 557,328,535 compressed bytes total. Only complete
newline-terminated records before gzip truncation count. 115 matches the full
manifest SHA-256. 111 starts from a prefiltered local sample. Keep builds
separate. Require solo Silent A10 standard, no modifiers, non-custom on Codex,
valid on sts2.fun. Deduplicate by run hash. Abandons count as losses.

Both Codex cohorts have null player tokens throughout. The constant in-game
player number 1 cannot identify people. Strength is unknown for every such row.
On 111, use the site's pseudonymous player key within build. Only runs with
start plus duration strictly earlier than the current start qualify. Ties and
overlaps stay out. Duration may omit offline time. Uploads can be selective.
An exploratory 50% raw cutoff with 20 priors found nobody. The exported
exploratory rule requires at least 20 priors and a 95% Wilson lower bound
above 30%. Two players qualify at some point, covering 293 eligible runs,
282 with snapshots and 1,526 rows. This post hoc threshold needs independent
validation. Never transfer player ratings between sources or patches.

## Interpretation

Each `<patch>.jsonl` row is a human-deck-v1 joint loadout. Group by hashed
run_id for splits. Floor counts completed map points globally before entry,
act is one-based, room is the target type. Start with five Strikes, five
Defends, Neutralize, Survivor, Ascender's Bane and Ring of the Snake. Require
56 opening healing before max HP gains. This rejected an Archipelago start
found in the initial terminal audit. Other hidden mods may remain.

Use only preceding point stats. Omitted empty mutation arrays and zero
upgrade levels follow the source serialization. Count purchases once via
picked choices and card gains. Preserve duplicates and joint inventories.
Order is bookkeeping, including equivalent copies and potion slots.
Stop the prefix on missing required evidence, multi-room ambiguity, unsupported
card properties, enchantments, conflicting mutations or inventory errors.
Per-build `<patch>.report.json` includes stop counts and input digest.

Verified means internally consistent prefix under these assumptions. It
does not establish exact engine replay, RNG, counters, slot order, or the
absence of unlogged changes. No simulator proofs are included. After emitting
rows, compare terminal deck and upgrade multiplicities, relics and potions
on fully traversed histories only. All 514 audited inventories matched.
This diagnostic never gates rows. Partial prefixes remain unaudited and
heavily favor early fights. Keep these data isolated from main training.
