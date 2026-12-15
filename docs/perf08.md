# PERF-08 · Schema 14 memory and recovery

## Decision and budget

Measure training memory and end-to-end decisions per second separately for full native and serial GPU desktop. Compare the same offsets from a cold supervisor launch, including collection, upload, learner work, save and supervised restart. The targets are 2 GiB less peak physical memory in full mode, 3 GiB less in desktop mode, at least 95% of the respective wall rate and a full rotation with no guard trip through restart. Aim for 4,500 unique decisions/s at full speed. Report evaluation and pressure windows separately. No gameplay, model, rollout, mix, numerical schedule or guard changes. Keep the [active mode](../AGENTS.md#active-main-run) until a switch is requested.

Use the existing supervisor for live evidence. Run only bounded, single-threaded CPU checks on frozen data when headroom allows. Never run another GPU job, compete for a recovery window or open or close user applications. Stop probes on a resource conflict or parity failure. Preserve the [watcher](schema14_interfaces.md#recovery-watch), publication and integrity rules. Keep the last verified path if evidence is inconclusive. A desktop claim needs a separately approved live window including the actual foreground workload.

## Baseline

At v12208 the trainer had published and entered the next collection when available physical memory fell to 3.995 GiB. Free Windows commit was 15.339 GiB and disk space was 31.661 GiB. The watch correctly waited after trainer exit. Around 22:11 UTC on 15 December, free RAM remained about 14.4 GiB without the trainer. The full recovery gate therefore could not admit another launch. No supervisor remained behind the old PID file. The paired evaluator waited for the training lock.

Eight GPU desktop launches on 15 December from v12160 or v12176 hit the physical guard. The v12160 launch at 21:43:02 CET published v12176. The remaining two completed updates were provisional. The earlier attempts and abandoned tails measure pressure only. Read the ordered segment journal and published pointer before counting decisions. An input vN records the completion of vN+1.

## Counters

Run `py -3.14 -B -S scripts/schema14_memory.py` from the repository root on x64 Windows for one sample. Add `--out artifacts/s14-memory-example.jsonl --duration 1800 --interval 0.5` for a new bounded log. An adjacent file with the same stem and the extension `.stop` ends sampling. This reader cannot launch or attach a supervisor. Keep raw logs local.

Each role contains a process count, private working set in bytes and private commit in bytes from a single Windows process snapshot. The observer checks offsets on its own process against GetProcessMemoryInfo. It groups the supervisor, direct Python workers and their simulator children. The apps group covers League, Firefox, Discord and Spotify when present. The game flag requires the actual game process. The system-wide private total already includes those groups. Never sum their RSS. Private working sets exclude shared mappings, file-backed code, some driver allocations and the file cache. Compare simultaneous totals at each sample. Do not add independent role peaks. Cross-check against available system RAM, free commit and the non-training workload. System deltas alone cannot isolate trainer effects.

The old watch-memory.jsonl contains private commit only. The guard line and update minima measure system headroom. Neither establishes past private residency. ROCm allocator releases and pinned allocator counters also need separate labels. Match the launch PID, timestamps, gates and publication records before comparing runs.
