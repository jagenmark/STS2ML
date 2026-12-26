# Token-efficient navigation for agents

Start with one question and one search. If the task already names a file and a symbol, go straight there. Reuse instructions and excerpts already in context. Always follow [AGENTS.md](../AGENTS.md), including safety, verification and handoff requirements.

Run these PowerShell examples from the repository root. Pick **one** route.

## What did we decide?

With an experiment ID, read its [register](experiments/README.md) entry through the evidence links.

```powershell
git grep -h -A 8 '^### REG-06 ' -- docs/experiments/README.md
```

For a status question, stop if the observation and next step answer it. To explain why the result qualified, follow the linked report and locate the decision rule.

```powershell
git grep -n '^## ' -- docs/schema13-campfire-swap.md
git grep -h -A 5 '^## Protocol fixed' -- docs/schema13-campfire-swap.md
```

Without an ID, search register headings for a distinctive term. Check the [backlog](ideas.md) for hypotheses and the [roadmap](roadmap.md) for priorities before proposing new work.

```powershell
git grep -i '^### .*rest-site' -- docs/experiments/README.md
```

## Where does the code do this?

For example, to find how rollout corruption is detected, search the [PPO code map](../experiments/silent_online/public_ppo/README.md) for the mechanism. Then inspect the matching implementation and test.

```powershell
$ppo = 'experiments/silent_online/public_ppo'
git grep -i 'CRC' -- "$ppo/README.md"
git grep -n -i 'crc' -- "$ppo/rollout_shard.py" "$ppo/test_rollout_shard.py"
```

When you know several line ranges in a small UTF-8 source file, read it once and return the excerpts in **one tool call**. Use one-based line numbers from the search. For example, to inspect lines 201-221, 351-371 and 713-733 of the runner from the repository root, run this single block.

```powershell
$path = "$PWD/experiments/silent_online/public_ppo/schema15/overlap_runner.py"
$lines = [IO.File]::ReadAllLines($path)
$lines[200..220]
$lines[350..370]
$lines[712..732]
```

PowerShell indexes from zero and includes both endpoints. Refresh after edits. Keep using `Get-Content -Tail` for growing logs and avoid loading large artifacts into memory.

Read the enclosing function before editing. Follow callers if they determine the behavior. Check [test prerequisites](../AGENTS.md#verification--test-commands) before running tests.

## What is running?

Use [run settings](windows-workstation.md#run-settings) for intended settings. For live status, verify current process and update evidence. Start with the [local dashboard](http://127.0.0.1:8845/live) or the latest relevant log records. Report any mismatch. Historical reports cannot establish current state.

## Keep output small

- Check `git status --short` before editing. `git grep` searches tracked files. Inspect relevant new files or local artifacts explicitly.
- For many matches, use `git grep -l` first. For large JSON or logs, select the fields and records needed before printing. A single line can contain an entire run.
- Expand the search when evidence conflicts, a dependency is unclear or a required check is missing. At handoff, cite the controlling file or experiment ID, what you verified and any open question.
