# STS2ML agent guide

## Project coordination

- Astra owns priorities, operations, storage, compute windows, recovery and [project status](PROJECT_STATUS.md). The user decides learning algorithm changes, major direction and long or costly experiments.
- Only approved work or incident recovery may interrupt training. Whoever pauses owns the verified restart. Coordinate with the current owner first.
- Delegate with a goal, owner, budget, stop criteria and deliverable. Contact Neon only for a specific advisory question the user explicitly requested.
- Always respond in the language of the user's latest message, unless explicitly instructed otherwise.
- Report blockers, decisions and completion to Astra. Lead with decisions the user needs to make. Include operational details when relevant.

## Safety Rules

**Before starting or resuming any training run, the launching agent must configure an independent automatic watchdog and verify that it can wake a recovery agent.** Reuse a verified watchdog if it covers this run. Monitor actual training and evaluation progress until completion or intentional stop. On errors, unexpected exits or stalled progress, the watchdog must automatically wake the recovery agent to diagnose, fix and test the problem, resume safely from the latest verified checkpoint, verify progress and report the outcome. All stop and escalation rules apply.

Before operating training, check [project status](PROJECT_STATUS.md), [run settings](docs/windows-workstation.md#run-settings) and live processes. On a mode change, verify the live configuration against the approved settings and update status and monitors together.

- Run one GPU job at a time, including evaluations. Check processes, watchers and compute windows before launching. Stop gracefully with the intended run’s `STOP` file. Never hard-kill a responsive supervisor.
- For unexpected failures, lead or nightwatch may diagnose, fix, test and resume in the selected mode. Preserve the verified checkpoint, verify healthy updates and report the incident. **Stop and escalate** on intentional `STOP`, nonfinite weights or losses, or three failures at one checkpoint without progress.
- Never overwrite checkpoints, weaken integrity checks, fabricate or skip actions, strip solver markers or substitute evaluation seeds. Account separately for fresh games, practice and seed replay.
- Protect EMA archives and dashboard inputs. Follow [experiment closeout](docs/windows-workstation.md#experiment-closeout) for heavy storage work. Reserve ≥10 GiB even when idle. Never recurse through NTFS junctions during cleanup.
- After recreating either live directory, follow the mandatory [dashboard restart](docs/windows-workstation.md#dashboard-restart).
- **Codex Cloud evaluator (`sts2-evaluator`):** Never use a browser or ask the user to click/paste in Codex Cloud UI when triggering or patching cloud evaluations. Always invoke the CLI directly from the repository root (`cwd=STS2ML`, stripping `OPENAI_*`, `AZURE_OPENAI_*`, `CODEX_*` env vars): `codex exec --cloud --env 55101e52-0b5e-4172-96da-286ca431ade0~asenvcfg_0f7086cdd7dc81918249ec6ac8047beb -m gpt-6.3-astra "<prompt>"`, instructing the worker to run `python3 "$(git rev-parse --show-toplevel)/scripts/patch_cloud_evaluator.py"` before `poll.py`. See [Codex Cloud evaluator](docs/windows-workstation.md#codex-cloud-evaluator).
- For automatic pushes, fetch and review all outgoing commits. Only verified local main may fast-forward via `git push --no-follow-tags origin refs/heads/main:refs/heads/main`. Report divergence. Never force-push. Other branches, tags or remotes require explicit approval.

## Documentation rules

- Write repository docs, plans and comments in English. Use [targeted navigation](docs/README.md), update guides in place and [archive](docs/archive/README.md) closed tracks.
- Check the [experiment register](docs/experiments/README.md) before proposing repeats. On experiment changes, edit [registry.json](docs/experiments/registry.json), run `py -3.14 scripts/check_docs.py --write` and commit both files. Update the [roadmap](docs/roadmap.md) or [ideas](docs/ideas.md) only when priorities or open questions change. Link evidence for discoveries. Backlog entries grant no run approval.
- Before replacing a subsystem, check its prior failure reports and tests. Verify retained capabilities such as [save-backed replay](docs/archive/schema14/schema14-migration-audit.md) or document the agreed exception.

## Verification & Test Commands

Stage new docs and evidence before checking links. Run relevant CPU tests from the root, respecting compute windows.

```powershell
py -3.14 scripts/check_docs.py
# Schema 15 public observation and action contract
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/schema15/tests/test_contract.py -q
# Shared rollout storage
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_rollout_shard.py -q
```
