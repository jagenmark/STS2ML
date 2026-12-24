# STS2ML agent guide

## Project coordination

- Astra owns priorities, operations, storage, compute windows, recovery and [project status](PROJECT_STATUS.md). The user decides learning algorithm changes, major direction and long or costly experiments.
- Only approved work or incident recovery may interrupt training. Whoever pauses owns the verified restart. Coordinate with the current owner first.
- Delegate with a goal, owner, budget, stop criteria and deliverable. Contact Neon only for a specific advisory question the user explicitly requested.
- Report blockers, decisions and completion to Astra. Lead summaries in Swedish cover user decisions first, training health, changes, owners, estimates and a recommendation.

<a id="active-main-run"></a>

## Safety Rules

**Before starting or resuming any training run, the launching agent must configure an independent automatic watchdog and verify that it can wake a recovery agent.** Reuse a verified watchdog if it covers this run. Monitor actual training and evaluation progress until completion or intentional stop. On errors, unexpected exits or stalled progress, the watchdog must automatically wake the recovery agent to diagnose, fix and test the problem, resume safely from the latest verified checkpoint, verify progress and report the outcome. All stop and escalation rules apply.

Before operating training, check [project status](PROJECT_STATUS.md), [run settings](docs/windows-workstation.md#run-settings) and live processes. Keep settings and monitors in sync.

- Run one GPU job at a time, including evaluations. Check processes, watchers and compute windows before launching. Stop gracefully with the intended run’s `STOP` file. Never hard-kill a responsive supervisor.
- For unexpected failures, lead or nightwatch may diagnose, fix, test and resume in the selected mode. Preserve the verified checkpoint, verify healthy updates and report the incident. **Stop and escalate** on intentional `STOP`, nonfinite weights or losses, or three failures at one checkpoint without progress.
- Never overwrite checkpoints, weaken integrity checks, fabricate or skip actions, strip solver markers or substitute evaluation seeds. Account separately for fresh games, practice and seed replay.
- Protect EMA archives and dashboard inputs. Follow [experiment closeout](docs/windows-workstation.md#experiment-closeout) for heavy storage work. Reserve ≥10 GiB even when idle. Never recurse through NTFS junctions during cleanup.
- After recreating either live directory, follow the mandatory [dashboard restart](docs/windows-workstation.md#dashboard-restart).
- For automatic pushes, fetch and review all outgoing commits. Only verified local main may fast-forward via `git push --no-follow-tags origin refs/heads/main:refs/heads/main`. Report divergence. Never force-push. Other branches, tags or remotes require explicit approval.

## Documentation rules

- Write repository docs, plans and comments in English. Use [targeted navigation](docs/token-efficient.md), update guides in place and [archive](docs/archive/README.md) closed tracks.
- Check the [experiment register](docs/experiments/README.md) before proposing repeats. On experiment changes, edit [registry.json](docs/experiments/registry.json), run `py -3.14 scripts/check_docs.py --write` and commit both files. Reconcile the [roadmap](docs/roadmap.md) and [ideas](docs/ideas.md). Link evidence for discoveries. Backlog entries grant no run approval.

## Verification & Test Commands

Stage new docs and evidence before checking links. Run relevant CPU tests from the root, respecting compute windows.

```powershell
py -3.14 scripts/check_docs.py
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_rollout_shard.py -q
```
