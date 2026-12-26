# ARCH-12 · Schema 14 enemy visibility and command audit

14 December 2026. [Per-class evidence](../../evidence/schema14-enemies.json) lists source class, encounter references, directly constructed intents, power references, risk flags and archived observation counts. Missing counts mean no mixed-archive coverage. No simulator, GPU, learner changes or live rollout reads are needed.

## Combat host v2

On 14 December 2026 Schema 14 switched at v3920 after 96,337,920 decisions. See [active run](../../windows-workstation.md#run-settings). The original audit below describes fast18b.

- In paired forced Fogmog and The Obscura fights, EyeWithTeeth and Parafright remained visible with Heal while reviving, could not be targeted and returned at full HP. Existing action indices were stable.
- The Architect fixture confirmed omission of the nonvisual Hidden intent. Natural event reachability and exact UI animation timing remain unverified.
- Explicit host permission enables discard after end turn in menu order. A full belt test discarded one potion and used another in the same turn. This does not measure frequency or win rate.

The [host tests](../../../experiments/silent_online/public_ppo/test_schema14_combat_host.py) need both staged hosts. Build only in a clean workspace during an approved private window. Never replace a loaded host.

~~~powershell
& experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1 -Mode Training -Name schema14-combat-v2 -ThroughputV5 -FirstTurnSetup -SettleMapEntry -ReusePublicCards -SegmentPaths -SeedTrial -DirectPileLookup -SkipMockProgress -ReusePublicRows -DirectHooks -CombatQueries -InlineSave -PublicRowWire -Schema14Combat
$env:S14_TEST_COMBAT_HOST = '1'
.venv/cpu/Scripts/python.exe -B -m pytest experiments/silent_online/public_ppo/test_schema14_combat_host.py -q
~~~

The [offline converter](../../../experiments/silent_online/public_ppo/schema14_combat_migrate.py) takes an original checkpoint and a new private destination. It replays both hosts and verifies the converted streams after CPU reload. Publication is separate. At v3920 all 24 lanes passed across 4,381 historical decisions. The original checkpoint, protocol and pointer remain in the rollback directory recorded in AGENTS.md. Model, EMA, optimizer, pending behavior and random state were preserved. Updates v3921 through v3923 each reported 24,576 decisions and 12 steps with one-generation lag under the new manifest. Routine restart uses the published checkpoint directly.

## Historical fast18b audit

## Scope and evidence

The local v0.114 inspection tree contains 122 concrete classes in Models.Monsters, including allies, helpers and test content. Names for all 122 match the frozen table. 104 have direct Monster<T> references in 89 encounter source files, including 15 classes referenced by boss rooms and 17 by elite rooms. Room counts include adds and are not counts of distinct bosses. Unreferenced classes can be dynamically summoned. Seventeen additional registry IDs do not correspond to concrete classes in that directory. The inventory includes direct class references and one parent, so constructed move counts do not measure frequency or all indirect effects. The 70 distinct power class references resolve to existing IDs. They can apply to players as well as enemies.

For each class a constructed menu offers Neutralize and Fire Potion against two active copies and one untargetable reviving copy. The five expected commands, target references and field vocabulary passed for all classes. These synthetic combinations test binding, not encounter reachability.

The SHA-pinned v16916 panel contains 380 combat menus from 20 species including 110 multi-enemy menus. Schema 14 regenerated all 2,564 saved commands in order, including 903 targeted choices. This compares against the old host menu. The live generator and encoder share visit_actions, so their agreement alone cannot establish UI completeness. No assertion covers every card-selection prompt or the actual legality of every possible target.

On all 55 [v26805 Test Subject visits](../schema13/mechanic_audit.md#test-subject-follow-up-at-v26805), 2,949 partial enemy snapshots including 53 reviving snapshots retained identity, max HP, vocabulary coverage and target availability. This includes selection snapshots, whereas the earlier 51 count covered combat-play menus only. The three max HP values were 111, 212 and 313. These traces lack complete boards and choices. The host gives no explicit remaining-form count. The current row survives revival in Schema 14 and past enemy rows are compressed before the transformer.

## Player, host and model

- NCreature.UpdateIntent reads NextMove.Intents. AttackIntent and MultiAttackIntent expose modified damage and repeats, StatusIntent exposes card count. RunSimulator exports type, damage, hits, total_damage, status_count and sometimes base_damage. The enemy encoder keeps the first five and binds visible power IDs, amounts and display amounts to the owner. It discards prose and base damage. In a constructed Weak case 12 and 13 both give 9 displayed damage. Do not expose hidden base damage without a public-information check. Power tooltip semantics are not explicit model rules.
- NTargetManager checks Creature.IsHittable including ShouldAllowHitting. The host uses living enemies for indices. Adaptable and Reattach retain disabled bodies under the host revival rules for Test Subject and Decimillipede respectively. With a live sibling segment the latter stays observable. The decoder requires positive HP, a targetable flag and no revival for a target reference.
- EyeWithTeeth and Parafright apply IllusionPower. Its AfterDeath keeps the dead owner, sets a HealIntent and denies hits until ReviveMove restores full HP. The fast18b IsReviving predicate only recognizes Adaptable and Reattach. These two bodies therefore disappear from the current enemy list during that interval. History may retain evidence. The model accepts a disabled row if supplied. Screen visibility during the animation and decision impact still require replay.
- WaterfallGiant.TriggerAboutToBlowState sets current and maximum HP to 999999999 and HpDisplay.InfiniteWithoutNumbers. The host passes numeric HP and the model consumes it. The giant remains alive for the stun and explosion. A visible infinite-health marker could avoid an extreme magnitude. No lost action was established.
- Fourteen of 15 intent enum values fit the vocabulary. HiddenIntent has no sprite or hover tip. Architect, BigDummy, OneHpMonster, TenHpMonster and DeprecatedMonster construct it. Only Architect has a direct encounter reference, for an event layout. A synthetic Hidden row fails. Do not infer a live crash or invent a hidden action label. Check the actual menu before considering omission of the nonvisual marker.
- Potion discard exists in the player popup and host subject to locks. The combat policy offers use and end turn but no discard. In 279 archive menus at least one potion lacked an explicit discard prohibition. That is a screening count, not confirmed UI availability. Test legal discard with a full belt and a potion generator before adding a command. This is a general menu gap.

## Reproduction

Run from the root with the pinned fast18b DLL, v114-parity-inspect sources, Test Subject traces and v16916 inputs present. The audit checks the host DLL and archive digest. The local decompilation is assumed to match v0.114, not independently authenticated. Counts are static or frozen. No live UI or headless gameplay was driven.

~~~powershell
$p = "experiments/silent_online/public_ppo"
py -3.14 -B "$p/schema14_enemy_audit.py" --out docs/evidence/schema14-enemies.json
py -3.14 -B -m pytest -q -p no:cacheprovider "$p/test_schema14_enemy_audit.py"
~~~
