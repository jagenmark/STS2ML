# Build in a new directory. No files in the running hosts are replaced.
param(
    [Parameter(Mandatory)][ValidateSet('Training','Pimc')][string]$Mode,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]+$')][string]$Name,
    [switch]$CompactRestore,
    [switch]$PublicPile,
    [switch]$ThroughputV2,
    [switch]$ThroughputV3,
    [switch]$ThroughputV4,
    [switch]$ThroughputV5,
    [switch]$FirstTurnSetup,
    [switch]$SettleMapEntry,
    [switch]$SeedTrial,
    [switch]$TurnWake,
    [switch]$RestoreMapOdds,
    [switch]$ReuseListenerBuffers,
    [switch]$ReusePublicCards,
    [switch]$SegmentPaths,
    [switch]$DirectPileLookup,
    [switch]$SkipMockProgress,
    [switch]$ReusePublicRows,
    [switch]$MeltedCounters,
    [switch]$DirectHooks,
    [switch]$CombatQueries,
    [switch]$InlineSave,
    [switch]$TurnSnapshot,
    [switch]$PublicRowWire,
    [switch]$Schema14Combat,
    [string]$Schema13Actor
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../../../..").Path
$pimc = $Mode -eq 'Pimc'
if ($Schema14Combat -and ($pimc -or !$PublicRowWire)) { throw 'Schema14Combat requires the training host with PublicRowWire' }
if ($TurnSnapshot) {
    if (!$pimc) { throw 'TurnSnapshot is restricted to the isolated PIMC host' }
    $SettleMapEntry = $true
    $ReusePublicCards = $true
    $SegmentPaths = $true
}
if ($SettleMapEntry) { $FirstTurnSetup = $true }
if ($CombatQueries) { $DirectHooks = $true }
if ($DirectHooks) {
    $DirectPileLookup = $true
    $SegmentPaths = $true
}
if ($DirectPileLookup) { $ThroughputV5 = $true }
if ($PublicRowWire) { $ReusePublicRows = $true }
if ($ReusePublicRows) { $ReusePublicCards = $true }
if ($FirstTurnSetup) { $ThroughputV5 = $true }
if ($ThroughputV5) { $ThroughputV4 = $true }
if ($ReusePublicCards) { $ThroughputV4 = $true }
if ($ThroughputV4) {
    $ReuseListenerBuffers = $true
    if ($pimc) {
        $CompactRestore = $true
        $RestoreMapOdds = $true
    }
}
if ($ReuseListenerBuffers) { $TurnWake = $true }
if ($TurnWake) { $ThroughputV3 = $true }
if ($ThroughputV3 -or $SegmentPaths) { $ThroughputV2 = $true }
if ($CompactRestore -and !$pimc) { throw 'CompactRestore requires the PIMC host' }
if ($RestoreMapOdds -and !$pimc) { throw 'RestoreMapOdds requires the PIMC host' }
if ($MeltedCounters -and !$pimc) { throw 'MeltedCounters requires the PIMC host' }
if ($SeedTrial -and $pimc) { throw 'SeedTrial is already included in PIMC v2' }
if ($PublicPile -and $pimc) { throw 'PublicPile was verified on the training host only' }
if ($ThroughputV2 -and $pimc -and !$CompactRestore) { throw 'PIMC ThroughputV2 requires CompactRestore' }
if ($Schema13Actor -and !$pimc) { throw 'Training pins PUBLIC_SCHEMA13_DLL separately' }
if ($pimc) {
    if (!$Schema13Actor) { $Schema13Actor = "$repo/artifacts/public-ppo-schema13-fp32/schema13_tokens.dll" }
    $Schema13Actor = (Resolve-Path -LiteralPath $Schema13Actor).Path
}
if ($pimc) {
    $base = "$repo/artifacts/public-ppo-pimc-v2-staging"
    $pin = 'e20b9b1f4e2dfc9a7dd69c29edf39ab8352b542f'
} else {
    $base = "$repo/artifacts/public-ppo-schema11-v114-parity4-staging"
    $pin = 'e1fa2e21af156e682b62b20485f5d796645ec336'
}
if ((git -C $base rev-parse HEAD) -ne $pin -or (git -C $base status --porcelain -- src)) {
    throw "Expected a clean host source at $pin"
}
$relative = "artifacts/$Name"
$runtime = Join-Path $repo $relative
if (Test-Path -LiteralPath $runtime) { throw "Choose a new host directory, $runtime already exists" }
$manifest = Get-Content "$base/runtime.json" -Raw | ConvertFrom-Json -AsHashtable
foreach ($key in $manifest.files.Keys) {
    if ((Get-FileHash -LiteralPath "$base/$key").Hash -ne $manifest.files[$key]) { throw "Changed $key" }
}
foreach ($file in (git -C $base ls-files src)) {
    New-Item -ItemType Directory -Force (Split-Path "$runtime/$file") | Out-Null
    Copy-Item -LiteralPath "$base/$file" -Destination "$runtime/$file"
}
foreach ($folder in 'lib','localization_eng','localization_zhs') {
    New-Item -ItemType Directory "$runtime/$folder" | Out-Null
    Get-ChildItem "$base/$folder" -File | Copy-Item -Destination "$runtime/$folder"
}
$patches = @('headless-mock-save-history.patch')
if ($pimc) { $patches += 'headless-pimc-prefix.patch' }
$patches += 'headless-player-turn-wait.patch'
if ($CompactRestore) { $patches += 'headless-pimc-compact.patch' }
if ($PublicPile -or $ThroughputV2) { $patches += 'headless-public-pile.patch' }
if ($ThroughputV2) {
    $patches += 'headless-throughput-v2-core.patch'
    if ($pimc) {
        $patches += 'headless-pimc-exact.patch', 'headless-pimc-shared-bag.patch'
        $manifest['pimc_exact_restore'] = 1
    } else {
        $patches += 'headless-throughput-v2-listeners.patch'
    }
    $patches += 'headless-first-combat-decision.patch'
    $manifest['throughput_v2'] = 1
}
if ($ThroughputV3) {
    $patches += 'headless-throughput-v3.patch', 'headless-preview-queries.patch'
    if ($pimc) {
        $patches += 'headless-pimc-save-copy.patch'
        $manifest['pimc_save_copy'] = 1
    } else {
        $patches += 'headless-throughput-v3-training.patch'
    }
    $manifest['throughput_v3'] = 1
}
if ($TurnWake) {
    $patches += 'headless-fairy-wait.patch', 'headless-turn-wake.patch'
    $manifest['turn_wake'] = 1
}
if ($RestoreMapOdds) {
    $patches += 'headless-pimc-map-odds.patch'
    $manifest['pimc_map_odds'] = 1
}
if ($ReuseListenerBuffers) {
    $patches += 'headless-action-listeners.patch'
    $manifest['action_listener_buffers'] = 1
}
if ($ThroughputV4) {
    $patches += 'headless-card-fields.patch', 'headless-combat-end-wake.patch', 'headless-settled-combat.patch'
    $manifest['throughput_v4'] = 1
    $manifest['settled_combat'] = 1
}
if ($ThroughputV5) {
    $patches += 'headless-live-queries.patch'
    $manifest['throughput_v5'] = 1
}
if ($ReusePublicCards) {
    $patches += 'headless-public-card-cache.patch'
    if ($pimc) {
        $patches += 'headless-pimc-card-cache.patch'
        $manifest['pimc_public_cards'] = 1
    } else {
        $patches += 'headless-training-card-cache.patch'
        $manifest['training_public_cards'] = 1
    }
}
if ($FirstTurnSetup) {
    $patches += 'headless-first-turn-setup.patch'
    $manifest['first_turn_setup'] = 1
}
if ($SettleMapEntry) {
    $patches += 'headless-settle-map-entry.patch'
    $manifest['settled_map_entry'] = 1
}
if ($SegmentPaths) {
    $patches += 'headless-segment-paths.patch'
    $manifest['segment_paths'] = 1
}
if ($SeedTrial) {
    $patches += 'headless-training-trial.patch'
    $manifest['seeded_trial'] = 1
}
if ($DirectPileLookup) {
    $patches += 'headless-direct-pile-lookup.patch'
    $manifest['direct_pile_lookup'] = 1
}
if ($SkipMockProgress) {
    $patches += 'headless-mock-progress.patch'
    $manifest['skip_mock_progress'] = 1
}
if ($ReusePublicRows) {
    $patches += 'headless-public-rows.patch'
    $patches += if ($pimc) { 'headless-pimc-history-row.patch' } else { 'headless-training-history-row.patch' }
    $manifest['reuse_public_rows'] = 1
}
if ($MeltedCounters) {
    $patches += 'headless-pimc-melted-counters.patch'
    $manifest['melted_turn_counters'] = 1
}
if ($DirectHooks) {
    $patches += 'headless-direct-hooks.patch'
    $manifest['direct_hooks'] = 1
}
if ($CombatQueries) {
    $patches += 'headless-combat-queries.patch'
    $manifest['combat_queries'] = 1
}
if ($InlineSave) {
    $patches += if ($pimc) { 'headless-pimc-inline-save.patch' } else { 'headless-training-inline-save.patch' }
    $manifest['inline_save'] = 1
}
if ($TurnSnapshot) {
    $patches += 'headless-pimc-turn-snapshot.patch'
    $manifest['pimc_turn_snapshot'] = 1
    $manifest['pimc_snapshot_min_prefix'] = 10
}
if ($PublicRowWire) {
    $patches += 'headless-public-row-wire.patch'
    $manifest['public_row_wire'] = 1
}
if ($Schema14Combat) {
    $patches += 'headless-schema14-combat.patch'
    $manifest['schema14_combat'] = 1
}
foreach ($patch in $patches) {
    git -C $repo apply "--directory=$relative" "$PSScriptRoot/$patch"
    if ($LASTEXITCODE) { throw "Could not apply $patch" }
}
$tools = Join-Path $repo 'artifacts/tools/dotnet'
$assets = "$runtime/client/artifacts"
New-Item -ItemType Directory -Force "$assets/upstreams/sts2-cli", "$assets/tools" | Out-Null
New-Item -ItemType Junction -Path "$assets/upstreams/sts2-cli/lib" -Target "$runtime/lib" | Out-Null
New-Item -ItemType Junction -Path "$assets/tools/dotnet" -Target $tools | Out-Null
$buildOptions = @()
if ($Schema14Combat) {
    $buildOptions = @('-p:IncludeSourceRevisionInInformationalVersion=false', "-p:PathMap=$runtime=/_/schema14-combat")
}
& "$tools/dotnet.exe" build "$runtime/src/Sts2Headless/Sts2Headless.csproj" -c Release -m:1 -p:UseSharedCompilation=false --disable-build-servers -p:NuGetAudit=false @buildOptions
if ($LASTEXITCODE) { throw 'Could not build the Release host' }
foreach ($key in @($manifest.files.Keys)) {
    $manifest.files[$key] = (Get-FileHash -LiteralPath "$runtime/$key").Hash.ToLowerInvariant()
}
if ($pimc) {
    Copy-Item -LiteralPath "$base/schema12_actor.dll" -Destination "$runtime/schema12_actor.dll"
    Copy-Item -LiteralPath $Schema13Actor -Destination "$runtime/schema13_actor.dll"
    $manifest['pimc_prefix'] = 1
    if ($CompactRestore) { $manifest['pimc_compact'] = 1 }
}
[IO.File]::WriteAllText("$runtime/runtime.json", ($manifest | ConvertTo-Json -Depth 4).Replace("`r`n", "`n") + "`n")
