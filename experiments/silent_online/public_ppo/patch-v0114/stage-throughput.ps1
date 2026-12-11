# Build in a new directory. No files in the running hosts are replaced.
param(
    [Parameter(Mandatory)][ValidateSet('Training','Pimc')][string]$Mode,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]+$')][string]$Name,
    [switch]$CompactRestore,
    [switch]$PublicPile
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../../../..").Path
$pimc = $Mode -eq 'Pimc'
if ($CompactRestore -and !$pimc) { throw 'CompactRestore requires the PIMC host' }
if ($PublicPile -and $pimc) { throw 'PublicPile was verified on the training host only' }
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
if ($PublicPile) { $patches += 'headless-public-pile.patch' }
foreach ($patch in $patches) {
    git -C $repo apply "--directory=$relative" "$PSScriptRoot/$patch"
    if ($LASTEXITCODE) { throw "Could not apply $patch" }
}
$tools = Join-Path $repo 'artifacts/tools/dotnet'
$assets = "$runtime/client/artifacts"
New-Item -ItemType Directory -Force "$assets/upstreams/sts2-cli", "$assets/tools" | Out-Null
New-Item -ItemType Junction -Path "$assets/upstreams/sts2-cli/lib" -Target "$runtime/lib" | Out-Null
New-Item -ItemType Junction -Path "$assets/tools/dotnet" -Target $tools | Out-Null
& "$tools/dotnet.exe" build "$runtime/src/Sts2Headless/Sts2Headless.csproj" -c Release -m:1 -p:UseSharedCompilation=false --disable-build-servers -p:NuGetAudit=false
if ($LASTEXITCODE) { throw 'Could not build the Release host' }
foreach ($key in @($manifest.files.Keys)) {
    $manifest.files[$key] = (Get-FileHash -LiteralPath "$runtime/$key").Hash.ToLowerInvariant()
}
if ($pimc) {
    Copy-Item -LiteralPath "$base/schema12_actor.dll" -Destination "$runtime/schema12_actor.dll"
    Copy-Item -LiteralPath "$repo/artifacts/public-ppo-schema13-fp32/schema13_tokens.dll" -Destination "$runtime/schema13_actor.dll"
    $manifest['pimc_prefix'] = 1
    if ($CompactRestore) { $manifest['pimc_compact'] = 1 }
}
[IO.File]::WriteAllText("$runtime/runtime.json", ($manifest | ConvertTo-Json -Depth 4).Replace("`r`n", "`n") + "`n")
