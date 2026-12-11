param(
    [Parameter(Mandatory)][string]$Output,
    [string]$GameRoot = 'C:/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2',
    [switch]$Schema11
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
$runtime = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $runtime) { throw "Choose a new runtime directory: $runtime" }
$game = Join-Path $GameRoot 'data_sts2_windows_x86_64'
$release = Get-Content -LiteralPath (Join-Path $GameRoot 'release_info.json') -Raw | ConvertFrom-Json
if ($release.version -ne 'v0.114.0' -or $release.commit -ne 'a7b9a9c0' -or
    (Get-FileHash -LiteralPath (Join-Path $game 'sts2.dll')).Hash -ne 'ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d') {
    throw 'Expected the Windows v0.114.0 Steam assembly (a7b9a9c0)'
}
$dotnetRoot = Join-Path $repo 'artifacts/tools/dotnet'
$dotnet = Join-Path $dotnetRoot 'dotnet.exe'
$patcher = Join-Path $repo 'artifacts/tools/sts2-patcher/bin/Debug/net9.0/Patcher.dll'
$upstream = Join-Path $repo 'artifacts/upstreams/sts2-cli'
$revision = 'fec723a21741a1a33a4f54dc9b28c50df31d6e45'

git -c core.autocrlf=false clone --no-hardlinks --no-checkout $upstream $runtime
if ($LASTEXITCODE) { throw 'Could not clone local headless source' }
git -C $runtime -c core.autocrlf=false checkout --detach $revision
if ($LASTEXITCODE) { throw 'Pinned headless revision unavailable' }
$scripts = Join-Path $repo 'scripts'
foreach ($patch in @('headless-runtime-identity.patch', 'headless-public-observation.patch', 'headless-training.patch')) {
    git -C $runtime apply (Join-Path $scripts $patch)
    if ($LASTEXITCODE) { throw "Could not apply $patch" }
}
$hostSource = Join-Path $runtime 'src/Sts2Headless'
foreach ($file in Get-ChildItem (Join-Path $scripts 'headless') -Filter '*.cs') {
    $target = Join-Path $hostSource $file.Name
    [IO.File]::WriteAllText($target, [IO.File]::ReadAllText($file.FullName).Replace("`r`n", "`n"))
}
git -C $runtime apply (Join-Path $PSScriptRoot 'headless.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 headless changes' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-a10.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 A10 headless changes' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-lifetime.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 headless lifetime changes' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-upgrade-preview.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 upgrade preview cache' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-amalgamator.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 Amalgamator fix' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-speed.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 headless speed changes' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-late-acts.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 late-act fixes' }
git -C $runtime apply (Join-Path $PSScriptRoot 'headless-shop-entry.patch')
if ($LASTEXITCODE) { throw 'Could not apply the v0.114.0 shop entry fix' }
if ($Schema11) {
    git -C $runtime apply (Join-Path $PSScriptRoot 'headless-schema11.patch')
    if ($LASTEXITCODE) { throw 'Could not apply the Schema 11 observation changes' }
    git -C $runtime apply (Join-Path $PSScriptRoot 'headless-knowledge-demon.patch')
    if ($LASTEXITCODE) { throw 'Could not apply the Schema 11 combat selection fixes' }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Schema11Selection.cs') -Destination $hostSource
    git -C $runtime apply (Join-Path $PSScriptRoot 'headless-rule-parity.patch')
    if ($LASTEXITCODE) { throw 'Could not apply the Schema 11 rule parity fixes' }
    git -C $runtime apply (Join-Path $PSScriptRoot 'headless-rule-parity2.patch')
    if ($LASTEXITCODE) { throw 'Could not apply the Schema 11 Package 2 rule parity fixes' }
    git -C $runtime apply (Join-Path $PSScriptRoot 'headless-rule-parity3.patch')
    if ($LASTEXITCODE) { throw 'Could not apply the Schema 11 boss credit and card export fixes' }
    git -C $runtime apply (Join-Path $PSScriptRoot 'headless-mock-save-history.patch')
    if ($LASTEXITCODE) { throw 'Could not apply the fresh-run mock save history fix' }
}

$lib = Join-Path $runtime 'lib'
New-Item -ItemType Directory -Path $lib | Out-Null
foreach ($name in @('sts2.dll','SmartFormat.dll','SmartFormat.ZString.dll','Sentry.dll','Sentry.Godot.dll',
                     'Steamworks.NET.dll','MonoMod.Backports.dll','MonoMod.ILHelpers.dll','0Harmony.dll','System.IO.Hashing.dll')) {
    Copy-Item -LiteralPath (Join-Path $game $name) -Destination $lib
}
Copy-Item -LiteralPath "$lib/sts2.dll" -Destination "$lib/sts2.dll.original"
& $dotnet $patcher "$lib/sts2.dll"
if ($LASTEXITCODE) { throw 'Game assembly patching failed' }
$vocabulary = Get-Content (Join-Path $PSScriptRoot '../schema10_ids_v0114.json') -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath "$lib/sts2.dll").Hash -ne $vocabulary.game_sha256) {
    throw 'The patched assembly does not match the schema 10 catalog'
}
py -3.14 -B "$runtime/scripts/extract_localization.py" (Join-Path $GameRoot 'SlayTheSpire2.pck') --root $runtime
if ($LASTEXITCODE) { throw 'Game localization extraction failed' }
$configuration = if ($Schema11) { 'Release' } else { 'Curriculum' }
& $dotnet build "$hostSource/Sts2Headless.csproj" -c $configuration --nologo -v minimal
if ($LASTEXITCODE) { throw 'Headless build failed' }

$assets = Join-Path $runtime 'client/artifacts'
New-Item -ItemType Directory -Force "$assets/upstreams/sts2-cli", "$assets/tools" | Out-Null
New-Item -ItemType Junction -Path "$assets/upstreams/sts2-cli/lib" -Target $lib | Out-Null
New-Item -ItemType Junction -Path "$assets/tools/dotnet" -Target $dotnetRoot | Out-Null
$binary = Join-Path $hostSource "bin/$configuration/net9.0"
$files = [ordered]@{}
Get-ChildItem -File $lib, "$runtime/localization_eng", "$runtime/localization_zhs", $binary |
    Sort-Object FullName | ForEach-Object {
        $relative = [IO.Path]::GetRelativePath($runtime, $_.FullName).Replace('\', '/')
        $files[$relative] = (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()
    }
$manifest = [ordered]@{ patch=$release.version; commit=$release.commit; files=$files }
if ($Schema11) { $manifest['observation_schema'] = 11 }
$manifestJson = $manifest | ConvertTo-Json -Depth 4
[IO.File]::WriteAllText("$runtime/runtime.json", $manifestJson.Replace("`r`n", "`n") + "`n")
