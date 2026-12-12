param(
    [Parameter(Mandatory)][string]$Output,
    [string]$Source = 'artifacts/public-ppo-schema13-v114-parity4-ram'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
$base = (Resolve-Path -LiteralPath $Source).Path
$runtime = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $runtime) { throw "Choose a new runtime directory: $runtime" }
$dest = [IO.Path]::GetRelativePath($repo, $runtime).Replace('\', '/')
if (-not $dest.StartsWith('artifacts/')) { throw 'Output must be a fresh directory under artifacts/' }
$manifest = Get-Content -Raw -LiteralPath "$base/runtime.json" | ConvertFrom-Json -AsHashtable
if ($manifest.patch -ne 'v0.114.0' -or $manifest.files['lib/sts2.dll'] -ne
    (Get-Content -Raw "$PSScriptRoot/../schema10_ids_v0114.json" | ConvertFrom-Json).game_sha256) {
    throw 'Expected the schema 13 v0.114.0 parity4 base'
}
# Copy only source and local assets. Never descend into the live client's junctions.
foreach ($dir in 'lib','localization_eng','localization_zhs','src/GodotStubs','src/Sts2Headless') {
    New-Item -ItemType Directory -Path "$runtime/$dir" | Out-Null
    Get-ChildItem -File "$base/$dir" | Where-Object {
        -not $dir.StartsWith('src/') -or $_.Extension -in '.cs','.csproj'
    } | Copy-Item -Destination "$runtime/$dir"
}
git -C $repo apply --no-index --directory=$dest "$PSScriptRoot/headless-potion-choices.patch"
if ($LASTEXITCODE) { throw 'Potion menu patch failed' }
Copy-Item -LiteralPath "$PSScriptRoot/PotionChoices.cs" -Destination "$runtime/src/Sts2Headless"
$dotnetRoot = Join-Path $repo 'artifacts/tools/dotnet'
& "$dotnetRoot/dotnet.exe" build "$runtime/src/Sts2Headless/Sts2Headless.csproj" -c Release --nologo -v minimal
if ($LASTEXITCODE) { throw 'Isolated build failed' }
$assets = "$runtime/client/artifacts"
New-Item -ItemType Directory -Path "$assets/upstreams/sts2-cli","$assets/tools" | Out-Null
New-Item -ItemType Junction -Path "$assets/upstreams/sts2-cli/lib" -Target "$runtime/lib" | Out-Null
New-Item -ItemType Junction -Path "$assets/tools/dotnet" -Target $dotnetRoot | Out-Null
$files = [ordered]@{}
Get-ChildItem -File "$runtime/lib","$runtime/localization_eng","$runtime/localization_zhs",
    "$runtime/src/Sts2Headless/bin/Release/net9.0" | Sort-Object FullName | ForEach-Object {
        $relative = [IO.Path]::GetRelativePath($runtime, $_.FullName).Replace('\', '/')
        $files[$relative] = (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()
        if ($relative -notlike 'src/*' -and $files[$relative] -ne $manifest.files[$relative]) {
            throw "Base runtime asset mismatch: $relative"
        }
    }
$manifest.files = $files
$manifest.potion_choices = 1
[IO.File]::WriteAllText("$runtime/runtime.json", ($manifest | ConvertTo-Json -Depth 4).Replace("`r`n", "`n") + "`n")
