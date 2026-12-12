# Build the optional, lossless actor-to-learner transport for Windows x64.
param([string]$Toolchain = 'C:/rtools45/x86_64-w64-mingw32.static.posix')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$dest = Join-Path $root 'artifacts/public-ppo-schema13-wire-deps'
New-Item -ItemType Directory -Force $dest | Out-Null
& "$Toolchain/bin/gcc.exe" -Wall -Wextra -O3 -fno-strict-aliasing -mavx512f -mpopcnt -shared -static -s `
    "$PSScriptRoot/schema13_sparse.c" -o "$dest/schema13_sparse2.dll"
if ($LASTEXITCODE) { throw 'Failed to build the Schema 13 board transport' }
