# Compile the optional observation encoder for Windows CPython 3.14.
param(
    [string]$Toolchain = 'C:/rtools45/x86_64-w64-mingw32.static.posix',
    [string]$Destination = $PSScriptRoot
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$work = Join-Path $root 'artifacts/tools/schema12-wire'
New-Item -ItemType Directory -Force $work | Out-Null
$python = py -3.14 -c "import sys; print(sys.prefix)"
$suffix = py -3.14 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
if ($LASTEXITCODE -or $suffix -ne '.cp314-win_amd64.pyd') { throw 'Requires Windows CPython 3.14 x64' }
$src = Join-Path $work '_schema12_wire_v3.c'
New-Item -ItemType Directory -Force $Destination | Out-Null
$dest = Join-Path $Destination "_schema12_wire_v3$suffix"
py -3.14 -m cython -3 --module-name _schema12_wire_v3 "$PSScriptRoot/_schema12_wire.pyx" -o $src
if ($LASTEXITCODE) { throw 'Requires Cython in the actor interpreter' }
& "$Toolchain/bin/gcc.exe" -O3 -fno-strict-aliasing -shared -static -s "-I$python/Include" -o "$work/_schema12_wire_v3$suffix" $src "$python/libs/python314.lib"
if ($LASTEXITCODE) { throw 'Failed to build the Schema 12 wire encoder' }
Copy-Item -LiteralPath "$work/_schema12_wire_v3$suffix" -Destination $dest
