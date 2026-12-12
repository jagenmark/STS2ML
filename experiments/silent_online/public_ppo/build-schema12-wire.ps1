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
$src = Join-Path $work '_schema12_wire_v4.c'
New-Item -ItemType Directory -Force $Destination | Out-Null
$dest = Join-Path $Destination "_schema12_wire_v4$suffix"
$generated = Join-Path $work '_schema12_wire_v4.pyx'
py -3.14 "$PSScriptRoot/_schema12_build.py" $generated
if ($LASTEXITCODE) { throw 'Failed to prepare the actor codec' }
py -3.14 -m cython -3 $generated -o $src
if ($LASTEXITCODE) { throw 'Requires Cython in the actor interpreter' }
& "$Toolchain/bin/gcc.exe" -O3 -fno-strict-aliasing -shared -static -s "-I$python/Include" -o "$work/_schema12_wire_v4$suffix" $src "$python/libs/python314.lib"
if ($LASTEXITCODE) { throw 'Failed to build the Schema 12 wire encoder' }
Copy-Item -LiteralPath "$work/_schema12_wire_v4$suffix" -Destination $dest

# Compile the same role-only projection as the Python fallback, with Cython
# signatures for the hottest per-card loops. Pin the module to its source.
$roles = Join-Path $work '_root_roles_v3.py'
Copy-Item -LiteralPath "$PSScriptRoot/root_roles.py" -Destination $roles
Copy-Item -LiteralPath "$PSScriptRoot/_root_roles_v3.pxd" -Destination $work
$hash = (Get-FileHash -LiteralPath $roles -Algorithm SHA256).Hash.ToLowerInvariant()
Add-Content -LiteralPath $roles -Encoding Ascii -Value "`nSOURCE_SHA256 = '$hash'"
py -3.14 -m cython -3 $roles -o "$work/_root_roles_v3.c"
if ($LASTEXITCODE) { throw 'Failed to compile the role projection' }
& "$Toolchain/bin/gcc.exe" -O3 -fno-strict-aliasing -shared -static -s "-I$python/Include" -o "$work/_root_roles_v3$suffix" "$work/_root_roles_v3.c" "$python/libs/python314.lib"
if ($LASTEXITCODE) { throw 'Failed to build the role projection' }
Copy-Item -LiteralPath "$work/_root_roles_v3$suffix" -Destination $Destination

# Optional serializer for ResponseWire's canonical SHA-256 input.
py -3.14 -m cython -3 "$PSScriptRoot/_response_canonical_v1.pyx" -o "$work/_response_canonical_v1.c"
if ($LASTEXITCODE) { throw 'Failed to compile the response writer' }
& "$Toolchain/bin/gcc.exe" -O3 -fno-strict-aliasing -shared -static -s "-I$python/Include" -o "$work/_response_canonical_v1$suffix" "$work/_response_canonical_v1.c" "$python/libs/python314.lib"
if ($LASTEXITCODE) { throw 'Failed to build the response writer' }
Copy-Item -LiteralPath "$work/_response_canonical_v1$suffix" -Destination $Destination
