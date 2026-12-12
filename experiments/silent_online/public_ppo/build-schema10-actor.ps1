param(
    [string]$Toolchain = 'C:/rtools45/x86_64-w64-mingw32.static.posix',
    [string]$Output,
    [string]$BuildDirectory = (Join-Path $PSScriptRoot '../../../artifacts/tools/schema10-actor-openblas'),
    [ValidateSet(10,11,12,13)][int]$Schema = 10,
    [ValidateSet('ZEN','SKYLAKEX','COOPERLAKE')][string]$Target = 'ZEN',
    [int]$Jobs = 8,
    [switch]$Prepack,
    [switch]$TokenPanels,
    [switch]$ReuseBoards,
    [switch]$SharePanels,
    [switch]$CheckTailExp,
    [switch]$ReuseOpenBLAS
)
$ErrorActionPreference = 'Stop'
if ($ReuseBoards -and !$TokenPanels) { throw 'ReuseBoards requires -TokenPanels' }
if ($CheckTailExp -and !$TokenPanels) { throw 'CheckTailExp requires -TokenPanels' }
if ($SharePanels -and !$TokenPanels) { throw 'SharePanels requires -TokenPanels' }
if ($TokenPanels -and ($Schema -ne 13 -or !$Prepack -or $Target -ne 'SKYLAKEX' -or !$Output)) {
    throw 'TokenPanels requires -Schema 13 -Prepack -Target SKYLAKEX and an explicit -Output'
}
if (!$Output) {
    if ($Schema -ge 12) {
        $Output = Join-Path $PSScriptRoot "../../../artifacts/public-ppo-schema${Schema}-fp32/schema${Schema}_actor.dll"
        $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Output)
    } else {
        $Output = Join-Path $PSScriptRoot "schema${Schema}_actor.dll"
    }
}
$directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDirectory)
$null = New-Item -ItemType Directory -Force -Path $directory
$version = '0.3.29'
$archive = Join-Path $directory "OpenBLAS-$version.tar.gz"
$source = Join-Path $directory "OpenBLAS-$version"
$build = Join-Path $directory $(if ($Target -eq 'ZEN') { 'blas-build' } else { "blas-build-$Target" })
$openblas = Join-Path $build 'lib/libopenblas.a'
$gcc = Join-Path $Toolchain 'bin/gcc.exe'
if (!$ReuseOpenBLAS) {
    $sha256 = '38240EEE1B29E2BDE47EBB5D61160207DC68668A54CAC62C076BB5032013B1EB'
    if (!(Test-Path -LiteralPath $archive)) {
        Invoke-WebRequest "https://codeload.github.com/OpenMathLib/OpenBLAS/tar.gz/refs/tags/v$version" -OutFile $archive
    }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne $sha256) {
        throw "Unexpected OpenBLAS archive SHA-256 ($archive)"
    }
    if (!(Test-Path -LiteralPath $source)) {
        tar.exe -xf $archive -C $directory
        if ($LASTEXITCODE) { throw 'OpenBLAS extraction failed' }
    }

    $cmake = Join-Path $Toolchain 'bin/cmake.exe'
    & $cmake -S $source -B $build -G Ninja "-DCMAKE_C_COMPILER=$gcc" "-DCMAKE_ASM_COMPILER=$gcc" `
        -DCMAKE_BUILD_TYPE=Release "-DTARGET=$Target" -DNUM_THREADS=1 -DUSE_THREAD=OFF -DUSE_OPENMP=OFF `
        -DUSE_LOCKING=ON -DBUFFERSIZE=19 -DONLY_CBLAS=ON -DBUILD_WITHOUT_LAPACK=ON `
        -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF -DBUILD_SINGLE=ON -DFIXED_LIBNAME=ON
    if ($LASTEXITCODE) { throw 'OpenBLAS configuration failed' }
    & $cmake --build $build --parallel $Jobs
    if ($LASTEXITCODE) { throw 'OpenBLAS build failed' }
}
if (!(Test-Path -LiteralPath $openblas)) { throw "OpenBLAS static library missing: $openblas" }

# MinGW otherwise derives the preferred PE image base from the output path.
$base = switch ($Schema) {
    13 { '0x1d6ca0000' }
    12 { '0x1d6ba0000' }
    11 { '0x1d6aa0000' }
    10 { '0x1d69a0000' }
}
if ($Schema -ge 12 -and !$Prepack) { throw "Schema $Schema requires prepacked AVX-512 SGEMM" }
if ($Prepack -and ($Schema -lt 11 -or $Target -eq 'ZEN')) { throw 'Prepack requires an AVX-512 build of Schema 11 or later' }
$flags = @('-std=c17', '-O3', '-march=x86-64-v3', '-fno-math-errno', '-Wall', '-Wextra', '-Werror', '-s',
           '-I', (Join-Path $Toolchain 'include'), '-shared', '-static', "-Wl,--no-insert-timestamp,--image-base,$base")
if ($Prepack) { $flags += '-DPREPACK_SGEMM' }
if ($ReuseBoards) { $flags += '-DSCHEMA13_TOKEN_MEMO' }
if ($TokenPanels) { $flags += '-DSCHEMA13_TOKEN_PANELS' }
$libraries = @($openblas)
if ($SharePanels) {
    # The single-call BCryptHash declaration requires Windows 10 or later.
    $flags += @('-DSCHEMA13_SHARED_PANELS', '-D_WIN32_WINNT=0x0A00')
    $libraries += '-lbcrypt'
}
if ($CheckTailExp) {
    # Compile the same translation unit, flags and CRT in a private executable.
    $probe = Join-Path $directory ("check-tail-exp-" + [guid]::NewGuid().ToString('N') + ".exe")
    $testFlags = @($flags | Where-Object { $_ -ne '-shared' })
    try {
        & $gcc @testFlags -o $probe (Join-Path $PSScriptRoot 'check_schema13_exp.c') @libraries
        if ($LASTEXITCODE) { throw 'Scalar softmax check build failed' }
        & $probe
        if ($LASTEXITCODE) { throw 'Scalar softmax differs from expf' }
    } finally {
        if (Test-Path -LiteralPath $probe) { Remove-Item -LiteralPath $probe }
    }
}
& $gcc @flags -o $Output (Join-Path $PSScriptRoot "schema${Schema}_actor.c") @libraries
if ($LASTEXITCODE) { throw "Schema $Schema actor DLL build failed" }
