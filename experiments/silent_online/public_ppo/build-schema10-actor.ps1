param(
    [string]$Toolchain = 'C:/rtools45/x86_64-w64-mingw32.static.posix',
    [string]$Output = (Join-Path $PSScriptRoot 'schema10_actor.dll'),
    [string]$BuildDirectory = (Join-Path $PSScriptRoot '../../../artifacts/tools/schema10-actor-openblas')
)
$ErrorActionPreference = 'Stop'
$directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDirectory)
$null = New-Item -ItemType Directory -Force -Path $directory
$version = '0.3.29'
$archive = Join-Path $directory "OpenBLAS-$version.tar.gz"
$source = Join-Path $directory "OpenBLAS-$version"
$build = Join-Path $directory 'blas-build'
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

$gcc = Join-Path $Toolchain 'bin/gcc.exe'
$cmake = Join-Path $Toolchain 'bin/cmake.exe'
& $cmake -S $source -B $build -G Ninja "-DCMAKE_C_COMPILER=$gcc" "-DCMAKE_ASM_COMPILER=$gcc" `
    -DCMAKE_BUILD_TYPE=Release -DTARGET=ZEN -DNUM_THREADS=1 -DUSE_THREAD=OFF -DUSE_OPENMP=OFF `
    -DUSE_LOCKING=ON -DBUFFERSIZE=19 -DONLY_CBLAS=ON -DBUILD_WITHOUT_LAPACK=ON `
    -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF -DBUILD_SINGLE=ON -DFIXED_LIBNAME=ON
if ($LASTEXITCODE) { throw 'OpenBLAS configuration failed' }
& $cmake --build $build --parallel 8
if ($LASTEXITCODE) { throw 'OpenBLAS build failed' }

$openblas = Join-Path $build 'lib/libopenblas.a'
# MinGW otherwise derives the preferred PE image base from the output path.
& $gcc -std=c17 -O3 -march=x86-64-v3 -fno-math-errno -Wall -Wextra -Werror -s `
    -I (Join-Path $Toolchain 'include') -shared -static '-Wl,--no-insert-timestamp,--image-base,0x1d69a0000' `
    -o $Output (Join-Path $PSScriptRoot 'schema10_actor.c') $openblas
if ($LASTEXITCODE) { throw 'Schema 10 actor DLL build failed' }
