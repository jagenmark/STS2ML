$ErrorActionPreference = 'Stop'
$out = $PSScriptRoot
$repo = (Resolve-Path "$out/../..").Path
$source = "$repo/experiments/silent_online/public_ppo"
$runtime114 = (Resolve-Path "$out/../public-ppo-schema10-speed-host/runtime-fast").Path
$runtime111 = (Resolve-Path "$repo/artifacts/upstreams/sts2-cli").Path
$rocm = "$repo/.venv/rocm/Scripts/python.exe"
$cpu = "$repo/.venv/cpu/Scripts/python.exe"
$py = (Get-Command py).Source
$dotnet = "$repo/artifacts/tools/dotnet/dotnet.exe"
$env:PUBLIC_MODEL_SCHEMA = '10'
$env:PUBLIC_PATCH_RUNTIME = $runtime114
$env:PYTHONUTF8 = '1'
$results = [ordered]@{}

function Test-Suite($name, $exe, [string[]]$arguments) {
    & $exe @arguments *> "$out/$name.log"
    $results[$name] = $LASTEXITCODE
    Write-Output "$name $LASTEXITCODE"
}

Push-Location $repo
try {
    Test-Suite schema10-tests $rocm @("$source/verify_schema10.py", '-v')
    Test-Suite pipeline-tests $py @('-3.14', '-m', 'unittest', 'discover', '-s', $source, '-p', 'test_*.py', '-v')
    Test-Suite host-tests $py @('-3.14', '-m', 'pytest', '-q', "$source/patch-v0114", '--basetemp', "$out/host-test-data-py314")
    Test-Suite repo-tests $cpu @('-m', 'pytest', '-q')
    Test-Suite live-engine-v114 $py @('-3.14', "$source/verify_schema10.py", '--live', "$out/live-engine-v114.json")
    Remove-Item Env:PUBLIC_PATCH_RUNTIME
    Test-Suite live-engine-v111 $py @('-3.14', "$source/verify_schema10.py", '--live', "$out/live-engine-v111.json")

    foreach ($case in @(@('v114', $runtime114), @('v111', $runtime111))) {
        $patch, $runtime = $case
        $testRoot = "$out/native-data-$patch"
        $testLib = "$testRoot/artifacts/upstreams/sts2-cli/lib"
        if (!(Test-Path -LiteralPath $testLib)) {
            New-Item -ItemType Directory -Force (Split-Path $testLib) | Out-Null
            New-Item -ItemType Junction -Path $testLib -Target "$runtime/lib" | Out-Null
        }
        foreach ($group in @('native', 'native-events')) {
            $binary = "$runtime/src/Sts2Headless/bin/Probe-$patch-$group/net9.0/Probe.dll"
            Test-Suite "$group-$patch" $dotnet @($binary, $testRoot)
        }
    }

    $results | ConvertTo-Json | Set-Content -Encoding utf8 "$out/test-status.json"
    if ($results.Values | Where-Object { $_ -ne 0 }) {
        throw 'One or more test suites failed'
    }
}
finally {
    Pop-Location
}
