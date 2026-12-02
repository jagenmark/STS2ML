$ErrorActionPreference = 'Stop'
$out = $PSScriptRoot
$repo = (Resolve-Path "$out/../..").Path
$source = "$repo/experiments/silent_online/public_ppo"
$runtime114 = (Resolve-Path "$out/runtime-v114-fixed").Path
$runtime111 = (Resolve-Path "$repo/artifacts/upstreams/sts2-cli").Path
$rocm = "$repo/.venv/rocm/Scripts/python.exe"
$cpu = "$repo/.venv/cpu/Scripts/python.exe"
$py = (Get-Command py).Source
$env:PUBLIC_MODEL_SCHEMA = '10'
$env:PUBLIC_PATCH_RUNTIME = $runtime114
$env:PUBLIC_SCHEMA10_INFERENCE = 'native'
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
    Test-Suite host-tests $py @('-3.14', '-m', 'pytest', '-q', "$source/patch-v0114", '--basetemp', "$out/host-test-data-final")
    Test-Suite repo-tests $cpu @('-m', 'pytest', '-q')
    Test-Suite live-engine-v114 $py @('-3.14', "$source/verify_schema10.py", '--live', "$out/live-engine-v114.json")
    Test-Suite native-build-v114 $py @('-3.14', "$out/run_native.py", "$runtime114/client", $runtime114, 'Curriculum', 'v114')
    Remove-Item Env:PUBLIC_PATCH_RUNTIME
    Test-Suite live-engine-v111 $py @('-3.14', "$source/verify_schema10.py", '--live', "$out/live-engine-v111.json")
    $dotnet = "$repo/artifacts/tools/dotnet/dotnet.exe"
    foreach ($group in @('native', 'native-events')) {
        Test-Suite "$group-v111" $dotnet @("$runtime111/src/Sts2Headless/bin/Probe-v111-$group/net9.0/Probe.dll",
                                        "$out/../public-ppo-schema10-speed-gpu/native-data-v111")
    }
    $env:PUBLIC_PATCH_RUNTIME = $runtime114
    $env:PYTHONPATH = $source
    Test-Suite numeric-parity $rocm @("$out/parity.py", 'numeric')
    Test-Suite replay-parity $py @('-3.14', "$out/parity.py", 'all-cpu')
    $results | ConvertTo-Json | Set-Content -Encoding utf8 "$out/test-status.json"
    if ($results.Values | Where-Object { $_ -ne 0 }) {
        throw 'One or more test suites failed'
    }
}
finally {
    Pop-Location
}
