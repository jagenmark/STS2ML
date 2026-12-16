# One bounded, resumable CPU crossover, independent of the scheduled EMA series.
param([Parameter(Mandatory)][ValidateRange(1,2147483647)][int]$Version)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$run = 'artifacts/public-ppo-schema14-v114-main'
$pair = "$run/paired-evals"
$dest = "$run/hybrid-evals/v$Version"
[void][IO.Directory]::CreateDirectory($dest)
$log = "$dest/run.log"
$owner = [IO.File]::Open("$dest/runner.lock",[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::Write,[IO.FileShare]::None)
try {
    $deadline = [DateTime]::UtcNow.AddMinutes(75)
    "Queued v$Version $([DateTime]::UtcNow.ToString('o')) PID $PID" | Add-Content $log
    while ([DateTime]::UtcNow -lt $deadline) {
        if (Test-Path "$run/STOP") { exit 75 }
        if (Test-Path "$dest/finished.json") { exit 0 }
        if (!(Test-Path "$pair/v$Version-192.json") -or (Test-Path "$pair/cpu.lock") -or
            !(Test-Path 'artifacts/s14-cpu.lock') -or (Test-Path "$pair/backfill.request")) {
            Start-Sleep -Seconds 15
            continue
        }
        $next = (Get-ScheduledTaskInfo STS2ML-S14-PairedEMA).NextRunTime
        if ($next -lt (Get-Date).AddMinutes(35)) { throw 'Insufficient window before scheduled EMA' }
        $secure = Get-Content -LiteralPath "$pair/resume.dpapi" | ConvertTo-SecureString
        $env:S14_EVAL_KEY = [Net.NetworkCredential]::new('', $secure).Password
        try {
            & .venv/cpu/Scripts/python.exe -B -u experiments/silent_online/public_ppo/schema14_hybrid.py --version $Version *>> $log
            $code = $LASTEXITCODE
        } finally { Remove-Item Env:S14_EVAL_KEY -ErrorAction SilentlyContinue }
        "Exit $code $([DateTime]::UtcNow.ToString('o'))" | Add-Content $log
        if ($code -ne 75) { exit $code }
        Start-Sleep -Seconds 90
    }
    'Window expired, rerun with the same version to resume' | Add-Content $log
    exit 75
} finally {
    $owner.Dispose()
}
