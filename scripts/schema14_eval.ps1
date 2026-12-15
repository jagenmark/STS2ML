# One idle CPU worker, with the resource guards in schema14_eval.py.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$run = 'artifacts/public-ppo-schema14-v114-main'
if (Test-Path "$run/STOP") {exit 0}
$log = "$run/paired-evaluation.log"
[DateTime]::UtcNow.ToString('o') | Add-Content -LiteralPath $log
$keyFile = "$run/paired-evals/resume.dpapi"
[void][IO.Directory]::CreateDirectory("$run/paired-evals")
if (!(Test-Path -LiteralPath $keyFile)) {
    $secret = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
    ConvertTo-SecureString $secret -AsPlainText -Force | ConvertFrom-SecureString | Set-Content -LiteralPath $keyFile
}
$secure = Get-Content -LiteralPath $keyFile | ConvertTo-SecureString
$env:S14_EVAL_KEY = [Net.NetworkCredential]::new('', $secure).Password
$deadline = [DateTime]::UtcNow.AddMinutes(45)
while ([DateTime]::UtcNow -lt $deadline) {
    if (Test-Path "$run/STOP") { exit 75 }
    if (!(Test-Path 'artifacts/s14-cpu.lock')) {
        "Waiting for training lock $([DateTime]::UtcNow.ToString('o'))" | Add-Content -LiteralPath $log
        Start-Sleep -Seconds 15
        continue
    }
    $request = "$run/paired-evals/backfill.request"
    if (Test-Path -LiteralPath $request) {
        $version = [int](Get-Content -LiteralPath $request)
        & .venv/cpu/Scripts/python.exe -B -u experiments/silent_online/public_ppo/schema14_eval.py --backfill $version *>> $log
        $code = $LASTEXITCODE
        if ($code -eq 75) {
            if ([DateTime]::UtcNow -ge $deadline) { exit 75 }
            Start-Sleep -Seconds 120
            continue
        }
        # A bad archive must never disable the recurring paired evaluator.
        $suffix = if ($code -eq 0) { 'done' } else { 'failed' }
        $receipt = "$request.$version.$suffix"
        if (Test-Path -LiteralPath $receipt) { $receipt += "." + [Guid]::NewGuid().ToString("N") }
        Move-Item -LiteralPath $request -Destination $receipt
    }
    & .venv/cpu/Scripts/python.exe -B -u experiments/silent_online/public_ppo/schema14_eval.py --pairs 192 *>> $log
    $code = $LASTEXITCODE
    if ($code -ne 75 -or [DateTime]::UtcNow -ge $deadline) { exit $code }
    Start-Sleep -Seconds 120
}
exit 75
