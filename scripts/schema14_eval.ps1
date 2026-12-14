# One idle CPU worker, with the resource guards in schema14_eval.py.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$run = 'artifacts/public-ppo-schema14-v114-main'
if ((Test-Path "$run/STOP") -or !(Test-Path 'artifacts/s14-cpu.lock')) {exit 0}
$log = "$run/paired-evaluation.log"
[DateTime]::UtcNow.ToString('o') | Add-Content -LiteralPath $log
& .venv/cpu/Scripts/python.exe -B -u experiments/silent_online/public_ppo/schema14_eval.py --pairs 192 *>> $log
exit $LASTEXITCODE
