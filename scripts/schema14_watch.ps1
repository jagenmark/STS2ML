# Windows local watchdog for the explicitly authorized Schema 14 run.
[CmdletBinding(DefaultParameterSetName='Attach')]
param(
    [Parameter(Mandatory, ParameterSetName='Attach')][ValidatePattern('^\d{8}-\d{6}$')][string]$Tag,
    [Parameter(Mandatory, ParameterSetName='Resume')][switch]$Resume,
    [Parameter(ParameterSetName='Resume')][Parameter(ParameterSetName='Attach')]
    [Alias("HalfSpeed")][switch]$Desktop,
    [Parameter(ParameterSetName='Resume')][Parameter(ParameterSetName='Attach')]
    [switch]$GpuInference,
    [Parameter(Mandatory, ParameterSetName='Test')][switch]$SelfTest
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$base = 'artifacts/public-ppo-schema14-v114-main'
$trainer = 'experiments/silent_online/public_ppo/schema14_main.py'
$state = "$base/watch-state.json"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'

function Get-TrainingModeArguments([bool]$useDesktop, [bool]$useGpu) {
    if ($useGpu -and !$useDesktop) { throw 'GPU actor inference requires -Desktop' }
    if ($useGpu) { return ' --desktop --gpu-inference' }
    if ($useDesktop) { return ' --desktop' }
    return ''
}
$modeArguments = Get-TrainingModeArguments $Desktop $GpuInference

function Get-RecoveryAction([bool]$running, [bool]$paused, [int]$seconds, [string]$failure, [int]$attempts) {
    if ($paused) { return 'pause' }
    if ($running) {
        if ($seconds -ge 300) { return 'stalled' }
        return 'healthy'
    }
    if ($failure -match 'headroom|ownership changed|Reservation changed|out of memory|disk full|No space left|MemoryError') { return 'safety' }
    if ($attempts -gt 0 -or ($failure -and $failure -notmatch '^(BrokenPipeError|ConnectionResetError|EOFError|TimeoutError):')) { return 'fault' }
    return 'retry'
}
function Get-LastFailure([string[]]$lines) {
    foreach ($line in $lines) { if ($line.Trim()) { $last = $line.Trim() } }
    return [string]$last
}
if ($SelfTest) {
    if ((Get-LastFailure @('Traceback','ValueError: unknown','', '  ')) -ne 'ValueError: unknown') { throw 'Lost failure before blank line' }
    foreach ($case in @(
        @($true,$false,299,'',0,'healthy'), @($true,$false,300,'',0,'stalled'),
        @($false,$true,0,'',0,'pause'), @($false,$false,0,'MemoryError: x',0,'safety'),
        @($false,$false,0,'ValueError: Unknown frozen public feature',0,'fault'),
        @($false,$false,0,'BrokenPipeError: network',0,'retry'),
        @($false,$false,0,'',1,'fault'), @($false,$false,0,'',0,'retry'))) {
        $inputs = $case[0..4]
        if ((Get-RecoveryAction @inputs) -ne $case[5]) { throw 'Incorrect recovery decision' }
    }
    if ((Get-TrainingModeArguments $false $false) -ne '' -or
        (Get-TrainingModeArguments $true $false) -ne ' --desktop' -or
        (Get-TrainingModeArguments $true $true) -ne ' --desktop --gpu-inference') {
        throw 'Incorrect training mode'
    }
    $rejected = $false
    try { Get-TrainingModeArguments $false $true } catch { $rejected = $true }
    if (!$rejected) { throw 'Unexpected full-speed GPU actor' }
    '8 recovery decisions and 4 training modes passed'
    exit
}
$python = (Resolve-Path .venv/rocm/Scripts/python.exe).Path
function Write-WatchState([string]$status) {
    $mode = if ($Desktop) { 'desktop' } else { 'full' }
    $backend = if ($GpuInference) { 'gpu' } else { 'native' }
    $record = @{mode=$mode; actor_backend=$backend; status=$status; watcher=$PID; tag=$script:Tag; time=[DateTime]::UtcNow.ToString('o'); retries=$script:attempts}
    $record | ConvertTo-Json -Compress | Set-Content -LiteralPath "$state.tmp" -Encoding utf8
    [IO.File]::Move((Join-Path $PWD "$state.tmp"),(Join-Path $PWD $state),$true)
}
function Send-Incident([string]$reason) {
    Write-WatchState $reason
    $secret = Get-Content -LiteralPath "$base/watch-hook.dpapi" | ConvertTo-SecureString
    $uri = [Net.NetworkCredential]::new('', $secret).Password
    if ($uri -notmatch '^https://relay\.t3\.codes/') {throw 'Unexpected relay'}
    while (!(Test-Path "$base/STOP")) {
        try {
            $body = @{event='s14-incident'; reason=$reason; tag=$script:Tag} | ConvertTo-Json -Compress
            $response = Invoke-WebRequest -Method Post -Uri $uri -Body $body -ContentType 'application/json' -MaximumRedirection 0 -TimeoutSec 15
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 300) {
                "Delivered $reason at $([DateTime]::UtcNow.ToString('o'))"
                return
            }
        } catch { 'Delivery failed, retrying in 60 seconds' }
        Start-Sleep -Seconds 60
    }
}
function Start-VerifiedResume {
    if ((Test-Path "$base/STOP") -or (Test-Path 'artifacts/s14-cpu.lock')) {throw 'Paused or locked'}
    $conflicts = Get-CimInstance Win32_Process | Where-Object {
        $_.Name -in 'dotnet.exe','Sts2Headless.exe' -or
        ($_.Name -like 'python*' -and $_.CommandLine -match 'schema14_(main|speed|pilot|device)|ppo_(long|timed|actor|learner)')
    }
    if ($conflicts) { throw 'Competing process' }
    & $python -B -c "import sys; sys.path.insert(0,'experiments/silent_online/public_ppo'); from schema14_main import guard,stopped; stopped(); print(guard())"
    if ($LASTEXITCODE -ne 0) { throw 'Guard failure' }
    $latest = Get-Content "$base/train/latest.json" -Raw | ConvertFrom-Json
    if ($latest.version -lt 1 -or !(Test-Path "$base/train/v$($latest.version).pt")) { throw 'Missing checkpoint' }
    $script:Tag = Get-Date -Format yyyyMMdd-HHmmss
    $launchArgs = "-B -u $trainer --out $base --resume"
    $launchArgs += $modeArguments
    Start-Process -FilePath $python -ArgumentList $launchArgs -WorkingDirectory $PWD.Path -WindowStyle Hidden -RedirectStandardOutput "artifacts/s14-main-$script:Tag.log" -RedirectStandardError "artifacts/s14-main-$script:Tag.err"
    $script:started = [DateTime]::UtcNow
}
$lock = [IO.File]::Open((Join-Path $PWD "$base/watch.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $attempts = 0
    $started = [DateTime]::UtcNow
    if ($Resume) { Start-VerifiedResume }
    while ($true) {
        if (Test-Path "$base/STOP") { Write-WatchState 'pause'; break }
        $log = Get-Item -LiteralPath "artifacts/s14-main-$Tag.log"
        $runPid = [int](Get-Content "$base/supervisor.pid" -Raw)
        $proc = Get-Process -Id $runPid -ErrorAction SilentlyContinue
        $running = $proc -and $proc.ProcessName -like 'python*' -and (Test-Path 'artifacts/s14-cpu.lock')
        $age = ([DateTime]::UtcNow - $log.LastWriteTimeUtc).TotalSeconds
        if (!$running -and ([DateTime]::UtcNow - $started).TotalSeconds -lt 45) {
            Write-WatchState 'starting'
            Start-Sleep -Seconds 5
            continue
        }
        $failure = ''
        if (!$running) { $failure = Get-LastFailure (Get-Content -LiteralPath "artifacts/s14-main-$Tag.err" -Tail 64) }
        $action = Get-RecoveryAction $running (Test-Path "$base/STOP") $age $failure $attempts
        if ($action -eq 'healthy') {
            Write-WatchState 'healthy'
            Start-Sleep -Seconds 20
        } elseif ($action -eq 'pause') {
            Write-WatchState 'pause'
            break
        } elseif ($action -eq 'retry') {
            $attempts++
            Write-WatchState 'retry'
            Start-Sleep -Seconds 10
            Start-VerifiedResume
        } else {
            Send-Incident $action
            break
        }
    }
} catch {
    if (Test-Path "$base/STOP") { Write-WatchState 'pause' }
    else { Send-Incident 'watch-failure' }
} finally { $lock.Dispose() }
