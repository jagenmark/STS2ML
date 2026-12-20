# Windows local watchdog for the explicitly authorized Schema 14 run.
[CmdletBinding(DefaultParameterSetName='Attach')]
param(
    [Parameter(Mandatory, ParameterSetName='Attach')][ValidatePattern('^\d{8}-\d{6}$')][string]$Tag,
    [Parameter(Mandatory, ParameterSetName='Resume')][switch]$Resume,
    [Parameter(ParameterSetName='Resume')][ValidatePattern('^\d{8}-\d{6}$')][string]$RecoverTag,
    [Parameter(ParameterSetName='Resume')][Parameter(ParameterSetName='Attach')]
    [Alias("HalfSpeed")][switch]$Desktop,
    [Parameter(ParameterSetName='Resume')][switch]$WaitForMemory,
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

function Test-MemoryTrip([string]$line) {
    if ($line -notmatch "^RuntimeError: Pilot headroom: \{'ram': (\d+(?:\.\d+)?), 'commit': (\d+(?:\.\d+)?), 'disk': (\d+(?:\.\d+)?)\}$") { return $false }
    return [double]$Matches[3] -ge 15 -and ([double]$Matches[1] -lt 4 -or [double]$Matches[2] -lt 7.5)
}
function Get-RecoveryLimits([bool]$desktopMode) {
    if ($desktopMode) { return @{ram=10.5;commit=20.5;disk=15} }
    return @{ram=15;commit=26;disk=15}
}
function Get-MemoryProgress($free, [int]$count, [bool]$desktopMode) {
    $required = Get-RecoveryLimits $desktopMode
    foreach ($name in 'ram','commit','disk') {
        $value = $free.$name
        if ($value -isnot [ValueType] -or $value -is [bool] -or ![double]::IsFinite($value) -or $value -lt 0) {
            throw 'Invalid memory measurement'
        }
    }
    if ($free.disk -lt $required.disk) { throw 'Disk safety hold' }
    $blocked = @()
    if ($free.ram -lt $required.ram) { $blocked += 'ram' }
    if ($free.commit -lt $required.commit) { $blocked += 'commit' }
    $stable = if ($blocked.Count) { 0 } else { $count + 1 }
    return @{phase='sampling';free_gib=$free;required_gib=$required;blocked=$blocked;
             stable=$stable;needed=4;interval_seconds=20}
}
function Get-Progress([string]$path) {
    $tail = Get-Content -LiteralPath $path -Tail 32
    $versions = @($tail | ForEach-Object { if ($_ -match '^update (\d+) ') { [int]$Matches[1] } })
    if (!$versions.Count) { return 0 }
    return $versions[-1]
}
function Test-Recovered($version,$origin,$failedAt) {
    return $version -ge ($origin + 3) -and $version -gt $failedAt
}
function Test-PlannedRecycle($line,$ownerId,$published,$failure) {
    return (!$failure -and $published -gt 0 -and $published % 64 -eq 0 -and
            $line -ceq "recycle $published $ownerId")
}
function Write-MemorySample($trainerProcess,$path) {
    # Diagnostics must never prevent recovery when a process exits during sampling.
    try {
        $all = Get-Process
        $workers = @($all | Where-Object { $_.Name -eq 'python' -and $_.Parent.Id -eq $trainerProcess.Id })
        $hosts = @(Get-Process dotnet -ErrorAction SilentlyContinue | Where-Object { $workers.Count -and $_.Parent.Id -in $workers.Id })
        $row = @{utc=[DateTime]::UtcNow.ToString('o'); tag=$script:Tag; version=(Get-Progress $path)
            pid=$trainerProcess.Id; learner=$trainerProcess.PrivateMemorySize64
            system_process_private=($all | Measure-Object PrivateMemorySize64 -Sum).Sum
            workers=$workers.Count; actors=($workers | Measure-Object PrivateMemorySize64 -Sum).Sum
            hosts=$hosts.Count; engines=($hosts | Measure-Object PrivateMemorySize64 -Sum).Sum}
        $row | ConvertTo-Json -Compress | Add-Content -LiteralPath "$base/watch-memory.jsonl" -Encoding utf8
    } catch { Write-Warning 'Skipped memory sample' }
}

function Get-RecoveryAction([bool]$running, [bool]$paused, [int]$seconds, [string]$failure, [int]$attempts) {
    if ($paused) { return 'pause' }
    if ($running) {
        if ($seconds -ge 300) { return 'stalled' }
        return 'healthy'
    }
    if (Test-MemoryTrip $failure) {
        if ($attempts -ge 2) { return 'memory-backoff' }
        return 'memory-wait'
    }
    if ($failure -match 'headroom|ownership changed|Reservation changed|out of memory|disk full|No space left|MemoryError') { return 'safety' }
    if ($attempts -ge 2 -or ($failure -and $failure -notmatch '^(BrokenPipeError|ConnectionResetError|EOFError|TimeoutError):')) { return 'fault' }
    return 'retry'
}
function Wait-HealthyOwner($trainerProcess, [int]$ownerId) {
    # This is only a wake-up. Never infer a clean rotation from an exit signal.
    # Use the Process already checked by the healthy poll, without a PID lookup.
    if ($trainerProcess.Id -ne $ownerId) { throw 'Healthy owner changed before wait' }
    $notice = @{owner=$ownerId; started=$trainerProcess.StartTime; exited=$false}
    $timer = [Diagnostics.Stopwatch]::StartNew()
    try {
        $notice.exited = $trainerProcess.HasExited -or $trainerProcess.WaitForExit(20000)
    } catch {
        # If exit cannot be confirmed, preserve the normal polling interval.
        if ($trainerProcess.HasExited) { $notice.exited = $true }
        else {
            $remaining = 20000 - $timer.ElapsedMilliseconds
            if ($remaining -gt 0) { Start-Sleep -Milliseconds $remaining }
        }
    } finally { $trainerProcess.Dispose() }
    return $notice
}
function Get-SupervisorAction($trainerProcess, [int]$ownerId, [bool]$locked, [bool]$paused,
        [int]$seconds, [string]$failure, [int]$attempts, [int]$published, [string]$lastLine, $retiring,
        $lastHealthy=$null) {
    if ($paused) { return 'pause' }
    if ($lastHealthy) {
        if ($ownerId -ne $lastHealthy.owner) { return 'safety' }
        if ($trainerProcess -and ($lastHealthy.exited -or
                ($lastHealthy.started -and $trainerProcess.StartTime -and
                 $lastHealthy.started -ne $trainerProcess.StartTime))) { return 'safety' }
    }
    if ($retiring -and ($locked -or $ownerId -ne $retiring.owner)) { return 'safety' }
    $isPython = $trainerProcess -and $trainerProcess.ProcessName -like 'python*'
    $running = $isPython -and $locked
    if (!$running -and !$failure) {
        # main closes its exclusive lock before Python finishes tearing down ROCm.
        # A released lock alone does not mean the recorded owner has exited.
        if ($retiring -and $published -ne $retiring.version) { return 'safety' }
        if (Test-PlannedRecycle $lastLine $ownerId $published $failure) {
            if ($locked -or ($trainerProcess -and !$isPython)) { return 'safety' }
            if (!$trainerProcess) { return 'recycle' }
            if ($seconds -ge 300) { return 'stalled' }
            return 'retiring'
        }
        # A conflicting recycle marker cannot fall through to a generic retry.
        if ($retiring -or $lastLine -match '^recycle(?:\s|$)') { return 'safety' }
    }
    return Get-RecoveryAction $running $paused $seconds $failure $attempts
}
function Get-LastFailure([string[]]$lines) {
    foreach ($line in $lines) { if ($line.Trim()) { $last = $line.Trim() } }
    return [string]$last
}
function Test-LiveCardFailure([string]$failure) {
    # Only a candidate. The Python check requires the complete engine trace.
    return $failure -cmatch '^lane=\d+ trajectory=\d+ step=\d+ mode=(practice|full) action=play_card index=\d+$'
}
function Test-NotesHost($process) {
    $hostDll = Join-Path $PWD 'artifacts/notes-lab/bundle/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
    return ($process.Name -eq 'dotnet.exe' -and $process.CommandLine -and
        $process.CommandLine.TrimEnd('"').EndsWith((' ' + $hostDll), [StringComparison]::OrdinalIgnoreCase))
}

function Test-SingleAttemptHold([int]$checkpoint, [string]$decision) {
    # Four interrupted segments. No further retries until publication advances.
    return ($checkpoint -eq 31488 -and $decision -in 'retry','memory-wait','memory-backoff','fault')
}
if ($SelfTest) {
    foreach ($decision in 'retry','memory-wait','memory-backoff','fault') {
        if (!(Test-SingleAttemptHold 31488 $decision) -or (Test-SingleAttemptHold 31552 $decision)) {
            throw 'Single attempt boundary'
        }
    }
    foreach ($decision in 'pause','healthy','retiring','recycle') {
        if (Test-SingleAttemptHold 31488 $decision) { throw 'Unexpected single attempt hold' }
    }
    $testLab = @{Name='dotnet.exe';CommandLine=('dotnet ' + (Join-Path $PWD 'artifacts/notes-lab/bundle/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'))}
    if (!(Test-NotesHost $testLab) -or (Test-NotesHost @{Name='dotnet.exe';CommandLine='dotnet other.dll'})) { throw 'Notes host classification' }
    if ((Get-LastFailure @('Traceback','ValueError: unknown','', '  ')) -ne 'ValueError: unknown') { throw 'Lost failure before blank line' }
    $cardFailure = 'lane=4 trajectory=922541 step=27 mode=practice action=play_card index=6'
    if (!(Test-LiveCardFailure $cardFailure) -or (Test-LiveCardFailure ($cardFailure.Replace('play_card','end_turn'))) -or
        (Get-RecoveryAction $false $false 0 $cardFailure 0) -ne 'fault') { throw 'Engine recovery routing' }
    foreach ($case in @(
        @($true,$false,299,'',0,'healthy'), @($true,$false,300,'',0,'stalled'),
        @($false,$true,0,'',0,'pause'), @($false,$false,0,'MemoryError: x',0,'safety'),
        @($false,$false,0,'ValueError: Unknown frozen public feature',0,'fault'),
        @($false,$false,0,'BrokenPipeError: network',0,'retry'),
        @($false,$false,0,'',1,'retry'), @($false,$false,0,'',2,'fault'), @($false,$false,0,'',0,'retry'))) {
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
    $trip = "RuntimeError: Pilot headroom: {'ram': 4.510677337646484, 'commit': 7.482440948486328, 'disk': 23.742881774902344}"
    if ((Get-RecoveryAction 0 0 0 $trip 0) -ne 'memory-wait' -or
        (Get-RecoveryAction 0 0 0 $trip 1) -ne 'memory-wait' -or
        (Get-RecoveryAction 0 0 0 $trip 2) -ne 'memory-backoff' -or
        (Get-RecoveryAction 0 1 0 $trip 0) -ne 'pause' -or
        (Get-RecoveryAction 0 0 0 ($trip.Replace('23.74','14.74')) 0) -ne 'safety' -or
        !(Test-MemoryTrip "RuntimeError: Pilot headroom: {'ram': 3.96, 'commit': 10, 'disk': 20}") -or
        (Test-MemoryTrip 'RuntimeError: Pilot headroom: bad')) { throw 'Incorrect memory classification' }
    $sample = @{ram=15;commit=26;disk=16}
    $progress = Get-MemoryProgress $sample 3 0
    if ($progress.stable -ne 4 -or $progress.blocked.Count -or $progress.needed -ne 4) { throw 'Stable window' }
    $desk = @{ram=10.5;commit=20.5;disk=15}
    $both = Get-MemoryProgress $desk 3 0
    if ((Get-MemoryProgress $desk 3 1).stable -ne 4 -or $both.stable -ne 0 -or
        ($both.blocked -join ',') -ne 'ram,commit') { throw 'Desktop threshold' }
    $desk.ram=10.49
    $progress = Get-MemoryProgress $desk 3 1
    if ($progress.stable -ne 0 -or ($progress.blocked -join ',') -ne 'ram') { throw 'Desktop RAM reset' }
    $desk.ram=11
    $desk.commit=20.49
    $progress = Get-MemoryProgress $desk 3 1
    if ($progress.stable -ne 0 -or ($progress.blocked -join ',') -ne 'commit') { throw 'Desktop commit reset' }
    $sample.commit=25
    if ((Get-MemoryProgress $sample 3 0).stable -ne 0 -or (Get-MemoryProgress $sample 3 1).stable -ne 4) { throw 'Pressure reset' }
    $sample.disk=14.99
    $rejected=$false
    try { Get-MemoryProgress $sample 3 1 } catch { $rejected = $_.Exception.Message -eq 'Disk safety hold' }
    if (!$rejected) { throw 'Missing disk safety hold' }
    $rejected=$false
    try { Get-MemoryProgress @{ram=16;disk=16} 3 0 } catch { $rejected = $_.Exception.Message -eq 'Invalid memory measurement' }
    if (!$rejected) { throw 'Missing commit counter accepted' }
    if ((Test-Recovered 11 9 10) -or (Test-Recovered 14 9 14) -or !(Test-Recovered 15 9 14)) { throw 'Progress check' }
    if (!(Test-PlannedRecycle 'recycle 5376 100' 100 5376 '') -or
        (Test-PlannedRecycle 'recycle 5376 100' 101 5376 '') -or
        (Test-PlannedRecycle 'recycle 5376 100' 100 5312 '') -or
        (Test-PlannedRecycle 'recycle 5376 100' 100 5376 'MemoryError')) { throw 'Invalid recycle decision' }
    # Replay the v12672 ordering without opening a lock, starting a process or
    # touching the run directory. The old decision for the middle poll was retry.
    $probe = @{trainerProcess=@{ProcessName='python'}; ownerId=12208; locked=$true;
        paused=$false; seconds=1; failure=''; attempts=0; published=12672;
        lastLine='recycle 12672 12208'; retiring=$null}
    if ((Get-SupervisorAction @probe) -ne 'healthy') { throw 'Live owner still holds the lock' }
    $probe.locked = $false
    if ((Get-SupervisorAction @probe) -ne 'retiring') { throw 'Unlocked live owner charged a retry' }
    $probe.retiring = @{owner=12208; version=12672}
    foreach ($case in @(
        @('retiring',@{seconds=299;attempts=2}), @('stalled',@{seconds=300}),
        @('pause',@{paused=$true;seconds=300}), @('pause',@{paused=$true;trainerProcess=$null}),
        @('safety',@{ownerId=12209}), @('safety',@{published=12736}),
        @('safety',@{lastLine='recycle 12672 9'}), @('safety',@{locked=$true}),
        @('safety',@{trainerProcess=@{ProcessName='unrelated'}}),
        @('fault',@{failure='ValueError: unexpected stream'}),
        @('memory-wait',@{failure=$trip}), @('memory-backoff',@{failure=$trip;attempts=2}),
        @('retry',@{failure='TimeoutError: pipe'}), @('fault',@{failure='TimeoutError: pipe';attempts=2}),
        @('safety',@{failure='MemoryError: x'}), @('recycle',@{trainerProcess=$null;attempts=2}),
        @('retry',@{lastLine='saved 12672';retiring=$null;trainerProcess=$null}),
        @('fault',@{lastLine='saved 12672';retiring=$null;attempts=2}),
        @('recycle',@{retiring=$null;trainerProcess=$null}))) {
        $check = $probe.Clone()
        foreach ($key in $case[1].Keys) { $check[$key] = $case[1][$key] }
        $actual = Get-SupervisorAction @check
        if ($actual -ne $case[0]) { throw "Expected $($case[0]) after recycle, got $actual" }
    }
    # Keep these tests free of real sleepers, processes, locks and launches.
    $wrongOwner = $false
    try { Wait-HealthyOwner @{Id=12209} 12208 }
    catch { $wrongOwner = $_.Exception.Message -eq 'Healthy owner changed before wait' }
    if (!$wrongOwner) { throw 'Waited for a different process' }
    foreach ($case in 'timeout','during','before','race') {
        $fake = [pscustomobject]@{Id=12208;ProcessName='python';StartTime=101;Disposed=$false;
            HasExited=($case -eq 'before');During=$case;WaitMs=0}
        $fake | Add-Member ScriptMethod WaitForExit {
            param($ms)
            $this.WaitMs = $ms
            if ($this.During -eq 'race') { $this.HasExited = $true; throw 'Just exited' }
            return $this.During -eq 'during'
        }
        $fake | Add-Member ScriptMethod Dispose { $this.Disposed = $true }
        $notice = Wait-HealthyOwner $fake 12208
        $expectedMs = if ($case -eq 'before') { 0 } else { 20000 }
        if ($notice.owner -ne 12208 -or $notice.started -ne 101 -or !$fake.Disposed -or
            $notice.exited -ne ($case -ne 'timeout') -or $fake.WaitMs -ne $expectedMs) {
            throw "Incorrect healthy wait for $case"
        }
        $check = $probe.Clone()
        $check.retiring = $null
        $check.lastHealthy = $notice
        $check.trainerProcess = $null
        if ((Get-SupervisorAction @check) -ne 'recycle') { throw 'Lost verified marker on recheck' }
        $check.trainerProcess = @{ProcessName='python'; StartTime=101}
        $check.locked = $true
        $expected = if ($case -eq 'timeout') { 'healthy' } else { 'safety' }
        if ((Get-SupervisorAction @check) -ne $expected) { throw 'Incorrect owner on recheck' }
        $check.trainerProcess.StartTime = 102
        if ((Get-SupervisorAction @check) -ne 'safety') { throw 'Reused process ID' }
    }
    foreach ($case in @(
        @('pause',@{paused=$true;ownerId=9999}), @('safety',@{ownerId=9999}),
        @('safety',@{locked=$true}), @('safety',@{lastLine='recycle 12672 9'}),
        @('safety',@{published=12736}), @('fault',@{failure='ValueError: late error'}),
        @('memory-wait',@{failure=$trip}), @('memory-backoff',@{failure=$trip;attempts=2}),
        @('retry',@{lastLine='saved 12672'}), @('retry',@{failure='TimeoutError: pipe'}),
        @('fault',@{failure='TimeoutError: pipe';attempts=2}))) {
        $check = $probe.Clone()
        $check.trainerProcess = $check.retiring = $null
        $check.lastHealthy = $notice
        foreach ($key in $case[1].Keys) { $check[$key] = $case[1][$key] }
        if ((Get-SupervisorAction @check) -ne $case[0]) { throw "Incorrect wake-up action, expected $($case[0])" }
    }
    'Recovery decisions, memory gates, owner wait and exit, recycle, progress and training modes passed'
    exit
}
$python = (Resolve-Path .venv/rocm/Scripts/python.exe).Path
function Write-WatchState([string]$status, $memoryWait=$null) {
    $mode = if ($Desktop) { 'desktop' } else { 'full' }
    $backend = if ($GpuInference) { 'gpu' } else { 'native' }
    $record = @{mode=$mode; actor_backend=$backend; status=$status; watcher=$PID; tag=$script:Tag; time=[DateTime]::UtcNow.ToString('o'); retries=$script:attempts}
    $record.failed_at = $script:failedAt
    $record.verified = $script:verified
    if ($null -ne $memoryWait) { $record.memory_wait = $memoryWait }
    $record | ConvertTo-Json -Depth 4 -Compress | Set-Content -LiteralPath "$state.tmp" -Encoding utf8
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
function Wait-MemoryMargin {
    $stable = 0
    Write-WatchState 'memory-wait' @{phase='checking';required_gib=(Get-RecoveryLimits $Desktop)}
    while ($stable -lt 4) {
        if (Test-Path "$base/STOP") { throw 'Paused' }
        $sample = & $python -B -S -c "import ctypes,json,shutil; m=(ctypes.c_ulonglong*8)(); m[0]=64; assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); print(json.dumps(dict(ram=m[2]/2**30,commit=m[4]/2**30,disk=shutil.disk_usage('.').free/2**30)))"
        if ($LASTEXITCODE -ne 0 -or !$sample) { throw 'Memory measurement failed' }
        $progress = Get-MemoryProgress ($sample | ConvertFrom-Json) $stable $Desktop
        $stable = $progress.stable
        Write-WatchState 'memory-wait' $progress
        if ($stable -lt $progress.needed) { Start-Sleep -Seconds $progress.interval_seconds }
    }
}
function Start-EngineRecovery([string]$failedTag) {
    $ownerId = [int](Get-Content "$base/supervisor.pid" -Raw)
    if (Get-Process -Id $ownerId -ErrorAction SilentlyContinue) { return $false }
    $boundary = & $python -B -S scripts/schema14_engine_retry.py $failedTag
    if ($LASTEXITCODE -ne 0 -or !$boundary) { return $false }
    $script:Tag = $failedTag
    $script:failedAt = Get-Progress "artifacts/s14-main-$failedTag.log"
    $script:attempts++
    Wait-MemoryMargin
    Start-VerifiedResume -expectedVersion ([int]$boundary) | Out-Host
    return $true
}
function Start-VerifiedResume([switch]$AfterRotation, [int]$expectedOwner, [int]$expectedVersion) {
    if ((Test-Path "$base/STOP") -or (Test-Path 'artifacts/s14-cpu.lock')) {throw 'Paused or locked'}
    $notesUntil = [DateTime]::UtcNow.AddSeconds(160)
    $until = [DateTime]::UtcNow.AddSeconds(60)
    while ($true) {
        if ((Test-Path "$base/STOP") -or (Test-Path 'artifacts/s14-cpu.lock')) {throw 'Paused or locked'}
        $conflicts = Get-CimInstance Win32_Process | Where-Object {
            $_.Name -in 'dotnet.exe','Sts2Headless.exe' -or
            ($_.Name -like 'python*' -and $_.CommandLine -match 'schema14_(main|speed|pilot|device)|ppo_(long|timed|actor|learner)')
        }
        if (!$conflicts) { break }
        foreach ($other in $conflicts) {
            Write-Warning "Resume blocked by $($other.Name) pid=$($other.ProcessId) parent=$($other.ParentProcessId)"
        }
        # Notes closes its isolated simulator after 120 seconds of inactivity.
        # Wait for actual exit. Never start across a competing job.
        if (@($conflicts).Count -eq 1 -and (Test-NotesHost @($conflicts)[0]) -and [DateTime]::UtcNow -lt $notesUntil) {
            Start-Sleep -Seconds 3
            continue
        }
        if (!$AfterRotation -or [DateTime]::UtcNow -ge $until) { throw 'Competing process' }
        Start-Sleep -Seconds 5
    }
    & $python -B -c "import sys; sys.path.insert(0,'experiments/silent_online/public_ppo'); from schema14_main import guard,stopped; stopped(); print(guard())"
    if ($LASTEXITCODE -ne 0) { throw 'Guard failure' }
    $latest = Get-Content "$base/train/latest.json" -Raw | ConvertFrom-Json
    if ($latest.version -lt 1 -or !(Test-Path "$base/train/v$($latest.version).pt")) { throw 'Missing checkpoint' }
    if ($expectedVersion -and $latest.version -ne $expectedVersion) { throw 'Recovery checkpoint changed' }
    if ($AfterRotation) {
        # The conflict wait can outlive the original observation. Check the same
        # owner, publication, terminal marker and error tail again before launch.
        $lastLine = Get-Content -LiteralPath "artifacts/s14-main-$Tag.log" -Tail 1
        $failure = Get-LastFailure (Get-Content -LiteralPath "artifacts/s14-main-$Tag.err" -Tail 64)
        if ($latest.version -ne $expectedVersion -or
            [int](Get-Content "$base/supervisor.pid" -Raw) -ne $expectedOwner -or
            (Get-Process -Id $expectedOwner -ErrorAction SilentlyContinue) -or
            !(Test-PlannedRecycle $lastLine $expectedOwner $expectedVersion $failure)) {
            throw 'Rotation changed during launch checks'
        }
    }
    if ((Test-Path "$base/STOP") -or (Test-Path 'artifacts/s14-cpu.lock')) {throw 'Paused or locked'}
    $script:origin = [int]$latest.version
    $script:Tag = Get-Date -Format yyyyMMdd-HHmmss
    $launchArgs = "-B -u $trainer --out $base --resume --supervised-recycle"
    $launchArgs += $modeArguments
    Start-Process -FilePath $python -ArgumentList $launchArgs -WorkingDirectory $PWD.Path -WindowStyle Hidden -RedirectStandardOutput "artifacts/s14-main-$script:Tag.log" -RedirectStandardError "artifacts/s14-main-$script:Tag.err"
    $script:started = [DateTime]::UtcNow
}
$lock = [IO.File]::Open((Join-Path $PWD "$base/watch.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $attempts = 0
    $failedAt = 0
    $verified = 0
    $retiring = $null
    $lastHealthy = $null
    $started = [DateTime]::UtcNow
    if ($RecoverTag) {
        # A webhook may inherit a fault from an older, already exited watcher.
        $prior = Get-Content $state -Raw | ConvertFrom-Json
        if ($prior.status -ne 'fault' -or $prior.tag -ne $RecoverTag -or
            ($prior.mode -eq 'desktop') -ne [bool]$Desktop -or
            ($prior.actor_backend -eq 'gpu') -ne [bool]$GpuInference -or
            (Get-Process -Id $prior.watcher -ErrorAction SilentlyContinue)) {
            Write-Warning 'Stale or incompatible incident'
            exit 1
        }
        if (!(Start-EngineRecovery $RecoverTag)) { Write-Warning 'Engine recovery denied'; exit 1 }
    } else {
        if ($WaitForMemory) { Wait-MemoryMargin }
        if ($Resume) { Start-VerifiedResume }
    }
    while ($true) {
        if (Test-Path "$base/STOP") { Write-WatchState 'pause'; break }
        $log = Get-Item -LiteralPath "artifacts/s14-main-$Tag.log"
        $runPid = [int](Get-Content "$base/supervisor.pid" -Raw)
        $proc = Get-Process -Id $runPid -ErrorAction SilentlyContinue
        $cpuLocked = Test-Path 'artifacts/s14-cpu.lock'
        $running = $proc -and $proc.ProcessName -like 'python*' -and $cpuLocked
        $age = ([DateTime]::UtcNow - $log.LastWriteTimeUtc).TotalSeconds
        if (!$running -and ([DateTime]::UtcNow - $started).TotalSeconds -lt 45) {
            Write-WatchState 'starting'
            Start-Sleep -Seconds 5
            continue
        }
        $failure = ''
        if (!$running) { $failure = Get-LastFailure (Get-Content -LiteralPath "artifacts/s14-main-$Tag.err" -Tail 64) }
        $published = 0
        $lastLine = ''
        if (!$running -and !$failure) {
            $published = [int](Get-Content "$base/train/latest.json" -Raw | ConvertFrom-Json).version
            $lastLine = Get-Content -LiteralPath $log.FullName -Tail 1
        }
        if ($retiring) { $age = [Math]::Max($age, $retiring.timer.Elapsed.TotalSeconds) }
        $action = Get-SupervisorAction $proc $runPid $cpuLocked (Test-Path "$base/STOP") $age $failure $attempts $published $lastLine $retiring $lastHealthy
        $lastHealthy = $null
        if ($action -eq 'retiring') {
            if (!$retiring) {
                $retiring = @{owner=$runPid; version=$published; timer=[Diagnostics.Stopwatch]::StartNew()}
            }
            Write-WatchState 'recycling'
            Start-Sleep -Seconds 1
            continue
        }
        $retiring = $null
        if ($action -eq 'recycle') {
            Write-WatchState 'recycling'
            Start-VerifiedResume -AfterRotation -expectedOwner $runPid -expectedVersion $published
            continue
        }
        if ($action -eq 'healthy') {
            Write-MemorySample $proc $log.FullName
            if ($attempts) {
                $progress = Get-Progress $log.FullName
                if (Test-Recovered $progress $origin $failedAt) {
                    $verified = $progress
                    if ([int](Get-Content "$base/train/latest.json" -Raw | ConvertFrom-Json).version -gt $failedAt) {
                        $attempts = 0
                        $failedAt = 0
                    }
                }
            }
            Write-WatchState 'healthy'
            $lastHealthy = Wait-HealthyOwner $proc $runPid
            continue
        } elseif ($action -eq 'pause') {
            Write-WatchState 'pause'
            break
        } elseif (Test-SingleAttemptHold ([int](Get-Content "$base/train/latest.json" -Raw | ConvertFrom-Json).version) $action) {
            Send-Incident 'fault'
            break
        } elseif ($action -in 'retry','memory-wait','memory-backoff') {
            $failedAt = [Math]::Max($failedAt,(Get-Progress $log.FullName))
            $verified = 0
            if ($action -eq 'memory-backoff') {
                # Repeated confirmed memory trips only. Preserve the retry cap
                # for all other failures, and never retry during a manual stop.
                Write-WatchState 'memory-wait' @{phase='backoff';required_gib=(Get-RecoveryLimits $Desktop);
                    resume_checks_utc=[DateTime]::UtcNow.AddMinutes(5).ToString('o')}
                for ($tick = 0; $tick -lt 30; $tick++) {
                    if (Test-Path "$base/STOP") { throw 'Paused' }
                    Start-Sleep -Seconds 10
                }
            }
            if ($action -in 'memory-wait','memory-backoff') { Wait-MemoryMargin }
            $attempts++
            Write-WatchState 'retry'
            Start-Sleep -Seconds 10
            Start-VerifiedResume
        } else {
            if ($action -eq 'fault' -and !$cpuLocked -and (Test-LiveCardFailure $failure)) {
                # The training lock can disappear before Python finishes teardown.
                if ($proc -and $proc.ProcessName -like 'python*' -and $age -lt 300) {
                    Start-Sleep -Seconds 1
                    continue
                }
                if (!$proc -and (Start-EngineRecovery $Tag)) { continue }
            }
            Send-Incident $action
            break
        }
    }
} catch {
    Write-Warning "Watcher failure at line $($_.InvocationInfo.ScriptLineNumber) $($_.Exception.GetType().Name)"
    if (Test-Path "$base/STOP") { Write-WatchState 'pause' }
    else { Send-Incident 'watch-failure' }
} finally { $lock.Dispose() }
