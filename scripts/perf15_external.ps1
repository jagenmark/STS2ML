# Observe competing Python CPU use without opening command lines or touching training state.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z][a-zA-Z0-9_]*$')][string]$Name,
    [int[]]$IgnoreProcessId = @()
)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '../artifacts/s15-phase2b-qual'
$folder = Join-Path $root $Name
$pidPath = Join-Path $folder 'supervisor.pid'
$trace = Join-Path $folder 'external.jsonl'
$deadline = [DateTime]::UtcNow.AddMinutes(12)
while (-not (Test-Path -LiteralPath $pidPath)) {
    if ([DateTime]::UtcNow -gt $deadline) { throw 'Private run did not start' }
    Start-Sleep -Seconds 1
}
if (Test-Path -LiteralPath $trace) { throw 'Trace already exists' }
$owner = Get-Process -Id ([int](Get-Content -LiteralPath $pidPath -Raw))
if ($owner.ProcessName -ne 'python') { throw 'Invalid private learner PID' }
$excluded = @($owner.Id, $owner.Parent.Id) + $IgnoreProcessId
while (!$owner.HasExited) {
    $other = @(Get-Process -Name python -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -notin $excluded -and $_.Parent.Id -ne $owner.Id } |
        ForEach-Object { if ($null -ne $_.CPU) { @{ pid = $_.Id; cpu = $_.CPU } } })
    [ordered]@{
        clock = [Diagnostics.Stopwatch]::GetTimestamp() / [Diagnostics.Stopwatch]::Frequency
        processes = $other
    } | ConvertTo-Json -Depth 3 -Compress | Add-Content -LiteralPath $trace -Encoding utf8
    if ($owner.WaitForExit(5000)) { break }
}
