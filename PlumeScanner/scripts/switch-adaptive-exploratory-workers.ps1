param(
    [Parameter(Mandatory=$true)][string]$Output,
    [switch]$ResumeOnly
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$run = [IO.Path]::GetFullPath($Output, $root)
$allowed = [IO.Path]::GetFullPath('outputs/adaptive-vs-fixed-exploratory', $root)
if (!$run.StartsWith($allowed + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose an existing independent exploratory run directory.'
}
$branch = git -C $root branch --show-current
if ($branch -ne 'shulun/adaptive-vs-fixed') { throw 'Unexpected worktree branch.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONUTF8 = '1'
$python = (Resolve-Path (Join-Path $root '.venv/Scripts/python.exe')).Path
$old = @(0,1) | ForEach-Object { Get-Content -Raw -LiteralPath (Join-Path $run "shard-$_-status.json") | ConvertFrom-Json }
if (!$ResumeOnly) {
    # Allow the current fast display records to finish, then release the old workers.
    # A record counts only after its atomically published case JSON exists.
    $showcase = @('P0','P3') | ForEach-Object { Join-Path $run "cases/$_--r025--medium--continuous--seed-0.json" }
    $waitUntil = [DateTime]::UtcNow.AddMinutes(12)
    while ([DateTime]::UtcNow -lt $waitUntil -and @($showcase | Where-Object { !(Test-Path -LiteralPath $_) }).Count) {
        if (@($old | Where-Object { Get-Process -Id $_.pid -ErrorAction SilentlyContinue }).Count -eq 0) { break }
        Start-Sleep -Seconds 3
    }
    $instances = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
    foreach ($row in $old) {
        $target = $instances | Where-Object {
            $_.ProcessId -eq $row.pid -and $_.CommandLine.Contains('scripts/run-adaptive-vs-fixed-exploratory.py') -and
            $_.CommandLine.Contains($run) -and $_.CommandLine.Contains("--shard $($row.command[5]) --deadline ")
        }
        # The exact shard argument also guards against a stale receipt or reused PID.
        if (!$target -and (Get-Process -Id $row.pid -ErrorAction SilentlyContinue)) {
            throw "Legacy PID $($row.pid) does not match its exploratory command."
        }
        if ($target) {
            Stop-Process -Id $target.ProcessId
            Wait-Process -Id $target.ProcessId -Timeout 15 -ErrorAction SilentlyContinue
        }
    }
}
foreach ($row in $old) {
    if (Get-Process -Id $row.pid -ErrorAction SilentlyContinue) { throw "Legacy worker $($row.pid) is still active." }
}
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmssfffZ')
Push-Location -LiteralPath $root
try {
    & $python -B scripts/run-adaptive-exploratory-elastic.py --output $run --prepare
    if ($LASTEXITCODE -ne 0) { throw 'Could not verify the elastic run inputs and existing results.' }
} finally {
    Pop-Location
}
$slots = if (Test-Path -LiteralPath (Join-Path $run 'elastic-memory-fallback.json')) { @(0,1) } else { @(0,1,2,3) }
foreach ($slot in $slots) {
    $statusFile = Join-Path $run "elastic-worker-$slot-status.json"
    if (Test-Path -LiteralPath $statusFile) {
        $previous = Get-Content -Raw -LiteralPath $statusFile | ConvertFrom-Json
        if ($previous.state -eq 'running' -and (Get-Process -Id $previous.pid -ErrorAction SilentlyContinue)) { continue }
    }
    $name = Join-Path $run "elastic-process-$slot-$stamp"
    $startArgs = @('-B','-u','scripts/run-adaptive-exploratory-elastic.py','--output',('"{0}"' -f $run),'--worker',$slot)
    $startParameters = @{
        FilePath=$python; ArgumentList=$startArgs; WorkingDirectory=$root; WindowStyle='Hidden'
        RedirectStandardOutput="$name.stdout.log"; RedirectStandardError="$name.stderr.log"; PassThru=$true
    }
    $worker = Start-Process @startParameters
    $worker.PriorityClass = [Diagnostics.ProcessPriorityClass]::BelowNormal
    [ordered]@{parent_pid=$worker.Id; slot=$slot; priority=$worker.PriorityClass.ToString(); args=$startArgs} |
        ConvertTo-Json -Compress | Tee-Object -FilePath "$name.json"
}
