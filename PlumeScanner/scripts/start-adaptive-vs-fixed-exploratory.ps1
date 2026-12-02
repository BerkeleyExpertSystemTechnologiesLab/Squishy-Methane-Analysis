param(
    [Parameter(Mandatory=$true)][string]$Output,
    [int[]]$Shards = @(0, 1)
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$outputRoot = [IO.Path]::GetFullPath($Output, $root)
$allowed = [IO.Path]::GetFullPath('outputs/adaptive-vs-fixed-exploratory', $root)
if (!$outputRoot.StartsWith($allowed + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a run directory beneath outputs/adaptive-vs-fixed-exploratory.'
}
if (!$Shards.Count -or ($Shards | Sort-Object -Unique).Count -ne $Shards.Count -or
    @($Shards | Where-Object { $_ -notin @(0, 1) }).Count) { throw 'Choose shard 0 and/or 1.' }
$branch = git -C $root branch --show-current
if ($branch -ne 'shulun/adaptive-vs-fixed') { throw 'Unexpected worktree branch.' }
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONUTF8 = '1'
$python = (Resolve-Path (Join-Path $root '.venv/Scripts/python.exe')).Path
$opts = Get-Content -Raw -LiteralPath (Join-Path $root 'configs/adaptive-vs-fixed-exploratory/experiment.json') | ConvertFrom-Json
$deadlineFile = Join-Path $outputRoot 'launch.json'
if (Test-Path -LiteralPath $deadlineFile) {
    $launch = Get-Content -Raw -LiteralPath $deadlineFile | ConvertFrom-Json -DateKind String
} else {
    $start = [DateTime]::UtcNow
    $launch = [ordered]@{
        start = $start.ToString('o')
        simulation_deadline = $start.AddHours([double]$opts.budget_hours.simulation).ToString('o')
        delivery_deadline = $start.AddHours([double]$opts.budget_hours.total).ToString('o')
    }
    $launch | ConvertTo-Json | Set-Content -LiteralPath $deadlineFile -Encoding utf8
}
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmssfffZ')
foreach ($shard in $Shards) {
    $stem = Join-Path $outputRoot "process-$shard-$stamp"
    $startArgs = @('-u', 'scripts/run-adaptive-vs-fixed-exploratory.py',
                   '--output', ('"{0}"' -f $outputRoot), '--shard', $shard,
                   '--deadline', $launch.simulation_deadline)
    $startParameters = @{
        FilePath=$python; ArgumentList=$startArgs; WorkingDirectory=$root; WindowStyle='Hidden'
        RedirectStandardOutput="$stem.stdout.log"; RedirectStandardError="$stem.stderr.log"; PassThru=$true
    }
    $worker = Start-Process @startParameters
    $worker.PriorityClass = [Diagnostics.ProcessPriorityClass]::BelowNormal
    [ordered]@{parent_pid=$worker.Id; shard=$shard; priority=$worker.PriorityClass.ToString();
               args=$startArgs; stdout="$stem.stdout.log"; stderr="$stem.stderr.log"} |
        ConvertTo-Json -Compress | Tee-Object -FilePath "$stem.json"
}
