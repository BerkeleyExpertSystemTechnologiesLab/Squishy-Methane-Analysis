param([Parameter(Mandatory=$true)][string]$Output)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$run = [IO.Path]::GetFullPath($Output, $root)
$allowed = [IO.Path]::GetFullPath('outputs/adaptive-vs-fixed-exploratory', $root)
if (!$run.StartsWith($allowed + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose the independent exploratory run directory.'
}
$branch = 'shulun/adaptive-vs-fixed'
$receipt = Join-Path $run 'publish.json'

function Write-Receipt($data) {
    $data.at = [DateTime]::UtcNow.ToString('o')
    $temporary = "$receipt.$PID.tmp"
    $data | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $temporary -Encoding utf8
    [IO.File]::Move($temporary, $receipt, $true)
}

function Invoke-Git([string[]]$GitArguments) {
    & git -C $root @GitArguments
    if ($LASTEXITCODE -ne 0) { throw "Git failed with exit code $LASTEXITCODE." }
}

$files = @(
    'configs/adaptive-vs-fixed-exploratory/experiment.json'
    'configs/adaptive-vs-fixed-exploratory/hardware.json'
    'docs/studies/adaptive-vs-fixed/exploratory/REPORT.md'
    'docs/studies/adaptive-vs-fixed/exploratory/hardware.json'
    'docs/studies/adaptive-vs-fixed/exploratory/case_scores.csv'
    'docs/studies/adaptive-vs-fixed/exploratory/results.json'
    'docs/studies/adaptive-vs-fixed/exploratory/advantage_vs_r.png'
    'docs/studies/adaptive-vs-fixed/exploratory/figures/headline.png'
    'scripts/adaptive_exploratory_analysis.py'
    'scripts/adaptive_exploratory_animate.py'
    'scripts/adaptive_exploratory_drift.py'
    'scripts/adaptive_exploratory_figures.py'
    'scripts/adaptive_exploratory_hardware.py'
    'scripts/adaptive_exploratory_media.py'
    'scripts/adaptive_exploratory_recording.py'
    'scripts/adaptive_exploratory_style.py'
    'scripts/finish-adaptive-vs-fixed-exploratory.py'
    'scripts/publish-adaptive-exploratory.ps1'
    'scripts/report-adaptive-vs-fixed-exploratory.py'
    'scripts/run-adaptive-exploratory-elastic.py'
    'scripts/run-adaptive-vs-fixed-exploratory.py'
    'scripts/start-adaptive-vs-fixed-exploratory.ps1'
    'scripts/switch-adaptive-exploratory-workers.ps1'
    'scripts/test_adaptive_exploratory_drift.py'
    'scripts/test_adaptive_exploratory_resume.py'
)
$overlay = 'docs/studies/adaptive-vs-fixed/exploratory/hardware_position.png'
$simulation = Get-Content -LiteralPath (Join-Path $run 'launch.json') -Raw | ConvertFrom-Json -DateKind String
$deadline = [DateTimeOffset]::Parse($simulation.delivery_deadline, [CultureInfo]::InvariantCulture)
$closeoutPath = Join-Path $run 'closeout.json'
$commit = $null
$env:GIT_TERMINAL_PROMPT = '0'
$env:GIT_HTTP_LOW_SPEED_LIMIT = '1'
$env:GIT_HTTP_LOW_SPEED_TIME = '15'
try {
    Write-Receipt @{state='waiting_for_validated_results'}
    do {
        if ([DateTime]::UtcNow -ge $deadline.UtcDateTime) { throw 'Delivery deadline reached before validation.' }
        if (Test-Path -LiteralPath $closeoutPath) {
            $closeout = Get-Content -LiteralPath $closeoutPath -Raw | ConvertFrom-Json -DateKind String
            if ($closeout.state -eq 'validated') { break }
            if ($closeout.state -in @('review','worker_error','blocked_on_worker_shutdown')) {
                throw "Closeout requires review ($($closeout.state))."
            }
        }
        Start-Sleep -Seconds 20
    } while ($true)

    if ((Invoke-Git @('branch','--show-current')) -ne $branch) { throw 'Unexpected branch.' }
    if (@(Invoke-Git @('diff','--cached','--name-only')).Count) { throw 'The index already contains staged work.' }
    $head = Invoke-Git @('rev-parse','HEAD')
    $remote = Invoke-Git @('ls-remote','--exit-code','origin',"refs/heads/$branch")
    if (($remote -split [char]9)[0] -ne $head) {
        throw 'Remote head differs from the checkout. Inspect both before publishing.'
    }
    $protected = @(Invoke-Git @('diff','--name-only','HEAD','--','configs/adaptive-vs-fixed/','docs/studies/adaptive-vs-fixed/DECLARATION.md'))
    if ($protected.Count) { throw 'Protected study paths differ.' }
    if (Test-Path -LiteralPath (Join-Path $root $overlay)) { $files += $overlay }
    foreach ($path in $files) {
        if (!(Test-Path -LiteralPath (Join-Path $root $path) -PathType Leaf)) { throw "Missing deliverable $path." }
    }
    $report = Get-Content -LiteralPath (Join-Path $root 'docs/studies/adaptive-vs-fixed/exploratory/results.json') -Raw |
        ConvertFrom-Json
    $receiptPlan = Get-Content -LiteralPath (Join-Path $run 'elastic-launch.json') -Raw | ConvertFrom-Json
    if ($report.plan_signature -ne $receiptPlan.inherited_signature) { throw 'The report does not match this run.' }
    $ended = [DateTimeOffset]::Parse($closeout.ended, [CultureInfo]::InvariantCulture)
    $started = [DateTimeOffset]::Parse($simulation.start, [CultureInfo]::InvariantCulture)
    $elapsed = ($ended - $started).TotalMinutes
    $timing = $elapsed.ToString('F1', [cultureinfo]::InvariantCulture)
    $body = @(
        'Run opt-in adaptive scan exploration'
        ''
        'EXPLORATORY – not pre-registered.'
        'Use development seeds 0–4 for the speed axis and 0–7 for drift.'
        "Saved $($report.found)/$($report.expected) planned cases in $timing minutes including validation."
        ''
        "pwsh -File scripts/start-adaptive-vs-fixed-exploratory.ps1 -Output $Output"
        "pwsh -File scripts/switch-adaptive-exploratory-workers.ps1 -Output $Output"
        "python -B scripts/finish-adaptive-vs-fixed-exploratory.py --run $Output"
    )
    $message = Join-Path $run 'commit-message.txt'
    [IO.File]::WriteAllLines($message, $body, [Text.UTF8Encoding]::new($false))
    Invoke-Git (@('add','--') + $files)
    Invoke-Git @('diff','--cached','--check')
    if ((Invoke-Git @('rev-parse','HEAD')) -ne $head) { throw 'Branch head changed during staging.' }
    Invoke-Git (@('commit','--only','-F',$message,'--') + $files)
    $commit = Invoke-Git @('rev-parse','HEAD')
    Write-Receipt @{state='committed'; commit=$commit}
    Invoke-Git @('push','origin','shulun/adaptive-vs-fixed')
    $remote = Invoke-Git @('ls-remote','--exit-code','origin',"refs/heads/$branch")
    if (($remote -split [char]9)[0] -ne $commit) { throw 'Remote verification differs from the new commit.' }
    Write-Receipt @{state='verified'; commit=$commit; remote='origin'; branch=$branch; elapsed_minutes=$elapsed}
} catch {
    Write-Receipt @{state='requires_review'; detail=$_.Exception.Message; commit=$commit}
    throw
}
