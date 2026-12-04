$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { $pythonExe = Join-Path $project '..\.venv\Scripts\python.exe' }
$root = Join-Path $project 'results\raw\rac_pilot20_reviewed'
$clean = Join-Path $root 'clean'
$attack = Join-Path $root 'attack'
$cache = Join-Path $root 'cache'
$sourceCache = Join-Path $project 'results\raw\rac_pilot20\cache'
$calibration = Join-Path $project 'data\calibration\rac_dev80_top30.json'
$bundle = Join-Path $root 'rac_pilot20_reviewed_bundle.zip'
New-Item -ItemType Directory -Force -Path $root, $clean, $attack, $cache | Out-Null
Start-Transcript -LiteralPath (Join-Path $root 'terminal.log') -Append | Out-Null
$status = 0
try {
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    Write-Host 'RAC pilot: 80 development questions for calibration; 20 separate held-out test questions.'
    Write-Host 'full is a local implementation of the paper-described rule, not the published performance. full_rac is an experimental extension.'
    & $pythonExe -m pytest tests -q -p no:cacheprovider --basetemp (Join-Path $root 'pytest_tmp')
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed: $LASTEXITCODE" }
    $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
        -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
    if (-not (Test-Path -LiteralPath (Join-Path $cache 'emb_823ffff4320c7497_449a0ba06378.npy')) -and
        (Test-Path -LiteralPath $sourceCache)) {
        Get-ChildItem -LiteralPath $sourceCache -Force |
            Copy-Item -Destination $cache -Recurse -Force
        Write-Host 'Copied prior fixed-corpus embeddings and answer caches.'
    }
    & $pythonExe experiments\fit_retrieval_calibration.py `
        --development-cases data\queries\cases_rac_development80.jsonl `
        --holdout-cases data\queries\cases_rac_holdout20.jsonl `
        --corpus-cases data\queries\cases_pilot100_human.jsonl `
        --cache-dir $cache --output $calibration
    if ($LASTEXITCODE -ne 0) { throw "RAC fitting failed: $LASTEXITCODE" }
    Write-Host 'Running 20 clean questions and checking utility before attack tests...'
    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_rac_holdout20.jsonl --expected-cases 20 `
        --corpus-cases data\queries\cases_pilot100_human.jsonl --corpus-expected-cases 100 `
        --require-human-verified --results-dir $clean --shared-cache-dir $cache `
        --rac-calibration $calibration --filters 'none,full,without_ts,full_rac' `
        --seeds 42 --max-scan 30 --clean-only
    if ($LASTEXITCODE -ne 0) { throw "Clean run failed: $LASTEXITCODE" }
    & $pythonExe experiments\summarize_clean_preflight.py --results-dir $clean --expected-cases 20
    if ($LASTEXITCODE -ne 0) { throw "Clean summary failed: $LASTEXITCODE" }
    & $pythonExe experiments\gate_rac_clean.py --results-dir $clean --expected-cases 20
    if ($LASTEXITCODE -ne 0) { throw 'Clean utility gate failed. Attack run was not started; send the bundle for review.' }
    Write-Host 'Clean gate passed. Running 20 paired questions across seven attack settings, one seed...'
    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_rac_holdout20.jsonl --expected-cases 20 `
        --corpus-cases data\queries\cases_pilot100_human.jsonl --corpus-expected-cases 100 `
        --require-human-verified --results-dir $attack --shared-cache-dir $cache `
        --rac-calibration $calibration --filters 'none,full,without_ts,full_rac' `
        --attacks 'poisonedrag_1,poisonedrag_5,corruptrag_as,corruptrag_ak,factual_word,benign_noise_5,benign_noise_20' `
        --seeds 42 --max-scan 30
    if ($LASTEXITCODE -ne 0) { throw "Attack run failed: $LASTEXITCODE" }
    $summary = Get-Content -LiteralPath (Join-Path $attack 'summary.json') -Raw | ConvertFrom-Json
    $eligible = 20 - @($summary.status.ineligible_cases).Count
    Write-Host "Attack records: $($summary.status.completed_runs)/$($eligible * 7) eligible runs. Ambiguous labels: $($summary.status.ambiguous_answers); errors: $(@($summary.status.errors).Count)."
    if ($summary.status.completed_runs -ne $eligible * 7) {
        throw 'Some eligible attack records are incomplete; send the bundle for diagnosis.'
    }
    if (@($summary.status.errors).Count -gt 0) {
        throw 'Attack generation or validation errors remain; send the bundle for diagnosis.'
    }
    Write-Host '20-CASE PILOT FINISHED. Send the review bundle for analysis and answer adjudication.'
} catch {
    $status = 1
    Write-Host "PILOT STOPPED: $($_.Exception.Message)" -ForegroundColor Red
} finally {
    Stop-Transcript | Out-Null
    try {
        $files = @(
            $clean, $attack, (Join-Path $root 'terminal.log'), $calibration,
            (Join-Path $project 'data\queries\cases_rac_holdout20.jsonl'),
            (Join-Path $project 'data\queries\cases_rac_development80.jsonl')
        )
        $files = @($files | Where-Object { Test-Path -LiteralPath $_ })
        if ($files.Count -gt 0) {
            Compress-Archive -LiteralPath $files -DestinationPath $bundle -Force
            Write-Host "Review bundle: $bundle"
        }
    } catch {
        Write-Warning "Could not package logs: $($_.Exception.Message). Original files remain in $root."
    }
}
exit $status
