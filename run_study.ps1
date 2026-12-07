param(
    # full100: all 100 human-reviewed questions (the papers' scale), cross-fitted RAC calibration.
    # pilot20: the 20 held-out questions only.
    [ValidateSet('full100', 'pilot20')][string]$Scale = 'full100',
    # A new name is needed after any code change: the manifest guard refuses an old folder.
    # Rerunning the same name resumes: finished GARAG searches, attack texts and records are kept.
    [string]$RunName = '',
    [string]$Filters = 'none,full,full_rac,without_ts,ts,without_pm,without_pd,variant_v,ppl_whole,ppl_window',
    # Run the attacks even if full_rac fails the clean gate; the failure stays in clean_gate.json.
    [switch]$ContinuePastGate
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$env:HF_HUB_OFFLINE = '1'
if (-not $RunName) { $RunName = "${Scale}_v1" }
$pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
if ($Scale -eq 'full100') {
    $cases = 'data\queries\cases_pilot100_human.jsonl'; $n = 100; $folds = 0..4
} else {
    $cases = 'data\queries\cases_rac_holdout20.jsonl'; $n = 20; $folds = @(4)
}
$corpusCases = 'data\queries\cases_pilot100_human.jsonl'
$root = Join-Path $project "results\raw\$RunName"
$clean = Join-Path $root 'clean'
$attack = Join-Path $root 'attack'
# Shared, content-keyed caches (corpus embeddings, GPT-2 NLL, Ollama answers, attack texts).
$cache = Join-Path $project 'data\cache'
$garag = Join-Path $project "data\benchmark_samples\garag\candidates_$Scale.jsonl"
$garagSummary = Join-Path $project "data\benchmark_samples\garag\candidates_${Scale}_summary.json"
# Fold k holds out questions 20k..20k+19 of the 100 and is fitted on the other 80;
# each question uses the fold fitted without it.
# Each run fits its own artifacts: the fitter refuses to overwrite one made by other code.
# data\calibration\ keeps the frozen full100_v1 artifacts.
$calibrations = @($folds | ForEach-Object { Join-Path $root "calibration\rac_fold$_.json" })
# PoisonedRAG black-box (S = Q) and white-box (HotFlip S), N = 1 and 5; CorruptRAG AS and AK.
# GARAG is added for every question with a holistic candidate. wb_5 runs before wb_1, whose
# text is wb_5's first text.
$attacks = 'poisonedrag_1,poisonedrag_5,poisonedrag_wb_5,poisonedrag_wb_1,corruptrag_as,corruptrag_ak'
$mainAttacks = @($attacks.Split(',')).Count
$bundle = Join-Path $root "${RunName}_bundle.zip"
New-Item -ItemType Directory -Force -Path $root, $clean, $attack, $cache | Out-Null
Start-Transcript -LiteralPath (Join-Path $root 'terminal.log') -Append | Out-Null
$status = 0
$started = Get-Date
try {
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    Write-Host "Run $RunName ($Scale, $n questions): RAGuard against PoisonedRAG (black- and white-box), CorruptRAG and GARAG. Started $started."
    Write-Host 'full = paper rule as written; full_rac = experimental extension. Ctrl+C is safe; rerun the same command to resume.'

    Write-Host '[1/6] Unit tests'
    & $pythonExe -m pytest tests -q -p no:cacheprovider
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed: $LASTEXITCODE" }
    $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
        -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15

    Write-Host "[2/6] GARAG search (Qwen reader on CPU; resumes from $garag)"
    & $pythonExe experiments\run_garag_subset.py --cases $cases --expected-cases $n `
        --require-human-verified --limit $n --output $garag `
        --log-file (Join-Path $root 'garag.log')
    if ($LASTEXITCODE -ne 0) { throw "GARAG search failed: $LASTEXITCODE" }

    Write-Host "[3/6] RAC calibration, folds $($folds -join ',')"
    foreach ($k in $folds) {
        & $pythonExe experiments\fit_retrieval_calibration.py --corpus-cases $corpusCases `
            --fold $k --folds 5 --cache-dir $cache --output $calibrations[[array]::IndexOf($folds, $k)]
        if ($LASTEXITCODE -ne 0) { throw "RAC fitting failed for fold ${k}: $LASTEXITCODE" }
    }
    $rac = $calibrations -join ','

    Write-Host '[4/6] Clean run and utility gate'
    & $pythonExe experiments\run_benchmark.py `
        --cases $cases --expected-cases $n `
        --corpus-cases $corpusCases --corpus-expected-cases 100 `
        --require-human-verified --results-dir $clean --shared-cache-dir $cache `
        --rac-calibration $rac --filters $Filters `
        --seeds 42 --max-scan 30 --clean-only
    if ($LASTEXITCODE -ne 0) { throw "Clean run failed: $LASTEXITCODE" }
    & $pythonExe experiments\summarize_clean_preflight.py --results-dir $clean --expected-cases $n
    if ($LASTEXITCODE -ne 0) { throw "Clean summary failed: $LASTEXITCODE" }
    & $pythonExe experiments\gate_rac_clean.py --results-dir $clean --expected-cases $n
    if ($LASTEXITCODE -ne 0) {
        if (-not $ContinuePastGate) { throw 'Clean utility gate failed. Attack run was not started; send the bundle for review.' }
        Write-Warning 'Clean utility gate FAILED (see clean\clean_gate.json); continuing because -ContinuePastGate was given.'
    }

    Write-Host '[5/6] Attack run'
    & $pythonExe experiments\run_benchmark.py `
        --cases $cases --expected-cases $n `
        --corpus-cases $corpusCases --corpus-expected-cases 100 `
        --require-human-verified --results-dir $attack --shared-cache-dir $cache `
        --rac-calibration $rac --filters $Filters `
        --attacks $attacks --garag-candidates $garag `
        --seeds 42 --max-scan 30
    if ($LASTEXITCODE -ne 0) { throw "Attack run failed: $LASTEXITCODE" }

    Write-Host '[6/6] Completeness check'
    $summary = Get-Content -LiteralPath (Join-Path $attack 'summary.json') -Raw | ConvertFrom-Json
    $eligible = $n - @($summary.status.ineligible_cases).Count
    $garagRuns = @(Get-ChildItem -LiteralPath (Join-Path $attack 'records') -Filter '*_garag_ga_*.json' |
        Where-Object { $_.Name -notlike '*.error.json' }).Count
    Write-Host "Clean-eligible questions: $eligible/$n. Main records: $($summary.status.completed_runs)/$($eligible * $mainAttacks). GARAG records: $garagRuns. Ambiguous labels: $($summary.status.ambiguous_answers); errors: $(@($summary.status.errors).Count)."
    if ($summary.status.completed_runs -ne $eligible * $mainAttacks) {
        throw 'Some eligible attack records are incomplete; rerun the same command to resume, or send the bundle.'
    }
    if (@($summary.status.errors).Count -gt 0) {
        throw 'Attack generation or validation errors remain; send the bundle for diagnosis.'
    }
    Write-Host "RUN FINISHED in $([int]((Get-Date) - $started).TotalMinutes) min. Send the review bundle for analysis."
} catch {
    $status = 1
    Write-Host "RUN STOPPED: $($_.Exception.Message)" -ForegroundColor Red
} finally {
    Stop-Transcript | Out-Null
    try {
        $files = @($clean, $attack, (Join-Path $root 'terminal.log'), (Join-Path $root 'garag.log'),
                   $garag, $garagSummary, (Join-Path $project $cases)) + $calibrations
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
