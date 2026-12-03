$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$out = Join-Path $project 'results\raw\part3b_attack100'
$sourceCache = Join-Path $project 'results\raw\part3a_clean100\cache'
$gaFile = Join-Path $project 'data\benchmark_samples\garag\pilot100_candidates.jsonl'
$eligibleFile = Join-Path $project 'results\metrics\part3a_clean100_reviewed\clean_summary.json'
$adjudFile = Join-Path $project 'data\queries\adjudications.jsonl'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Start-Transcript -LiteralPath (Join-Path $out 'terminal.log') -Append | Out-Null

try {
    $pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    if (-not (Test-Path -LiteralPath $sourceCache)) { throw "Clean preflight cache missing: $sourceCache" }
    if (-not (Test-Path -LiteralPath $eligibleFile)) { throw "Reviewed clean summary missing: $eligibleFile" }
    if (-not (Test-Path -LiteralPath $adjudFile)) { throw "Reviewed clean adjudications missing: $adjudFile" }
    Write-Host "Reviewed clean adjudications SHA256: $((Get-FileHash -LiteralPath $adjudFile -Algorithm SHA256).Hash)"
    Write-Host 'PART 3B: 100-case attack pilot; clean-ineligible questions are skipped'
    Write-Host 'Three seeds for insertion/noise; one seed for factual replacement.'
    Write-Host 'Full RAGuard is retained as a paper-style reference; report its clean-utility failure.'
    $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
        -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
    & $pythonExe -m pytest tests -q -p no:cacheprovider
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }

    Write-Host 'Generating five GARAG candidates from clean-eligible reviewed cases...'
    & $pythonExe experiments\run_garag_subset.py `
        --cases data\queries\cases_pilot100_human.jsonl --expected-cases 100 `
        --require-human-verified --eligible-qids $eligibleFile `
        --output $gaFile --limit 5 --log-file (Join-Path $out 'ga_search.log')
    if ($LASTEXITCODE -ne 0) { throw "GARAG search failed with exit code $LASTEXITCODE" }
    $gaCount = @(Get-Content -LiteralPath $gaFile | Where-Object { $_.Trim() }).Count
    if ($gaCount -ne 5) { throw "Expected five GARAG candidates; found $gaCount" }

    $targetCache = Join-Path $out 'cache'
    if (-not (Test-Path -LiteralPath $targetCache)) {
        New-Item -ItemType Directory -Force -Path $targetCache | Out-Null
        Get-ChildItem -LiteralPath $sourceCache -Force |
            Copy-Item -Destination $targetCache -Recurse -Force
        Write-Host 'Copied clean-preflight embeddings, NLL scores, and answer caches.'
    }
    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_pilot100_human.jsonl --expected-cases 100 `
        --require-human-verified `
        --results-dir results\raw\part3b_attack100 `
        --attacks 'poisonedrag_1,poisonedrag_5,corruptrag_as,corruptrag_ak,factual_word,factual_sentence,benign_noise_1,benign_noise_5,benign_noise_10,benign_noise_20' `
        --filters 'none,full,without_ts,pd,pm,ts' --seeds '42,43,44' `
        --max-scan 30 --ts-reference random_corpus `
        --garag-candidates $gaFile
    if ($LASTEXITCODE -ne 0) { throw "attack benchmark failed with exit code $LASTEXITCODE" }
    $summary = Get-Content -LiteralPath (Join-Path $out 'summary.json') -Raw | ConvertFrom-Json
    $skipped = @($summary.status.ineligible_cases).Count
    $eligibleExpected = (100 - $skipped) * 26
    Write-Host "Completed attack records: $($summary.status.completed_runs)/$eligibleExpected eligible-case runs."
    Write-Host "Clean-ineligible cases: $skipped; ambiguous variant labels: $($summary.status.ambiguous_answers); error records: $(@($summary.status.errors).Count)."
    if ($summary.status.completed_runs -ne $eligibleExpected) {
        throw "Some eligible attack records are missing. Send the review bundle for diagnosis."
    }
    if ($summary.results.garag_ga.runs -ne 5) {
        throw "Expected five GARAG comparisons; send the review bundle for diagnosis."
    }
    Write-Host "MODEL RUN FINISHED. Send $out\part3b_review_bundle.zip for answer review."
} catch {
    Write-Host "PART 3B STOPPED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Stop-Transcript | Out-Null
    try {
        $names = @('terminal.log','ga_search.log','console.log','events.jsonl','manifest.json','resume_audit.md',
                   'summary.json','report.md','per_run.csv','review_queue.jsonl')
        $files = @($names | ForEach-Object { Join-Path $out $_ } |
                   Where-Object { Test-Path -LiteralPath $_ })
        if (Test-Path -LiteralPath $gaFile) { $files += $gaFile }
        if (Test-Path -LiteralPath $adjudFile) { $files += $adjudFile }
        $recordDir = Join-Path $out 'records'
        if (Test-Path -LiteralPath $recordDir) {
            $files += @(Get-ChildItem -LiteralPath $recordDir -Filter '*.json' -File |
                        ForEach-Object FullName)
        }
        if ($files.Count -gt 0) {
            $bundle = Join-Path $out 'part3b_review_bundle.zip'
            Compress-Archive -LiteralPath $files -DestinationPath $bundle -Force
            Write-Host "Review bundle: $bundle"
        }
    } catch {
        Write-Warning "Could not package logs: $($_.Exception.Message). Original files remain in $out."
    }
}
