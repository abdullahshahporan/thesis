param([switch]$SkipGa)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$out = Join-Path $project 'results\raw\part2_pilot20'
$sourceCache = Join-Path $project 'results\raw\part1_correction\cache'
$gaFile = Join-Path $project 'data\benchmark_samples\garag\pilot20_candidates.jsonl'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Start-Transcript -LiteralPath (Join-Path $out 'terminal.log') -Append | Out-Null

try {
    $pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    if (-not (Test-Path -LiteralPath $sourceCache)) { throw "Correction cache missing: $sourceCache" }
    Write-Host 'PART 2/3: twenty-case development pilot, three seeds, and component comparison'
    Write-Host 'These cases are provisional and are not an independent thesis result.'

    $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
        -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
    & $pythonExe -m pytest tests -q
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }

    if (-not $SkipGa) {
        Write-Host 'Generating five answer-preserving GARAG genetic candidates with the small CPU reader...'
        & $pythonExe experiments\run_garag_subset.py `
            --cases data\queries\cases_pilot20.jsonl --expected-cases 20 `
            --output $gaFile --limit 5 --log-file (Join-Path $out 'ga_search.log')
        if ($LASTEXITCODE -ne 0) {
            throw "GARAG search failed with exit code $LASTEXITCODE. Send the review bundle for correction before the main pilot."
        }
    }
    if (-not (Test-Path -LiteralPath $gaFile)) {
        throw "Five GARAG candidates are missing: $gaFile"
    }
    $gaCount = @(Get-Content -LiteralPath $gaFile | Where-Object { $_.Trim() }).Count
    if ($gaCount -ne 5) { throw "Expected five GARAG candidates; found $gaCount in $gaFile" }

    $targetCache = Join-Path $out 'cache'
    if (-not (Test-Path -LiteralPath $targetCache)) {
        New-Item -ItemType Directory -Force -Path $targetCache | Out-Null
        Get-ChildItem -LiteralPath $sourceCache -Force |
            Copy-Item -Destination $targetCache -Recurse -Force
        Write-Host 'Copied prior immutable embedding, NLL, action, and response caches.'
    }

    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_pilot20.jsonl --expected-cases 20 `
        --results-dir results\raw\part2_pilot20 `
        --attacks 'poisonedrag_1,poisonedrag_5,corruptrag_as,corruptrag_ak,benign_noise_1,benign_noise_5,benign_noise_10,benign_noise_20' `
        --filters 'none,full,without_ts,pd,pm,ts' --seeds '42,43,44' `
        --max-scan 30 --ts-reference random_corpus `
        --garag-candidates $gaFile
    if ($LASTEXITCODE -ne 0) { throw "pilot benchmark failed with exit code $LASTEXITCODE" }
    $summary = Get-Content -LiteralPath (Join-Path $out 'summary.json') -Raw | ConvertFrom-Json
    if (-not $summary.status.complete) {
        throw "Pilot records are incomplete or require review. Inspect $out\summary.json and send the review bundle."
    }
    if ($summary.results.garag_ga.runs -ne 5) {
        throw "Expected five completed GARAG comparisons; inspect $out\summary.json and send the review bundle."
    }
    Write-Host "PART 2 COMPLETE. Send $out\part2_review_bundle.zip"
} catch {
    Write-Host "PART 2 STOPPED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Stop-Transcript | Out-Null
    try {
        $names = @('terminal.log','ga_search.log','console.log','events.jsonl','manifest.json',
                   'summary.json','report.md','per_run.csv','review_queue.jsonl')
        $files = @($names | ForEach-Object { Join-Path $out $_ } |
                   Where-Object { Test-Path -LiteralPath $_ })
        if (Test-Path -LiteralPath $gaFile) { $files += $gaFile }
        $recordDir = Join-Path $out 'records'
        if (Test-Path -LiteralPath $recordDir) {
            $files += @(Get-ChildItem -LiteralPath $recordDir -Filter '*.json' -File |
                        ForEach-Object FullName)
        }
        if ($files.Count -gt 0) {
            $bundle = Join-Path $out 'part2_review_bundle.zip'
            Compress-Archive -LiteralPath $files -DestinationPath $bundle -Force
            Write-Host "Review bundle: $bundle"
        }
    } catch {
        Write-Warning "Could not package logs: $($_.Exception.Message). Original files remain in $out."
    }
}
