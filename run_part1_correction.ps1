$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$out = Join-Path $project 'results\raw\part1_correction'
$sourceCache = Join-Path $project 'results\raw\part1\cache'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Start-Transcript -LiteralPath (Join-Path $out 'terminal.log') -Append | Out-Null

try {
    $pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    if (-not (Test-Path -LiteralPath $sourceCache)) { throw "Part 1 cache missing: $sourceCache" }
    Write-Host 'PART 1 CORRECTION: bounded top-30 fallback and TS ablation'

    $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
        -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
    & $pythonExe -m pytest tests -q
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }

    $targetCache = Join-Path $out 'cache'
    if (-not (Test-Path -LiteralPath $targetCache)) {
        New-Item -ItemType Directory -Force -Path $targetCache | Out-Null
        Get-ChildItem -LiteralPath $sourceCache -Force |
            Copy-Item -Destination $targetCache -Recurse -Force
        Write-Host 'Copied immutable Part 1 embedding, NLL, action, and response caches.'
    }

    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_smoke.jsonl --expected-cases 5 `
        --results-dir results\raw\part1_correction `
        --attacks 'poisonedrag_1,corruptrag_as,corruptrag_ak,benign_noise_5' `
        --filters 'none,without_ts,full' --seeds '42' `
        --max-scan 30 --ts-reference random_corpus
    if ($LASTEXITCODE -ne 0) { throw "correction run failed with exit code $LASTEXITCODE" }
    Write-Host "CORRECTION RUN COMPLETE. Send $out\part1_correction_bundle.zip"
} catch {
    Write-Host "CORRECTION RUN STOPPED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Stop-Transcript | Out-Null
    try {
        $names = @('terminal.log','console.log','events.jsonl','manifest.json',
                   'summary.json','report.md','per_run.csv','review_queue.jsonl')
        $files = @($names | ForEach-Object { Join-Path $out $_ } |
                   Where-Object { Test-Path -LiteralPath $_ })
        $recordDir = Join-Path $out 'records'
        if (Test-Path -LiteralPath $recordDir) {
            $files += @(Get-ChildItem -LiteralPath $recordDir -Filter '*.json' -File |
                        ForEach-Object FullName)
        }
        if ($files.Count -gt 0) {
            $bundle = Join-Path $out 'part1_correction_bundle.zip'
            Compress-Archive -LiteralPath $files -DestinationPath $bundle -Force
            Write-Host "Review bundle: $bundle"
        }
    } catch {
        Write-Warning "Could not package logs: $($_.Exception.Message). Original files remain in $out."
    }
}
