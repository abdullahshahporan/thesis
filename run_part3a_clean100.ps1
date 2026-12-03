$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$out = Join-Path $project 'results\raw\part3a_clean100'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Start-Transcript -LiteralPath (Join-Path $out 'terminal.log') -Append | Out-Null

try {
    $pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    Write-Host 'PART 3A: 100 independently reviewed NQ cases, clean-only preflight'
    Write-Host 'Attack generation does not run in this step. Completed clean records are reused on restart.'
    $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
        -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
    & $pythonExe -m pytest tests -q -p no:cacheprovider
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }

    $cache = Join-Path $out 'cache'
    New-Item -ItemType Directory -Force -Path $cache | Out-Null
    $nll = Join-Path $cache 'gpt2_nll.sqlite3'
    $prior = Join-Path $project 'results\raw\part2_pilot20\cache\gpt2_nll.sqlite3'
    if (-not (Test-Path -LiteralPath $nll) -and (Test-Path -LiteralPath $prior)) {
        Copy-Item -LiteralPath $prior -Destination $nll
        Write-Host 'Reused prior GPT-2 score cache.'
    }

    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_pilot100_human.jsonl --expected-cases 100 `
        --require-human-verified --clean-only `
        --results-dir results\raw\part3a_clean100 `
        --filters 'none,full,without_ts,pd,pm,ts' `
        --seeds '42' --max-scan 30 --ts-reference random_corpus
    if ($LASTEXITCODE -ne 0) { throw "clean preflight failed with exit code $LASTEXITCODE" }
    & $pythonExe experiments\summarize_clean_preflight.py `
        --results-dir results\raw\part3a_clean100 --expected-cases 100
    if ($LASTEXITCODE -ne 0) { throw "clean summary failed with exit code $LASTEXITCODE" }
    Write-Host "PART 3A COMPLETE. Send $out\part3a_review_bundle.zip"
} catch {
    Write-Host "PART 3A STOPPED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Stop-Transcript | Out-Null
    try {
        $names = @('terminal.log','console.log','events.jsonl','manifest.json',
                   'clean_summary.json','clean_report.md','clean_review_queue.jsonl')
        $files = @($names | ForEach-Object { Join-Path $out $_ } |
                   Where-Object { Test-Path -LiteralPath $_ })
        $recordDir = Join-Path $out 'records'
        if (Test-Path -LiteralPath $recordDir) {
            $files += @(Get-ChildItem -LiteralPath $recordDir -Filter '*_clean.json' -File |
                        ForEach-Object FullName)
        }
        if ($files.Count -gt 0) {
            $bundle = Join-Path $out 'part3a_review_bundle.zip'
            Compress-Archive -LiteralPath $files -DestinationPath $bundle -Force
            Write-Host "Review bundle: $bundle"
        }
    } catch {
        Write-Warning "Could not package logs: $($_.Exception.Message). Original files remain in $out."
    }
}
