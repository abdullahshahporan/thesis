param(
    [switch]$SkipPull
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $project
$out = Join-Path $project 'results\raw\part1'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$transcript = Join-Path $out 'phase1_terminal.log'
Start-Transcript -LiteralPath $transcript -Append | Out-Null

try {
    $pythonExe = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    $ollamaExe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Python missing: $pythonExe" }
    if (-not (Test-Path -LiteralPath $ollamaExe)) { throw "Ollama missing: $ollamaExe" }

    Write-Host 'PART 1/3: environment, tests, and five-case smoke comparison'
    & $pythonExe --version
    & $ollamaExe --version

    try { $null = Invoke-RestMethod 'http://localhost:11434/api/tags' -TimeoutSec 3 }
    catch {
        Write-Host 'Starting Ollama service...'
        Start-Process -FilePath $ollamaExe -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
        $ready = $false
        for ($i = 0; $i -lt 20; $i++) {
            Start-Sleep -Seconds 2
            try { $null = Invoke-RestMethod 'http://localhost:11434/api/tags' -TimeoutSec 3; $ready = $true; break }
            catch { }
        }
        if (-not $ready) { throw 'Ollama service did not become ready on port 11434.' }
    }

    $modelReady = $false
    try {
        $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
            -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
        $modelReady = $true
    } catch { }
    if (-not $modelReady) {
        if ($SkipPull) { throw 'llama3.1:8b is missing and -SkipPull was specified.' }
        Write-Host 'Pulling/resuming llama3.1:8b; the model blob is not complete yet...'
        & $ollamaExe pull 'llama3.1:8b'
        if ($LASTEXITCODE -ne 0) { throw "ollama pull failed with exit code $LASTEXITCODE" }
        $null = Invoke-RestMethod 'http://localhost:11434/api/show' -Method Post `
            -Body '{"model":"llama3.1:8b"}' -ContentType 'application/json' -TimeoutSec 15
    }

    Write-Host 'Running unit tests...'
    & $pythonExe -m pytest tests -q
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }

    Write-Host 'Running five-case smoke study. Completed attack records are reused on restart.'
    & $pythonExe experiments\run_benchmark.py `
        --cases data\queries\cases_smoke.jsonl --expected-cases 5 `
        --results-dir results\raw\part1 `
        --attacks 'poisonedrag_1,corruptrag_as,corruptrag_ak,benign_noise_5' `
        --filters 'none,full' --seeds '42'
    if ($LASTEXITCODE -ne 0) { throw "benchmark failed with exit code $LASTEXITCODE" }

    Write-Host "PART 1 COMPLETE. Send the full logs in $out, especially phase1_terminal.log, console.log, events.jsonl, summary.json, report.md, and review_queue.jsonl."
} catch {
    Write-Host "PART 1 STOPPED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Stop-Transcript | Out-Null
    try {
        $names = @('phase1_terminal.log','console.log',
                   'events.jsonl','manifest.json','summary.json','report.md',
                   'per_run.csv','review_queue.jsonl')
        $files = @($names | ForEach-Object { Join-Path $out $_ } | Where-Object { Test-Path -LiteralPath $_ })
        $files += @(Get-ChildItem -LiteralPath $out -Filter 'manifest_preflight_failed_*.json' -File -ErrorAction SilentlyContinue |
                    ForEach-Object FullName)
        $recordDir = Join-Path $out 'records'
        if (Test-Path -LiteralPath $recordDir) {
            $files += @(Get-ChildItem -LiteralPath $recordDir -Filter '*.json' -File | ForEach-Object FullName)
        }
        if ($files.Count -gt 0) {
            $bundle = Join-Path $out 'phase1_review_bundle.zip'
            Compress-Archive -LiteralPath $files -DestinationPath $bundle -Force
            Write-Host "Review bundle: $bundle"
        }
    } catch {
        Write-Warning "Could not package logs: $($_.Exception.Message). The original log files remain in $out."
    }
}
