# Copies what the Kaggle English run already computed into this repo, so the lab English run
# reuses it: the corpus embeddings (8 GB), every cached LLM answer and attack text, the
# automatic cases and the NQ-open file. Run it before the first queue start:
#   powershell -ExecutionPolicy Bypass -File lab\import_kaggle_output.ps1 -From "D:\kaggle_output"
# -From: the folder where you extracted the Kaggle notebook output (it holds rag-security-benchmark).
param([Parameter(Mandatory = $true)][string]$From)
$ErrorActionPreference = "Stop"
$Repo = Split-Path $PSScriptRoot -Parent

$src = Get-ChildItem -Path $From -Directory -Recurse -Filter "rag-security-benchmark" |
    Where-Object { Test-Path (Join-Path $_.FullName "data\cache") } | Select-Object -First 1
if (-not $src) { throw "No rag-security-benchmark\data\cache under $From; extract the Kaggle output there first." }
$src = $src.FullName
Write-Host "Kaggle output: $src"

function Copy-Tree([string]$From, [string]$To) {
    & robocopy $From $To /E /R:1 /W:1 /NFL /NDL /NJH /NP | Out-Host
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE) for $From" }
}

Copy-Tree (Join-Path $src "data\cache") (Join-Path $Repo "data\cache")
New-Item -ItemType Directory -Force -Path (Join-Path $Repo "data\queries") | Out-Null
Get-ChildItem (Join-Path $src "data\queries") -Filter "cases_auto_nq*" | Copy-Item -Destination (Join-Path $Repo "data\queries") -Force
Get-ChildItem (Join-Path $src "data") -Filter "nq_open_*" | Copy-Item -Destination (Join-Path $Repo "data") -Force
$kaggleRuns = Join-Path $src "results\raw"
if (Test-Path $kaggleRuns) { Copy-Tree $kaggleRuns (Join-Path $Repo "results\raw") }  # kept for reference

$emb = Get-ChildItem (Join-Path $Repo "data\cache") -Filter "emb_*.npy" | Sort-Object Length -Descending | Select-Object -First 1
$answers = (Get-ChildItem (Join-Path $Repo "data\cache\ollama") -Filter "*.json" -ErrorAction SilentlyContinue).Count
Write-Host ("Largest embedding file: {0} ({1:N1} GB); cached LLM answers: {2}" -f $emb.Name, ($emb.Length / 1GB), $answers)
if (-not (Test-Path (Join-Path $Repo "data\queries\cases_auto_nq.jsonl"))) { Write-Warning "cases_auto_nq.jsonl was not in the Kaggle output." }
