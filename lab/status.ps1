# Progress report: run it any time (powershell -File lab\status.ps1). The watchdog also writes
# its output to lab/logs/status.txt every 30 minutes.
$ErrorActionPreference = "SilentlyContinue"
. "$PSScriptRoot\lab_config.ps1"
$State = Join-Path $PSScriptRoot "state"
$Logs = Join-Path $PSScriptRoot "logs"

function Get-Tail([string]$Path, [int]$Count) {
    # Reads a file another process is still writing.
    try {
        $stream = [System.IO.File]::Open($Path, "Open", "Read", "ReadWrite,Delete")
        $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
        $lines = $reader.ReadToEnd() -split "`r?`n" | Where-Object { $_ -ne "" }
        $reader.Dispose()
        return $lines | Select-Object -Last $Count
    } catch { return @("(cannot read $Path)") }
}

"=== Lab status {0} ===" -f (Get-Date -Format "yyyy-MM-dd HH:mm")
$queuePid = (Get-Content (Join-Path $State "queue.winpid") -ErrorAction SilentlyContinue | Select-Object -First 1)
$alive = $queuePid -and (Get-Process -Id ([int]$queuePid) -ErrorAction SilentlyContinue)
"Queue: {0}; current job: {1}" -f $(if ($alive) { "running (pid $queuePid)" } else { "not running" }),
    $(Get-Content (Join-Path $State "current_job") -ErrorAction SilentlyContinue | Select-Object -First 1)
foreach ($flag in "PAUSE", "FINISHED", "ALL_DONE") {
    if (Test-Path (Join-Path $State $flag)) { "Flag: $flag" }
}
"Done jobs: " + ((Get-ChildItem $State -Filter *.done | ForEach-Object { $_.BaseName }) -join ", ")
Get-ChildItem $State -Filter *.fails | ForEach-Object { "Failed job: {0} ({1} times)" -f $_.BaseName, (Get-Content $_.FullName) }

""
"Run                          cases  clean  attack (2 per question)"
Get-ChildItem (Join-Path $Repo "results\raw") -Directory -Filter "lab_*" | ForEach-Object {
    $cases = 0
    $manifest = Join-Path $_.FullName "clean\manifest.json"
    if (Test-Path $manifest) { $cases = ((Get-Content $manifest -Raw | ConvertFrom-Json).case_ids).Count }
    $clean = (Get-ChildItem (Join-Path $_.FullName "clean\records") -Filter "*_clean.json").Count
    $attack = (Get-ChildItem (Join-Path $_.FullName "attack\records") -Filter "*_42.json").Count
    "{0,-28} {1,5}  {2,5}  {3,6}" -f $_.Name, $cases, $clean, $attack
}

""
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    "GPU (use %, memory, temperature): " + ((& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader) -join " ")
}
$drive = (Get-Item $Repo).PSDrive
"Disk {0}: {1:N0} GB free" -f $drive.Name, ($drive.Free / 1GB)
"AnyDesk: " + ((Get-Content (Join-Path $Logs "anydesk.log") -ErrorAction SilentlyContinue | Select-Object -Last 1))

""
"--- queue.log (last 8) ---"
Get-Tail (Join-Path $Logs "queue.log") 8
$job = Get-Content (Join-Path $State "current_job") -ErrorAction SilentlyContinue | Select-Object -First 1
if ($job) {
    ""
    "--- $job.log (last 8) ---"
    Get-Tail (Join-Path $Logs "$job.log") 8
}
