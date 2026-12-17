# Runs every 30 minutes and at startup (Task Scheduler task "RAG-Watchdog", made by setup_lab.ps1).
# 1. Starts Ollama if it does not answer.  2. Starts lab/queue.sh if it is not running.
# 3. Restarts the queue if its log has not grown for $StallHours.  4. Writes lab/logs/status.txt.
# Pause: create lab/state/PAUSE (the watchdog then starts nothing). Logs: lab/logs/watchdog.log.
$ErrorActionPreference = "Continue"
. "$PSScriptRoot\lab_config.ps1"
$State = Join-Path $PSScriptRoot "state"
$Logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $State, $Logs | Out-Null

function Write-Log([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -Path (Join-Path $Logs "watchdog.log") -Value $line -Encoding utf8
}

# Started through WMI, so the process is not a child of this scheduled task and keeps
# running when the task ends.
function Start-Detached([string]$CommandLine, [string]$Directory) {
    $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $CommandLine; CurrentDirectory = $Directory; ProcessStartupInformation = $startup }
    if ($result.ReturnValue -ne 0) {
        Write-Log "could not start: $CommandLine (WMI code $($result.ReturnValue))"
        return $null
    }
    return $result.ProcessId
}

function Test-Ollama {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 10 | Out-Null; return $true }
    catch { return $false }
}

# Size of a file another process is writing (the directory entry can lag behind).
function Get-LiveSize([string]$Path) {
    try {
        $stream = [System.IO.File]::Open($Path, "Open", "Read", "ReadWrite,Delete")
        try { return $stream.Length } finally { $stream.Dispose() }
    } catch { return -1 }
}

if (Test-Path (Join-Path $State "PAUSE")) {
    Write-Log "paused (lab/state/PAUSE exists); nothing started"
    exit 0
}

if (-not (Test-Ollama)) {
    $ollamaLog = Join-Path $Logs "ollama.log"
    $cmd = "cmd.exe /s /c `"set OLLAMA_MODELS=$OllamaModels&& set OLLAMA_MAX_LOADED_MODELS=1&& " +
           "set OLLAMA_KEEP_ALIVE=10m&& `"$OllamaExe`" serve >> `"$ollamaLog`" 2>&1`""
    $id = Start-Detached $cmd $Repo
    Write-Log "Ollama was not answering; started it (pid $id)"
    for ($i = 0; $i -lt 12 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 10 }
    if (-not (Test-Ollama)) { Write-Log "Ollama still not answering after 2 minutes; see lab/logs/ollama.log" }
}

$finished = Test-Path (Join-Path $State "FINISHED")
$running = $false
$pidFile = Join-Path $State "queue.winpid"
if (Test-Path $pidFile) {
    $queuePid = [int]((Get-Content $pidFile -Raw).Trim())
    $process = Get-Process -Id $queuePid -ErrorAction SilentlyContinue
    $running = [bool]($process -and $process.ProcessName -eq "bash")
}

if ($running) {
    # Stall check: the current job's log must grow at least once every $StallHours.
    $job = (Get-Content (Join-Path $State "current_job") -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($job) {
        $size = Get-LiveSize (Join-Path $Logs "$job.log")
        $mark = Join-Path $State "progress.txt"
        $prev = if (Test-Path $mark) { (Get-Content $mark -Raw).Trim().Split("|") } else { @() }
        if ($prev.Count -eq 3 -and $prev[0] -eq $job -and [long]$prev[1] -eq $size) {
            $hours = ((Get-Date) - [datetime]::FromFileTime([long]$prev[2])).TotalHours
            if ($hours -gt $StallHours) {
                Write-Log ("STALL: {0}.log has not grown for {1:N1} h; killing the queue (pid {2}) to restart it" -f $job, $hours, $queuePid)
                & taskkill.exe /PID $queuePid /T /F | Out-Null
                Remove-Item $mark -ErrorAction SilentlyContinue
                $running = $false
            }
        } else {
            Set-Content -Path $mark -Value ("{0}|{1}|{2}" -f $job, $size, (Get-Date).ToFileTime()) -Encoding ascii
        }
    }
}

if (-not $running -and -not $finished) {
    $id = Start-Detached "`"$Bash`" lab/queue.sh" $Repo
    Write-Log "queue was not running; started lab/queue.sh (pid $id)"
} elseif ($running) {
    Write-Log "queue running (pid $queuePid)"
} else {
    Write-Log "queue finished (lab/state/FINISHED); nothing to start"
}

try {
    & (Join-Path $PSScriptRoot "status.ps1") | Out-File -FilePath (Join-Path $Logs "status.txt") -Encoding utf8
    if ($StatusCopyTo) {
        New-Item -ItemType Directory -Force -Path $StatusCopyTo | Out-Null
        Copy-Item (Join-Path $Logs "status.txt") (Join-Path $StatusCopyTo "lab_status.txt") -Force
    }
} catch { Write-Log "status report failed: $_" }
