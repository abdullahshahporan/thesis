# Runs every hour and at startup (Task Scheduler task "RAG-AnyDesk-Check", made by setup_lab.ps1).
# Keeps AnyDesk reachable: the service must run and start with Windows, and AnyDesk must be
# online. Who may connect, and without anyone clicking Accept, is set once in AnyDesk itself:
# Unattended Access with a password, limited to your own AnyDesk ID (INSTRUCTION.md, step 6).
# This script never accepts connection requests. Log: lab/logs/anydesk.log.
$ErrorActionPreference = "Continue"
. "$PSScriptRoot\lab_config.ps1"
$Logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null

function Write-Log([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -Path (Join-Path $Logs "anydesk.log") -Value $line -Encoding utf8
}

function Get-AnyDeskStatus {
    return ((& $AnyDeskExe --get-status | Out-String).Trim())
}

$service = Get-Service -Name "AnyDesk*" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $service) {
    Write-Log "AnyDesk service not found: install AnyDesk (the installed version, not the portable one)"
    exit 1
}
if ($service.StartType -ne "Automatic") {
    Set-Service -Name $service.Name -StartupType Automatic
    Write-Log "AnyDesk service start type was $($service.StartType); set to Automatic"
}
if ($service.Status -ne "Running") {
    Start-Service -Name $service.Name
    Write-Log "AnyDesk service was $($service.Status); started it"
    Start-Sleep -Seconds 20
}

$id = (& $AnyDeskExe --get-id | Out-String).Trim()
$status = Get-AnyDeskStatus
if ($status -ne "online") {
    Restart-Service -Name $service.Name -Force
    Start-Sleep -Seconds 30
    $status = Get-AnyDeskStatus
    Write-Log "AnyDesk was not online; restarted the service, now: '$status'"
}
if ($id -ne $AnyDeskId) {
    Write-Log "WARNING: this PC's AnyDesk ID is '$id', not $AnyDeskId as set in lab_config.ps1"
}
Write-Log "AnyDesk id=$id status=$status"
