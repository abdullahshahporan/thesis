# Sets the AnyDesk Unattended Access password from the command line (run as Administrator).
# Asks for it hidden, so it is not saved in the PowerShell history the way "echo pw | AnyDesk.exe" is.
# Uses AnyDesk's documented "--set-password <permission profile>" (password read from stdin).
param([string]$PermissionProfile = "_full_access")  # AnyDesk 7+: the profile name; older versions take none
$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this in PowerShell as Administrator."
}
$exe = @("C:\Program Files (x86)\AnyDesk\AnyDesk.exe", "C:\Program Files\AnyDesk\AnyDesk.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { throw "Installed AnyDesk not found (the portable version cannot do unattended access)." }

function Read-Plain([string]$Prompt) {
    [Net.NetworkCredential]::new("", (Read-Host -Prompt $Prompt -AsSecureString)).Password
}
$pw = Read-Plain "New AnyDesk password (at least 12 characters)"
if ($pw.Length -lt 12) { throw "Too short: use at least 12 characters." }
if ($pw -ne (Read-Plain "Type it again")) { throw "The two passwords differ; nothing was changed." }

$pw | & $exe --set-password $PermissionProfile
$code = $LASTEXITCODE
$pw = $null
Write-Host "AnyDesk exit code: $code (0 = accepted)."
Write-Host "Check: AnyDesk > Settings > Security > Unattended Access shows a password, or connect from home."
