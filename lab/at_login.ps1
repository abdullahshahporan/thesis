# Runs at login (Startup folder shortcut made by setup_lab.ps1). Opens VS Code on the repo; the
# folder's .vscode/tasks.json then shows the live status. It only shows: the scheduled
# watchdog runs the queue, so nothing here starts a second run.
# With auto-login on, it locks the screen afterwards so people at the lab cannot use the account.
$Logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$config = Join-Path $PSScriptRoot "lab_config.ps1"
$LockAfterLogin = $true
if (Test-Path $config) { . $config }
$Repo = Split-Path $PSScriptRoot -Parent

$code = @("$env:LOCALAPPDATA\Programs\Microsoft VS Code\Code.exe", "C:\Program Files\Microsoft VS Code\Code.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
if ($code) {
    Start-Process -FilePath $code -ArgumentList "`"$Repo`""
    Add-Content (Join-Path $Logs "watchdog.log") "$stamp at_login: opened VS Code on $Repo"
} else {
    Add-Content (Join-Path $Logs "watchdog.log") "$stamp at_login: VS Code not found, not opened"
}
if ($LockAfterLogin) {
    Start-Sleep -Seconds 90   # time for VS Code and its status task to open
    rundll32.exe user32.dll,LockWorkStation
}
