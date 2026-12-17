# One-time setup of the lab PC. Run in PowerShell **as Administrator**, from any folder:
#   powershell -ExecutionPolicy Bypass -File "<repo>\lab\setup_lab.ps1"
# It: writes lab/lab_config.ps1, makes the Python environment (.venv) with CUDA torch,
# downloads the Hugging Face models, pulls the Ollama models, stops sleep on AC power,
# and registers the two scheduled tasks (watchdog every 30 min, AnyDesk check every hour).
# Safe to run again; it skips what is already done.
param(
    [string]$AnyDeskId = "1912691771",   # the lab PC itself (home PC is 1295322044)
    [string]$StatusCopyTo = "",          # e.g. "G:\My Drive\lab_status" to see status.txt on Drive
    [switch]$SkipModels                  # skip the large downloads (Ollama and Hugging Face)
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path $PSScriptRoot -Parent

function Step([string]$Text) { Write-Host "`n==> $Text" -ForegroundColor Cyan }
function First-Existing([string[]]$Paths) { $Paths | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1 }

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this script in PowerShell as Administrator (right click > Run as administrator)."
}

Step "Checking the installed programs"
$Bash = First-Existing @("C:\Program Files\Git\bin\bash.exe", "C:\Program Files (x86)\Git\bin\bash.exe")
$OllamaExe = First-Existing @("$env:LOCALAPPDATA\Programs\Ollama\ollama.exe", "C:\Program Files\Ollama\ollama.exe")
$AnyDeskExe = First-Existing @("C:\Program Files (x86)\AnyDesk\AnyDesk.exe", "C:\Program Files\AnyDesk\AnyDesk.exe")
$missing = @()
if (-not $Bash) { $missing += "Git for Windows (Git Bash)" }
if (-not $OllamaExe) { $missing += "Ollama for Windows" }
if (-not $AnyDeskExe) { Write-Warning "AnyDesk (installed version) not found; the AnyDesk check will only log that." }
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { $missing += "Python 3.12 from python.org (with the py launcher)" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { $missing += "the NVIDIA driver (nvidia-smi)" }
if ($missing) { throw ("Install first: " + ($missing -join "; ")) }
& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

Step "Writing lab\lab_config.ps1"
$config = @"
# Written by setup_lab.ps1 on $(Get-Date -Format "yyyy-MM-dd"). Literal paths, because the
# scheduled tasks run without a logged-in desktop.
`$Repo = "$Repo"
`$Bash = "$Bash"
`$OllamaExe = "$OllamaExe"
`$OllamaModels = "$(if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { "$env:USERPROFILE\.ollama\models" })"
`$AnyDeskExe = "$AnyDeskExe"
`$AnyDeskId = "$AnyDeskId"
`$StallHours = 3
`$StatusCopyTo = "$StatusCopyTo"
`$LockAfterLogin = `$true   # at_login.ps1 locks the screen 90 s after VS Code opens
"@
Set-Content -Path (Join-Path $PSScriptRoot "lab_config.ps1") -Value $config -Encoding utf8

Step "Python environment (.venv) with CUDA torch"
$Python = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { & py -3.12 -m venv (Join-Path $Repo ".venv") }
& $Python -m pip install --upgrade pip
& $Python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "pip could not install CUDA torch (see the messages above)" }
& $Python -m pip install -r (Join-Path $PSScriptRoot "requirements-lab.txt")
if ($LASTEXITCODE -ne 0) { throw "pip could not install lab\requirements-lab.txt (see the messages above)" }
& $Python -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "torch cannot use the GPU; update the NVIDIA driver and run this script again." }

if (-not $SkipModels) {
    Step "Hugging Face models (into data\hf_home)"
    $env:HF_HOME = Join-Path $Repo "data\hf_home"
    $prefetch = @"
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
for name, cls in [("facebook/contriever", AutoModel), ("facebook/mcontriever-msmarco", AutoModel),
                  ("gpt2", AutoModelForCausalLM), ("bigscience/bloom-560m", AutoModelForCausalLM),
                  ("facebook/nllb-200-distilled-600M", AutoModelForSeq2SeqLM)]:
    AutoTokenizer.from_pretrained(name); cls.from_pretrained(name); print("ok", name)
"@
    & $Python -c $prefetch

    Step "Ollama models (about 30 GB)"
    try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 5 | Out-Null }
    catch { Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep -Seconds 15 }
    foreach ($model in "gemma3:27b", "gemma3:12b", "llama3.1:8b") { & $OllamaExe pull $model }
    & $OllamaExe list
}

Step "Ollama: the watchdog starts it, so the tray app should not start at login"
$startupLink = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\Ollama.lnk"
if (Test-Path $startupLink) {
    Rename-Item $startupLink "Ollama.lnk.disabled" -Force
    Write-Host "Renamed $startupLink to Ollama.lnk.disabled (rename it back to undo)."
}

Step "At login: open VS Code on the repo (lab\at_login.ps1)"
$loginLink = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\RAG-Lab-VSCode.lnk"
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($loginLink)
$shortcut.TargetPath = "powershell.exe"
$shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $PSScriptRoot "at_login.ps1")`""
$shortcut.WindowStyle = 7  # minimized
$shortcut.Save()
Write-Host "Made $loginLink (delete it to stop VS Code opening at login)."

Step "Power: never sleep or hibernate on AC power"
& powercfg /change standby-timeout-ac 0
& powercfg /change hibernate-timeout-ac 0

Step "Scheduled tasks (they run at startup even before anyone logs in)"
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
foreach ($task in @(@{ Name = "RAG-Watchdog"; Script = "watchdog.ps1"; Minutes = 30 },
                    @{ Name = "RAG-AnyDesk-Check"; Script = "anydesk_check.ps1"; Minutes = 60 })) {
    $action = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $PSScriptRoot $task.Script)`""
    $atStartup = New-ScheduledTaskTrigger -AtStartup
    $atStartup.Delay = "PT2M"  # let the network and the GPU driver come up first
    $repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) `
        -RepetitionInterval (New-TimeSpan -Minutes $task.Minutes)
    Register-ScheduledTask -TaskName $task.Name -Action $action -Trigger @($atStartup, $repeat) `
        -Principal $principal -Settings $settings -Force | Out-Null
    Write-Host "Registered $($task.Name) (every $($task.Minutes) min and at startup)"
}

Step "Done"
Write-Host "The watchdog starts the queue within 2 minutes. Check progress with:"
Write-Host "  powershell -File `"$PSScriptRoot\status.ps1`""
Write-Host "Still to do by hand: AnyDesk Unattended Access, auto-login and the BIOS power setting (INSTRUCTION.md, steps 5 and 6)."
