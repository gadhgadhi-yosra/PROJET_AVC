# Registers the scheduled task that runs launch_opt.py at 01:05 on 2026-11-21 (just after the Kaggle GPU quota
# refresh at 00:00 UTC). Windowless (pythonw), may wake the laptop, runs on battery, no time limit, restarts
# up to 5 times if it crashes (launch_opt_state.json prevents pushing anything twice).
# Run:      powershell -ExecutionPolicy Bypass -File kaggle\register_opt_task.ps1
# Progress: Get-Content kaggle\launch_opt.log -Tail 20
# Cancel:   Unregister-ScheduledTask -TaskName atlas3-kaggle-opt -Confirm:$false
$root = Split-Path -Parent $PSScriptRoot   # the folder that contains kaggle/
$py = Join-Path (Split-Path -Parent (& py -3.11 -c "import sys; print(sys.executable)")) "pythonw.exe"
if (-not (Test-Path $py)) { throw "pythonw not found: $py" }
$act = New-ScheduledTaskAction -Execute $py -Argument ('"' + (Join-Path $PSScriptRoot "launch_opt.py") + '"') `
    -WorkingDirectory $root
$at = [datetime]"2026-11-21T01:05:00"
if ($at -lt (Get-Date)) { $at = (Get-Date).AddMinutes(1) }  # fixed time already passed -> start in 1 min
$trg = New-ScheduledTaskTrigger -Once -At $at
$set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -WakeToRun `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "atlas3-kaggle-opt" -Action $act -Trigger $trg -Settings $set -Force `
    -Description "Kaggle nnU-Net opt round: smoke test, then opt-unet + opt-resenc (kaggle/launch_opt.py)" | Out-Null
Get-ScheduledTask -TaskName "atlas3-kaggle-opt" | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
