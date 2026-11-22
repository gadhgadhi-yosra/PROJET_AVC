# Waits for the final Kaggle runs, then fetches each one and logs it (metrics + model) to MLflow.
# Run as scheduled task 'atlas3-kaggle-watch'; log in kaggle/watch_<run>.log. Retries on network errors.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)   # projet/nnunet
$runs = @("final-unet", "final-resenc")
$jobs = foreach ($r in $runs) {
    Start-Job -Name $r -ArgumentList $r, (Get-Location).Path -ScriptBlock {
        param($r, $dir)
        Set-Location $dir
        $log = "kaggle\watch_$r.log"
        for ($i = 1; $i -le 30; $i++) {
            "=== attempt $i $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
            $out = & py -3.11 kaggle/run.py watch $r --every 10 2>&1 | ForEach-Object { "$_" }
            $out | Out-File $log -Append -Encoding utf8
            if (($out -join "`n") -match "mlflow: \d+ final metrics logged") { "=== done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8; return }
            Start-Sleep 300   # network error, MLflow down, laptop asleep... try again in 5 min
        }
    }
}
$jobs | Wait-Job | Out-Null
"watch_finals finished $(Get-Date -Format s)" | Out-File "kaggle\watch_finals.log" -Append -Encoding utf8
