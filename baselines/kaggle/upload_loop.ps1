# Runs `run.py upload-data` detached from any terminal / Claude session and
# retries until it succeeds (the Kaggle CLI skips files that are already sent).
# Progress: kaggle\upload.log   Stop: delete kaggle\upload.pid's process tree
#   taskkill /PID (Get-Content kaggle\upload.pid) /T /F
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot          # ...\projet\nnunet
Set-Location $root
$log = Join-Path $PSScriptRoot 'upload.log'
$PID | Out-File -Encoding ascii (Join-Path $PSScriptRoot 'upload.pid')
$env:PYTHONUNBUFFERED = '1'
$maxAttempts = 8

for ($n = 1; $n -le $maxAttempts; $n++) {
    cmd /c "echo === attempt $n/$maxAttempts %DATE% %TIME% ===>> `"$log`""
    cmd /c "py -3.11 kaggle\run.py upload-data >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    cmd /c "echo exit: $code >> `"$log`""
    if ($code -eq 0) { break }
    Start-Sleep -Seconds 120
}
cmd /c "echo === upload_loop finished (last exit $code) %DATE% %TIME% ===>> `"$log`""
Remove-Item (Join-Path $PSScriptRoot 'upload.pid') -ErrorAction SilentlyContinue
