$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Project Python environment is missing. See app/README.md for setup.' }
$appUrl = 'http://127.0.0.1:8765'
$alreadyRunning = $false
try { $health = Invoke-RestMethod -Uri "$appUrl/api/health" -TimeoutSec 2; $alreadyRunning = $health.app -eq 'attendance-studio' } catch { }
if (-not $alreadyRunning) {
    $logFolder = Join-Path $projectRoot 'app\data'
    New-Item -ItemType Directory -Force -Path $logFolder | Out-Null
    Start-Process -FilePath $pythonPath -ArgumentList @('-m', 'app.server') -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logFolder 'server.log') -RedirectStandardError (Join-Path $logFolder 'server_error.log') | Out-Null
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 500
        try { $health = Invoke-RestMethod -Uri "$appUrl/api/health" -TimeoutSec 1; if ($health.app -eq 'attendance-studio') { $ready = $true; break } } catch { }
    }
    if (-not $ready) { throw "Attendance Studio did not start. Check $logFolder\server_error.log" }
}
Start-Process $appUrl
