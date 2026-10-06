param([switch]$NoZmq)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $projectRoot)
Set-Location -LiteralPath $projectRoot
$pythonCommand = Get-Command python -ErrorAction Stop
$venvPython = Join-Path $workspaceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    & $pythonCommand.Source -m venv (Join-Path $workspaceRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python virtual environment' }
}
& $venvPython -m pip install -r requirements.txt -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw 'Failed to install development dependencies' }

$toolRoot = Join-Path $workspaceRoot '.tools'
$toolBin = Join-Path $toolRoot 'w64devkit\bin'
$compilerPath = Join-Path $toolBin 'g++.exe'
if (-not (Test-Path -LiteralPath $compilerPath)) {
    New-Item -ItemType Directory -Force -Path $toolRoot | Out-Null
    $archivePath = Join-Path $toolRoot 'w64devkit-x64-2.4.0.7z.exe'
    if (-not (Test-Path -LiteralPath $archivePath)) {
        Invoke-WebRequest -Uri 'https://github.com/skeeto/w64devkit/releases/download/v2.4.0/w64devkit-x64-2.4.0.7z.exe' -OutFile $archivePath
    }
    $expectedHash = '80678c29a56982d7d3b342f12a0060157df5654c38d82d4adc40704070d6aafb'
    if ((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
        throw 'Portable compiler archive checksum mismatch'
    }
    $extractor = Start-Process -FilePath $archivePath -ArgumentList @('-y', ('-o"' + $toolRoot + '"')) -WindowStyle Hidden -PassThru -Wait
    if ($extractor.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $compilerPath)) { throw 'Portable compiler extraction failed' }
}
$env:PATH = $toolBin + ';' + (Join-Path $workspaceRoot '.venv\Scripts') + ';' + $env:PATH
$cmakePath = Join-Path $workspaceRoot '.venv\Scripts\cmake.exe'
$ctestPath = Join-Path $workspaceRoot '.venv\Scripts\ctest.exe'
$zmqSetting = if ($NoZmq) { 'OFF' } else { 'ON' }
& $cmakePath -S $workspaceRoot -B (Join-Path $workspaceRoot 'build') -G Ninja -DCMAKE_BUILD_TYPE=Release ('-DCMAKE_C_COMPILER=' + (Join-Path $toolBin 'gcc.exe')) ('-DCMAKE_CXX_COMPILER=' + $compilerPath) ('-DTRACKING_ENABLE_ZMQ=' + $zmqSetting)
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
& $cmakePath --build (Join-Path $workspaceRoot 'build') --parallel 4
if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }
& $ctestPath --test-dir (Join-Path $workspaceRoot 'build') --output-on-failure
if ($LASTEXITCODE -ne 0) { throw 'Tracker tests failed' }
Write-Output 'SG-4 build and tests passed. From the workspace run: .\.venv\Scripts\python.exe modules\sg4_tracking\tools\run_demo.py --video'

