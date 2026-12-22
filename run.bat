@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\pythonw.exe" (
    echo ExamReader Python environment is missing: .venv\Scripts\pythonw.exe
    popd
    exit /b 1
)

powershell.exe -NoProfile -NonInteractive -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "foreach ($name in 'GEMINI_API_KEY', 'DEPLOY_API_KEY') {" ^
    "    $value = [Environment]::GetEnvironmentVariable($name, 'User');" ^
    "    if ([string]::IsNullOrWhiteSpace($value)) { $value = [Environment]::GetEnvironmentVariable($name, 'Machine') };" ^
    "    [Environment]::SetEnvironmentVariable($name, $value, 'Process');" ^
    "    if ([string]::IsNullOrWhiteSpace($value)) { Write-Warning ($name + ' is not set in Windows') }" ^
    "};" ^
    "Start-Process -FilePath (Join-Path $PWD '.venv\Scripts\pythonw.exe') -ArgumentList '-m','examreader','view' -WorkingDirectory $PWD.Path -WindowStyle Normal"

set "examreader_exit=%ERRORLEVEL%"
popd
exit /b %examreader_exit%
