@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 (
    echo Proje klasoru acilamadi.
    pause
    exit /b 1
)

if not exist "pyproject.toml" goto :missing_project
if not exist "src\examreader\__main__.py" goto :missing_project

echo ExamReader kurulumu
set "version_check=import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if not exist ".venv\Scripts\pythonw.exe" goto :prepare_python
".venv\Scripts\python.exe" -c "import tkinter, pip; %version_check%" >nul 2>&1
if not errorlevel 1 goto :install_project

:prepare_python
call :find_python
if not errorlevel 1 goto :create_venv
where.exe winget.exe >nul 2>&1
if errorlevel 1 goto :missing_python
echo Python 3.12 kuruluyor...
winget.exe install --id Python.Python.3.12 --exact --source winget --scope user --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto :missing_python
call :find_python
if errorlevel 1 goto :missing_python

:create_venv
if exist ".venv" (
    call :backup_venv
    if errorlevel 1 goto :failed
)
echo Python ortami olusturuluyor...
%python_command% -m venv .venv
if errorlevel 1 goto :failed

:install_project
echo ExamReader ve bagimliliklari kuruluyor...
".venv\Scripts\python.exe" -m pip install --timeout 15 --retries 2 -e .
if errorlevel 1 goto :failed
if not exist ".venv\Scripts\pythonw.exe" goto :failed
".venv\Scripts\python.exe" -m examreader --help >nul
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -c "import tkinter; from examreader import viewer"
if errorlevel 1 goto :failed

echo Kurulum tamamlandi. ExamReader'i acmak icin run.bat dosyasini calistirin.
popd
if /i not "%~1"=="/nopause" pause
exit /b 0

:missing_project
echo Proje dosyalari eksik. kurulum.bat dosyasini ExamReader klasorunden calistirin.
goto :failed

:missing_python
echo Tkinter destekli Python 3.12 bulunamadi veya WinGet kurulumu basarisiz oldu.
echo Python 3.12'yi kurup kurulum.bat dosyasini yeniden calistirin.
goto :failed

:failed
echo Kurulum tamamlanamadi. Yukaridaki hata mesajini kontrol edin.
popd
if /i not "%~1"=="/nopause" pause
exit /b 1

:backup_venv
set "backup_name=.venv-eski-%RANDOM%-%RANDOM%"
if exist "%backup_name%" goto :backup_venv
ren ".venv" "%backup_name%"
if errorlevel 1 exit /b 1
echo Kullanilamayan Python ortami "%backup_name%" olarak saklandi.
exit /b 0

:find_python
for %%P in ("%LocalAppData%\Programs\Python\Python312\python.exe" "%LocalAppData%\Python\pythoncore-3.12-64\python.exe" "%ProgramFiles%\Python312\python.exe") do (
    if exist "%%~P" (
        "%%~P" -c "import tkinter, venv; %version_check%" >nul 2>&1
        if not errorlevel 1 (
            set python_command="%%~P"
            exit /b 0
        )
    )
)
py -3.12 -c "import tkinter, venv; %version_check%" >nul 2>&1
if not errorlevel 1 (
    set "python_command=py -3.12"
    exit /b 0
)
exit /b 1
