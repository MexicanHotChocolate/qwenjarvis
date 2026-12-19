@echo off
rem ============================================================================
rem  run_jarvis.bat - one-click launcher for Jarvis (Windows 11)
rem
rem   [1/7] Desktop shortcut for the Jarvis Chrome profile (created once)
rem   [2/7] Python 3.11+ on PATH
rem   [3/7] .venv (rebuilt when broken or created in another folder, e.g. OneDrive)
rem   [4/7] requirements.txt (reinstalled quietly, only when it changes)
rem   [5/7] Ollama server (started when not running)
rem   [6/7] Model menu (the chosen model is pulled when missing)
rem   [7/7] Chrome debug session on port 9222 (via launch_jarvis_chrome.bat)
rem   then: python main.py --model <choice>; pauses only when something fails.
rem
rem  "run_jarvis.bat 2" picks menu option 2 without asking.
rem  Every path is built from "%~dp0", so the folder may contain spaces.
rem ============================================================================
setlocal EnableExtensions DisableDelayedExpansion
rem "<nul": chcp (like find.exe and activate.bat below) would otherwise swallow piped input.
chcp 65001 <nul >nul
title Jarvis - local autonomous agent
cd /d "%~dp0"

set "HERE=%~dp0"
set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "PIP_LOG=%~dp0.venv\pip-install.log"
set "FIND_EXE=%SystemRoot%\System32\find.exe"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

rem Models offered by the menu.
set "MODEL_FAST=qwen2.5:7b"
set "MODEL_ACCURATE=qwen2.5:14b"

rem Endpoints from .env (defaults match config.py); real environment variables win.
set "OLLAMA_URL=http://127.0.0.1:11434"
set "CHROME_PORT=9222"
if exist "%~dp0.env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%~dp0.env") do (
        if /i "%%A"=="OLLAMA_ENDPOINT" if not "%%~B"=="" set "OLLAMA_URL=%%~B"
        if /i "%%A"=="CHROME_DEBUG_PORT" if not "%%~B"=="" set "CHROME_PORT=%%~B"
    )
)
if defined OLLAMA_ENDPOINT set "OLLAMA_URL=%OLLAMA_ENDPOINT%"
if defined CHROME_DEBUG_PORT set "CHROME_PORT=%CHROME_DEBUG_PORT%"
if "%OLLAMA_URL:~-1%"=="/" set "OLLAMA_URL=%OLLAMA_URL:~0,-1%"

echo.
echo  ==========================================
echo    J A R V I S  -  local autonomous agent
echo  ==========================================
echo.

rem --- [1/7] Desktop shortcut --------------------------------------------------
rem The Desktop may be redirected (OneDrive), so PowerShell resolves the real folder.
rem Set JARVIS_SHORTCUT_DIR to put the shortcut somewhere else.
set "HERE_PS=%HERE:'=''%"
set "CHROME_ICON="
for %%P in ("%ProgramFiles%\Google\Chrome\Application\chrome.exe" "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" "%LocalAppData%\Google\Chrome\Application\chrome.exe") do if not defined CHROME_ICON if exist "%%~P" set "CHROME_ICON=%%~P"
set "CHROME_ICON_PS="
if defined CHROME_ICON set "CHROME_ICON_PS=%CHROME_ICON:'=''%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$dir = if ($env:JARVIS_SHORTCUT_DIR) { $env:JARVIS_SHORTCUT_DIR } else { [Environment]::GetFolderPath('Desktop') }; $lnk = Join-Path $dir 'Jarvis Chrome (Debug Profile).lnk'; if (Test-Path -LiteralPath $lnk) { Write-Output '[1/7] Desktop shortcut already exists.' } else { $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk); $s.TargetPath = '%HERE_PS%launch_jarvis_chrome.bat'; $s.WorkingDirectory = '%HERE_PS%'; $s.WindowStyle = 7; $s.Description = 'Open the Jarvis Chrome profile with remote debugging'; if ('%CHROME_ICON_PS%') { $s.IconLocation = '%CHROME_ICON_PS%,0' }; $s.Save(); Write-Output ('[1/7] Created desktop shortcut: ' + $lnk) }" <nul
if errorlevel 1 echo [WARN] Could not create the desktop shortcut; launch_jarvis_chrome.bat still works on its own.
rem ("<nul" on PowerShell and find.exe stops them from swallowing piped input meant for the model menu.)

rem --- [2/7] Python 3.11+ --------------------------------------------------------
set "PY_CMD="
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set "PY_CMD=python"
if not defined PY_CMD py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set "PY_CMD=py -3"
if not defined PY_CMD (
    echo [ERROR] Python 3.11 or newer was not found on PATH.
    echo         Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    goto :fail
)
set "PY_VERSION=unknown"
for /f "tokens=2" %%V in ('%PY_CMD% --version 2^>^&1') do set "PY_VERSION=%%V"
echo [2/7] Python %PY_VERSION% found.

rem --- [3/7] Virtual environment ---------------------------------------------------
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys" >nul 2>&1 || (
        echo [3/7] The existing .venv is broken; rebuilding it...
        rmdir /s /q "%VENV_DIR%"
    )
)
rem A venv copied from another folder still points there (activate.bat hard-codes its path).
if exist "%VENV_DIR%\Scripts\activate.bat" (
    "%FIND_EXE%" /i "VIRTUAL_ENV=%VENV_DIR%" "%VENV_DIR%\Scripts\activate.bat" <nul >nul 2>&1 || (
        echo [3/7] .venv was created in another folder ^(for example OneDrive^); rebuilding it here...
        rmdir /s /q "%VENV_DIR%"
    )
)
if exist "%VENV_PY%" (
    echo [3/7] Virtual environment found.
) else (
    if exist "%VENV_DIR%" rmdir /s /q "%VENV_DIR%"
    echo [3/7] Creating the virtual environment in .venv ...
    %PY_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Could not create the virtual environment.
        goto :fail
    )
)
call "%VENV_DIR%\Scripts\activate.bat" <nul
if not defined VIRTUAL_ENV (
    echo [ERROR] Could not activate .venv.
    goto :fail
)

rem --- [4/7] Dependencies (reinstalled only when requirements.txt changes) ----------
set "REQ_HASH="
set "OLD_HASH="
rem Python writes the hash to a file: parsing its output with "for /f" trips over cmd's quote stripping.
"%VENV_PY%" -c "import hashlib, pathlib; pathlib.Path('.venv', '.requirements.new').write_text(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())"
if exist "%VENV_DIR%\.requirements.new" set /p REQ_HASH=<"%VENV_DIR%\.requirements.new"
if exist "%VENV_DIR%\.requirements.sha256" set /p OLD_HASH=<"%VENV_DIR%\.requirements.sha256"
if defined REQ_HASH if "%REQ_HASH%"=="%OLD_HASH%" (
    echo [4/7] Dependencies are up to date.
    goto :deps_ok
)
echo [4/7] Installing dependencies quietly (the first run takes a few minutes)...
"%VENV_PY%" -m pip install --upgrade pip --quiet >"%PIP_LOG%" 2>&1
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt" --quiet >>"%PIP_LOG%" 2>&1
if errorlevel 1 (
    echo [ERROR] Installing requirements.txt failed. Last lines of .venv\pip-install.log:
    powershell -NoProfile -Command "Get-Content -LiteralPath '%PIP_LOG%' -Tail 15" <nul
    goto :fail
)
if exist "%VENV_DIR%\.requirements.new" move /y "%VENV_DIR%\.requirements.new" "%VENV_DIR%\.requirements.sha256" >nul
echo [4/7] Dependencies installed.
:deps_ok

rem --- [5/7] Ollama server --------------------------------------------------------
where ollama >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Ollama is not installed or not on PATH. Install it from https://ollama.com/download
    goto :fail
)
set "OLLAMA_HOST=%OLLAMA_URL%"
call :ollama_alive && goto :ollama_ok
echo [5/7] Ollama is not running; starting "ollama serve"...
start "Ollama" /min ollama serve
call :sleep 4
set /a OLLAMA_WAIT=0
:wait_ollama
call :ollama_alive && goto :ollama_ok
set /a OLLAMA_WAIT+=1
if %OLLAMA_WAIT% geq 26 (
    echo [ERROR] Ollama did not answer at %OLLAMA_URL% within 30 seconds.
    goto :fail
)
call :sleep 1
goto :wait_ollama
:ollama_ok
echo [5/7] Ollama is reachable at %OLLAMA_URL%.

rem --- [6/7] Model for this session ------------------------------------------------
set "MODEL_CHOICE=%~1"
if defined MODEL_CHOICE goto :check_choice
:ask_model
echo.
echo ======================================================
echo  Select Model for this Session:
echo  [1] %MODEL_ACCURATE% (Recommended - higher reasoning; ~9GB, fits 12GB+ VRAM at 8K ctx)
echo  [2] %MODEL_FAST%  (Lighter/faster fallback - lower VRAM)
echo ======================================================
set "MODEL_CHOICE="
set /p "MODEL_CHOICE=Enter selection [1 or 2] (Default is 1): "
:check_choice
if not defined MODEL_CHOICE set "MODEL_CHOICE=1"
set "MODEL_CHOICE=%MODEL_CHOICE: =%"
if not defined MODEL_CHOICE set "MODEL_CHOICE=1"
if "%MODEL_CHOICE%"=="1" (set "JARVIS_MODEL=%MODEL_ACCURATE%" & goto :model_chosen)
if "%MODEL_CHOICE%"=="2" (set "JARVIS_MODEL=%MODEL_FAST%" & goto :model_chosen)
echo Please type 1 or 2.
set "MODEL_CHOICE="
goto :ask_model
:model_chosen
echo.
echo [6/7] Model for this session: %JARVIS_MODEL%
ollama list 2>nul | findstr /b /i /c:"%JARVIS_MODEL% " >nul
if not errorlevel 1 goto :model_ok
set "MODEL_SIZE_NOTE="
if /i "%JARVIS_MODEL%"=="%MODEL_ACCURATE%" set "MODEL_SIZE_NOTE= (about 9 GB)"
echo       %JARVIS_MODEL% is not downloaded yet%MODEL_SIZE_NOTE%; pulling it now...
ollama pull %JARVIS_MODEL%
if errorlevel 1 (
    echo [ERROR] "ollama pull %JARVIS_MODEL%" failed.
    goto :fail
)
:model_ok
echo       %JARVIS_MODEL% is available.

rem --- [7/7] Chrome debug session ------------------------------------------------------
call :chrome_alive && goto :chrome_ok
echo [7/7] Chrome is not listening on port %CHROME_PORT%; opening it with launch_jarvis_chrome.bat...
call "%~dp0launch_jarvis_chrome.bat"
set /a CHROME_WAIT=0
:wait_chrome
call :sleep 1
call :chrome_alive && goto :chrome_ok
set /a CHROME_WAIT+=1
if %CHROME_WAIT% lss 20 goto :wait_chrome
echo       Chrome did not open its debug port; asking Jarvis for a diagnosis...
"%VENV_PY%" -m core.browser_manager
if errorlevel 1 (
    echo [ERROR] Chrome could not be started with remote debugging; see the message above.
    goto :fail
)
:chrome_ok
echo [7/7] Chrome DevTools is active on port %CHROME_PORT%.

rem --- Run --------------------------------------------------------------------------
echo.
echo Starting Jarvis with %JARVIS_MODEL%. Type "exit" to quit.
echo.
"%VENV_PY%" "%~dp0main.py" --model "%JARVIS_MODEL%"
set "EXIT_CODE=%ERRORLEVEL%"
if "%EXIT_CODE%"=="0" goto :clean_exit
if "%EXIT_CODE%"=="130" goto :clean_exit
echo.
echo [ERROR] Jarvis stopped unexpectedly (exit code %EXIT_CODE%).
goto :fail

:clean_exit
echo.
echo Jarvis shut down cleanly.
endlocal
exit /b 0

:fail
echo.
echo Jarvis stopped because of the error above. Fix the cause, then run run_jarvis.bat again.
pause
endlocal
exit /b 1

rem --- Helpers --------------------------------------------------------------------------
:ollama_alive
curl -s -f -o nul -m 3 "%OLLAMA_URL%/api/tags" >nul 2>&1
exit /b %ERRORLEVEL%

:chrome_alive
curl -s -f -o nul -m 2 "http://127.0.0.1:%CHROME_PORT%/json/version" >nul 2>&1
exit /b %ERRORLEVEL%

:sleep
timeout /t %~1 /nobreak >nul 2>&1 && exit /b 0
rem timeout refuses to run when stdin is redirected; fall back to ping.
set /a "PING_COUNT=%~1 + 1"
ping -n %PING_COUNT% 127.0.0.1 >nul
exit /b 0
