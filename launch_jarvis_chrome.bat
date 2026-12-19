@echo off
rem ============================================================================
rem  launch_jarvis_chrome.bat - open the Jarvis Chrome profile on its own
rem
rem  Starts Chrome with remote debugging and the dedicated Jarvis profile, without
rem  the agent. Use it to sign in to Google, Outlook,
rem  YouTube and Gemini; Jarvis attaches to this same browser later.
rem  Settings come from .env when present (same names as config.py).
rem ============================================================================
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"

set "CHROME_EXE="
set "CHROME_PROFILE=C:\JarvisChromeProfile"
set "CHROME_PORT=9222"
if exist ".env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
        if /i "%%A"=="CHROME_BINARY_PATH" if not "%%~B"=="" set "CHROME_EXE=%%~B"
        if /i "%%A"=="CHROME_PROFILE_DIR" if not "%%~B"=="" set "CHROME_PROFILE=%%~B"
        if /i "%%A"=="CHROME_DEBUG_PORT" if not "%%~B"=="" set "CHROME_PORT=%%~B"
    )
)
rem Real environment variables win over .env, exactly as in config.py.
if defined CHROME_BINARY_PATH set "CHROME_EXE=%CHROME_BINARY_PATH%"
if defined CHROME_PROFILE_DIR set "CHROME_PROFILE=%CHROME_PROFILE_DIR%"
if defined CHROME_DEBUG_PORT set "CHROME_PORT=%CHROME_DEBUG_PORT%"
rem Expand variables such as %USERPROFILE% written inside .env values.
if defined CHROME_EXE call set "CHROME_EXE=%CHROME_EXE%"
call set "CHROME_PROFILE=%CHROME_PROFILE%"

if defined CHROME_EXE if not exist "%CHROME_EXE%" set "CHROME_EXE="
if not defined CHROME_EXE if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "CHROME_EXE=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not defined CHROME_EXE if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "CHROME_EXE=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if not defined CHROME_EXE if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" set "CHROME_EXE=%LocalAppData%\Google\Chrome\Application\chrome.exe"
if not defined CHROME_EXE (
    echo [ERROR] Google Chrome was not found. Install it or set CHROME_BINARY_PATH in .env.
    pause
    exit /b 1
)

rem Same flags Jarvis uses when it launches Chrome itself (core\browser_manager.py).
start "" "%CHROME_EXE%" --remote-debugging-port=%CHROME_PORT% --user-data-dir="%CHROME_PROFILE%" --no-first-run --no-default-browser-check --disable-background-timer-throttling --disable-backgrounding-occluded-windows --disable-renderer-backgrounding
exit /b 0
