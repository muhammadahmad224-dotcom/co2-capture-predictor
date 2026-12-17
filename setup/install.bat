@echo off
rem Double-click installer for Windows. It hands over to install.ps1, which
rem finds a suitable Python 3.9+ and runs scripts\install.py.
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
if errorlevel 1 (
    echo.
    echo Installation failed. Review the message above.
    pause
    exit /b 1
)

echo.
pause
endlocal
