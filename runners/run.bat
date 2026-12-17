@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -Pause %*
if errorlevel 1 (
    echo.
    echo Pipeline failed. Review the message above.
    pause
)
endlocal
