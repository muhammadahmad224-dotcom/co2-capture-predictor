@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ===============================================
echo   CO2 Capture Predictor - one-click start
echo ===============================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo [start] First run: installing Python environment and dependencies...
  if exist "wheels\*" (
    call setup\install.bat --offline
  ) else (
    call setup\install.bat
  )
  if errorlevel 1 goto :error
) else (
  echo [start] Environment found. Checking packages...
  ".venv\Scripts\python.exe" scripts\install.py --check
  if errorlevel 1 (
    echo [start] Missing packages - running installer...
    if exist "wheels\*" (
      call setup\install.bat --offline
    ) else (
      call setup\install.bat
    )
    if errorlevel 1 goto :error
  )
)

REM Open VS Code if available (optional)
where code >nul 2>nul
if %errorlevel%==0 (
  echo [start] Opening VS Code...
  start "" code .
) else (
  if exist "%LocalAppData%\Programs\Microsoft VS Code\Code.exe" (
    echo [start] Opening VS Code...
    start "" "%LocalAppData%\Programs\Microsoft VS Code\Code.exe" .
  ) else (
    if exist "%ProgramFiles%\Microsoft VS Code\Code.exe" (
      echo [start] Opening VS Code...
      start "" "%ProgramFiles%\Microsoft VS Code\Code.exe" .
    ) else (
      echo [start] VS Code not found ^(optional^). Continuing...
    )
  )
)

echo.
echo [start] Running training pipeline ^(results shown below^)...
echo -----------------------------------------------
".venv\Scripts\python.exe" co2_capture_ml_pipeline.py
if errorlevel 1 goto :error
echo -----------------------------------------------
echo [start] Training finished.
echo.

echo [start] Launching the app...
echo [start] Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" scripts\launcher.py %*
goto :eof

:error
echo.
echo [start] Setup or training failed. See the message above.
pause
exit /b 1
