@echo off
rem Remove the project virtual environment, generated launchers and the
rem desktop shortcut. Project files and model artefacts are kept.
setlocal
cd /d "%~dp0.."

echo This removes:
echo   - the project .venv folder
echo   - generated Start CO2 Predictor launchers
echo   - the desktop shortcut (if present)
echo.
echo Your dataset, model artefacts and source files are NOT removed.
echo.
set /p REPLY=Continue? [y/N] 
if /i not "%REPLY%"=="y" if /i not "%REPLY%"=="yes" (
    echo Cancelled.
    pause
    exit /b 0
)

if exist ".venv" rmdir /s /q ".venv"
if exist "launchers" rmdir /s /q "launchers"
if exist "%USERPROFILE%\Desktop\CO2 Capture Predictor.lnk" (
    del /q "%USERPROFILE%\Desktop\CO2 Capture Predictor.lnk"
)

echo Uninstalled. Project files were left untouched.
pause
endlocal
