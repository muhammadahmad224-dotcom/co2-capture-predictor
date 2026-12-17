param(
    [switch]$Local
)
$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $PSScriptRoot
$appFile = if ($Local) { "app_local.py" } else { "app.py" }
$appPath = Join-Path $projectDir $appFile
$parentVenvPython = Join-Path $projectDir "../.venv/bin/python"
$localVenvPython = Join-Path $projectDir ".venv/bin/python"
$windowsVenvPython = Join-Path $projectDir "../.venv/Scripts/python.exe"
$localWindowsVenvPython = Join-Path $projectDir ".venv/Scripts/python.exe"

if (Test-Path -LiteralPath $localWindowsVenvPython) {
    $pythonPath = $localWindowsVenvPython
} elseif (Test-Path -LiteralPath $windowsVenvPython) {
    $pythonPath = $windowsVenvPython
} elseif (Test-Path -LiteralPath $parentVenvPython) {
    $pythonPath = $parentVenvPython
} elseif (Test-Path -LiteralPath $localVenvPython) {
    $pythonPath = $localVenvPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw "Python was not found. Install Python 3.9+ first."
    }
    $pythonPath = $pythonCommand.Source
}

Write-Host "Launching CO2 Capture GUI ($appFile)"
& $pythonPath -m streamlit run $appPath @args
