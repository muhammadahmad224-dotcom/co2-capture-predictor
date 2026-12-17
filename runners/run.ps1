bash .vscode/run_all.sh
param(
    [switch]$Pause
)
$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $PSScriptRoot
$pipelinePath = Join-Path $projectDir "co2_capture_ml_pipeline.py"

# Prefer the venv created by the installer, then a parent venv, then py/python.
$pythonPath = $null
$pythonArgs = @()
$candidates = @(
    (Join-Path $projectDir ".venv/Scripts/python.exe"),
    (Join-Path $projectDir "../.venv/Scripts/python.exe"),
    (Join-Path $projectDir ".venv/bin/python"),
    (Join-Path $projectDir "../.venv/bin/python")
)
foreach ($candidate in $candidates) {
    if (Test-Path -LiteralPath $candidate) {
        $pythonPath = $candidate
        break
    }
}

if ($null -eq $pythonPath) {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        $pythonPath = "py"
        $pythonArgs = @("-3")
    } else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $pythonCommand) {
            throw "Python was not found. Run setup\install.bat first."
        }
        $pythonPath = $pythonCommand.Source
    }
}

& $pythonPath @pythonArgs -c "import pandas, numpy, sklearn, matplotlib, seaborn, joblib" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "Required packages are missing. Run setup\install.bat (or setup\install.ps1) first."
}

# The app reads this file when no in-app training run has happened.
$logDir = Join-Path $projectDir "outputs/logs"
$logPath = Join-Path $logDir "training_log.txt"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$utf8NoBom = New-Object System.Text.UTF8Encoding -ArgumentList $false
$started = Get-Date
$header = @(
    "`$ $pythonPath $($pythonArgs -join ' ') $pipelinePath"
    "working directory: $projectDir"
    "started $($started.ToString('dd MMM yyyy HH:mm:ss'))"
    "MPLBACKEND=Agg - PYTHONUNBUFFERED=1"
    ""
) -join "`r`n"
[System.IO.File]::WriteAllText($logPath, $header, $utf8NoBom)

$previousMplBackend = $env:MPLBACKEND
$previousUnbuffered = $env:PYTHONUNBUFFERED
$pipelineExitCode = 1
try {
    $env:MPLBACKEND = "Agg"
    $env:PYTHONUNBUFFERED = "1"
    Write-Host "Running co2_capture_ml_pipeline.py ..."
    Write-Host "Full output is being saved to outputs/logs/training_log.txt"
    Write-Host ""
    # Keep stderr flowing through the loop instead of becoming a terminating error.
    $ErrorActionPreference = "Continue"
    & $pythonPath @pythonArgs $pipelinePath @args 2>&1 | ForEach-Object {
        $line = $_.ToString()
        Write-Host $line
        [System.IO.File]::AppendAllText(
            $logPath,
            $line + [Environment]::NewLine,
            $utf8NoBom
        )
    }
    if ($null -eq $LASTEXITCODE) {
        $pipelineExitCode = 0
    } else {
        $pipelineExitCode = $LASTEXITCODE
    }
} finally {
    $env:MPLBACKEND = $previousMplBackend
    $env:PYTHONUNBUFFERED = $previousUnbuffered
    $ErrorActionPreference = "Stop"
}

$finished = Get-Date
$footer = @(
    ""
    "finished $($finished.ToString('dd MMM yyyy HH:mm:ss')) - exit $pipelineExitCode - $([int]($finished - $started).TotalSeconds) s"
) -join "`r`n"
[System.IO.File]::AppendAllText($logPath, $footer, $utf8NoBom)

if ($pipelineExitCode -ne 0) {
    throw "Pipeline exited with status $pipelineExitCode. See outputs/logs/training_log.txt."
}

if ($Pause) {
    Read-Host "Pipeline finished. Press Enter to close"
}
