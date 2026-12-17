$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $PSScriptRoot
$installer = Join-Path $projectDir "scripts/install.py"
if (-not (Test-Path -LiteralPath $installer)) {
    throw "scripts/install.py is missing from $projectDir"
}

# Accept both PowerShell switches (-Offline) and the shared double-dash form
# (--offline), then forward everything to scripts/install.py.
$installArgs = @()
foreach ($arg in $args) {
    switch -Regex ($arg) {
        '^--?offline$'         { $installArgs += "--offline"; break }
        '^--?check$'           { $installArgs += "--check"; break }
        '^--?no-?shortcut$'    { $installArgs += "--no-shortcut"; break }
        '^--?launchers-?only$' { $installArgs += "--launchers-only"; break }
        '^--?shortcut$'        { break }
        default                { $installArgs += $arg }
    }
}

$candidates = @(
    @{ Exe = "py";      Args = @("-3.12") },
    @{ Exe = "py";      Args = @("-3.11") },
    @{ Exe = "py";      Args = @("-3.10") },
    @{ Exe = "py";      Args = @("-3.9")  },
    @{ Exe = "py";      Args = @("-3")    },
    @{ Exe = "python";  Args = @()        },
    @{ Exe = "python3"; Args = @()        }
)

$pythonExe = $null
$pythonArgs = @()
foreach ($candidate in $candidates) {
    $exe = $candidate.Exe
    $extra = @($candidate.Args)
    if ($null -eq (Get-Command $exe -ErrorAction SilentlyContinue)) {
        continue
    }
    try {
        & $exe @extra -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" *> $null
        if ($LASTEXITCODE -eq 0) {
            $pythonExe = $exe
            $pythonArgs = $extra
            break
        }
    } catch {
        # Candidate is not usable; try the next one.
    }
}

if ($null -eq $pythonExe) {
    throw "Python 3.9 or newer was not found. Install it from https://www.python.org/downloads/ and run install.bat again."
}

Write-Host "Using $(& $pythonExe @pythonArgs --version 2>&1)"
& $pythonExe @pythonArgs $installer @installArgs
exit $LASTEXITCODE
