#!/usr/bin/env python3
"""
Cross-platform installer for the CO2 Capture Capacity Predictor.

It creates a project-local virtual environment, installs the pinned
dependencies, verifies the model artefacts and writes double-click launchers
for Windows, macOS and Linux.

Examples:
    python scripts/install.py
    python scripts/install.py --check
    python scripts/install.py --offline
    python scripts/install.py --no-shortcut
    python scripts/install.py --launchers-only
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
MIN_VERSION = (3, 9)
MODERN_FROM = (3, 13)
APP_NAME = "CO2 Capture Predictor"


def log(message):
    print(f"[install] {message}", flush=True)


def warn(message):
    print(f"[install] WARNING: {message}", flush=True)


def fail(message, code=1):
    print(f"[install] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def version_text():
    return ".".join(str(part) for part in sys.version_info[:3])


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(command, **kwargs):
    log("$ " + " ".join(str(part) for part in command))
    subprocess.check_call([str(part) for part in command], **kwargs)


def check_python():
    if sys.version_info < MIN_VERSION:
        fail(
            f"Python {MIN_VERSION[0]}.{MIN_VERSION[1]}+ is required; "
            f"this interpreter is {version_text()}."
        )
    if sys.version_info >= MODERN_FROM:
        warn(
            f"Python {version_text()} is newer than the tested range (3.9-3.12). "
            "The modern dependency set will be used. If a package fails to "
            "install, install Python 3.12 and run the installer again."
        )
    else:
        log(f"Python {version_text()} detected.")


def create_venv():
    python = venv_python()
    if python.exists():
        log(f"Using existing environment: {VENV}")
        return python
    if VENV.exists():
        warn("The existing .venv is incomplete; recreating it.")
        shutil.rmtree(VENV)
    log(f"Creating virtual environment: {VENV}")
    try:
        venv.EnvBuilder(with_pip=True, clear=False, upgrade_deps=False).create(str(VENV))
    except Exception as exc:
        fail(
            "Could not create the virtual environment. On Debian/Ubuntu install "
            "python3-venv (sudo apt install python3-venv) and try again. "
            f"Details: {exc}"
        )
    if not python.exists():
        fail("The virtual environment was created but its Python was not found.")
    return python


def requirements_file():
    modern = ROOT / "requirements-modern.txt"
    pinned = ROOT / "requirements.txt"
    if sys.version_info >= MODERN_FROM and modern.exists():
        return modern
    return pinned


def install_dependencies(python, offline):
    pip = [python, "-m", "pip"]
    if offline:
        wheels = ROOT / "wheels"
        if not wheels.exists():
            fail(
                "Offline install requested but the wheels/ folder is missing. "
                "On a PC with internet run: "
                "python -m pip download -r requirements.txt -d wheels"
            )
        if sys.version_info >= MODERN_FROM:
            fail(
                f"Python {version_text()} is newer than the bundled offline "
                "wheels (Python 3.9-3.12 on Windows). Install Python 3.12 and "
                "run the launcher again, or run setup/install.bat without "
                "--offline on a computer with internet."
            )
        log("Installing from the local wheels/ folder (no internet).")
        run(
            pip
            + [
                "install",
                "--no-input",
                "--disable-pip-version-check",
                "--no-index",
                "--find-links",
                str(wheels),
                "-r",
                str(requirements_file()),
            ]
        )
        return

    log("Upgrading pip, setuptools and wheel.")
    run(
        pip
        + [
            "install",
            "--upgrade",
            "pip",
            "setuptools",
            "wheel",
            "--no-input",
            "--disable-pip-version-check",
        ]
    )
    requirement = requirements_file()
    log(f"Installing dependencies from {requirement.name} (internet required).")
    try:
        run(
            pip
            + [
                "install",
                "--no-input",
                "--disable-pip-version-check",
                "-r",
                str(requirement),
            ]
        )
    except subprocess.CalledProcessError:
        modern = ROOT / "requirements-modern.txt"
        if requirement != modern and modern.exists():
            warn("The pinned install failed; retrying with the modern dependency set.")
            run(
                pip
                + [
                    "install",
                    "--no-input",
                    "--disable-pip-version-check",
                    "-r",
                    str(modern),
                ]
            )
        else:
            raise

    # Optional: faster file watching. Never fail the install for this.
    try:
        watchdog_cmd = pip + ["install", "--no-input", "--disable-pip-version-check", "watchdog"]
        log("$ " + " ".join(str(part) for part in watchdog_cmd) + " (optional)")
        subprocess.run([str(part) for part in watchdog_cmd], check=False)
    except Exception:
        pass


def verify_environment(python):
    code = (
        "import streamlit, sklearn, pandas, numpy, matplotlib, joblib, openpyxl, xlrd, plotly; "
        "print('streamlit', streamlit.__version__); "
        "print('scikit-learn', sklearn.__version__); "
        "print('pandas', pandas.__version__); "
        "print('numpy', numpy.__version__); "
        "print('matplotlib', matplotlib.__version__); "
        "print('plotly', plotly.__version__)"
    )
    log("Verifying the installed packages.")
    run([python, "-c", code])


def check_artefacts(verbose=True):
    required = [
        ROOT / "dataset.csv",
        ROOT / "app.py",
        ROOT / "viz3d.py",
        ROOT / "outputs" / "best_model.joblib",
        ROOT / "outputs" / "model_metadata.json",
        ROOT / "outputs" / "feature_importance.csv",
        ROOT / "outputs" / "model_comparison.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        if verbose:
            warn("Some model files are missing:")
            for path in missing:
                print(f"          - {path.relative_to(ROOT)}")
            warn(
                "Run the pipeline once (runners\\run.bat on Windows, ./runners/run.sh elsewhere) "
                "to rebuild them. The GUI shows setup instructions until then."
            )
    elif verbose:
        log("Dataset and model artefacts are present.")
    return not missing


def check_fonts(verbose=True):
    font_dir = ROOT / "static" / "fonts"
    fonts_css = font_dir / "fonts.css"
    if not fonts_css.exists():
        if verbose:
            warn("The fallback font stylesheet is missing; the UI will use system fonts.")
        return False
    declared = set(
        re.findall(r"url\('([^']+\.woff2)'\)", fonts_css.read_text(encoding="utf-8"))
    )
    missing = [
        name for name in declared if not (font_dir / Path(name).name).exists()
    ]
    if declared and not missing:
        if verbose:
            log(f"Fallback font is present ({len(declared)} files).")
        return True
    if verbose:
        if missing:
            warn("These fallback font files are missing:")
            for name in sorted(missing):
                print(f"          - {Path(name).name}")
        else:
            warn("No font files are declared; the UI will use system fonts.")
    return False


def write_text(path, content, newline=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=newline) as handle:
        handle.write(content)


def make_executable(path):
    try:
        path.chmod(path.stat().st_mode | 0o111)
    except OSError:
        pass


def write_launchers():
    launcher_dir = ROOT / "launchers"
    launcher_dir.mkdir(parents=True, exist_ok=True)
    windows_deploy = """@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\\Scripts\\python.exe" (
    echo The environment is not installed yet.
    echo Run setup\\install.bat first.
    pause
    exit /b 1
)
".venv\\Scripts\\python.exe" scripts\\launcher.py
if errorlevel 1 pause
endlocal
"""
    windows_dev = windows_deploy.replace(
        "scripts\\launcher.py", "scripts\\launcher.py --dev"
    )
    mac_deploy = """#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
if [ ! -x ".venv/bin/python" ]; then
  echo "The environment is not installed yet."
  echo "Run setup/install.command first."
  read -n 1 -s -r -p "Press any key to close."
  exit 1
fi
.venv/bin/python scripts/launcher.py
status=$?
if [ $status -ne 0 ]; then
  echo
  read -n 1 -s -r -p "The app stopped with an error. Press any key to close."
fi
"""
    mac_dev = mac_deploy.replace("scripts/launcher.py", "scripts/launcher.py --dev")
    linux_deploy = """#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
if [ ! -x ".venv/bin/python" ]; then
  echo "The environment is not installed yet."
  echo "Run setup/install.sh first."
  exit 1
fi
exec .venv/bin/python scripts/launcher.py
"""
    linux_dev = linux_deploy.replace("scripts/launcher.py", "scripts/launcher.py --dev")

    files = [
        ("Start CO2 Predictor.bat", windows_deploy, "\r\n", False),
        ("Start CO2 Predictor (Developer).bat", windows_dev, "\r\n", False),
        ("Start CO2 Predictor.command", mac_deploy, None, True),
        ("Start CO2 Predictor (Developer).command", mac_dev, None, True),
        ("start-co2-predictor.sh", linux_deploy, None, True),
        ("start-co2-predictor-dev.sh", linux_dev, None, True),
    ]
    for name, content, newline, executable in files:
        path = launcher_dir / name
        write_text(path, content, newline=newline)
        if executable:
            make_executable(path)
    log(f"Created double-click launchers in {launcher_dir.name}/.")


def create_desktop_shortcut(python):
    try:
        if os.name == "nt":
            desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
            if not desktop.exists():
                return
            bat = ROOT / "launchers" / "Start CO2 Predictor.bat"
            script = ROOT / ".create_shortcut.ps1"
            escaped_bat = str(bat).replace("'", "''")
            escaped_root = str(ROOT).replace("'", "''")
            escaped_python = str(python).replace("'", "''")
            write_text(
                script,
                "$desktop = [Environment]::GetFolderPath('Desktop')\n"
                "$ws = New-Object -ComObject WScript.Shell\n"
                "$shortcut = $ws.CreateShortcut((Join-Path $desktop 'CO2 Capture Predictor.lnk'))\n"
                f"$shortcut.TargetPath = '{escaped_bat}'\n"
                f"$shortcut.WorkingDirectory = '{escaped_root}'\n"
                f"$shortcut.IconLocation = '{escaped_python},0'\n"
                "$shortcut.Description = 'CO2 Capture Predictor'\n"
                "$shortcut.Save()\n",
                newline="\r\n",
            )
            try:
                run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(script),
                    ]
                )
                log("Created a desktop shortcut.")
            finally:
                try:
                    script.unlink()
                except OSError:
                    pass
            return

        desktop = Path.home() / "Desktop"
        if not desktop.exists():
            return
        if sys.platform == "darwin":
            shortcut = desktop / "CO2 Capture Predictor.command"
            write_text(
                shortcut,
                "#!/bin/bash\n"
                f'cd "{ROOT}" || exit 1\n'
                f'exec "{python}" "{ROOT / "scripts" / "launcher.py"}"\n',
            )
            make_executable(shortcut)
            log(f"Created desktop shortcut: {shortcut}")
        else:
            shortcut = desktop / "co2-capture-predictor.desktop"
            write_text(
                shortcut,
                "[Desktop Entry]\n"
                "Type=Application\n"
                "Name=CO2 Capture Predictor\n"
                "Comment=Screening tool for amine-functionalised CO2 sorbents\n"
                f'Exec="{python}" "{ROOT / "scripts" / "launcher.py"}"\n'
                f"Path={ROOT}\n"
                "Terminal=false\n"
                "Categories=Education;Science;\n",
            )
            make_executable(shortcut)
            applications = Path.home() / ".local" / "share" / "applications"
            if applications.exists():
                shutil.copy2(shortcut, applications / shortcut.name)
            log(f"Created desktop shortcut: {shortcut}")
    except Exception as exc:
        warn(f"Could not create a desktop shortcut: {exc}")


def check_mode():
    print(f"Project : {ROOT}")
    print(f"Python  : {version_text()} ({sys.executable})")
    python_ok = sys.version_info >= MIN_VERSION
    print(f"          {'OK' if python_ok else 'TOO OLD (3.9+ required)'}")
    python = venv_python()
    print(f"Venv    : {python if python.exists() else 'missing'}")
    packages_ok = False
    if python.exists():
        try:
            output = subprocess.check_output(
                [
                    str(python),
                    "-c",
                    "import streamlit, sklearn, plotly; "
                    "print('streamlit ' + streamlit.__version__ + ', scikit-learn ' "
                    "+ sklearn.__version__ + ', plotly ' + plotly.__version__)",
                ],
                stderr=subprocess.STDOUT,
                text=True,
            ).strip()
            print(f"Packages: OK ({output})")
            packages_ok = True
        except Exception as exc:
            print(f"Packages: MISSING ({exc})")
    artefacts_ok = check_artefacts(verbose=False)
    fonts_ok = check_fonts(verbose=False)
    print(f"Artefacts: {'OK' if artefacts_ok else 'incomplete'}")
    print(f"Fonts   : {'OK' if fonts_ok else 'missing'}")
    print(
        "Launch  : "
        + (
            "launchers/Start CO2 Predictor.bat"
            if os.name == "nt"
            else "launchers/Start CO2 Predictor.command"
            if sys.platform == "darwin"
            else "launchers/start-co2-predictor.sh"
        )
    )
    return 0 if (python_ok and python.exists() and packages_ok) else 1


def print_summary():
    print()
    log("Installation complete.")
    print()
    print("Start the app:")
    if os.name == "nt":
        print("  double-click  launchers\\Start CO2 Predictor.bat")
        print("  developer     launchers\\Start CO2 Predictor (Developer).bat")
        print("  pipeline      runners\\run.bat  (or  .\\runners\\run.ps1)")
    elif sys.platform == "darwin":
        print("  double-click  launchers/Start CO2 Predictor.command")
        print("  developer     launchers/Start CO2 Predictor (Developer).command")
        print("  pipeline      ./runners/run.sh")
    else:
        print("  ./launchers/start-co2-predictor.sh")
        print("  ./launchers/start-co2-predictor-dev.sh   (Backend tab enabled)")
        print("  ./runners/run.sh                        (retrain the model)")
    print()
    print("The app runs entirely offline after this install.")
    print("Retrain from the local build: open the Backend tab.")


def main():
    parser = argparse.ArgumentParser(
        description="Install the CO2 Capture Capacity Predictor."
    )
    parser.add_argument("--check", action="store_true", help="check only, change nothing")
    parser.add_argument("--offline", action="store_true", help="install from wheels/ without internet")
    parser.add_argument("--shortcut", action="store_true", help="force a desktop shortcut")
    parser.add_argument("--no-shortcut", action="store_true", help="skip the desktop shortcut")
    parser.add_argument("--launchers-only", action="store_true", help="only write launchers")
    args = parser.parse_args()

    if args.launchers_only:
        write_launchers()
        return 0
    if args.check:
        return check_mode()

    log(f"{APP_NAME} installer")
    check_python()
    python = create_venv()
    install_dependencies(python, args.offline)
    verify_environment(python)
    check_artefacts()
    check_fonts()
    write_launchers()
    if not args.no_shortcut:
        create_desktop_shortcut(python)
    print_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
