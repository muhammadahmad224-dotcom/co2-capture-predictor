#!/usr/bin/env python3
"""
Desktop launcher for the CO2 Capture Capacity Predictor.

It starts the Streamlit app on the first free port, waits until the server is
healthy, opens the default browser and shuts the server down cleanly when the
launcher is closed (Ctrl+C).

Examples:
    python scripts/launcher.py            hosted build (app.py)
    python scripts/launcher.py --dev      local build (app_local.py, Backend tab)
    python scripts/launcher.py --no-browser --port 8600
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8501
HEALTH_PATH = "/_stcore/health"


def say(message):
    print(f"[launcher] {message}", flush=True)


def fail(message, code=1):
    print(f"[launcher] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def port_is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def choose_port(preferred, attempts=40):
    for port in range(preferred, preferred + attempts):
        if port_is_free(port):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def health_ok(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_for_server(process, url, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        if health_ok(url):
            return True
        time.sleep(0.25)
    return False


def stop_process(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=6)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Launch the CO2 Capture Predictor.")
    parser.add_argument(
        "--dev",
        "--local",
        dest="dev",
        action="store_true",
        help="use app_local.py (adds the Backend/retrain tab)",
    )
    parser.add_argument("--port", type=int, default=None, help="exact port to use")
    parser.add_argument(
        "--preferred-port",
        type=int,
        default=DEFAULT_PORT,
        help=f"first port to try (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser window"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="seconds to wait for the server to start (default 90)",
    )
    return parser.parse_args(argv)


def _venv_python():
    if os.name == "nt":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python"


def _maybe_reexec_into_venv():
    """If launched with a Python that lacks deps, prefer the project venv."""
    venv_py = _venv_python()
    if not venv_py.exists():
        return
    try:
        same = Path(sys.executable).resolve() == venv_py.resolve()
    except Exception:
        same = False
    if same:
        return
    # Re-run this launcher with the project venv so dependencies match.
    os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve())] + sys.argv[1:])


def _cleanup_stale_project_processes():
    """Kill old Streamlit runs for this project so a stale broken process doesn't block."""
    root = str(ROOT)
    try:
        result = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True)
    except Exception:
        return
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, cmd = parts
        if "streamlit" not in cmd.lower() or root not in cmd:
            continue
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        say(f"Stopping stale project Streamlit process (PID {pid}).")
        try:
            os.kill(pid, 15)
        except Exception:
            pass
    time.sleep(1)


def _missing_packages():
    missing = []
    for name in ("streamlit", "sklearn", "pandas", "numpy", "matplotlib", "joblib", "openpyxl", "xlrd", "plotly"):
        try:
            __import__(name)
        except Exception:
            missing.append(name)
    return missing


def _auto_install_if_needed():
    missing = _missing_packages()
    if not missing:
        return
    installer = ROOT / "scripts" / "install.py"
    if not installer.exists():
        fail(
            "Missing Python packages: " + ", ".join(missing) + ". "
            "Run setup/install.sh (or setup/install.bat on Windows) first."
        )
    say("Missing packages detected (" + ", ".join(missing) + "). Running the installer...")
    result = subprocess.run([sys.executable, str(installer)], cwd=str(ROOT))
    if result.returncode != 0:
        fail("Automatic install failed. Run setup/install.sh (or setup/install.bat) manually.")
    # If the installer created/used the project venv, switch into it.
    venv_py = _venv_python()
    if venv_py.exists():
        try:
            same = Path(sys.executable).resolve() == venv_py.resolve()
        except Exception:
            same = False
        if not same:
            os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve())] + sys.argv[1:])
    still_missing = _missing_packages()
    if still_missing:
        fail("Packages still missing after install: " + ", ".join(still_missing))


def main(argv=None):
    args = parse_args(argv)
    _maybe_reexec_into_venv()
    _auto_install_if_needed()

    app = ROOT / ("app_local.py" if args.dev else "app.py")
    if not app.exists():
        fail(f"{app.name} is missing from {ROOT}")

    _cleanup_stale_project_processes()
    port = args.port or choose_port(args.preferred_port)
    if args.port and not port_is_free(port):
        fail(f"Port {port} is already in use. Choose another with --port.")

    base_url = f"http://127.0.0.1:{port}"
    health_url = base_url + HEALTH_PATH
    display_url = f"http://localhost:{port}"
    build = "local build (Backend tab)" if args.dev else "hosted build"

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--server.fileWatcherType",
        "poll" if args.dev else "none",
        "--browser.gatherUsageStats",
        "false",
    ]

    environment = os.environ.copy()
    environment["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    environment.setdefault("MPLBACKEND", "Agg")

    say(f"Starting the {build}.")
    say(f"Project: {ROOT}")
    process = subprocess.Popen(command, cwd=str(ROOT), env=environment)

    try:
        if not wait_for_server(process, health_url, args.timeout):
            if process.poll() is not None:
                fail(f"Streamlit exited before the app was ready (code {process.returncode}).")
            fail(
                "The app did not become ready in time. "
                "Try again, or run: python -m streamlit run app.py"
            )

        say(f"Ready at {display_url}")
        say("Close this window or press Ctrl+C to stop the app.")
        if not args.no_browser:
            try:
                webbrowser.open(display_url, new=2)
            except Exception as exc:  # pragma: no cover - browser is best effort
                say(f"Could not open a browser automatically ({exc}).")
                say(f"Open {display_url} manually.")

        returncode = process.wait()
        return returncode if returncode and returncode > 0 else 0
    except KeyboardInterrupt:
        say("Stopping the app.")
        return 0
    finally:
        stop_process(process)


if __name__ == "__main__":
    raise SystemExit(main())
