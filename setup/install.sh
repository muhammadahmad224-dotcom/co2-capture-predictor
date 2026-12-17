#!/usr/bin/env bash
# Install the CO2 Capture Capacity Predictor on macOS or Linux.
#
#   ./install.sh                 normal install (internet required)
#   ./install.sh --offline       install from the local wheels/ folder
#   ./install.sh --check         report the current setup
#   ./install.sh --no-shortcut   skip the desktop shortcut
#
# The script finds a suitable Python (3.9 or newer) and hands over to
# scripts/install.py, which creates the project .venv and double-click launchers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

is_supported() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1
}

PYTHON=""
for candidate in python3.12 python3.11 python3.10 python3.9 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && is_supported "$candidate"; then
        PYTHON="$(command -v "$candidate")"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "ERROR: Python 3.9 or newer was not found." >&2
    echo "Install Python from https://www.python.org/downloads/ and run this again." >&2
    exit 1
fi

echo "Using $("$PYTHON" --version 2>&1) at $PYTHON"
exec "$PYTHON" "$PROJECT_DIR/scripts/install.py" "$@"
