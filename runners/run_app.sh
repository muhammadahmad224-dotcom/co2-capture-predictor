#!/usr/bin/env bash
# Launch the Streamlit GUI from any working directory.
#
#   ./run_app.sh          hosted build (app.py, no training controls)
#   ./run_app.sh local    local build (app_local.py, Backend tab enabled)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

APP="app.py"
if [ "${1:-}" = "local" ] || [ "${1:-}" = "dev" ]; then
    APP="app_local.py"
    shift
fi

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/.venv/bin/python"
elif [ -x "$PROJECT_DIR/../.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/../.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    echo "ERROR: Python 3 was not found. Install Python 3.9+ first." >&2
    exit 1
fi

if ! "$PYTHON" -c "import streamlit" >/dev/null 2>&1; then
    echo "ERROR: Streamlit is not installed for $PYTHON" >&2
    echo "Run ./setup/install.sh or: $PYTHON -m pip install -r requirements.txt" >&2
    exit 1
fi

echo "Launching CO2 Capture GUI ($APP) with $("$PYTHON" --version 2>&1)"
exec "$PYTHON" -m streamlit run "$PROJECT_DIR/$APP" "$@"
