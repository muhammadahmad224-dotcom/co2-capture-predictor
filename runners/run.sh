#!/usr/bin/env bash
# Run the CO2-capture ML pipeline from any working directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# Prefer a project-local venv, then the course venv one level up, then system Python.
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

if ! "$PYTHON" -c "import pandas, numpy, sklearn, matplotlib, seaborn, joblib" >/dev/null 2>&1; then
    echo "ERROR: required packages are missing for $PYTHON" >&2
    echo "Run ./setup/install.sh to create a local environment." >&2
    exit 1
fi

echo "Python      : $("$PYTHON" --version 2>&1)"
echo "Project dir : $PROJECT_DIR"
echo

# The app reads this file when no in-app training run has happened.
LOG_DIR="$PROJECT_DIR/outputs/logs"
LOG_PATH="$LOG_DIR/training_log.txt"
mkdir -p "$LOG_DIR"
{
    echo "\$ $PYTHON $PROJECT_DIR/co2_capture_ml_pipeline.py $*"
    echo "working directory: $PROJECT_DIR"
    echo "started $(date '+%d %b %Y %H:%M:%S')"
    echo "MPLBACKEND=Agg - PYTHONUNBUFFERED=1"
    echo
} > "$LOG_PATH"

echo "Full output is being saved to outputs/logs/training_log.txt"
echo

set +e
MPLBACKEND=Agg PYTHONUNBUFFERED=1 "$PYTHON" "$PROJECT_DIR/co2_capture_ml_pipeline.py" "$@" 2>&1 | tee -a "$LOG_PATH"
PIPELINE_EXIT=${PIPESTATUS[0]}
set -e

{
    echo
    echo "finished $(date '+%d %b %Y %H:%M:%S') - exit $PIPELINE_EXIT"
} >> "$LOG_PATH"

exit "$PIPELINE_EXIT"
