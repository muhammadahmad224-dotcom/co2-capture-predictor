#!/usr/bin/env bash
# One-click start for Linux: installs deps, opens VS Code, runs training, launches GUI.
set -uo pipefail
cd "$(cd "$(dirname "$0")" && pwd)" || exit 1
ROOT="$PWD"

echo "==============================================="
echo "  CO2 Capture Predictor - one-click start"
echo "==============================================="
echo

if [ ! -x ".venv/bin/python" ]; then
  echo "[start] First run: installing Python environment and dependencies..."
  if [ -d wheels ] && [ "$(ls -A wheels 2>/dev/null)" ]; then bash ./setup/install.sh --offline; else bash ./setup/install.sh; fi || { echo "[start] Install failed."; exit 1; }
else
  echo "[start] Environment found. Checking packages..."
  if ! ./.venv/bin/python scripts/install.py --check; then
    if [ -d wheels ] && [ "$(ls -A wheels 2>/dev/null)" ]; then bash ./setup/install.sh --offline; else bash ./setup/install.sh; fi || { echo "[start] Install failed."; exit 1; }
  fi
fi

if command -v code >/dev/null 2>&1; then
  echo "[start] Opening VS Code..."
  code . >/dev/null 2>&1 || true
fi

echo
echo "[start] Running training pipeline (results shown below)..."
echo "-----------------------------------------------"
./.venv/bin/python co2_capture_ml_pipeline.py || { echo "[start] Training failed."; exit 1; }
echo "-----------------------------------------------"
echo "[start] Training finished."
echo
echo "[start] Launching the app (terminal output will stay here)..."
exec ./.venv/bin/python scripts/launcher.py "$@"
