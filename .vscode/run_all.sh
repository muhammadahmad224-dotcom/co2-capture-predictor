#!/usr/bin/env bash
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
echo "[run] Training pipeline..."
./.venv/bin/python co2_capture_ml_pipeline.py || { echo "[run] Training failed."; exit 1; }
echo
echo "[run] Starting GUI..."
exec ./.venv/bin/python scripts/launcher.py
