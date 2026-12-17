#!/usr/bin/env bash
# One-click start for macOS: installs deps, opens VS Code, runs training+GUI in VS Code terminal.
set -uo pipefail
cd "$(cd "$(dirname "$0")" && pwd)" || exit 1
ROOT="$PWD"

echo "==============================================="
echo "  CO2 Capture Predictor - one-click start"
echo "==============================================="
echo

# 1) Install everything automatically if needed
if [ ! -x ".venv/bin/python" ]; then
  echo "[start] First run: installing Python environment and dependencies..."
  bash ./setup/install.sh || { echo "[start] Install failed. See above."; read -r -p "Press Enter to close..." _; exit 1; }
else
  echo "[start] Environment found. Checking packages..."
  if ! ./.venv/bin/python scripts/install.py --check; then
    echo "[start] Fixing missing packages..."
    bash ./setup/install.sh || { echo "[start] Install failed. See above."; read -r -p "Press Enter to close..." _; exit 1; }
  fi
fi

# 2) Open VS Code (works even if 'code' CLI is not installed)
VSCODE_APP=""
for app in "Visual Studio Code" "Visual Studio Code - Insiders" "VSCodium"; do
  if [ -d "/Applications/$app.app" ]; then VSCODE_APP="$app"; break; fi
done

if command -v code >/dev/null 2>&1; then
  echo "[start] Opening VS Code..."
  code . >/dev/null 2>&1 || true
elif [ -n "$VSCODE_APP" ]; then
  echo "[start] Opening $VSCODE_APP..."
  open -a "$VSCODE_APP" "$ROOT" >/dev/null 2>&1 || true
else
  echo "[start] VS Code not found. Running in this terminal instead."
  VSCODE_APP=""
fi

# 3) Create a runnable script (location-independent)
mkdir -p "$ROOT/.vscode"
RUN_SCRIPT="$ROOT/.vscode/run_all.sh"
cat > "$RUN_SCRIPT" <<'RUN'
#!/usr/bin/env bash
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
echo "[run] Training pipeline..."
./.venv/bin/python co2_capture_ml_pipeline.py || { echo "[run] Training failed."; exit 1; }
echo
echo "[run] Starting GUI..."
exec ./.venv/bin/python scripts/launcher.py
RUN
chmod +x "$RUN_SCRIPT"

# 4) Run in VS Code terminal when possible, otherwise run here
if [ -n "$VSCODE_APP" ]; then
  APP_NAME="$VSCODE_APP"
  echo "[start] Trying to run training + GUI in VS Code terminal..."
  osascript >/dev/null 2>&1 <<OSA || true
tell application "$APP_NAME" to activate
delay 1
end tell
OSA
  sleep 1
  osascript >/dev/null 2>&1 <<OSA || true
tell application "$APP_NAME" to activate
tell application "System Events"
  keystroke "\`" using {control down}
  delay 1
  keystroke "bash .vscode/run_all.sh"
  delay 0.2
  key code 36
end tell
OSA
  echo
  echo "[start] If VS Code did not auto-run, open VS Code terminal and run:"
  echo "  bash .vscode/run_all.sh"
  echo
  echo "[start] You can close this window after VS Code starts."
  read -r -p "Press Enter to close..." _
else
  echo "[start] Running training + GUI in this terminal..."
  bash "$RUN_SCRIPT"
fi
