#!/usr/bin/env bash
# Remove the project virtual environment, generated launchers and the desktop
# shortcut. Project files, the dataset and the trained model are kept.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "This removes:"
echo "  - the project .venv folder"
echo "  - generated Start CO2 Predictor launchers"
echo "  - the desktop shortcut (if present)"
echo
echo "Your dataset, model artefacts and source files are NOT removed."
echo
read -r -p "Continue? [y/N] " reply
case "$reply" in
    [yY]|[yY][eE][sS]) ;;
    *) echo "Cancelled."; exit 0 ;;
esac

rm -rf "$PROJECT_DIR/.venv"
rm -rf "$PROJECT_DIR/launchers"

DESKTOP="$HOME/Desktop"
if [ -f "$DESKTOP/CO2 Capture Predictor.command" ]; then
    rm -f "$DESKTOP/CO2 Capture Predictor.command"
fi
if [ -f "$DESKTOP/co2-capture-predictor.desktop" ]; then
    rm -f "$DESKTOP/co2-capture-predictor.desktop"
fi
if [ -f "$HOME/.local/share/applications/co2-capture-predictor.desktop" ]; then
    rm -f "$HOME/.local/share/applications/co2-capture-predictor.desktop"
fi

echo "Uninstalled. Project files were left untouched."
