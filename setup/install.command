#!/bin/bash
# Double-click installer for macOS. Finder runs .command files in Terminal.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ ! -f "./install.sh" ]; then
    echo "install.sh is missing from the setup folder."
    read -n 1 -s -r -p "Press any key to close."
    exit 1
fi

chmod +x ./install.sh "$PROJECT_DIR/scripts/install.py" "$PROJECT_DIR/scripts/launcher.py" 2>/dev/null || true
./install.sh "$@"
status=$?

echo
if [ $status -eq 0 ]; then
    read -n 1 -s -r -p "Installation finished. Press any key to close."
else
    read -n 1 -s -r -p "Installation failed. Press any key to close."
fi
exit $status
