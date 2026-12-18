#!/usr/bin/env bash
# Start the mirror by itself when the Pi's desktop starts. Run it ONCE, and only after the mirror
# works by hand (python scripts/check_pi.py is all OK and bash deploy/run_mirror.sh shows you on the TV).
#     bash scripts/install_autostart.sh            turn autostart on
#     bash scripts/install_autostart.sh --remove   turn it off again
# NOT YET TESTED ON A RASPBERRY PI: test one cold boot (power off, power on, no keyboard).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
XDG_FILE="$HOME/.config/autostart/tryon-mirror.desktop"
LABWC_FILE="$HOME/.config/labwc/autostart"
MARK="# tryon-mirror"

if [ "${1:-}" = "--remove" ]; then
    rm -f "$XDG_FILE"
    [ -f "$LABWC_FILE" ] && sed -i "/$MARK/d" "$LABWC_FILE"
    echo "Autostart is off. The mirror will not start by itself any more."
    exit 0
fi

if [ ! -e .venv/bin/python ]; then
    echo "No .venv here: run bash scripts/install_pi.sh first." >&2
    exit 1
fi

# Both the standard desktop autostart folder and labwc's own file are filled in (the Pi OS desktop reads
# one of them, depending on its version). run_mirror.sh allows only one copy, so a double start is harmless.
mkdir -p "$(dirname "$XDG_FILE")"
cat > "$XDG_FILE" <<DESKTOP
[Desktop Entry]
Type=Application
Name=AR try-on mirror
Exec=bash $ROOT/deploy/run_mirror.sh boot
Terminal=false
DESKTOP
if [ -d "$(dirname "$LABWC_FILE")" ]; then
    sed -i "/$MARK/d" "$LABWC_FILE" 2>/dev/null || true
    echo "bash $ROOT/deploy/run_mirror.sh boot & $MARK" >> "$LABWC_FILE"
fi
echo "Autostart is on. Restart the Pi to test it: sudo reboot"
echo "To stop it later: bash scripts/install_autostart.sh --remove"
echo "If the mirror does not appear, read data/debug/mirror.log"
