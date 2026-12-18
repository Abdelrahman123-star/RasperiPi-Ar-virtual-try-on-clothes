#!/usr/bin/env bash
# One-command setup for a Raspberry Pi 5 (Raspberry Pi OS 64-bit). Run it from the project folder:
#     bash scripts/install_pi.sh
# It is safe to run again. It does NOT touch your .env file. NOT YET TESTED ON A RASPBERRY PI.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/6 system packages (asks for your password)"
sudo apt update
sudo apt install -y build-essential python3-dev libgl-dev libegl-dev libgles2 libglfw3 curl git libusb-1.0-0-dev

echo "== 2/6 Python 3.12 environment (uv)"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv --python 3.12 .venv

echo "== 3/6 Python packages (moderngl is built here, this can take a few minutes)"
uv pip install --python .venv/bin/python -r requirements-pi.txt

echo "== 4/6 Kinect (libfreenect library, permission rule, kernel driver off)"
# The kernel driver gspca_kinect gives colour OR depth, never both, and would block libfreenect.
sudo apt install -y libfreenect-dev || echo "libfreenect-dev is not in apt here: build libfreenect from source (docs/05)"
sudo cp deploy/51-kinect.rules /etc/udev/rules.d/51-kinect.rules
echo "blacklist gspca_kinect" | sudo tee /etc/modprobe.d/blacklist-kinect.conf >/dev/null
sudo udevadm control --reload-rules && sudo udevadm trigger || true
sudo modprobe -r gspca_kinect 2>/dev/null || true

echo "== 5/6 body tracking model"
.venv/bin/python scripts/download_models.py

echo "== 6/6 .env and self-test"
if [ ! -f .env ]; then
    cp .env.example .env
    chmod 600 .env
    echo "Created .env from the example. Open it and fill in the 4 lines (see below)."
fi
echo "self-test:"
.venv/bin/python scripts/check_pi.py || true

echo
echo "Next steps:"
echo "  1. nano .env     fill in SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_EMAIL, SUPABASE_PASSWORD (same login as the phone app)"
echo "  2. plug in the Kinect with its 12 V power adapter"
echo "  3. .venv/bin/python scripts/check_pi.py     (all lines OK or understood WARN)"
echo "  4. bash deploy/run_mirror.sh                (the mirror on the TV)"
echo "  5. bash scripts/install_autostart.sh        (only when step 4 works)"
