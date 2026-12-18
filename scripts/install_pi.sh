#!/usr/bin/env bash
# One-command setup for a Raspberry Pi 5 (Raspberry Pi OS 64-bit). Run it from the project folder:
#     bash scripts/install_pi.sh
# It is safe to run again. It does NOT touch your .env file. NOT YET TESTED ON A RASPBERRY PI.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/5 system packages (asks for your password)"
sudo apt update
sudo apt install -y build-essential python3-dev libgl-dev libegl-dev libgles2 libglfw3 curl git

echo "== 2/5 Python 3.12 environment (uv)"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv --python 3.12 .venv

echo "== 3/5 Python packages (moderngl is built here, this can take a few minutes)"
uv pip install --python .venv/bin/python -r requirements-pi.txt

echo "== 4/5 body tracking model"
.venv/bin/python scripts/download_models.py

echo "== 5/5 self-test"
.venv/bin/python scripts/check_pi.py || true

echo
echo "Next: put your phone-app login in .env (SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_EMAIL, SUPABASE_PASSWORD),"
echo "plug in the camera, then run:  .venv/bin/python scripts/check_pi.py   and   bash deploy/run_mirror.sh"
