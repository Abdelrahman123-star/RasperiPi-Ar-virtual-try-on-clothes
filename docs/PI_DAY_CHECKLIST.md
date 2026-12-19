# Pi day checklist

Do the steps in order. Stop at the first problem and send me what the step printed (and the newest file in `data/debug/`).

## Before you start
- [x] Raspberry Pi OS **64-bit with desktop**, updated (`sudo apt update && sudo apt full-upgrade -y`). `uname -m` prints `aarch64`.
- [x] SSH on (`halouser@halo.local` / `192.168.1.21`), so you can type from the laptop.
- [x] Active cooler fitted, the official 27 W power supply, the TV on HDMI.
- [x] Kinect plugged into a USB port **and its own 12 V adapter plugged into the wall**.

## Steps
1. [x] Get the code: `git clone <your repo URL>` and `cd` into it (`~/Desktop/RasperiPi-Ar-virtual-try-on-clothes`).
2. [x] `bash scripts/install_pi.sh` (builds `moderngl`, installs Python 3.12 deps and pose model).
3. [x] `.env` filled in on the Pi (same 4 Supabase lines as the phone app; never copied through git).
4. [x] `.venv/bin/python scripts/check_pi.py` passed (`OpenGL 3.1 Mesa / V3D 7.1.10.2`, camera quad `21.5 ms/frame`, body tracking `26 ms = 38 FPS`, CPU `43 C`, power/heat OK; saved `pi_check_20261219_034356.txt` — review `WARN` lines).
5. [x] `PYTHONPATH=src DISPLAY=:0 bash deploy/run_mirror.sh` — live mirror confirmed working on the TV.
6. [ ] In the mirror: Settings > "Debug: where is the problem?" Every stage should be green. Save a report.
7. [ ] Try the clothes: verify download from the phone app and note the first build time on the Pi.
8. [ ] Install editable package (`~/.local/bin/uv pip install --python .venv/bin/python --no-deps -e .`), run `bash scripts/install_autostart.sh`, then `sudo reboot` and check the mirror starts by itself (plus 30-min soak test). To turn it off: `bash scripts/install_autostart.sh --remove`.

## If something fails
| Problem | Try |
|---|---|
| `moderngl` does not build | `sudo apt install -y build-essential python3-dev libgl-dev libegl-dev`, run the installer again |
| Window / shader error | `.venv/bin/python scripts/check_gl.py` and send the output |
| "The Kinect needs the libfreenect library" | `sudo apt install libfreenect-dev`; if not found, build it from source (`docs/05`) |
| "Kinect gave no picture" | 12 V adapter plugged in? `lsusb` shows 3 Microsoft devices (045e)? Unplug and plug again |
| Depth line WARN | Kinect colour works but not depth: set `camera.depth: false` in `config/local.yaml` and tell me |
| Very low FPS | Check the temperature line; lower `pose.inference_width`; lower `render.width/height` to 1280x720 |
| No camera at all | Use a USB webcam: `camera.source: 0` and `camera.depth: false` in `config/local.yaml` |

Send me: the `pi_check_*.txt` file, `data/debug/mirror.log` (last 50 lines) and any saved debug report. They contain no photos and no passwords.
