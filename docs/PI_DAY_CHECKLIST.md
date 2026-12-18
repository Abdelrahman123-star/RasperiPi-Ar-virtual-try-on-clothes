# Pi day checklist

Do the steps in order. Stop at the first problem and send me what the step printed (and the newest file in `data/debug/`).

## Before you start
- [ ] Raspberry Pi OS **64-bit with desktop**, updated (`sudo apt update && sudo apt full-upgrade -y`). `uname -m` prints `aarch64`.
- [ ] SSH on (set it in Raspberry Pi Imager: hostname, Wi-Fi, SSH), so you can type from the laptop.
- [ ] Active cooler fitted, the official 27 W power supply, the TV on HDMI.
- [ ] Kinect plugged into a USB port **and its own 12 V adapter plugged into the wall**.

## Steps
1. [ ] Get the code: `git clone <your repo URL>` and `cd` into it (or copy the folder by USB).
2. [ ] `bash scripts/install_pi.sh` (some minutes: it builds `moderngl`). It ends with a self-test and creates `.env`.
3. [ ] `nano .env` and fill in the 4 lines (the same login as the phone app). Never copy `.env` through git.
4. [ ] `.venv/bin/python scripts/check_pi.py`. Every line should be OK. Look at the numbers:
   - OpenGL line: version and GPU name (record them in `docs/PROGRESS.md`).
   - Camera: about 30 FPS and a "Kinect depth" line with readings on more than 10% of pixels.
   - Body tracking: 20 FPS or more. If lower, set `pose.inference_width: 192` in `config/local.yaml`.
   - Pi health: temperature under 75 C and no "weak power supply".
5. [ ] `bash deploy/run_mirror.sh`. You should see the welcome screen on the TV and the Kinect picture. Stand 2-2.5 m away.
6. [ ] In the mirror: Settings > "Debug: where is the problem?" Every stage should be green. Save a report.
7. [ ] Try the clothes: they download from the phone app and build on the Pi (the first build time is not measured yet: note it).
8. [ ] Only when 5 to 7 work: `bash scripts/install_autostart.sh`, then `sudo reboot` and check the mirror starts by itself. To turn it off: `bash scripts/install_autostart.sh --remove`.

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
