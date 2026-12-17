# 05 — Raspberry Pi 5 setup (16 GB, TV, keyboard/mouse)

## Hardware checklist
- Official 27 W USB-C power supply (the Pi 5 can throttle or warn on weak supplies).
- ACTIVE COOLING is strongly recommended (the official Active Cooler is cheap). Sustained CPU load will otherwise throttle and the FPS will drop. Check with `vcgencmd measure_temp` and `vcgencmd get_throttled`.
- Fast storage (good microSD, or NVMe if available).

## Camera options with ZERO budget (choose one; code supports all via `camera.source`)
1. **Phone as IP camera** (recommended for now): install an "IP Webcam"-style Android app (or an RTSP camera app) and set `camera.source: "http://PHONE_IP:8080/video"` (or the RTSP URL) in `config/local.yaml`. Phone and Pi on the same Wi-Fi. Expect some added latency (about 100-300 ms); keep resolution at 640x480 and measure.
2. **Any old USB webcam** (friends, university lab, old laptop). It works the same as the laptop webcam: `camera.source: 0`. Wide field of view is best so the whole body fits at 1.5-2 m.
3. **Video file** for development: `camera.source: "assets/test_videos/walk.mp4"`. Use this for Phase 0 benchmarks so you can test the Pi before you have any camera.
Note: the laptop's built-in camera cannot be used by the Pi.

## OS and Python
1. Raspberry Pi OS **64-bit** (aarch64), updated: `sudo apt update && sudo apt full-upgrade -y`.
2. `python3 --version`. MediaPipe needs a supported version (see docs/03). If the system Python is too new:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements-pi.txt
```
   Otherwise: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-pi.txt`.
3. System libraries if wheels complain: `sudo apt install -y libgl1 libegl1 libglfw3 libgles2 libatlas-base-dev`.
4. Verify: `python scripts/check_env.py` and `python scripts/check_gl.py` (prints GL version and renderer; save it in docs/PROGRESS.md).

## Display
- TV via HDMI at 1920x1080. Run fullscreen (`render.fullscreen: true`). The image is mirrored in software (`camera.mirror: true`).
- Prefer rendering at 1280x720 and letting the GPU scale to 1080p if the budget is missed (docs/10).

## Kiosk / autostart (Phase 7, not before)
Create a systemd user service or a desktop autostart entry that runs `python -m tryon.app --profile pi`. Include restart-on-failure and a clean exit key (Esc held 2 s). Test a cold boot with no keyboard attached.

## Deployment from the laptop
Use git: `git pull` on the Pi. Never edit code on the Pi directly. Keep `.env` on the Pi only.

## What was checked before the Pi arrived (2026-12-10, on the Windows laptop only)
- **OpenGL:** the app now falls back to an OpenGL 3.1 window and GLSL 1.40 shaders. Simulated on the laptop's driver; not run on Mesa/V3D.
- **Packages (PyPI listing):** every pinned dependency has an aarch64 wheel or is pure Python, **except `moderngl` 5.13.0**, which would be compiled on the Pi. Install build tools first:
```bash
sudo apt install -y build-essential python3-dev libgl-dev libegl-dev
```
- **Python version:** use 3.12 (`uv venv --python 3.12 .venv`). The pinned `numpy` 2.5.5 has no wheel for 3.11, and the project does not allow 3.13.
- **Camera:** the Kinect depth reader is Windows-only. On the Pi the automatic measuring and arm occlusion fall back to the colour-only methods. Using the Kinect's colour picture through Linux's `gspca_kinect` driver is untested.
- **Autostart:** `deploy/run_mirror.sh` (restarts after a crash) and `deploy/tryon-mirror.desktop`. Untested; whether the Pi's desktop reads `~/.config/autostart` must be checked on the device.
- **Speed:** unknown. No Pi number exists for pose, rendering or the new features.

## Wardrobe from the phone app (see docs/14_PHONE_TO_MIRROR.md)
The Pi signs in to the same Supabase account as the phone app with `SUPABASE_EMAIL` / `SUPABASE_PASSWORD` in `.env` (on the Pi only). For the Pi profile use `wardrobe.sync_interval_s: 60`. Building a garment from a photo takes 10-20 s on the laptop; the Pi time is not measured: run `python -m tryon.reconstruct` on one item and record it in `docs/PROGRESS.md` before relying on it.

Update 2026-12-17: the Pi will download a front and a back photo per garment from the database and build the garment from those (`docs/14`).
