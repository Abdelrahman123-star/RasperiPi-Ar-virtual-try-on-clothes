# AR Virtual Try-On Mirror

Real-time AR try-on: camera -> body tracking -> 3D garments from your Supabase wardrobe, on a Windows laptop first, then on a Raspberry Pi 5 connected to a TV.

## Map
- `AGENTS.md` — mission + non-negotiable rules (always active)
- `.agents/rules/` — detailed rules (style, performance budget, geometry, security, testing, garments)
- `.agents/workflows/` — repeatable procedures
- `docs/` — brief, architecture, roadmap, setup guides, algorithms, risks, references, progress log; `docs/14_PHONE_TO_MIRROR.md` = how phone-app clothes reach the mirror
- `src/tryon/` — the mirror (`app.py` is the main loop, `ui/` the hand-controlled screens incl. the debug screen)
- `scripts/` — `check_pi.py` (self-test), `install_pi.sh`, OpenGL probe, model download, benchmarks, capture replay
- `config/` — YAML profiles (`default`, `laptop`, `pi`; create `local.yaml` for personal overrides)
- `tests/` — pytest (no camera needed)

## Quick start (Windows, PowerShell)
```powershell
py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt ; pip install -e .
python scripts/download_models.py ; python scripts/check_pi.py ; python scripts/check_gl.py
pytest -q
```
Full guides: `docs/04_SETUP_WINDOWS.md`, `docs/05_SETUP_RASPBERRY_PI.md`.

## Status
See `docs/PROGRESS.md`. Phases 0-6 are approved; **Phase 7 is running live on the Raspberry Pi 5 + TV + Xbox 360 Kinect v1** (`OpenGL 3.1 Mesa / V3D 7.1.10.2`, `38 FPS` pose, `43 C`). Remaining for Phase 7 DoD: cold-boot autostart verification and a 30-minute soak test (see `docs/PI_DAY_CHECKLIST.md`).

## Run the mirror with a Kinect v1
```powershell
python -m tryon.app --profile kinect
```
Stand 2-2.5 m away: it tells you where to stand and measures you by itself. Hold a hand on an on-screen button for one second to press it. Settings > "Debug: where is the problem?" shows one check per stage and saves a report.

## Raspberry Pi 5
```bash
git clone <this repo> && cd <this repo>
bash scripts/install_pi.sh          # packages, Python 3.12, model, then the self-test
.venv/bin/python scripts/check_pi.py
.venv/bin/python -m tryon.app --profile pi
```
The Kinect v1 is the main camera (needs its 12 V adapter). Follow `docs/PI_DAY_CHECKLIST.md` step by step. Details and what is not measured yet: `docs/05_SETUP_RASPBERRY_PI.md`.

## Add your own clothes (two photos)
1. Make a folder in `data/wardrobe_inputs/` with the clothes type in its name: `tshirt_005`, `sweatshirt_002`, `pants_002`.
2. Put two photos in it, named `front.jpg` and `back.jpg` (garment flat, whole, sleeves spread, good light).
3. Start the mirror. It builds the 3D garment by itself (about 10 s) and adds it as a new outfit. If it does not appear, `data/wardrobe/REPORT.txt` says why.
