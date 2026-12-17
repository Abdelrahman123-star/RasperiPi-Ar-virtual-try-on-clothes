# AR Virtual Try-On Mirror

Real-time AR try-on: camera -> body tracking -> 3D garments from your Supabase wardrobe, on a Windows laptop first, then on a Raspberry Pi 5 connected to a TV.

## How to use this environment with Antigravity
1. Unzip, open the folder in Antigravity, run `git init` and make a first commit.
2. Antigravity loads `AGENTS.md` / `GEMINI.md` and `.agents/rules/*.md` automatically (the strict rules). Workflows are in `.agents/workflows/` (also copied to `.agent/workflows/` for older versions); use them with `/start-phase`, `/benchmark`, `/review-before-done`, `/add-garment-type`, `/port-to-pi`.
3. Put your phone-app repo next to this folder (read-only reference), for example `../wardrobe-app`.
4. Open `PROMPTS.md` and paste Prompt 0 into the agent.

## Map
- `AGENTS.md` / `GEMINI.md` — mission + non-negotiable rules (always active)
- `.agents/rules/` — detailed rules (style, performance budget, geometry, security, testing, garments)
- `.agents/workflows/` — repeatable procedures
- `docs/` — brief, architecture, roadmap, setup guides, algorithms, risks, references, progress log; `docs/14_PHONE_TO_MIRROR.md` = how phone-app clothes reach the mirror
- `src/tryon/` — package (camera, config, filters, platform are implemented; the rest are stubs for later phases)
- `scripts/` — environment check, OpenGL probe, model download, pose benchmark
- `config/` — YAML profiles (`default`, `laptop`, `pi`; create `local.yaml` for personal overrides)
- `tests/` — pytest (11 tests, no camera needed)

## Quick start (Windows, PowerShell)
```powershell
py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt ; pip install -e .
python scripts/download_models.py ; python scripts/check_env.py ; python scripts/check_gl.py
pytest -q
```
Full guides: `docs/04_SETUP_WINDOWS.md`, `docs/05_SETUP_RASPBERRY_PI.md`.

## Status
See `docs/PROGRESS.md`. Phases 0-6 are approved; what still needs testing is in `docs/CHECK_WHEN_BACK.md`.

## Run the mirror with a Kinect v1
```powershell
python -m tryon.app --profile kinect
```
Stand 2-2.5 m away: it tells you where to stand and measures you by itself. Hold a hand on an on-screen button to change clothes.

## Add your own clothes (two photos)
1. Make a folder in `data/wardrobe_inputs/` with the clothes type in its name: `tshirt_005`, `sweatshirt_002`, `pants_002`.
2. Put two photos in it, named `front.jpg` and `back.jpg` (garment flat, whole, sleeves spread, good light).
3. Start the mirror. It builds the 3D garment by itself (about 10 s) and adds it as a new outfit. If it does not appear, `data/wardrobe/REPORT.txt` says why.
