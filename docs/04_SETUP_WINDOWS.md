# 04 — Windows 11 setup (HP ZBook G6)

1. Install Git and Python 3.11 (python.org installer with "Add to PATH", or `winget install Python.Python.3.11`).
2. In PowerShell inside the project folder:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
copy .env.example .env             # then fill in Supabase values (ANON key only)
python scripts/download_models.py
python scripts/check_env.py
python scripts/check_gl.py
```
3. Webcam: the code tries Media Foundation (`cv2.CAP_MSMF`) first and falls back to DirectShow (`cv2.CAP_DSHOW`). On the HP ZBook webcam at 1280x720, MSMF measured 30.5 FPS / 1.1 s to open vs DirectShow 20.2 FPS / 2.6 s (D-025). Keep this inside `src/tryon/platform/`.
4. Hybrid graphics: the ZBook has Intel integrated graphics plus the NVIDIA T1000. For this project either is fine for rendering. If you want the NVIDIA GPU, set Python to "High performance" in Windows Settings > System > Display > Graphics.
5. The T1000 has little VRAM, so do not plan on running large neural models locally. Use the cloud for the optional Phase 8.
6. Test without a camera at any time with a video file: `python scripts/benchmark_pose.py --source assets/test_videos/walk.mp4`. Record one with your phone (person standing, turning slowly, raising arms) and put it in `assets/test_videos/`.
