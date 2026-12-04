# 03 — Tech stack (approved list; anything else needs user approval)

| Purpose | Choice | Why | Fallback |
|---|---|---|---|
| Language | Python 3.11 (3.10-3.12 OK) | User's choice; MediaPipe wheels exist for these versions | — |
| Camera/video | OpenCV (`opencv-python`; `-headless` on Pi) | Same code on both machines | `imageio` / `ffmpeg` pipe |
| Pose + mask | MediaPipe **Tasks API** `PoseLandmarker` (lite model) | CPU-friendly, 33 landmarks, 3D world landmarks, segmentation mask | ONNX Runtime + MoveNet/RTMPose (docs/12) |
| Smoothing | One Euro filter (own implementation, `filters.py`) | Standard for jittery landmarks | Exponential smoothing |
| 3D rendering | `moderngl` + `glfw` window | Light, OpenGL ES-level features run on Pi 5 | `pygame` + moderngl, or Panda3D |
| Math | numpy | Everything is small matrices | — |
| Config | PyYAML | Simple profiles | — |
| Wardrobe | `supabase` (supabase-py), `requests`, `pillow` | Reads existing database | REST via `requests` |
| Background removal (Phase 5) | Prefer the cutout already produced by the phone pipeline; else `rembg` (needs approval, check aarch64) | Avoid heavy models on the Pi | Do removal on laptop/cloud ahead of time |
| Tests/lint | pytest, ruff | Fast, simple | — |

Important version notes:
- Raspberry Pi OS may ship a newer system Python than MediaPipe supports. Check `python3 --version` on the Pi. If it is newer than 3.12, install Python 3.11 with `uv` (https://docs.astral.sh/uv/) and create the venv from it.
- MediaPipe: use `mediapipe.tasks.python.vision.PoseLandmarker`. The older `mp.solutions.pose` API is legacy; do not use it for new code.
- Pi 5 OpenGL: the Pi 5 GPU is driven by the open-source Mesa driver which exposes roughly OpenGL 3.1 / OpenGL ES 3.1. Write shaders in a conservative dialect (GLSL 3.00 es / 1.40 style features), no compute, no geometry shaders, no tessellation. Verify with `scripts/check_gl.py` BEFORE writing the renderer.
- Pin exact versions in requirements.txt after Phase 0 (`pip freeze` of the working set, filtered to direct deps).
