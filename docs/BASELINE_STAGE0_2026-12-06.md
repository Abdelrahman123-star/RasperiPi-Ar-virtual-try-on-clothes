# Stage 0 visual baseline — 2026-12-06

## Scope

This is a read-only baseline for the Phase 6 application before visual improvements.
No runtime code, garment generation, rendering, body tracking, dependencies, Supabase
configuration, or credentials were changed.

Machine: Windows 11, AMD64, Python 3.12.0 in `.venv`.

## Commands executed

```text
git status --short --branch
ruff check .
ruff format --check .
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/check_env.py
.venv/Scripts/python.exe scripts/check_gl.py
.venv/Scripts/python.exe scripts/benchmark_render.py --profile laptop --seconds 5 --warmup 1 --no-vsync --hidden
.venv/Scripts/python.exe scripts/benchmark_render.py --profile laptop --seconds 5 --warmup 1 --vsync --hidden
.venv/Scripts/python.exe scripts/benchmark_render.py --profile laptop --seconds 5 --warmup 1 --no-vsync --hidden --debug-limbs
.venv/Scripts/python.exe scripts/benchmark_pose.py --source 0 --seconds 8 --warmup 2 --width 1280 --height 720 --infer-width 256
.venv/Scripts/python.exe scripts/evaluate_fit.py --profile laptop --seconds 10 --warmup 3
.venv/Scripts/python.exe -m tryon.app --profile laptop --mode gl --duration 8
.venv/Scripts/python.exe scripts/record_session.py --profile laptop --source 0 --name stage0_webcam_motion_20261206 --seconds 45 --no-preview
```

## Environment and OpenGL

`check_env.py` passed. Installed runtime packages detected:

- NumPy 2.5.5
- OpenCV 5.1.0
- MediaPipe 1.3.0
- moderngl 5.13.0
- GLFW 2.11.0
- PyYAML 6.0.4
- Pillow 13.0.0
- supabase-py 2.34.1
- requests 2.34.2

`check_gl.py` passed:

- GL version: `4.6.0 - Build 32.0.101.7026`
- Renderer: `Intel(R) RaptorLake-S Mobile Graphics Controller`
- Vendor: Intel
- moderngl context version: 460
- Maximum texture size: 16384
- Reported GLSL version: `None` from moderngl context info

## Quality-gate status

- `pytest -q`: **not run** — the configured `.venv` has no `pytest` module.
- `ruff check .`: **not run** — `ruff` is not installed or available on PATH.
- `ruff format --check .`: **not run** — `ruff` is not installed or available on PATH.
- No dependencies were installed because Stage 0 explicitly forbids package installation.

## Rendering benchmarks

All rendering benchmarks used the laptop profile at 1280x720 with a hidden window.

| Scenario | Frames | Mean ms | p50 ms | p95 ms | FPS |
|---|---:|---:|---:|---:|---:|
| Garments, no vsync | 661 | 7.50 | 7.41 | 8.63 | 133.3 |
| Garments, vsync | 641 | 7.74 | 7.03 | 12.59 | 129.1 |
| Debug limbs, no vsync | 909 | 5.43 | 5.32 | 6.39 | 184.0 |

An initial parallel attempt caused an OpenBLAS allocation failure; the vsync benchmark
was rerun alone and completed successfully. This is recorded as an environment/process
contention observation, not as an application failure.

## Webcam pose benchmark

Source `0`, capture 1280x720, inference width 256, segmentation enabled:

- Frames measured: 162
- Pose detected: 162 frames
- Inference mean: 11.3 ms
- Inference p50: 10.4 ms
- Inference p95: 15.9 ms
- Inference-only maximum: 88.4 FPS

MediaPipe emitted repeated LiteRT/OpenBLAS informational warnings and one projection
warning about missing image dimensions. The process still completed successfully.

## Live fit and application smoke test

`evaluate_fit.py` for 10 seconds after a 3-second warmup reported:

- Frames evaluated: 197
- Dropouts: 0
- Facing flips: 0
- Torso overlap: 26.8%
- Spill outside person mask: 37.7%
- Shoulder error: 133.1 px
- Frame jitter: mean 8.16 px, p95 30.22 px
- Pose inference: p50 10.9 ms, p95 12.6 ms

These values are the current measured baseline for this run. They are substantially
worse than the earlier 2026-12-05 result, so the next stage must first reproduce the
framing/calibration conditions before interpreting a visual change as an improvement.

The live GL application smoke test completed successfully:

- Render FPS: 108.7
- Pose FPS: 19.6
- Inference p50: 22.2 ms
- Inference p95: 34.3 ms
- Existing local wardrobe cache loaded 13 items.
- Existing background read-only wardrobe sync also completed; no Supabase data or
  configuration was changed.

## Recorded webcam evidence

The explicit local recording created these gitignored files:

- `data/recordings/stage0_webcam_motion_20261206.mp4`
- `data/recordings/stage0_webcam_motion_20261206.json`

Recording summary:

- 898 total frames
- 893 detected frames
- Yaw range: -2.4° to +79.0°
- Large yaw flips: 0
- Existing evaluator stability: 100.0%

The recording was intended to contain standing, arm raising, walking in place, turning,
and leaning. The recording tool has no action markers, so those motions cannot be
evaluated independently. Landmark ranges show substantial wrist, ankle, and nose motion,
but this is not sufficient evidence to claim that every requested movement was captured.
No face-free webcam image was committed; the raw recording remains local and gitignored.

## Known limitations and failures

1. No Raspberry Pi hardware, Pi camera, Pi OpenGL driver, temperature, or throttling
   measurement was available.
2. No bundled test video was available for reproducible camera-free motion evaluation.
3. The quality gate could not run because `pytest` and `ruff` are absent, and installing
   them was prohibited.
4. The fit run showed high spill and shoulder error; this is documented only and was not
   fixed in Stage 0.
5. The 45-second recording has no timestamped action labels, so movement-specific
   conclusions are limited.

## Stage 1 handoff

Use this report and the two local recording files as the comparison baseline. Before
implementing Stage 1, reproduce the fit run with a deliberately calibrated, fully visible
standing pose and create separately labelled motion recordings if per-motion metrics are
required.
