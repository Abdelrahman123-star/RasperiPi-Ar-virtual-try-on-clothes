# PROGRESS (agent updates this at the end of every task)

## 2026-12-22 - Class diagram of the whole project
- `docs/class_diagram/`: 13 sheets (mirror, phone app, API, database) as one PDF, PNG pictures and editable Mermaid `.mmd` files.
- Class, field and method names were checked by script against both repositories. No code changed.
- `simple_class_diagram`: a one-page version for the report, with 13 main classes and simplified names.
- `halo_overview_class_diagram`: the full HALO plan by phase (14 classes); it includes planned features that are not built yet.

## 2026-12-20 - Raspberry Pi 5 live mirror running on TV (`main`)
- Full `scripts/check_pi.py` completed on Raspberry Pi 5 (`aarch64`, Python 3.12, Xbox 360 Kinect v1 Model 1473 via camera-only `libfreenect.so`, D-087):
  - OpenGL `3.1 Mesa 26.2.8-1~bpo13+0~rpt1` (GLSL 310), GPU `V3D 7.1.10.2`, all shaders compiled, camera picture alone `21.5 ms/frame` (~46.5 FPS).
  - Body tracking (`pose_landmarker_lite.task`): **`26 ms/frame = 38 FPS`** (budget >= 15 FPS).
  - Pi health: **CPU `43 C`**, power and heat OK.
  - Result: `Works, but read the WARN lines` (saved on Pi at `data/debug/pi_check_20261219_034356.txt`).
- `.env` configured on the Pi (not in git) and live mirror launched on the TV via `PYTHONPATH=src DISPLAY=:0 bash deploy/run_mirror.sh` — confirmed working by the user.
- Open / not yet verified on Pi 5:
  - `scripts/install_pi.sh` does not install `-e .` and `deploy/run_mirror.sh` does not set `PYTHONPATH=src` (needed before unattended autostart).
  - Full `pi_check_20261219_034356.txt` camera/depth % and `WARN` lines not yet copied into this log.
  - Cold-boot kiosk autostart (`scripts/install_autostart.sh`) and 30-minute soak test not yet verified.
  - First phone-app garment build time on Pi 5 not yet measured.

## 2026-12-19 - Raspberry Pi 5 bring-up: OpenGL OK, Kinect Model 1473 camera-only fix (`main`)
- First real Pi 5 run of `scripts/check_pi.py`:
  - OpenGL `3.1 Mesa 26.2.8-1~bpo13+0~rpt1` (GLSL code 310), GPU `V3D 7.1.10.2`, all shaders compiled, drawing camera picture alone `21.5 ms/frame`.
  - `libfreenect_sync` printed `Could not open audio: -1` and hung on the user's Kinect Model 1473 (`045e:02ad` / `02ae`).
  - Probed `libfreenect.so` with `freenect_select_subdevices(ctx, FREENECT_DEVICE_CAMERA)` on the Pi 5: `init: 0`, `num_devices: 1`, `open: 0` immediately.
- Fix: switched `src/tryon/platform/kinect_linux.py` from `libfreenect_sync.so` to camera-only `libfreenect.so` (RGB + registered depth, skipping motor/audio); updated `tests/test_kinect_source.py` (see D-087).
- Gate: `ruff check .` clean, `ruff format --check .` clean (160 files), `python -m pytest -q` -> `423 passed, 1 skipped`.
- Open: awaiting `git pull` + full `scripts/check_pi.py` run on the Pi 5 to measure live camera/depth/pose FPS and temperature.



## 2026-12-17 - T-shirt looked transparent (branch phase-7g-garment-fit)

- Cause: the light map and fold map copied brightness from the video, including where the wearer's white
  top ends and the dark trousers begin, so those clothes seemed to show through. Alpha was 1.
- Fix: the light map varies left to right only, and folds are read only well inside the worn top.
- Checked on the saved snapshot that showed it; two regression tests added. Not yet tried live.

## 2026-12-17 - T-shirt looked cartoonish at the chest and belly (branch phase-7g-garment-fit)

- Cause: the photo texture was fine. The torso was lit as smooth ovals (dark sides like a pipe, a visible
  line where the waist oval meets the chest oval) and had no folds.
- Fix: the big shading uses a much flatter normal, and the creases of the clothes the person is really
  wearing are read from the video (brightness divided by its blur, inside the person only) and
  multiplied onto the garment. See D-081.
- Checked on three saved Kinect snapshots (long-sleeve top and tank top). 387 tests passed, 1 skipped.
- Measured: 2.97 ms per camera frame on the laptop for the fold map. Not measured on the Pi.
- Open: not yet tried live in motion by the user. A strong print on the wearer's own top may show faintly.

## 2026-12-17 - Phone t-shirt on the Kinect: sleeves, width, body size, room light (branch phase-7g-garment-fit)

The first t-shirt photographed in the phone app looked bad on the Kinect. Four fixes, each checked on the
same two saved snapshots:

- Sleeves: a white stripe on a white sheet read as background and cut both sleeves off. Fabric of the
  garment's colour just beyond such a gap is joined back on; a cuff detected on the shoulder is taken
  from the other sleeve. Sleeve length on this shirt: 7.5 / 2.7 cm before, 8.5 / 6.5 cm after.
- Width: looser fit (shoulder seam 5.5 cm outside the joint instead of 3, ease up to 2.8 cm instead of 1.2),
  and turns under 15 deg are ignored when placing the garment (13 deg was read on a person standing square).
- Body size: live measuring with the depth sensor now also updates shoulder width, torso, upper arm and
  forearm. Before, a person the 3 s measurement missed kept the average body's lengths.
- Light: the garment is shaded by a heavily blurred 80x60 light map of the video and sampled slightly
  softer. Measured 0.34 ms per frame on the laptop. Not measured on the Pi.
- Checks: ruff clean, 386 tests passed, 1 skipped. The three older t-shirt photo sets still build valid.
- Open: not yet tried live by the user. The live length measuring is covered by unit tests only
  (snapshots hold one frame). Armpit confidence on this photo pair is still low (0.32).

## Fix: Kinect picture was not mirrored (2026-12-17)
- The Kinect v1 driver delivers a mirrored picture, and `FrameSource` flipped it again. `kinect_win.py` now
  un-mirrors colour and aligned depth, so the app's single flip gives a mirror view. Needs a look on the device.

## Phase 7e: phone photos -> mirror, over Supabase (2026-12-17)
- New `src/tryon/wardrobe/photos.py`: a background thread downloads the signed-in user's front/back photos
  from the private `garment-photos` bucket into `data/wardrobe_inputs/<type>_phone_<id>/` every 30 s. The
  existing input watcher builds them. `--standalone` turns it off. One-off: `python -m tryon.wardrobe.photos`.
- `SupabaseWardrobe` now filters by `user_id` (admin accounts can select every user's rows).
- Measured on the laptop with a real t-shirt uploaded from the phone app: download 5.3 s (including sign-in),
  build 14 s, status valid. Gate: ruff clean, pytest 371 passed, 1 skipped.
- Not verified yet: wearing it in front of the camera, delete/retake against the real database, the Pi.

## Current status
- 2026-12-20 (latest, `main`): **Phase 7 in progress on Raspberry Pi 5.** The mirror runs live on the Pi 5 + TV + Xbox 360 Kinect v1 Model 1473 (`OpenGL 3.1 Mesa`, GPU `V3D 7.1.10.2`, pose `38 FPS` / `26 ms`, CPU `43 C`). Remaining for Phase 7 DoD: fix `PYTHONPATH`/`-e .` for `run_mirror.sh`, verify cold-boot autostart, run 30-minute soak test, and log full `pi_check` + live session metrics.
- Last approved phase: 6 (Wardrobe integration and outfits)

## Benchmarks (measured; append rows, never edit old ones)
| Date | Machine | Source | Resolution | Pose model | Pose FPS | p50 ms | p95 ms | Render FPS | Temp | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04 | Windows AMD64 (HP ZBook G6) | webcam `0` | 1280x720 (infer 256) | pose_landmarker_lite.task | 78.3 (max infer) | 12.0 | 14.3 | n/a | n/a | 100 frames in 10 s (~10 FPS webcam delivery); 0 poses detected (shutter/lighting/framing); seg mask ON |
| 2026-12-04 | Windows AMD64 (HP ZBook G6) | webcam `0` | 640x480 (infer 256) | pose_landmarker_lite.task | 83.7 (max infer) | 11.8 | 12.6 | n/a | n/a | 100 frames in 10 s (~10 FPS webcam delivery); 0 poses detected (shutter/lighting/framing); seg mask ON |
| 2026-12-04 | Windows AMD64 (HP ZBook G6) | webcam `0` (`tryon.app`) | 1280x720 (infer 256) | pose_landmarker_lite.task | 9.9 (cam-limited) | 25.9 | 39.1 | 58.8 | n/a | 4 s automated smoke test (`--profile laptop`); decoupled display stayed ~59 FPS |
| 2026-12-04 | Windows AMD64 (HP ZBook G6) | webcam `0` (`tryon.app`, live user) | 1280x720 (infer 256) | pose_landmarker_lite.task | ~30 (live) | 22.1–26.0 | ~40.0 | 55–60 | n/a | Live user test: smooth mirrored skeleton, front yaw ±1–2 deg, smooth ±75 deg on 90 deg turns (no flips), calibration saved (shoulder 0.32 m) |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`) | 1280x720 | n/a | n/a | 4.92 (render) | 6.26 (render) | 197.0 | n/a | 777 frames; per-frame RGB upload + depth-only occluders + debug capsules |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --vsync`) | 1280x720 | n/a | n/a | 16.53 (render) | 17.73 (render) | 60.3 | n/a | 240 frames; steady 60 Hz vsync |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | webcam `0` (`tryon.app --mode gl`) | 1280x720 (infer 256) | pose_landmarker_lite.task | 23.3 | 34.4 | 72.0 | 59.8 | n/a | 4 s live GL smoke test; OpenGL 3.3 core, video quad + depth occluders + 3D capsules |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | webcam `0` (`tryon.app --mode gl`, live user) | 1280x720 (infer 256) | pose_landmarker_lite.task | ~30 (live) | ~24 | ~40 | 60.0 | n/a | Live user verification after multi-segment depth + multi-joint alignment fix; 90 deg turn stable, occlusion working, Phase 2 approved |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, garments) | 1280x720 | n/a | n/a | 5.37 (render) | 7.94 (render) | 173.0 | n/a | 684 frames; LBS skinned tshirt (969 verts) + pants (983 verts) + occluders + video upload |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --vsync`, garments) | 1280x720 | n/a | n/a | 16.61 (render) | 20.15 (render) | 59.9 | n/a | 238 frames; steady 60 Hz vsync with skinned tshirt + pants |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | webcam `0` (`tryon.app --mode gl`, garments) | 1280x720 (infer 256) | pose_landmarker_lite.task | 15.1 | 51.2 | 115.4 | 59.9 | n/a | 4 s live GL garments smoke test; cached tshirt + pants fitted from body_profile.json |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, `.glb` tshirt + pants) | 1280x720 | n/a | n/a | 4.99 (render) | 13.74 (render) | 160.3 | n/a | 634 frames; sculpted `tshirt.glb` (11,255 verts decimated from 122k) + pants (983 verts) + occluders |
| 2026-12-04 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --vsync`, `.glb` tshirt + pants) | 1280x720 | n/a | n/a | 16.53 (render) | 24.88 (render) | 60.0 | n/a | 239 frames; steady 60 Hz vsync with sculpted `tshirt.glb` + pants |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, Plan B `.glb` + baked AO) | 1280x720 | n/a | n/a | 4.58 (render) | 5.99 (render) | 209.6 | n/a | 829 frames; welded `tshirt.glb` (10,970 verts) + baked fold/armpit AO + soft edge shading |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | webcam `0` (`tryon.app --mode gl`, Plan B) | 1280x720 (infer 256) | pose_landmarker_lite.task | 23.8 | 30.7 | 61.8 | 57.7 | n/a | 4 s live smoke test after pre-RGB downscale + 45 ms prediction + image-matched scale + ear neck occluder |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | webcam `0` (`evaluate_fit.py`, live user) | 1280x720 (infer 256) | pose_landmarker_lite.task | ~51.5 (max infer) | 19.4 | 23.7 | n/a | n/a | 119 frames; torso overlap 71.2%, spill 8.8%, shoulder err 28.3 px, frame jitter 0.36 px; Phase 3 approved |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, Phase 4) | 1280x720 | n/a | n/a | 5.03 (render) | 8.70 (render) | 181.7 | n/a | 717 frames; Phase 4 hand occluder spheres + neck occluder + mask-clipping shader |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | webcam `0` (`evaluate_fit.py`, live user, Phase 4) | 1280x720 (infer 256) | pose_landmarker_lite.task | ~58.5 (max infer) | 17.1 | 20.3 | n/a | n/a | 329 frames; dropouts=0, facing_flips=0, torso overlap 69.6%, spill 2.3%, shoulder err 4.7 px, jitter mean 1.26 px / p95 2.93 px; added `longsleeve.glb` + `[T]` top switch, below-cuff side-view occluder, off-screen limb sanitization; 60 tests pass; Phase 4 approved |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, Phase 5) | 1280x720 | n/a | n/a | 7.94 (render) | 17.31 (render) | 107.3 | n/a | 318 frames; Phase 5 mipmapped 512x512 textures (`garment.frag` sampler + 4 fabric patterns + RGBA cutout pipeline); 69 tests pass |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, PBR Option A) | 1280x720 | n/a | n/a | 6.24 (render) | 17.71 (render) | 122.8 | n/a | 366 frames; full glTF PBR (`baseColor` + `normalTexture` + `ORM`) + room-direction lighting; 92 tests pass |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, Cloth+IBL+Shadows) | 1280x720 | n/a | n/a | 8.70 (render) | 12.16 (render) | 108.2 | n/a | 323 frames; 96-particle Verlet cloth cage + DQS + live 16x9 webcam IBL + dynamic bend wrinkles + soft contact shadows; 96 tests pass |
| 2026-12-05 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, 4xMSAA+Phong+ACES) | 1280x720 | n/a | n/a | 11.21 (render) | 13.37 (render) | 88.6 | n/a | 264 frames; 4x MSAA + Phong subdivision (<4.5k->~14k verts) + UV-seam normal welding + cloth-calibrated ACES PBR; 96 tests pass |
| 2026-12-10 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | Xbox 360 Kinect v1 (`tryon.app --source kinect`) | 640x480 (infer 256) | pose_landmarker_lite.task | 21.5 | 35.5 | 58.2 | 60.0 | n/a | 4 s live GL smoke test via direct `Kinect10.dll` ctypes wrapper (`src/tryon/platform/kinect_win.py`); zero extra deps/OBS |
| 2026-12-10 | Windows AMD64 (HP ZBook G6, Intel UHD 630) | synthetic (`benchmark_render.py --no-vsync --hidden`, aspect viewport + fast-attack mask) | 1280x720 | n/a | n/a | 22.78 (render) | 33.30 (render) | 42.6 | n/a | 84 frames (shared iGPU while live app was open); verified 4:3 pillarbox viewport + clamped fast-attack person-mask shader |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | synthetic (`benchmark_render.py --no-vsync --hidden`, Stage 0) | 1280x720 | n/a | n/a | 7.41 | 8.63 | 133.3 | n/a | 661 frames; current visual baseline, garments |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | synthetic (`benchmark_render.py --vsync --hidden`, Stage 0) | 1280x720 | n/a | n/a | 7.03 | 12.59 | 129.1 | n/a | 641 frames; current visual baseline, garments |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | synthetic (`benchmark_render.py --no-vsync --hidden --debug-limbs`, Stage 0) | 1280x720 | n/a | n/a | 5.32 | 6.39 | 184.0 | n/a | 909 frames; current visual baseline, debug limbs |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`benchmark_pose.py`, Stage 0) | 1280x720 (infer 256) | pose_landmarker_lite.task | 88.4 (max infer) | 10.4 | 15.9 | n/a | n/a | 162 frames, 162 detected; segmentation ON |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`evaluate_fit.py`, Stage 0) | 1280x720 (infer 256) | pose_landmarker_lite.task | n/a | 10.9 | 12.6 | n/a | n/a | 197 evaluated; overlap 26.8%, spill 37.7%, shoulder error 133.1 px, jitter mean 8.16 px / p95 30.22 px, dropouts 0, facing flips 0 |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`tryon.app --mode gl`, Stage 0) | 1280x720 (infer 256) | pose_landmarker_lite.task | 19.6 | 22.2 | 34.3 | 108.7 | n/a | 8 s live GL smoke test; local cache loaded 13 wardrobe items; read-only sync completed |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`record_session.py`, Stage 0) | 1280x720 | pose_landmarker_lite.task | n/a | n/a | n/a | n/a | n/a | 898 frames, 893 detected; yaw -2.4..+79.0°, 0 flips, evaluator stability 100%; action segments were not labelled |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam `0` (`evaluate_segmentation.py`, live user, mode thread) | 1280x720 (infer 256, crop 256x256) | pose lite + selfie_multiclass_256x256 | 22.2 updates/s | 10.4 (pose) / 88.4 (class) | 11.8 (pose) / 96.1 (class) | n/a | n/a | label 2.2/2.8 ms; 255 of 503 class frames dropped (latest wins); RSS peak 401 MB; UNKNOWN 6.7%, conf 0.82, flicker 0.051 |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam `0` (`evaluate_segmentation.py`, live user, mode inline/3) | 1280x720 (infer 256) | pose lite + selfie_multiclass | 16.9 updates/s | 9.7 / 89.1 (class) | 10.8 / 95.8 (class) | n/a | n/a | pose gap p95 150 ms (stutter): inline schedule rejected |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam `0` (`tryon.app --standalone`, segmentation off, GIL 5 ms) | 1280x720 (infer 256) | pose lite | 20.2 | 21.7 | 29.8 | 143.2 | n/a | 25 s, person in frame; baseline for Stage 1 |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam `0` (`tryon.app --standalone --segmentation thread`, GIL 5 ms) | 1280x720 (infer 256) | pose lite + selfie_multiclass | 16.6 | 20.4 | 30.0 | 142.4 | n/a | label 33.4/53.7 ms: render thread starves inference thread (GIL) |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam `0` (`tryon.app --standalone`, segmentation off, GIL 0.5 ms) | 1280x720 (infer 256) | pose lite | 20.2 | 15.3 | 15.8 | 143.9 | n/a | switch interval alone speeds up existing pose inference |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam `0` (`tryon.app --standalone --segmentation thread`, GIL 0.5 ms) | 1280x720 (infer 256) | pose lite + selfie_multiclass | 20.3 | 15.2 | 17.0 | 140.2 | n/a | class 94/99 ms; label 4.9/8.4 ms; recommended configuration |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | recording `stage0_webcam_motion_20261206.mp4` (`compare_segmentation.py`) | 1280x720 (infer 256) | pose lite + selfie_multiclass | n/a | 81.0 (class) | 83.2 (class) | n/a | n/a | 448 frames; crop vs full frame: false person px turned 19.9% vs 39.2%, IoU 0.62 vs 0.53; front UNKNOWN 7.8% |
| 2026-12-19 | Raspberry Pi 5 (`aarch64`, V3D 7.1.10.2) | Xbox 360 Kinect v1 (`scripts/check_pi.py`) | 640x480 | pose_landmarker_lite.task | 38.0 | 26.0 | n/a | 46.5 (cam quad, 21.5 ms) | 43 C | OpenGL 3.1 Mesa 26.2.8, all shaders compiled; power & heat OK; live mirror confirmed on TV via `run_mirror.sh` |

## Environment facts (fill in during Phase 0)
- Laptop Python / pip freeze summary: Windows-11-10.0.26300-SP0, Python 3.12.5 (64bit, AMD64); `numpy==2.5.5`, `opencv-python==5.1.0.95`, `mediapipe==1.3.0`, `moderngl==5.13.0`, `glfw==2.11.0`, `pyyaml==6.0.4`, `pillow==13.0.0`, `python-dotenv==1.2.4`, `supabase==2.34.1`, `requests==2.34.2`; dev: `pytest==9.2.0`, `ruff==0.17.6`.
- Laptop OpenGL (from `scripts/check_gl.py`): `GL_VERSION: 4.6.0 - Build 31.0.101.2140`, `GL_RENDERER: Intel(R) UHD Graphics 630`, `GL_VENDOR: Intel`, `moderngl version_code: 460`, `max texture: 16384`.
- Pi OS version, Python version, GL version/renderer (from check_gl.py): Raspberry Pi 5 (`aarch64`), Python 3.12, `OpenGL 3.1 Mesa 26.2.8-1~bpo13+0~rpt1` (GLSL 310), GPU `V3D 7.1.10.2` (verified via `scripts/check_pi.py`, 2026-12-19).
- MediaPipe installable on Pi? yes (`pose_landmarker_lite.task` verified on Pi 5 `aarch64` Python 3.12 at `26 ms/frame = 38 FPS`, 2026-12-19).

## Open issues
- On a full 90° side turn, live yaw reaches ~±75–80° smoothly without flips (single-camera Z compression); documented as a known monocular RGB limitation in `docs/12_RISKS_AND_FALLBACKS.md`.
- `scripts/check_gl.py` printed `GLSL version: None` because `moderngl.Context.info` does not populate `GL_SHADING_LANGUAGE_VERSION` (context `version_code` is `460`, i.e., OpenGL 4.6). Shaders stay conservative (GLSL ES 3.00 / 330 core level) for Pi 5 compatibility.
- Laptop default GPU for Python is `Intel(R) UHD Graphics 630` (fine for development; can switch Python to NVIDIA T1000 in Windows Graphics settings if desired).
- Wrapping flat 2D phone-app garment cutouts (`crop_base64`) directly onto 3D meshes produces visible photo-lighting/seam artifacts; Phase 6 approved to keep current Supabase sync + offline cache + 3-layer outfit pipeline as-is and optionally upgrade to universal `.glb` import with embedded textures later.
- Stage 0 visual baseline is recorded in `docs/BASELINE_STAGE0_2026-12-06.md`. The current fit run is materially worse than the previous 2026-12-05 run, so Stage 1 must reproduce camera framing and calibration before comparing improvements.
- Phase 7 visual-improvement implementation is recorded in `docs/VISUAL_IMPROVEMENTS_PHASE7.md`. Latest serial validation: 100 tests passed; synthetic render 157.9 FPS; live GL smoke test 144.0 FPS render / 20.3 FPS pose; fit 89.3% overlap, 19.0% spill, 48.3 px shoulder error, 1.70 px mean jitter, 0 dropouts, 0 facing flips. Pi 5 hardware validation and a human-operated labelled action recording remain open.
- Universal fitting audit completed read-only in `docs/UNIVERSAL_FITTING_AUDIT_2026-12-06.md`: 13 cached wardrobe records, 5 GLB assets, T-key selection path, current category mappings, fitted mesh statistics, material flags, and compatibility gaps documented. No production fitting code changed in this audit.
- Universal standalone fitting update: added persistent GLB metadata, confidence-weighted/smoothed body measurements, category labels, default soft mask clipping, opaque garment alpha behavior, and `--standalone` no-network mode. `scripts/evaluate_garments.py` passed 18 structural OpenGL cases for each of 5 GLBs; human fit remains unverified because no person was visible during the latest webcam run.

| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | `scripts/evaluate_garments.py` | 1280x720 hidden GL | 5 GLBs | n/a | n/a | 23.8–28.0 | n/a | n/a | 18 synthetic rotation/distance cases per garment; all assets loaded and rendered; generic assets marked fallback-review |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | `tryon.app --mode gl --duration 6 --standalone` | 1280x720 (infer 256) | pose_landmarker_lite.task | 18.4 | 19.4 | 144.3 | 1.0 | n/a | Standalone no-network smoke test; no tracked person present, so fit/occlusion metrics unavailable |

| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | synthetic (`benchmark_render.py --no-vsync --hidden`, Phase 7 visual changes) | 1280x720 | n/a | n/a | 6.33 | 7.46 | 157.9 | n/a | 783 frames; bounded body observations, proportion-aware garment scale, person-region ambient RGB |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`benchmark_pose.py`, Phase 7 visual changes) | 640x480 capture, infer 256 | pose_landmarker_lite.task | 9.9 | 11.3 | n/a | n/a | n/a | 100 frames, 92 detected |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`tryon.app --mode gl`, Phase 7 visual changes) | 1280x720 (infer 256) | pose_landmarker_lite.task | 22.1 | 34.8 | 144.0 | 20.3 | n/a | 8 s live GL smoke test; 13 cached wardrobe items; no runtime failure |
| 2026-12-06 | Windows AMD64 (Intel RaptorLake-S Mobile Graphics Controller) | webcam `0` (`evaluate_fit.py`, Phase 7 visual changes) | 1280x720 (infer 256) | pose_landmarker_lite.task | n/a | 11.4 | 13.1 | n/a | n/a | 200 evaluated; overlap 89.3%, spill 19.0%, shoulder error 48.3 px, jitter mean 1.70 px / p95 5.53 px, dropouts 0, facing flips 0 |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | Stage 0 recording (`tryon.app --halo-garment`, synthetic-photo T-shirt) | 1280x720 (infer 256) | pose_landmarker_lite.task | 30.2 | 21.4 | 28.4 | 124.9 | n/a | Stage B: 13,034-vert photo-reconstructed tee via HALO loader (load 18 ms); offscreen frame 4.19 ms p50 vs 2.68 ms without garment |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam (`tryon.app --halo-garment data/wardrobe/tshirt_001`, live user, ~90 s) | 1280x720 (infer 256) | pose_landmarker_lite.task | 20.2 | 21.2 | 29.6 | 144.0 | n/a | First real-photo T-shirt (15,000 verts, 29,260 tris, load 58 ms); scale = size-M estimate (no tape measurement) |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam MSMF (`tryon.app --halo-garment tshirt_001`, live user, ~6 min) | 1280x720 (infer 256) | pose_landmarker_lite.task | 29.5 | 20.4 | 32.8 | 141.3 | n/a | After D-025..D-027: pose 20.2 -> 29.5 FPS; no body 7.3 % of frames, fading 2.6 %; not calibrated (default body, tee 75 cm) |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam MSMF (`tryon.app --halo-garment tshirt_001`, live user, ~73 s) | 1280x720 (infer 256) | pose_landmarker_lite.task | 23.9 | 12.5 | 19.4 | 58.4 | n/a | After D-028..D-030: loop capped 60 FPS -> inference p50 20.4 -> 12.5 ms; auto-calibrated in 26 s (shoulder 0.31 m); tee 61.4 cm; body lost 0.1 %, fading 0.7 %; tee drawn 4234 / hidden 0 |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam MSMF (`tryon.app --halo-garment tshirt_001 --halo-garment jeans_001`, live user, ~2.3 min) | 1280x720 (infer 256) | pose_landmarker_lite.task | 18.7 | 11.0 | 12.5 | 58.4 | n/a | First full outfit (tee 12,482 + jeans 10,540 verts); auto-calibrated in 27 s (tee 60.2 cm, jeans 110.4 cm); body lost 2.0 %, fading 2.0 %; tee drawn 7902/0, jeans drawn 4788 / hidden 3114 (knees not visible); hip_width_ratio stayed 1.0 (mask-scale bug, fixed after) |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam MSMF (outfit tshirt_001 + jeans_001 after D-035, live user, ~1.7 min) | 1280x720 (infer 256) | pose_landmarker_lite.task | 24.4 | 9.8 | 11.1 | 58.5 | n/a | Jeans hidden 1350/5742 (23.5 %, was 39 %; hips out of view); tee 5742/0; body lost 4.8 %, fading 5.0 %; auto-calibration never succeeded (0/20 valid frames each try: wrists/elbows/hips not all visible), so the hip-outline fix is NOT yet verified live; pose FPS back to 24.4, so the 18.7 earlier was not caused by the second mesh |
| 2026-12-08 | Windows AMD64 (HP ZBook G6) | webcam MSMF (groomed outfit, after D-036/D-037, live user, ~1.9 min) | 1280x720 (infer 256) | pose_landmarker_lite.task | 18.1 | 10.4 | 79.9 | n/a | n/a | Jeans drawn 6622 / hidden 169 (2.5 %, was 23.5-39 %); tee 6791/0; body lost 0.1 %, fading 0.3 %; auto-calibration failed all session (0/20 valid frames); B toggle not used; session ended with a traceback in the camera and render threads at cv2 calls (exception line filtered out of the log; looks like an external interrupt, not confirmed); render_fps not reported (0.0) |

- 2026-12-08 Stage 0 third-party integration audit (AR-only, no Pi work): cloned FashionCraft, Softwear, Drakit0 Try-On and PBD_Taichi to `..\HALO-AR-References\` (outside this repo). Results in `docs/THIRD_PARTY_INTEGRATION_AUDIT.md`. PBD_Taichi has no license and `taichi` has no aarch64 wheel, so it was rejected; Softwear has no portable code; Drakit0 contributes the multiclass-segmenter idea; FashionCraft is usable only as an offline GUI tool. 3 of 5 GLBs are missing from `assets/LICENSES.md` (all CC-BY-4.0). No source code changed; no tests run because nothing executable changed. Waiting for approval of the integration plan.

- 2026-12-08 Stage 1 (phase 7a) body segmentation: new `src/tryon/segmentation.py` (multiclass class model on a person crop in a latest-frame-wins thread + pose-guided, confidence-aware body-part map with UNKNOWN), app/CLI wiring (`--segmentation`, off by default), opt-in `runtime.gil_switch_interval_ms`, `scripts/evaluate_segmentation.py`, `scripts/compare_segmentation.py`, 36 new tests. Full report: `docs/INTEGRATION_IMPLEMENTATION_REPORT.md`. Quality gate: ruff clean, format clean, 139 passed, 2 failed (pre-existing on `main`, see below). Not connected to rendering yet (Stage 6).
- Pre-existing failing tests on `main` (commit `c892e5a`), reproduced in a clean worktree: `test_wardrobe.py::test_category_registry_maps_phone_app_taxonomy[long_sleeved_dress-...]` (dress maps to `longsleeve`, test expects `tshirt`) and `test_category_registry_exposes_distinct_fitting_profiles` (expects fit category `dress`). Not touched in Stage 1.
- Pre-existing performance issue found: the GL render loop (144 FPS) holds the GIL in `moderngl.Framebuffer.use` (~0.6 ms per call), starving the inference thread (pose infer ~21 ms in-app vs ~10 ms standalone). Opt-in mitigation `--gil-switch-ms 0.5` measured; renderer fix belongs to Stage 6.
- `assets/LICENSES.md` still lacks the 3 CC-BY-4.0 GLBs found in the Stage 0 audit (planned for Stage 3).
- 2026-12-08 Blender reference rig (tooling + docs only; no production code changed): `assets/blender/halo_reference_rig.{blend,glb}` + `_spec.json`, built by `scripts/blender/export_rig_spec.py` (reads `skeleton.py`) and `build_reference_rig.py` (Blender 5.2.3), checked by `verify_reference_rig.py` (PASS: 11 names match, heads <= 0.0005 mm, axes <= 0.011 deg, IBM err <= 1.2e-6) and `tests/test_reference_rig.py`. Guide: `docs/BLENDER_GARMENT_GUIDE.md`. Quality gate: ruff clean, format clean, 141 passed, 2 failed (same pre-existing wardrobe tests).
- GLB loader does NOT support glTF skins: `skins`, `JOINTS_0`, `WEIGHTS_0` and inverse bind matrices are never read (accessor reader cannot parse MAT4); garments are refit and auto-skinned, never using `neck` or leg bones. Role detection matches substrings of the node path, so names containing "arm" (e.g. `Armature`, `Garment`) become sleeves (confirmed by probe). GLB bottoms are not supported. Not fixed (out of scope).
- 2026-12-08 Garment reconstruction Stage A (research + architecture only, no production code): `docs/GARMENT_RECONSTRUCTION_ARCHITECTURE.md`. Cloned Clothware, AutoGarmentCode and the official GarmentCode (`korostele/garmentcode` does not exist) to `..\HALO-AR-References\`. Clothware: no root license, Py3.7/CUDA/PyTorch 1.10 stack. AutoGarmentCode `work/`: calls an OpenAI-compatible API (privacy violation) + SMPL tools. GarmentCode/pygarment 2.0.2 (MIT): installs on Py3.12/Windows in a separate scratch venv but pins numpy<2; T-shirt pattern 8 panels/16 stitches in 1.3 s, box mesh 7,175 verts in 0.56-2.0 s, crashes at 2 cm resolution, draping needs a CUDA Warp fork (not built). Proposed: local deterministic flat-lay-as-pattern reconstructor, no new dependencies for Stage B.

## Report template (use for every task)
**What changed:**
**What was verified (with evidence):**
**What was NOT verified:**
**Known limitations:**
**Suggested next step:**

## 2026-12-08 Garment reconstruction Stage B (T-shirt) - phase-7b
- Added `src/tryon/reconstruct/` (photo checks, segmentation, back->front registration, landmarks, panel mesh, T-shirt wrap, inner shell/rims, atlas texture, analytic weights, GLB writer/reader, cloth sidecar, validation, pipeline, engine preview, CLI `python -m tryon.reconstruct <dir> [--chest-width-cm] [--try-on]`).
- Added separate loader `src/tryon/garments/halo_loader.py` (name-mapped 11-bone skin, stored weights, photo atlas, layout + panel-hash checks, refit per BodyProfile). Generic `glb_loader.py` untouched.
- `app.py`: `--halo-garment DIR` (replaces the top layer), opt-in `--screenshot-dir/--screenshot-every`.
- Scripts: `make_synthetic_tshirt_inputs.py`, `evaluate_halo_garment.py`. Tests: `tests/test_reconstruct_tshirt.py` (7 tests incl. no-network check), fixture `tests/fixtures/synthetic_tshirt.py`.
- `.gitignore`: `data/wardrobe/`, `data/test_inputs/`, `data/wardrobe_inputs/`, `*.blend1`.
- Measured: build 2.1 s; load 18 ms / refit 37 ms; frame +1.5 ms on laptop; live 124.9 render FPS / 30.2 pose FPS. Synthetic accuracy: length 71.5/72 cm, neck drop 9.4/9 cm.
- Quality gate: ruff check + format clean; pytest 148 passed, 2 failed (pre-existing `test_wardrobe.py` taxonomy failures, unrelated).
- Open: no real photos tested yet; standing live webcam test with the user pending; shoulder ridge in side view; see docs/GARMENT_RECONSTRUCTION_STAGE_B_REPORT.md. Decisions D-022..D-024.

## 2026-12-08 Stage B on the first real photo pair (data/test_inputs/tshirt_001)
- Real flat-lay photos on a patterned carpet: the plain-background segmenter failed (carpet in the mask, shaded shirt removed); validation marked the item invalid. Added a textured-background mode (bilateral smoothing, garment seeds beyond the 98th percentile of border colour distance, GrabCut with border-only background seeds, close + open). Plain-background path unchanged.
- Fixed zero normals where front/back meet at a fold (fallback to unwelded / horizontal normal); the pipeline now also accepts `front.jpg.jpeg`-style names.
- Result `tshirt_001`: valid, outline IoU 0.95, build 3.4 s. Live webcam session ~90 s: render 144 FPS, pose 20.2 FPS. Scale is the size-M estimate (chest 52 cm -> length 82 cm, likely too large); armpit confidence 0.32 on the wearer-left side.
- Deleted (user request): all of `data/recordings/` (Stage 0 video + landmark JSON, Stage 1 frames) and the AR screenshots made from that video. User photos and generated garments kept.
- Open: user feedback from the live session; real chest measurement for scale; armpit landmark on fitted women's tees.

## 2026-12-08 AR fixes after user feedback (D-025..D-027)
- Webcam MSMF-first backend, fit-to-me garment sizing, top drawn with one visible shoulder, 0.6 s hold + 0.4 s fade, per-session visibility counts, screenshot option removed (no webcam data written by the app), script default to the deleted recording removed.
- Live session (~6 min): pose 29.5 FPS (was 20.2), render 141 FPS, body lost in 7.3 % of frames, fading 2.6 %. The user did not calibrate, so the default body was used (tee 75 cm; 64 cm expected on a 0.32 m-shoulder profile).
- Limitation of the counters: `hidden_low_vis` (26,932) counts all garment layers, including the pants hidden when hips/knees are out of view; per-layer counts are needed.
- Next (approved direction "do everything right"): cap the render loop to 60 FPS (GIL starvation, PROGRESS 2026-12-08), then phase 7a realism stages (silhouette occlusion, lighting match, stability).

## 2026-12-08 Landmark fit + auto-calibration live check (D-028..D-030)
- Auto-calibration needed 5 attempts (26 s) before 20 valid frames (wrists/hips visibility >= 0.6); result in memory only: shoulder 0.31 m, hip 0.20 m, torso 0.48 m, upper arm 0.21 m, forearm 0.18 m. The tee was refitted to 61.4 cm (63.2 cm on the default body).
- 60 FPS cap: render 58.4 FPS, pose inference p50 12.5 ms / p95 19.4 ms (was 20.4 / 32.8 at 141 FPS). Pose FPS 23.9 (camera-limited; 30.5 FPS measured in good light).
- Tracking loss fell to 0.1 % no-body + 0.7 % fading (was 7.3 % + 2.6 %); the tee was never hidden by the visibility rule (4234 drawn / 0 hidden). The default pants were hidden in 33 % of frames (hips/knees out of view), which inflated the earlier hidden count.
- Waiting for the user's visual feedback (fit at shoulders/hips, hand occluders with O toggle).

## 2026-12-08 Jeans as the bottom of a full outfit (D-031..D-034)
- What changed: trousers template (`reconstruct/trousers.py`); pipeline `reconstruct_garment()` with category auto-detection, photo names containing front/back (e.g. `Jeansfront.jpeg`), per-leg back-photo warp (`refine_back_rowwise`), texture-only fringe cleanup (`clean_texture_mask`), waist trim above the waistband corners; `validate_trousers` + a shared hole check; loader supports `jeans` (garment_type pants, layer 0, `fit_trousers_to_body`); `--halo-garment` can be repeated (bottom -> layer 0, top -> layer 1) with `layer_outfit` separation; CLI `--category`, `--waist-width-cm`, `--inseam-cm`, `--wear-with`; preview renders outfits; calibration measures `hip_width_ratio` from the person mask.
- Bug fixed on the way: `mesh_outline` matched OpenCV's float32 Delaunay points with rounded float64 keys, so some lattice columns silently lost their triangles (holes, seen as a white zigzag on the jeans). Fixed by keying the float32 values; validation now fails any mesh with holes. The existing tshirt_001 had 0 hole edges (checked).
- Real photos `data/test_inputs/jeans_001` (carpet background, no tape measurement -> fit_to_body): status valid, 10,540 verts / 19,716 tris, build 7.2 s (segmentation 4.5 s, textured mode). Measured flat (scale estimated from the default body hips): waist 29.2 cm, seat 48.4 cm, rise 38.6 cm (estimated, legs touch in the photo), inseam 81.5 cm. Back alignment IoU 0.867 affine -> 0.995 after the per-leg warp.
- Tests: new `tests/test_reconstruct_trousers.py` (8 tests, synthetic jeans fixture). Full suite 158 passed, 2 failed: `test_wardrobe` long_sleeved_dress mapping, which fails the same way on the previous commit (not touched here). ruff check/format clean.
- Known limits: ~20 hem vertices of one leg clamp onto the seam (ragged hem in the photo); white waistband label can show at the waist; the pants visibility rule needs both hips and one knee visible (stand back so knees are in view).
- Live full-outfit session (row above): pose 18.7 FPS (23.9 in the tee-only session; not yet investigated whether the second mesh or the scene caused it), render 58.4 FPS, inference p50 11.0 ms.
- Fixes after that session (D-035): (1) the person-outline measurements (hip_width_ratio and the older chest_width_ratio) guessed the mask scale from the farthest joint, but MediaPipe's mask is at inference resolution (256 px) while joints are in 1280x720 frame pixels, so they sampled the wrong place; BodyState now carries frame_size_px and both use it. (2) Pants/jeans are drawn whenever both hips are visible; knees below the frame are already posed hanging by the rig. Full suite 160 passed, same 2 old test_wardrobe failures.

## 2026-12-08 Garment grooming, steps 1-2 of the approved plan (D-036, D-037)
- What changed: `reconstruct/groom.py` (de-lighting, relief normal map, ORM); GLB stores normal/ORM/raw atlases (standard glTF material slots); loader `groomed=` switch; live **B** key toggles groomed/raw; pipeline `groom=True` (CLI `--no-groom`), `preview_raw.png` next to `preview.png`, `metadata.json["grooming"]` with metrics; background-palette edge cleanup for tops and bottoms; level waist trim.
- Measured on the real photos: fabric lighting variation tee 6.2 % -> 2.0 % (front), jeans 45 % -> 21 % (front, gain clamped 0.6..1.7). Build: groom 0.24 s (tee) / 0.35 s (jeans); texture step +0.6 s for the k-means edge cleanup. Render (1280x720 offscreen, outfit, incl. readback): raw 16.3-17.6 ms, groomed 17.7-17.9 ms per frame. Texture data 4.4 -> 13.3 MB.
- Tests: `tests/test_groom.py` (6). Full suite 166 passed, same 2 old test_wardrobe failures. Live check with the user not done yet.
- Next (approved plan): step 3 tidy shape (outline smoothing, straight hems/cuffs/waistband, symmetry when close), step 4 finished edges (clean hem bands, label removal).

## 2026-12-08 Switch between photo outfits with G; build every input folder (D-038)
- What changed: `python -m tryon.reconstruct --all` builds every sub-folder of `data/test_inputs/` as `data/wardrobe/<folder name>/` (garment type from the folder name: tshirt/tee, jeans/trousers/pants; unknown names use outline detection; dress/jacket/coat/hoodie/skirt/shorts/shirt/... are reported "not supported yet"); a failing folder is reported and the others continue; unchanged items come from the cache. New `garments/halo_outfits.py` reads `data/wardrobe/outfits.json` (named lists of item folders; without the file every built item is its own outfit) and skips missing/invalid/unsupported items with a warning. `python -m tryon.app --mode gl --standalone --outfits`: G = next outfit (loaded on the key press only), B = groomed/raw. A photo item that fails to load is skipped instead of stopping the mirror.
- User's folders: tshirt_001 and jeans_001 OK (rebuilt once because the cache key now includes the category; measurements identical, 0 hole edges). dress_011 and jacket_001 SKIP (no dress/jacket template). Also noticed: dress_011 front and back are the same file; jacket_001 photos are screenshots (close button on the front; the back shows a person wearing what looks like a different jacket).
- Measured: outfit switch (load + fit + layer, CPU) 159-173 ms for T-shirt + jeans, 87-98 ms for jeans alone, so the picture pauses ~0.2 s on a G press (never per frame). 10 s live smoke run: render 58.5 FPS, pose 22.0 FPS, inference p50 11.9 ms, switch to outfit 2 worked, no errors. An outfit without a top shows the built-in demo top (existing fallback).
- Tests: `tests/test_outfits.py` (19). Full suite 185 passed, same 2 old test_wardrobe failures; ruff check/format clean.
- Open: dress and jacket templates (separate tasks, need usable photos: flat front + back of the same item, no UI overlays or people); grooming steps 3-4; calibration at the laptop webcam.

## 2026-12-08 Photo garments are the default; new photos build automatically (D-039)
- Photos moved (user request) from `data/test_inputs/` to `data/wardrobe_inputs/` (git-ignored; the location the architecture doc planned); checksums of all 8 photos identical after the move. `data/test_inputs/` is now only for synthetic test data.
- `python -m tryon.app` (no flags) now shows the user's photo garments only: no demo/phone-wardrobe fallback layers are mixed in. `--demo` brings back the old demo mode; it is also used when there are no photo folders at all.
- Automatic outfit rules (no JSON needed): tops (T-shirt, later jacket) are worn on the current bottom, a dress is worn alone, bottoms alone only if there is nothing else. G or 1 = next outfit, 2 = next bottom, B = groomed/raw. `data/wardrobe/outfits.json` stays an optional override (removed the one made in the previous step: it overrode these rules).
- New photos: at start, if `data/wardrobe_inputs/` changed since the last build (file names/sizes/times + builder version, stored in `data/wardrobe/.inputs_signature.json`), `python -m tryon.reconstruct --all` runs first. While the mirror runs, `garments/input_watcher.py` checks every 5 s and, once the files stopped changing for one check, runs the same build as a separate lower-priority process (`platform.popen_low_priority`); finished items join the outfit list without a restart.
- Measured: startup build check with nothing new 0.3 s; with an unchanged signature no build process at all. 15 s live run with the user's exact command: outfit T-shirt + jeans, render 58.1 FPS, pose 20.5 FPS, inference p50 12.5 ms. Live adding of a folder while running was tested with a unit test (real child process, fake build command), not with a real photo build in the live app.
- Tests: `tests/test_outfits.py` 23. Full suite: 185 passed, 6 failed = the 2 old `test_wardrobe` failures + 4 `test_garments` failures caused by the 5 demo GLBs in `assets/garments/` being deleted in the working copy (not by this change; not committed; waiting for the user's decision).

## 2026-12-08 Calibration that works at a laptop webcam (D-040)
- Before: every calibration frame needed shoulders, elbows, wrists and hips at visibility >= 0.6, and thigh/shin were measured even from knees the camera could not see. At the laptop it failed for whole sessions.
- Now: only both shoulders (and facing the camera) are required. Each other segment is measured from the frames where its joints are visible (limbs per side); a segment seen in < 5 frames is estimated from the measured shoulder width with average proportions. The status message lists measured vs estimated parts and is logged.
- Plausibility guards: a shoulder-joint span outside 0.28-0.46 m rescales all measured lengths together (keeps proportions); an outline hip ratio outside 1.0-2.0 is ignored.
- Live run 1 (before the guards): calibrated on the 2nd attempt (~10 s) but MediaPipe's scale was ~0.6x (shoulders 0.21 m, hips 0.12 m, hip ratio 2.6) -> tee shrank to x0.69. Live run 2 (with guards): calibrated on the 1st attempt, all 7 segments measured, shoulders 0.29 m (no correction needed), tee refitted 63.2 -> 61.6 cm, jeans 120.6 -> 105.5 cm; tracking lost 0.2 %, jeans drawn 1352/1444 frames, render 58.2 FPS, pose 23.5 FPS.
- Tests: 4 new calibration tests in `tests/test_body.py`. Full suite 189 passed, 6 failed (2 old test_wardrobe + 4 test_garments from the deleted demo GLBs, unchanged).
- Not verified: whether the fitted sizes match the user's real body (needs the user's eye / a tape measure).

## 2026-12-08 Fix: T-shirt too big after calibration (D-041)
- User report: the tee fit before calibration and was too big after. Cause: the calibrated chest_width_ratio was 1.35 in both live runs = the clip ceiling, because the outline row at chest height included the arms resting against the body. Now only the torso run is measured and implausible values are discarded. Test: `test_chest_ratio_ignores_arms_beside_the_body`. Live re-check of the fit by the user pending.
- "G does not change the outfit": correct behaviour for a wardrobe with one wearable outfit (jacket/dress not buildable yet); next work adds jacket and dress templates.

## 2026-12-08 Jacket and dress from photos; G now cycles 3 outfits (D-042..D-045)
- Jacket (`category jacket`): the T-shirt template with long sleeves (sleeve weights already move from upper arm to forearm at the wearer's elbow distance). Two fixes made it work on the user's denim jacket: (1) orientation: the T-shirt rule turned it upside down (sleeves laid along the body); jackets now pick the view where the sleeve/body split rows are in the lower part (D-042); (2) landmarks: garment height is measured down the centre column, because the cuffs hang below the hem (T-shirt output unchanged except one sleeve 8.4 -> 8.6 cm). Outer layer 2 (+10 mm over a T-shirt when both are worn via outfits.json).
- Dress (`reconstruct/dress.py`): one body tube from the outline (bodice + skirt, cap sleeves fold onto the shoulders); waist row on the wearer's waist, bust width fitted with 2 cm ease, the skirt compressed if the hem would go below the ankles; skirt weights follow the thighs at the sides (max 0.6), pelvis at the centre, max 2 bones per vertex. Refit at load time like the other items (D-043).
- Shop photos smaller than 400 px are enlarged in memory (>= 250 px; file never changed) with a "texture is soft" warning; identical front/back photos are allowed with a warning (the user asked for this for the dress).
- Two general fixes found on the dark dress: (1) the strict outline mesher dropped triangles on concave outline stretches (see-through notches, "white diamonds" on side seams; 12 of 225 outline edges on the synthetic dress); outline edges are now exempt from the midpoint test (D-044); (2) the texture mask now stops 2 px inside the outline (anti-aliased edge pixels showed white on black fabric) (D-045). All 4 items rebuilt: valid, 0 holes, measurements unchanged.
- Results: jacket_001 valid (12,050 verts, sleeves 41.9/47.5 cm, low confidence on neckline/symmetry, white sherpa collar not segmented: it matches the beige carpet); dress_011 valid (14,528 verts, bust 50.4 / waist 37.3 / hem 90.9 cm flat, 142.9 cm long, back = front design). Outfit load on G: 115-140 ms (tops + jeans), 72 ms (dress). 30 s live run: outfits jacket+jeans / tshirt+jeans / dress, auto-calibrated (shoulder 0.30 m), render 58.0 FPS, pose 28.0 FPS, jacket drawn 1641/1641 tracked frames.
- Tests: `tests/test_reconstruct_dress_jacket.py` (6, incl. a notch test that fails on the old mesher); `test_outfits.py` updated (dress/jacket are now supported). Full suite 198 passed, 6 failed (2 old test_wardrobe + 4 from the deleted demo GLBs).
- Open: jacket collar/neck tips, sleeve length asymmetry; the dress skirt is a rigid tube with partial leg following (no cloth simulation); user's visual check of all three outfits and of the T-shirt size fix.

## 2026-12-08 Fix: garments started at the face instead of the shoulders/neck (D-046, D-047)
- User report: "all items start from my face". Measured in the bind pose (hip at 0, shoulder joints at 0.50 m, nose at +0.18 m above them): the top edge was +9.2 cm (T-shirt), +12.7 cm (dress, high neck) and +16.0 cm (jacket collar) above the shoulder joints, i.e. chin to mouth height. Causes: (1) the garment shoulder point was placed 5 cm above the pose shoulder landmark; (2) collars / high necklines rise another 4-11 cm above the shoulder point in the photos; (3) live, the spine bone scaled everything from mid-torso, so a clamped or wrong torso stretch (hips off-screen = guessed) moved the shoulder seam off the shoulders and stretched the collar upwards.
- Fix: shoulder point 2.5 cm above the shoulder landmark; everything above it is squeezed (one smooth vertical scale) so no upper garment rises more than 6.5 cm above the shoulder joints (base of the neck) (D-046). Live rig: the spine bone's top end is pinned to the real shoulders; when either hip has visibility < 0.5 the hips are placed the calibrated torso length below the shoulders (direction kept) instead of trusting the guess (D-047). The bind skeleton is unchanged (reference rig tests still pass).
- After (bind pose): top edge +6.5 cm for all three tops; centre-front neckline T-shirt +1.7 cm, jacket +4.6 cm, dress +6.4 cm. PIPELINE_VERSION 1 -> 2, so the app rebuilds the photo items once on next start; all 4 rebuilt: valid.
- Live check: inconclusive. During the 15 s runs the webcam tracked a small/distant figure (shoulder span 28-67 px), not a person sitting at the laptop, so the numbers do not show the fix on the user's body. Needs the user's visual check.
- Tests: `tests/test_neck_anchor.py` (4: collar squeeze, low necklines untouched, seam stays on the shoulders with a clamped stretch, guessed hips do not stretch the collar; the last two fail on the old rig). Full suite 202 passed, 6 failed (unchanged: 2 old test_wardrobe + 4 from the deleted demo GLBs).

## 2026-12-08 Cleanup after removing the demo GLBs
- The user removed the 5 imported demo GLBs from `assets/garments/` (commit 9cba98f) and wants them gone. `config/garments/{tshirt,longsleeve,jacket}.yaml` no longer point at them: demo mode uses the procedural garments (it already fell back to them with a warning). Procedural T-shirt ease 0.016 -> 0.024 m: without the sculpted GLB its waist sat 4 mm inside the procedural pants (`test_tshirt_layers_outside_pants_at_waist` caught it).
- Removed the 3 tests that loaded those specific GLB files. The GLB import code (`glb_loader.py`) stays (Blender garments); it has no asset-based test until a licensed GLB is added.
- Deleted (not in git): `.venv-1` (unused Python 3.14 venv containing only pip) and the empty `data/recordings/` and `data/test_inputs/` (scripts recreate them). Kept `.agent/workflows/`: README says it is the copy for older Antigravity versions.
- Full suite 203 passed, 2 failed (the 2 old `test_wardrobe` failures, unchanged).

## 2026-12-10 Merge into main and Kinect profile (D-049)
**What changed:** `main` fast-forwarded to `phase-7b-garment-reconstruction`, then Kinect capture merged; fixed the 2 old `test_wardrobe` failures (long-sleeved dress profile, coat subtype); added `config/kinect.yaml` (640x480, FOV 62 nominal, 960x720 window). Not pushed.
**Verified:** ruff check and format clean; pytest 214 passed, 1 skipped. 8 s `tryon.app --profile kinect --demo --standalone`: Kinect opened, render 58.2 FPS, pose 30.2 FPS, inference p50 16.8 / p95 20.3 ms. `benchmark_render.py --profile kinect --no-vsync --hidden`: 106.5 FPS, p50 8.52 / p95 13.15 ms (synthetic pose, procedural garments).
**Not verified:** nobody was in front of the Kinect (0 of 456 frames had a body), so fit, K clipping and occlusion are untested on the merged code. No photo garments exist on this PC yet. Pi not tested.
**Next step:** user adds front/back photos, recalibrates with the Kinect and reports what looks wrong.

## 2026-12-10 Photo garments failed to build from bed photos (D-050)
**What changed:** fallback cut-out in `reconstruct/images.py` + `tests/test_segment_clutter.py`.
**Verified:** `tshirt_001` and `jeans_001` now build; 6 s Kinect run loaded and drew both (143 tracked frames), render 58.0 FPS, pose 30.1 FPS, inference p50 19.6 / p95 24.2 ms. ruff clean; pytest 216 passed, 1 skipped.
**Not verified:** how the outfit looks on the user (no visual check).
**Open (seen in preview renders):** ridge across the T-shirt chest; trousers lose most of the white side stripes and bulge at the hips; jeans front and back are the same photo; trouser cuffs are cut off in the photo.

## 2026-12-10 Automatic wardrobe (docs/PLAN_AUTO_WARDROBE.md)
**What changed:** one bad folder no longer stops the batch; removed or failed items are hidden; `REPORT.txt` + on-screen line; garments appear even if the app started empty; better cut-out when floor or other items show; stripes near edges kept better; armpit ridge and thigh bulge fixed; builder version 3.
**Verified:** user photos: `jeans_001`, `tshirt_001`, `tshirt_003`, `tshirt_004` build and their previews were inspected. `tshirt_002` (long-sleeved sweatshirt) fails, also as a jacket. Kinect run (nobody in view): a copied folder was ready in 24 s while running, a removed one was no longer wearable; render 57.6 FPS, pose 29.9 FPS, inference p50 13.8 / p95 14.8 ms. ruff clean; pytest 221 passed, 1 skipped.
**Not verified:** garments on a person; the on-screen line seen by eye; starting with an empty wardrobe (code only, no test); Raspberry Pi.
**Open:** faint horizontal bands on light and printed shirts; colours look greyer than the photos (black jeans look navy); striped trousers still lose part of the stripe (24,157 of 63,611 bright pixels, was 45,420).

## 2026-12-10 Sleeve glitch investigation (plan only, no code changed)
Plan in `docs/PLAN_SLEEVES.md`. Found: saved body profile is implausible (torso 1.63 m); sleeve twist flips up to 145 deg with the arm toward the camera; 75 deg jump at the elbow visibility threshold. Synthetic poses only, not verified on live video.

## 2026-12-10 Sleeve glitch fixes (docs/PLAN_SLEEVES.md, D-052)
**Measured (synthetic poses):** worst frame-to-frame sleeve rotation with ~2 deg noise, arm toward camera: 145 -> 17 deg. Elbow visibility 0.46 -> 0.44: 75 -> 6 deg. Skeleton cost per frame 1.02 -> 0.55 ms. The bad saved profile is now ignored with a warning. Renders of six arm poses inspected.
**Checks:** ruff clean; pytest 227 passed, 1 skipped. Clothes rebuilt (builder version 4): 4 of 5 wearable.
**Live Kinect runs:** render 23.6 FPS, pose 14.7-18.6 FPS, lower than earlier today (57.6 / 29.9). The laptop was on battery; render benchmark (no vsync, hidden) still 105 FPS. Cause not confirmed: recheck on mains power.
**Not verified:** sleeves on a person; Raspberry Pi.

## 2026-12-10 Open neck fix from the user's live screenshot (D-053)
**Seen by user:** hole across the stomach, inside of the shirt at the neck, person very close (hips out of view).
**Fixed:** neck opening (builder version 5; inner shell and back faces hidden). Checked in renders and on the three T-shirt photos; ruff clean, pytest 229 passed, 1 skipped. 4 of 5 items wearable.
**Not changed:** the stomach hole matches the arm cut-out (reproduced; gone with cut-outs off, key O). Needs the user's live check with O, standing further back.
**Not verified:** on a person; Raspberry Pi.

## 2026-12-10 Plan: hands-free use and Kinect depth (docs/PLAN_HANDS_FREE_DEPTH.md, no code changed)
Probe: colour 30.2 FPS + depth 29.3 FPS at 640x480; depth-to-colour mapping 1.7 ms; only 18 % of pixels valid (0.80-1.00 m) in an uncontrolled scene, so a 2 m test is still needed. Waiting for approval. Physics/quality plan to follow separately.

## 2026-12-10 Hands-free plan, step 1: Kinect depth (branch hands-free-depth, D-054)
**Built:** depth capture lined up with colour; `scripts/check_depth.py` (live check, saves nothing). pytest 233 passed, 1 skipped; ruff clean.
**Measured (laptop on battery):** app before 57.9 render / 29.0-30.1 pose FPS, with depth 58.3 / 30.0-30.1. Lining up costs 1.4 ms per depth frame in the capture thread, plus the SDK mapping.
**Not passed yet:** the 90 % body-coverage mark. With the person about 0.87 m away only 2-4 % of the body had depth (the sensor starts at about 0.8 m); farthest reading seen 1.26 m. Needs the user's test at about 2 m.

**Step 1 passed (user's test, 2026-12-10):** body with depth 95 % (pass mark 90 %) at a median 2.38 m, 706 measured frames, farthest reading 3.98 m. At 0.6-0.87 m it was only 2-4 %. The tool's own 20.7 frames/s is its loop speed, not the camera's. Whether the colour overlay sat exactly on the body was not reported.

## 2026-12-10 Hands-free plan, step 2: "where to stand" messages
**Built:** `src/tryon/guide.py` (step back / come closer / move left or right / show your hips / hold still / perfect), distance from depth when there is one, large text on the mirror; `guide.enabled` in config. pytest 251 passed, 1 skipped; ruff clean. Banner costs 0.15 ms per frame.
**Live runs (2 x 20 s):** render 58.0 / 58.1 FPS, pose 29.9 / 30.2 FPS. Two automatic measurements gave torso 0.43 m and 0.60 m: auto-calibration still starts in any position (step 3).
**Not verified:** the messages have not been checked by the user on screen.

## 2026-12-10 Hands-free plan, step 3: automatic measuring (D-055)
**Built:** after "Hold still" a 3 s countdown measures each new person with real depth distances (colour estimate as fallback); no C key.
**Live runs (2 x 25 s):** measured with depth: shoulders 32 / 31 cm, torso 45 / 49 cm, hips 15 / 17 cm, upper arm 24 / 25 cm. Render 57.9 / 51.1 FPS, pose 30.0 / 28.5.
**Not verified:** the 3 cm tape-measure pass mark. Hip numbers look low: they are the distance between the tracker's hip points, not the width of the body.

## 2026-12-10 Hands-free plan, step 4: real arms in front using depth (D-056)
pytest 261 passed, 1 skipped; ruff clean. Live runs (2 x 25 s): render 57.6 / 58.1 FPS, pose 30.1 / 30.0. Arm mask 1.6 ms per camera frame (laptop).
**Not verified:** how it looks on a person (the user was away). Check: arms across the stomach, a hand on the chest, arms at the sides.

## 2026-12-10 Hands-free plan, step 5: change clothes by hand (D-057)
pytest 265 passed, 1 skipped; ruff clean. Live run: render 58.0 FPS, pose 29.8.
**Not verified:** the "9 of 10 presses, no accidental change in 2 minutes" pass mark (needs a person). With one pair of jeans only the "Next" button is shown.

## 2026-12-10 Physics and quality plan (docs/PLAN_PHYSICS_QUALITY.md, D-058, D-059)
- Colour on a flat test pose, photo vs screen (RGB): blue 48,72,96 -> 47,69,89 (before 64,87,105); black 24,32,40 -> 27,34,42 (before 40,48,57); pink 162,145,145 -> 153,139,137; jeans 30,36,44 -> 29,34,41.
- Torso surface ripple (normal-picture column std) pink 2.0 -> 0.7, black 1.1 -> 0.5, blue 1.1 -> 1.0. Sleeve stripes gone.
- Gravity visible with arms held out, none with arms down. render_frame 2.5 ms (offscreen, laptop). pytest 268 passed, 1 skipped.
- One test threshold changed (white clothes on near-white background now differ by less).
**Not verified:** how any of this looks on a real body.

## 2026-12-10 Raspberry Pi preparation (no Pi available, D-060)
OpenGL 3.1 + GLSL 1.40 path renders correctly when forced on the laptop. aarch64 wheels exist for all pins except `moderngl` 5.13.0 (compile on the Pi). Autostart files added, untested. Phase 7 is **not** done: its DoD needs the device.

Note on speed measurements this night: after the PC sat idle, vsync dropped to 24 FPS even for an empty window (11,000 FPS with vsync off), so the 23.5 FPS live runs after 23:25 measure Windows throttling, not the app. Last runs with an active screen: 58.0 render / 29.8 pose.

## 2026-12-14 Calculated-fit plan, step 1: sleeve holes (D-061, docs/PLAN_CALCULATED_FIT.md)
Cut-out pixels inside the sleeve on the reproduced pose, before -> after: tshirt_001 556/359 -> 0/0, tshirt_003 1139/429 -> 0/0, tshirt_004 2916/766 -> 0/0 (arms at 20/75 degrees). pytest 276 passed, 1 skipped. Live run: render 57.9 FPS, pose 30.0.
**Not verified:** on the user's body.

## 2026-12-14 Calculated-fit plan, steps 2-6 (D-062..D-066)
pytest 289 passed, 1 skipped; ruff clean. Sleeve holes still 0 on all three shirts. Simulated bodies: chest 30/30 cm and 43/44 cm (measured/true), neck 10/10 and 13/14, half depth 9/9 and 12/14. Arm mask cost 3.0 ms per camera frame. Live: 58.3 FPS render, 30.0 pose.
Collar: the dark jagged lines in the user's screenshot were **not reproduced**; a rim shading defect was fixed (stray dark pixels in a bright test room 4 -> 0).
**Not verified on a person:** in the live runs the user was too close for the sensor, so measuring from depth and the depth arm cut-out never ran on them. Snapshot key S not pressed by anyone yet.

## 2026-12-14 "Photo" hand button (D-067)
Hold a hand on "Photo", take a pose, the frame is saved after 5 s. Tested without a person pressing it.

## 2026-12-14 First snapshots on the user (5 usable)
Fit is poor. Measured: sleeve vertices follow the arm at most 61% (raised arms leave the sleeves behind); body reaches 6-7 cm above the shoulder joint, the shirts 3-5 cm; chest depth measured 30 cm but 23-26 cm in side views; arm cut edges are stair-stepped in side views. Fit scores (coverage, holes) did not catch any of this.
Fixed: replay_capture.py drew every snapshot over the first one's background. Fixes to the fit are proposed, not started.

## 2026-12-15 Fit fixes from real snapshots (D-068, D-069)
Same 5 snapshots, old -> new: sleeve on arm in front views 6-38% -> 91-100%; bare shoulder top 27-41% -> 11-15%; side view cut-out has no sliver from the hidden arm. pytest 295 passed, 1 skipped; live 58.3 FPS render, 30.1 pose; arm cut-out 3.2 ms per camera frame.
Open: some shoulder still shows; sleeves look short on raised arms; chest-depth side reading not yet seen live.

## 2026-12-15 Phone app to mirror (documentation only, D-070)
Read the sync code and the local cache (13 items from the phone app). Findings: sync works but its items never become photo garments; the phone app gives one crop, the builder wants two; 5 of 13 crops are under 400 px; 9 of 13 have a garment template, 5 of 13 are also big enough to build. One real crop built into a valid shirt in 4.3 s (back shows the front print). Written: `docs/14_PHONE_TO_MIRROR.md`; updated 00, 01, 02, 05, 09, 12, SCHEMA_NOTES, README, security rule. Not built, not run on a Pi.

## 2026-12-15 Quality plan step 1: measuring failed after a full turn (D-071)
**Seen live (laptop webcam, 1 h run):** 16 measuring attempts in a row, each "0/20 valid frames", while someone was changing outfits.
**Cause (reproduced in a test):** the body turn angle is unwrapped, so after one full turn it reads 360 deg while you face the mirror; the measuring check compared that raw number with its 20 deg limit and rejected every frame. The "facing" check wraps the angle, so the guide kept starting new attempts.
**Fixed:** the check wraps the angle. A failed attempt now logs why frames were rejected (shoulders hidden / turned N deg / tracking just started).
**Checks:** ruff clean; pytest 298 passed (2 new tests). Live 20 s webcam run with a person: measured first try (shoulders 0.30 m), body found in 99.8% of frames, render 58.5 FPS, pose 22.4 FPS (before: 58.6 / 24.7).
**Not verified live:** measuring after a real full turn (the run started fresh). Raspberry Pi.

## 2026-12-15 Step 1 seen live; replay works for webcam snapshots
**Live (webcam, 5 min, a person changing outfits):** measured 3 times without a key, shoulders 29 / 30 / 31 cm, torso 47-48 cm; body found in 98.1% of frames; render 58.5 FPS, pose 27.0. No full turn was logged, so the turn fix itself is still only tested in code.
**Replay fix:** `scripts/replay_capture.py` assumed the Kinect (62 deg, 640x480). Snapshots now store the camera field of view; replay uses each snapshot's own size and field of view (old snapshots: 62 deg with depth, 70 deg without, or `--fov`). pytest 299 passed; ruff clean.
**Waiting for:** the user's snapshots (key S) for step 2; none were taken in this session.

## 2026-12-15 Fitted tops sized from the person outline (webcam / Pi, D-072, D-073)
**Problem:** without the Kinect, chest, waist, body depth, neck and shoulder height were rules of thumb (e.g. depth = 0.31 x shoulders), and a top kept the photographed shirt's width wherever it was looser than the body.
**Built:** the pose model's person outline becomes a flat depth picture at the distance the renderer draws the body at, so the existing depth measuring reads chest / waist / hip width, shoulder height, neck and side-view chest depth in the renderer's own scale. Tops are capped at 1.2 cm (T-shirt) / 2 cm (jacket) between body and garment at every height. A measured waist is used at the height it was measured. The measuring banner now says "arms a little out".
**Measured (synthetic bodies, off-screen render, shirt width vs body outline below the sleeves, chest / waist / hip):**
- slim body: old -> new +13/+27/+20 % -> +4/+9/+6 %
- average: -2/+12/0 % -> +8/+8/+4 %
- large: -9/-6/-1 % (body showing at the sides) -> +7/+6/+5 %
Outline measuring within 1.5 cm of the true size at 1.8, 2.2 and 2.6 m (new tests). pytest 307 passed; ruff clean.
**Live (webcam, 45 s, laptop):** measured from the outline: waist 36 cm, hips 38 cm, shoulder top 6-8 cm above the joint. Chest and neck were not measured (arms against the body hide the chest edge; neck cause not checked). Render 58.4 FPS, pose 30.0. Side-view check costs 0.13 ms per frame until it has its reading.
**Open:** chest needs arms held a little out during the 3 s; neck not read live; the jacket front shows wavy folds at the hem (was there before); the outline includes the user's own clothes; not tried on the Raspberry Pi.

## 2026-12-15 Body measured continuously from the camera; clothes refit in the background (D-074)
**New jacket photos:** rejected by the builder, correctly: front (suede, crumpled on a bed) and back (corduroy, flat) are two different jackets (IoU 0.74). A front-only test build (flipped front as back) gave a mangled jacket and failed validation (7.1 % inside the body). The old jacket stays. Needed: front + back of the same jacket, flat, sleeves spread the same way. New folders are already picked up while the mirror runs (every 5 s, background build).
**Built:** `fit_watch.py`. Sizes (chest / waist / hip width, neck, shoulder height; arm thickness with depth only) are read about 10 times a second from frames facing the mirror; widths take the 30th percentile of the last 10 s (an arm merged into the outline only ever reads wider), other sizes the median. A size off by more than 1.5 cm refits the clothes on a worker thread, at most every 5 s; the GPU reuses the textures (hand-over 18-42 ms -> 3-5 ms). Sizes the 3 s measurement cannot read are taken from the live readings. Side-view chest depth now takes out the part of the width still visible at the measured turn, and is refused when deeper than the chest is wide.
**Measured:** refit build 56-93 ms per item (worker thread). Live (webcam, 60 s, person in view 99.9 %): chest 28 / waist 30 / hips 36 cm, shoulder top 8 cm; one live refit, then no size change for the rest of the minute (before the percentile and rate limit: chest 30-37 cm and about 10 refits a minute). Render 57.2 FPS, pose 28.9. Pose inference 19-21 ms in the last runs is the laptop on battery: `benchmark_pose.py` alone gives p50 21.6 ms (12 ms earlier today).
**Checks:** ruff clean; pytest 321 passed.
**Open:** neck still not read live; side depth read 29 cm before the new refusal (not re-checked live); not on the Raspberry Pi.

## 2026-12-17 Guided setup and UX fixes (branch `phase-7c-guided-ux`, D-075)
**Built:** five-step setup with on-screen help (body outline, arm arrows, progress ring), clothes hidden until measured, messages and hand buttons drawn over the clothes, outfit changes built on a worker thread. Inference thread and screen notice moved out of `app.py` (1338 -> 1099 lines).
**Checks:** ruff clean, ruff format clean, pytest green (new: guided steps, overlay, outfit loader). Real app run on the laptop with a scripted pose (turned 35 deg, then arms down, then correct): each step and message appeared as planned, clothes opacity 0 until measured, then 1.
**Measured:** app run render 58.3 FPS (cap 60); after an outfit change median frame 17 ms, longest 50 ms. `benchmark_render.py` before the work: 144.7 FPS, p95 8.04 ms.
**Not verified:** a real person in front of the Kinect or webcam (turn direction and the turn / arm limits need that), Raspberry Pi.

## 2026-12-17 Sweatshirts (branch `phase-7d-sweatshirt`, D-076)
**Built:** new garment type `sweatshirt`; the user's light blue sweatshirt builds as `sweatshirt_001` (10 s on the laptop) and is outfit 1 with the jeans.
**Checks:** ruff clean; pytest 355 passed, 1 skipped. Real app run with a scripted pose: drawn with the jeans, render 58.9 FPS. Rebuilt `jeans_001`, `tshirt_001`, `tshirt_003`, `tshirt_004`: GLB and both textures byte-identical to before the change.
**Open:** `sweatshirt_001` uses the back photo for the front (the original front photo does not segment: a sleeve is missed and bedding is included), so there is no logo until a new front photo is taken. Tested on one sweatshirt only. Not tried on a real person or the Pi.

## 2026-12-17 Sweatshirt did not appear: fixed (D-077)
**Cause:** the original front photo was copied into `sweatshirt_001`; the mirror rebuilt it, the build failed and the item was hidden.
**Fixed:** colour-based outline for sweatshirts; shape from the back photo, logo area from the front photo; an unreadable front photo no longer blocks the build.
**Checks:** ruff clean; pytest 357 passed, 1 skipped. `sweatshirt_001` READY from the user's original two photos, logo visible; real app run with a scripted pose draws it (57.4 FPS). The other four items rebuild byte-identical. Not tried on a real person.

## 2026-12-17 Check: do two photos give a try-on? + docs for the team decision (D-078)
Built 14 front/back test folders from scratch in a scratch directory (no code changes). Worked: 3 T-shirts, sweatshirt, trousers (also under a `sweatpants` folder name), PNG, smaller photos, sideways photos. Failed: 55 % brightness, files without front/back in the name, front photo only, shorts and hoodie (no template). Docs 00, 01, 02, 05, 09, 12, 14, SCHEMA_NOTES and README updated. Not tested: real sweatpants, jacket, dress, Raspberry Pi.

## 2026-12-17: Mirror interface (branch `phase-7h-mirror-ui`)
- Added the hand-controlled Studio interface: welcome, position, measuring, mirror, wardrobe, my outfit, saved outfits, new clothes from the phone, settings, camera problem. Wide and tall layouts (D-082).
- Settings shows camera type, input size, camera/tracking/screen FPS, depth sensor, FOV; options for camera view (normal/skeleton/depth), screen shape and hold time.
- Verified: ruff clean, pytest green; all ten screens rendered in both shapes; the real app run on a blank video with scripted clicks (open settings, switch to tall, close), 56.4 render FPS on the laptop.
- Not verified yet: pointing with a real hand in front of the Kinect (needs a person), depth view on the Kinect, anything on the Pi.

## 2026-12-17: T-shirt neck fit
- Fixed the collar sitting low and flat on the Kinect (D-083).
- Replayed the 6 saved snapshots: bare shoulder score 19-39% before, 7-24% after (mean 30.5% -> 13.5%); coverage unchanged.
- Open: a small wedge of the worn shirt can still show on one side of the neck. Not yet tested live.

## 2026-12-18: Debug screen (Settings -> Debug)
- 10 stage checks with plain-words "likely problem", per-stage numbers and files to open, recent warnings with the file that said them, and a saved text report (D-084).
- Verified: ruff clean, pytest green; real app run on a blank video with scripted clicks (Settings -> Debug -> pick stage -> Save report), wide and tall, report file read back.
- Not verified: with a real person and the Kinect (the checks for tracking, depth and hidden hips are unit-tested only).

## 2026-12-18: Raspberry Pi preparation (branch `phase-7i-pi-ready`, D-085)
- **Removed (about 5,400 lines, `src` is now 17.3k lines):** the 2D `--mode cv2`, `--demo`, `--halo-garment`, the old text hand buttons and photo countdown, the on-screen banner/notice classes, the `.glb` importer, the old phone-item sync (`wardrobe/sync.py`, `models.py`, `registry.py`), the Blender rig tools and test, and 4 evaluation scripts. The procedural generator stays for `benchmark_render.py` and the tests.
- **Added:** pinned `requirements-pi.txt`, `scripts/install_pi.sh`, `scripts/check_pi.py` (self-test with numbers), CPU temperature and throttling in Settings and Debug (Pi only), a cleaner `config/pi.yaml`, an updated `docs/05`.
- **Verified on the Windows laptop:** ruff check and format clean; pytest 421 passed, 1 skipped; the real app run on a blank video with scripted clicks (Settings > Debug > Save report) at 56 FPS render; `check_pi.py` all OK; all 5 shaders compile as GLSL 1.40 on an OpenGL 3.1 context.
- **Found by the real run, not by the tests:** a start-up crash in my first cleanup (`preview` used before it was defined). Fixed; this is why the real app is run after every cleanup.
- **NOT verified (needs the Pi):** install script, `moderngl` build, Mesa/V3D shaders, camera, FPS, temperature readings, autostart. No Pi speed numbers exist.
- **Known limit:** no Kinect depth on Linux, so on the Pi the arms-in-front and depth measuring fall back to the colour-only methods.

## 2026-12-18: Kinect on the Pi + file cleanup (D-086)
- **Kinect on Linux:** new `platform/kinect_linux.py` (libfreenect_sync through ctypes, no new Python package): BGR colour + 240x320 millimetre depth like the Windows reader. `config/pi.yaml` now uses `source: kinect`, `depth: true`, fov 62. `install_pi.sh` installs `libfreenect-dev`, `deploy/51-kinect.rules` and blacklists `gspca_kinect`. `check_pi.py` also checks the depth picture.
- **Verified:** 2 new unit tests with a stand-in library (colour order, half-size depth, release, error text). **NOT verified: any real Kinect on Linux, the libfreenect function signatures against the real header at runtime, the 12 V power, FPS with colour + depth.**
- **Removed:** docs/media pictures, `.agent/`, `GEMINI.md`, `PROMPTS.md`, `.antigravityignore`, the Blender guide, the empty `assets/` folders, `scripts/check_env.py`. Moved 12 old plan/report documents to `docs/archive/`.
- **Pi day helpers:** `docs/PI_DAY_CHECKLIST.md`; the installer creates `.env` from `.env.example` (mode 600, never printed); `scripts/install_autostart.sh` (+ `--remove`) fills both `~/.config/autostart` and labwc's autostart file; `deploy/run_mirror.sh` now allows one copy only, waits 8 s when started with `boot`, and logs to `data/debug/mirror.log`. The old `deploy/tryon-mirror.desktop` template was replaced by the generated entry.
- **Verified:** shell syntax of all three scripts; the autostart script on/off/on-twice in a throwaway home folder (no duplicate line). **NOT verified: any of it on a Pi** (`flock`, desktop reading the entry, cold boot).

## 2026-12-20: Pi test, second phone garment not shown
- First real Pi run works (Kinect colour + depth). Phone sync works: the log shows the item list fetched every 30 s (HTTP 200) and both items downloaded. `tshirt_phone_3dc72364908f` is READY; `tshirt_phone_a60fa58a98d4` built but failed the shape check, so it is hidden on purpose (REPORT.txt).
- Gap found: REPORT.txt only said "failed its checks". It now includes the real validation errors from metadata.json (`_failed_checks_text`), test added.
- Open: the cause for the second item (photos, or a long-sleeve shirt tagged `tshirt` on the phone) needs its metadata.json errors / photos.
- **Cause found (Pi metadata.json):** the only error was `mesh has holes (1 open edges inside the panel)`; every other metric was fine (99.98% outward, 154 seams closed, gap 0). Photo warnings: patterned background, cluttered edges, garment reaches the photo edge, low-confidence neckline.
- **Fix:** up to 4 open edges is now a warning (`MAX_TINY_HOLE_EDGES`, D-087), more is still an error. Test added. Not verified on that item: its photos are only on the Pi.

