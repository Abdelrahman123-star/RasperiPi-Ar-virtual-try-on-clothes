# PROGRESS (agent updates this at the end of every task)

## Current status
- Phase: 6 (approved — ready for Phase 7: Raspberry Pi port, optimization and kiosk)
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

## Environment facts (fill in during Phase 0)
- Laptop Python / pip freeze summary: Windows-11-10.0.26300-SP0, Python 3.12.5 (64bit, AMD64); `numpy==2.5.5`, `opencv-python==5.1.0.95`, `mediapipe==1.3.0`, `moderngl==5.13.0`, `glfw==2.11.0`, `pyyaml==6.0.4`, `pillow==13.0.0`, `python-dotenv==1.2.4`, `supabase==2.34.1`, `requests==2.34.2`; dev: `pytest==9.2.0`, `ruff==0.17.6`.
- Laptop OpenGL (from `scripts/check_gl.py`): `GL_VERSION: 4.6.0 - Build 31.0.101.2140`, `GL_RENDERER: Intel(R) UHD Graphics 630`, `GL_VENDOR: Intel`, `moderngl version_code: 460`, `max texture: 16384`.
- Pi OS version, Python version, GL version/renderer (from check_gl.py): Deferred to Phase 7 (see `docs/DECISIONS.md` D-003).
- MediaPipe installable on Pi? yes/no (+ version): Deferred to Phase 7 (see `docs/DECISIONS.md` D-003).

## Open issues
- On a full 90° side turn, live yaw reaches ~±75–80° smoothly without flips (single-camera Z compression); documented as a known monocular RGB limitation in `docs/12_RISKS_AND_FALLBACKS.md`.
- `scripts/check_gl.py` printed `GLSL version: None` because `moderngl.Context.info` does not populate `GL_SHADING_LANGUAGE_VERSION` (context `version_code` is `460`, i.e., OpenGL 4.6). Shaders stay conservative (GLSL ES 3.00 / 330 core level) for Pi 5 compatibility.
- Laptop default GPU for Python is `Intel(R) UHD Graphics 630` (fine for development; can switch Python to NVIDIA T1000 in Windows Graphics settings if desired).
- Wrapping flat 2D phone-app garment cutouts (`crop_base64`) directly onto 3D meshes produces visible photo-lighting/seam artifacts; Phase 6 approved to keep current Supabase sync + offline cache + 3-layer outfit pipeline as-is and optionally upgrade to universal `.glb` import with embedded textures later.

## Report template (use for every task)
**What changed:**
**What was verified (with evidence):**
**What was NOT verified:**
**Known limitations:**
**Suggested next step:**
