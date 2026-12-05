# DECISIONS (short ADRs: date, decision, why, alternatives)

## D-001 Procedural 3D garments instead of 2D overlay or neural try-on
Why: side views need 3D; neural try-on cannot run live on a Pi 5 without an accelerator; developer has no 3D modeling experience.
Alternatives: 2D warp (no side view), imported meshes (needs assets and skills), neural live (too heavy).

## D-002 Camera source abstraction (webcam / IP camera / video file)
Why: no camera budget for the Pi; allows testing and benchmarking without hardware.

## D-003 Laptop-only development and testing in Phases 0–6 (2026-12-04)
Decision: Develop and test exclusively on the Windows 11 laptop (HP ZBook G6) using its built-in webcam (`camera.source: 0`) for Phases 0–6; do not require the Raspberry Pi, a video file, or Pi benchmarks until Phase 7.
Why: Faster iteration for one junior developer without Pi camera hardware yet; keeps focus on delivering a working AR try-on pipeline first.
Constraint: The Raspberry Pi 5 performance budget (`.agents/rules/20-performance-budget.md`) stays active as a design constraint (lightweight code, decoupled threads, no heavy per-frame work, conservative OpenGL), and `requirements-pi.txt` / Pi hardware probes will be verified in Phase 7.
Alternatives: Cross-testing every phase on Pi with video files (slower loop, blocks Phase 0 without Pi setup).

## D-004 Synchronous PoseTracker inside a dedicated InferenceWorker thread (2026-12-04)
Decision: Implement `MediaPipePoseTracker` using Tasks `VIDEO` mode behind `PoseTracker.process(frame_rgb, timestamp_ms)` and run it in our own latest-frame-wins `InferenceWorker` thread rather than MediaPipe's `LIVE_STREAM` callback API.
Why: Keeps `PoseTracker` a tiny, synchronous, backend-agnostic interface (swapping to ONNX in Phase 7 requires zero threading changes) while still keeping the render/display thread completely non-blocking.
Alternatives: MediaPipe `LIVE_STREAM` callback (ties threading lifecycle to MediaPipe's internal API and differs from `VIDEO` mode used in tests/recordings).

## D-005 Video-aspect perspective projection & conservative GLSL 330 core (2026-12-04)
Decision: Build the 3D perspective matrix using the camera frame's aspect ratio (not the window's) and write shaders in `#version 330 core` using only OpenGL ES 3.00-compatible features; flush `moderngl` color/depth write masks via `ctx.screen.use()`.
Why: Matching the video aspect keeps 3D limbs/garments glued to the fullscreen video quad even if the window is resized; conservative GLSL makes the Phase 7 Pi 5 port a header-only change; `ctx.screen.use()` is required in moderngl 5.13 so depth-only occluders do not overwrite color pixels.
Alternatives: Letterboxing the video quad (adds black bars and extra viewport math); GLSL 4.6 features (would fail on Pi 5 Mesa).

## D-006 A-pose bind rig, torso-forward limb frames, and .npz garment cache (2026-12-04)
Decision: Generate procedural garments in a relaxed 30-degree A-pose, orient limb bone frames using the torso's forward vector as the Z hint, and cache generated meshes as compressed `.npz` files keyed by `(GarmentSpec, BodyProfile)`.
Why: A-pose minimizes armpit skinning distortion in natural standing posture; torso-forward Z hints prevent sleeve/leg twist glitches during 60–90 degree side turns; `.npz` caching guarantees zero mesh generation on the hot path.
Alternatives: T-pose bind (stretches armpits when arms hang down); world-axis limb hints (flip/twist when turning sideways); `.glb` cache (adds extra dependency).

## D-007 Pure-Python .glb garment auto-fitter & auto-skinner (2026-12-04)
Decision: Support optional static `.glb` garment meshes via `mesh_file` in `config/garments/*.yaml`, parsed in pure Python + numpy (`src/tryon/garments/glb_loader.py`) with automatic inner-shell stripping, spatial-grid decimation (`<= 20,000` verts), `BodyProfile` fitting, and 11-bone auto-skinning, cached to `.npz`.
Why: Procedural swept tubes looked too blocky for the t-shirt; sculpted CC-BY `.glb` assets give natural shoulders, collar ribbing, and fabric folds without requiring Blender, manual rigging, or any new Python dependency.
Alternatives: Procedural tubes only (too blocky); adding `trimesh`/`pygltflib` (extra dependencies to verify on aarch64); hand-rigging in Blender (out of scope for a junior Python developer).

## D-008 Image-matched placement, measured fit, and baked cloth AO in Phase 3 (2026-12-05)
Decision: Match 3D garment scale/position directly to in-frame 2D shoulder/torso pixels (`_image_matched_depth`), align `tshirt.glb` by its measured shoulder seam and 17.5° sleeve angle (with off-screen elbow fallback and ear-based neck occluder), add 45 ms velocity prediction, and pull forward baked per-vertex cloth AO + soft silhouette edge feathering (per user's `approved B`).
Why: Live screenshot showed oversized wing-like sleeves (from uncalibrated 70° FOV + oversized torso fit), bare shoulders above the shirt (aligning collar tip instead of shoulder seam), dark back-collar bars, and flat washed-out shading. Baked AO + feathering cost ~0 ms per frame and remain Pi-safe.
Alternatives: Waiting until Phase 5 for any cloth shading (left Phase 3 visually flat); calibrating FOV manually per laptop (fragile compared to direct 2D-to-3D pixel scale matching).

## D-009 Soft person-mask silhouette clipping & multi-cue facing hysteresis (2026-12-05)
Decision: Upload MediaPipe's small 1-channel segmentation mask (`256x144`) to `garment.frag` for soft silhouette feathering (`[K]` toggle), add wrist/hand occluder spheres, combine `abs(yaw)` + nose-vs-shoulder Z + face visibility with hysteresis (`>105°` back / `<80°` front) for `facing_front`, and fade in over 200 ms on re-acquisition.
Why: Prevents garment spill outside the real body silhouette, hides the shirt cleanly behind raised hands, fixes `facing_front` staying stuck on `FRONT` when MediaPipe keeps face visibility high, and eliminates abrupt pop-in when re-entering the camera frame.
Alternatives: Depth-only occluders without mask clipping (leaves ~8–10% shoulder spill); visibility-only facing check (fails when turning away).

## D-010 512x512 mipmapped front/back garment texture atlas & PNG cache (2026-12-05)
Decision: Synthesize or extract garment textures at `512x512` RGB (capped at `<= 1024x1024`, ~0.75 MB each) using a single front/back UV atlas (`u in [0, 0.5]` front, `u in [0.5, 1.0]` back), cached once as PNGs under `data/cache/textures/`, uploaded with `LINEAR_MIPMAP_LINEAR` filtering.
Why: Mipmapping eliminates stripe/plaid moiré shimmer during movement; a single atlas keeps draw calls at 1 per garment and enforces the front-only print / plain-back rule with zero extra shader branches; `512x512` stays well inside the Raspberry Pi 5 GPU memory budget (~1.5 MB per full outfit).
Alternatives: Separate front/back textures (doubles bindings/draw complexity); 2048x2048 textures (breaks Pi budget).

## D-011 Inline crop_base64 cache & 3-layer wardrobe registry (2026-12-05)
Decision: Read `public.wardrobe_items` directly via read-only `SupabaseWardrobe` (anon key + user auth, refusing `service_role`), decode inline `crop_base64` cutouts once to `data/cache/images/`, persist `data/cache/items.json`, and map DeepFashion2 categories + Fashion-CLIP subtypes/patterns to 3 layers (`bottom=0`, `top=1`, `outer=3`).
Why: Matches the real phone-app schema in `docs/SCHEMA_NOTES.md` without modifying the phone-app repo, starts instantaneously offline from cache, and keeps all network/disk I/O off the render thread via `WardrobeSyncWorker`.
Alternatives: Fetching images per frame (breaks offline & performance rules); inventing a separate storage bucket (does not exist in the phone-app schema).
