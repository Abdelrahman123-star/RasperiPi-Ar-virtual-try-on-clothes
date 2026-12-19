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

## D-012 Stage 0 baseline evidence before visual changes (2026-12-06)
Decision: Freeze the current Windows webcam, OpenGL, pose, fit, render, and motion-recording measurements before Stage 1; do not install missing development tools or change runtime code during baseline capture.
Why: The current fit run measured 26.8% torso overlap, 37.7% spill, and 133.1 px shoulder error, which differs materially from the previous run and must be reproducible before visual changes are judged.
Evidence: `docs/BASELINE_STAGE0_2026-12-06.md` and the gitignored `data/recordings/stage0_webcam_motion_20261206.*` files.

## D-013 Bounded visual corrections after Stage 0 (2026-12-06)
Decision: Add confidence-weighted body-shape scaling, observation jump rejection, person-region ambient sampling, and labelled recording evaluation while retaining the existing pose tracker, garment generation, occluders, mask clipping, wardrobe cache, and OpenGL interfaces.
Why: These are bounded changes at existing pipeline boundaries, so they address attachment, proportion, jitter, and lighting mismatch without introducing a new runtime dependency or changing the Phase 6 data contract.
Evidence: `docs/VISUAL_IMPROVEMENTS_PHASE7.md`; 100 tests passed; latest live smoke test completed at 144.0 FPS render / 20.3 FPS pose.

## D-014 Audit before universal fitting engine (2026-12-06)
Decision: Keep the existing T-key, wardrobe repository, procedural generator, GLB loader, and OpenGL interfaces stable while introducing universal fitting through metadata, semantic regions, stabilized measurements, and category-aware deformation layers.
Why: The audit found 13 cached wardrobe records and five GLBs with materially different mesh structures; dresses and skirts are currently mapped to unrelated fallback types, and several GLBs have only generic semantic parts. A universal metadata boundary is safer than garment-specific patches.
Evidence: `docs/UNIVERSAL_FITTING_AUDIT_2026-12-06.md`; no runtime source changes were made during the audit.

## D-015 Standalone fitting boundary and explicit fallback status (2026-12-06)
Decision: Add an explicit `--standalone` runtime mode, persist fitting metadata with every mesh cache, and mark generic GLBs `fallback-review` until semantic regions are verified.
Why: The current milestone excludes mobile, Supabase, authentication, and backend work. Generic GLBs cannot safely be treated as fully calibrated from geometry alone; an explicit status prevents unsupported garments from receiving fabricated success claims.
Evidence: `scripts/evaluate_garments.py` rendered all five GLBs across 18 cases each; only `tshirt.glb` had mesh-name semantic calibration. The standalone live smoke test completed at 144.3 FPS but had no tracked person.

## D-016 Third-party integration audit: study, don't vendor (2026-12-08)
Decision: Reject PBD_Taichi code and the `taichi` dependency; reject all Softwear code/assets; use Drakit0 only for the multiclass-segmenter idea; use FashionCraft only as an offline GUI authoring tool. Cloth physics (previously OUT in docs/00) is added to scope at the user's request as an independent numpy XPBD solver written from the published papers.
Why: PBD_Taichi has no license and `taichi` has no Linux aarch64 wheel (probed 2026-12-08); Softwear's HEAD does not build and its "physics" is a sway scalar; FashionCraft has no headless mode and its GLB export has no skin weights.
Evidence: `docs/THIRD_PARTY_INTEGRATION_AUDIT.md`.

## D-017 Body-part map = pose geometry first, class model as an aged hint, own thread (2026-12-08)
Decision: Estimate body parts per pose frame from the pose person mask + 2D bone capsules + pose depth, with confidence and an explicit UNKNOWN; run `selfie_multiclass_256x256` on a person crop in its own latest-frame-wins thread and use it only as a hint weighted by age and joint motion. Off by default.
Why: the class model costs ~90 ms (8x pose) at any input size; inline scheduling stalled pose for 150 ms (p95 gap) while the thread schedule did not reduce pose updates. Crop halves false person pixels when turned (39% to 20%).
Alternatives: run inline every N frames (stutter), use only the class mask (no torso/arm split), treat segmentation as depth (rejected: it has no depth).

## D-018 Class-hint and visibility rules changed after real-video evidence (2026-12-08)
Decision: no "clothes are not head" rule (head coverings are clothes on the head), and soft visibility for parts (penalty between 0.2 and 0.6, excluded below 0.2) instead of a hard 0.5 cut.
Why: on the Stage 0 recording the first rule turned a headscarf into UNKNOWN (9.6% to 20%), and wrists were below 0.5 visibility in 66-83% of frames although hands were visible. Both are covered by regression tests.

## D-019 Opt-in GIL switch interval for the live app (2026-12-08)
Decision: add `runtime.gil_switch_interval_ms` / `--gil-switch-ms` (default unchanged, 5 ms) and recommend 0.5 ms, pending user approval.
Why: a profile inside the app showed the 144 FPS render thread holding the GIL in `moderngl.Framebuffer.use` (~0.6 ms per call), starving the inference thread (pose infer 21.7 ms in-app vs ~10 ms standalone; labelling 33-51 ms vs ~3 ms). At 0.5 ms: pose infer 15.3 ms, labelling 4.9 ms, pose FPS 20.3 with segmentation on, render 140 FPS (from 143).
Alternatives: fix GL-call GIL use in the renderer (Stage 6 scope), a separate process for inference (complex).

## D-020 Blender reference rig is generated from the runtime skeleton (2026-12-08)
Decision: `assets/blender/halo_reference_rig.*` is generated (venv script dumps `skeleton.py` to JSON, a Blender script builds .blend/.glb from it) and a pytest compares the committed rig with the runtime. The Blender-only parent tree follows shared joints; the runtime has no hierarchy and ignores it.
Why: hand-built rigs drift silently; the user asked for an exact match without renaming or adding bones. Verified: heads <= 0.0005 mm, axes <= 0.011 deg, IBMs match the inverse runtime bind frames.
Alternatives: hand-modeled rig (unverifiable), flat armature without parents (exact too, but awkward to pose in Blender).

## D-021 Own flat-lay-as-pattern garment reconstructor (2026-12-08, approved)
Decision (approved by the user for Stage B): reconstruct garments from front/back flat-lay photos by treating each silhouette as a panel, wrapping it around the bind skeleton with category templates, zipping seams and computing analytic 2-bone weights; textures come straight from the photos.
Why: Clothware has no license and a 2020 CUDA stack; AutoGarmentCode sends images to an LLM API; GarmentCode (MIT) needs numpy<2 and a CUDA-only Warp fork to drape. Our approach needs no new dependency and preserves prints exactly.
Alternatives: GarmentCode as an optional offline backend for dresses/coats (separate venv), generative image-to-3D (rejected: invents detail).


## D-022 Separate HALO garment loader with refit from panel coordinates (2026-12-08)
Decision: generated garments are loaded by `garments/halo_loader.py`, not `glb_loader.py`. Joints are mapped by name to the 11 runtime bones (anything else is rejected), the stored weights are kept, and each vertex carries `_HALO_PANEL` = (X_g, Y_g, side, code) so the loader re-runs the same template wrap for the user's BodyProfile.
Why: the generic loader refits, auto-skins and guesses categories ("arm" substring), which would destroy generated weights and photo UVs. Refitting from panel coordinates keeps vertex i = vertex i, so weights and UVs stay valid; a SHA-256 of the panel attribute detects reordered vertices.
Alternatives: bake one GLB per user profile (stale after recalibration), generic loader with flags (risk of breaking existing assets).

## D-023 T-shirt wrap keeps the photo's vertical coordinate exactly (2026-12-08)
Decision: wrapped vertices use y = anchor + Y_g; the shoulder "roll" only moves x/z. The roll therefore stretches the fabric slightly (<= ~18 % over a few cm) near the shoulders.
Why: the first, length-conserving roll lowered the centre-front more than the sides, so horizontal stripes and the hem appeared curved in the engine render. Straight stripes/hem matter more visually than exact length near the collar.
Alternatives: length-conserving roll with a fade-out (more parameters, same artefact near the top), cloth simulation (Stage F).

## D-024 Validation captures: preview without occluders, opt-in AR screenshots (2026-12-08)
Decision: `preview.png` is rendered by the real engine with depth-only arm occluders off (no person in the preview). Update 2026-12-08: the AR screenshot option was removed at the user's request; nothing from the webcam is ever written to disk by the app.
Why: with occluders on, the preview shows arm-shaped holes that look like mesh defects.

## D-025 Windows webcam: Media Foundation first, DirectShow fallback (2026-12-08)
Decision: `platform.capture_backends()` returns [MSMF, DSHOW]; `FrameSource` uses the first that opens and delivers a frame. Replaces the DirectShow-only rule in docs/04.
Why: measured on the HP ZBook webcam at 1280x720: MSMF 30.5 FPS, opens in 1.1 s; DSHOW 20.2 FPS (YUY2), 2.6 s. DirectShow capped pose tracking at ~20 FPS and made the mirror look choppy.
Alternatives: DSHOW + MJPG (driver kept YUY2, still 20 FPS), lower resolution (worse image).

## D-026 "Fit to me" garment size when no tape measurement is given (2026-12-08)
Decision: without --chest-width-cm/--length-cm/--size, a reconstructed garment keeps its photographed proportions and the loader scales it so its flat chest = the wearer's calibrated body half-chest + 3.5 cm (FIT_EASE_FLAT_M). The size-M default was removed.
Why: the size-M guess made a fitted women's T-shirt 82 cm long ("a mini dress"). Measured: on a 0.32 m-shoulder profile the same shirt is now 64 cm. Real fit still needs body calibration (C key); without it the default body is used and the app logs a warning.
Alternatives: keep size labels (sizes differ by brand and cut), estimate size from the photo (no absolute scale in a photo).

## D-027 Keep the top visible when one shoulder is hidden; longer tracking hold (2026-12-08)
Decision: tops are drawn when max(L, R shoulder visibility) >= 0.30 (was min); body hold 0.60 s + fade 0.40 s (was 0.30 + 0.30). The app logs per-session counts of frames with no body, fading, drawn and hidden.
Why: the user saw the garment "erase" while moving: turning sideways hides one shoulder, and motion blur drops single tracking frames. Counts make the effect measurable instead of guessed.

## D-028 Fit reconstructed tops to the wearer's landmarks, not just scale them (2026-12-08)
Decision: in fit_to_body mode the loader fits width and length separately from the measured body: shoulder seams 3 cm outside the shoulder joints, chest never tighter than body + 1.2 cm (flat), hem 4 cm below the MediaPipe hip line; length/width factors may differ by at most 20 % so prints are not distorted. Replaces the uniform chest scaling of D-026.
Why: user feedback after D-026: still "a very big T-shirt" that "turns with me but does not fit me" (shoulders). Measured on a 0.32 m-shoulder profile: shoulder span 38 cm, chest 39 cm flat, length 59 cm (was 64 cm uniform, 82 cm size-M).
Alternatives: keep photographed length (long shirts stay dress-like on short torsos), per-vertex shrink-wrap to the body (needs a body surface we do not track).

## D-029 Automatic in-memory body calibration at session start (2026-12-08)
Decision: the GL loop starts the existing BodyCalibrator by itself when a front-facing, fully tracked person is seen, retries every 2 s until it succeeds, then refits the garments. The result stays in memory; only the manual C key still saves body_profile.json.
Why: the user never pressed C, so garments were fitted to the default body. Keeping auto results in memory avoids writing data about whoever stands in front of the mirror.

## D-030 Render loop capped at render.target_fps even with vsync (2026-12-08)
Decision: the loop sleeps to target_fps (60) regardless of vsync.
Why: on the 144 Hz laptop screen vsync allowed ~141-144 FPS against a 30 FPS camera; the extra frames hold the GIL in moderngl calls and slow pose inference (PROGRESS 2026-12-08). Effect to be measured in the next live session.

## D-031 Jeans from two flat-lay photos: trousers template on the same pipeline (2026-12-08)
Decision: a second template (src/tryon/reconstruct/trousers.py) reuses the T-shirt pipeline (segmentation, panels, two shells, GLB, loader). Seat = eased ellipse around the pelvis; each leg = a tube around the bind hip->knee->ankle polyline with circumference 2 x flat leg width (never tighter than the leg + 6 mm); 10 cm blend below the crotch. Weights: pelvis -> thigh -> shin only. Category is detected from the outline (two separate legs = trousers). Loaded as garment_type "pants", layer 0.
Why: the user wants a full outfit; a template fed by MediaPipe hip/knee/ankle lengths fits the body with no extra model or dependency.
Alternatives: generic GLB pants (no photo texture), learned garment reconstruction (too heavy for the Pi, needs a GPU).

## D-032 Crotch height from the rise rule when the legs touch in the photo (2026-12-08)
Decision: in a flat-lay the inner legs lie against each other below the real crotch, so the visible gap starts too low. If the gap is lower than 32 % of the waist-to-hem length, the crotch is placed there (confidence 0.4, warned in metadata) and the outline is slit from that point down to the gap.
Why: the real jeans photo gave a 58 cm rise from the visible gap; the rule gives 39 cm, normal for high-rise jeans.

## D-033 Fit jeans to the wearer: hips from the person outline, legs from hip->knee->ankle (2026-12-08)
Decision: fit_to_body jeans get width so the seat equals the body's hip circumference/2 + 2 cm, and length so the hem lands 4 cm below the ankle joints (thigh + shin from calibration). Calibration now also measures hip_width_ratio = person-outline hip width / MediaPipe hip-joint span (median of >= 5 samples, 1.0 when unknown); the body hip ellipse uses it.
Why: MediaPipe hip joints sit inside the body (~20 cm apart), so joint distance alone makes trousers far too narrow. The outline comes from the segmentation mask already computed every frame; nothing is saved.

## D-034 Layering a top over a bottom (2026-12-08)
Decision: when a top and a bottom are worn together, the top is moved out 4 mm along its normals (renderer offset) and the bottom's part above the hip line is pulled 8 mm toward the body axis in geometry (hidden under the top).
Why: both garments hug the hips with the same minimum ease (1-2 mm apart), so the jeans showed through the back of the T-shirt. A negative normal offset on the bottom was tried and rejected: it pushes the inner shell (plain inside colour) out through the photo texture.

## D-035 Person-outline measurements use the real frame size; bottoms need hips only (2026-12-08)
Decision: BodyState carries frame_size_px; mask measurements scale frame pixels to the mask with mw/frame_w, mh/frame_h (no guess when unknown). Pants/shorts are drawn when both hips are visible (>= 0.45); the knee condition is dropped.
Why: live session: hip_width_ratio never measured (mask 256 px wide vs 1280 px joints), jeans hidden in 39 % of frames because the knees were below a laptop camera's view. GarmentRig already poses invisible knees hanging down, so no spikes.

## D-036 Garment grooming at build time: de-lit albedo + cored relief + ORM (2026-12-08)
Decision: after the atlas is built, groom.py (OpenCV/NumPy) (1) removes the photo's baked lighting: illumination is estimated from plain-fabric pixels only (prints excluded) with mask-weighted blurs at 6 cm (room light) and a per-fabric crease scale (tee 3.5 mm strong "ironing", jeans 8 mm gentle so denim fades stay), and every pixel is multiplied by target/illumination in linear light; (2) makes a normal map from fine photo detail, damped at print edges and cored so only the strongest 20 % (seams, pockets, hems) becomes relief; (3) writes an ORM map (per-fabric roughness, mild seam occlusion). Stored as standard glTF normal/occlusion/metallicRoughness textures; the raw atlas is kept (extras.raw_albedo_texture) and the B key switches groomed/raw live.
Why: user asked to show photo garments "in a more well-groomed way". Baked flat-lay light looked dirty under the live light. Uncored relief doubled the photo's own fibre detail and looked grainy (rejected after close-up renders). Normal-map sign verified with a rendered dome (upper half brighter under the top light).
Cost (measured): build +0.24 s (tee) / +0.35 s (jeans); render +0.3..1.4 ms/frame on the laptop; texture data 4.4 -> 13.3 MB for the outfit (within the 1024 px texture budget).

## D-037 Texture edge cleanup by background colour, level waist trim (2026-12-08)
Decision: edge pixels are dropped from the texture mask only if they match the background palette (k-means of a ring just outside the outline) better than the garment palette; previously anything not matching the main garment colour was dropped, which erased the jeans' waistband and hem stitching. The jeans waist is trimmed level with the lower waistband corner when the corners are within 8 % of the waist width in height (the higher one is usually the back waistband peeking out).

## D-038 Photo outfits: a JSON list in the wardrobe folder, type from the folder name (2026-12-08)
Decision: outfits are named lists of item folders in `data/wardrobe/outfits.json` (git-ignored with the items); G cycles them and loads an outfit only on the key press. `--all` takes the garment type from the folder name and refuses known-unsupported names (dress, jacket, ...) instead of guessing from the outline.
Why: the outline detector only knows "two legs or not", so a dress or jacket would be built as a T-shirt and look wrong; a named refusal is honest. A plain JSON file is editable by hand and keeps the user's item names out of Git. Lazy loading keeps startup fast with many items (cost: ~0.2 s pause on a switch, measured).

## D-039 New photos are built by a background process, not a thread (2026-12-08)
Decision: the mirror never builds garments itself. A watcher thread only lists the photo folder every 5 s; a build runs `python -m tryon.reconstruct --all` as a child process at lower priority, and the mirror rescans metadata when it ends.
Why: a build is 3-7 s of NumPy/OpenCV work; in a thread it would hold the GIL and drop pose FPS (D-019), and a crash in it would take the mirror down. A separate process uses another core (the Pi 5 has 4) and fails alone. The last built folder state is saved so a normal start does not pay the 2-3 s process start.

## D-040 Calibrate from what the camera sees; keep proportions, guard the scale (2026-12-08)
Decision: calibration requires only the shoulders; other segments are measured when visible and otherwise estimated from the shoulder width; a shoulder span outside 0.28-0.46 m rescales all measured lengths together; outline hip ratios outside 1.0-2.0 are dropped.
Why: a laptop camera rarely sees wrists/hips/knees, so the old "all joints" rule never passed, and lengths from invisible knees were noise. MediaPipe's world landmarks were measured live at ~0.6x scale when seated close, while their proportions stayed consistent, so a single rescale fixes size without distorting shape. Ranges are wide adult limits, not tuned to one person.

## D-041 Chest outline ratio: torso run only, reject instead of clip (2026-12-08)
Decision: the chest ratio (outline width at chest height / shoulder-joint span) uses only the continuous outline run through the body centre, and a value outside 0.85-1.35 is discarded (not measured) instead of clipped.
Why: user report "T-shirt fit before calibration, too big after". At the laptop the arms touch the sides, the first-to-last outline pixel included both arms, the value hit the 1.35 clip in both live calibrations, and the T-shirt was widened ~35 %. Without a valid chest sample the default 1.0 is used (what fit before).

## D-042 Jacket = T-shirt template with long sleeves; orientation from the sleeve gaps (2026-12-08)
Decision: jackets reuse the T-shirt template (its sleeve wrap and elbow weights already handle any sleeve length); upright is chosen between the T-shirt guess and its flip by where the outline splits into sleeve | body | sleeve (lower part when upright). Height for landmarks is measured down the centre column.
Why: a new template would duplicate ~500 lines; the only failures on the real jacket were orientation (upside down) and cuffs hanging below the hem. Landmark-confidence scoring was tried first and also accepted the upside-down view.

## D-043 Dress = one tube with a two-part vertical scale and partial leg following (2026-12-08)
Decision: bodice scaled so the narrowest row is on the wearer's waist, bust width fitted (+2 cm), skirt compressed only if the hem would pass the ankles; skirt follows the thighs up to 60 % at the sides and 0 % at the centre.
Why: shop photos (mannequin, long legs) do not have flat-lay proportions: a uniform scale made the user's dress 1.97 m long, and fitting the narrow mannequin waist made the bust 61 cm flat. Side-only leg weights keep two bones per vertex, so the centre front cannot tear. No cloth simulation (Pi budget).

## D-044 Outline edges are exempt from the strict-mesh midpoint test (2026-12-08)
Decision: in `mesh_outline(strict_edges=True)` the midpoint check applies only to edges that bridge the shape, not to edges between neighbouring outline points.
Why: on concave stretches (dress waist) the chord midpoint lies just outside the mask, the triangle was dropped and front + back notches formed see-through diamonds. The hole check did not see them (both corners are outline points). Bridging across slits (jeans legs) is still rejected.

## D-045 Texture mask stops 2 px inside the outline (2026-12-08)
Decision: `clean_texture_mask` erodes its result by 2 px; the atlas fill continues the garment colour to the outline. Geometry keeps the full outline.
Why: anti-aliased edge pixels are half background; on a black dress on white they were bright. 2 px is < 1 % of the garment width at working size.

## D-046 Upper garments end at the base of the neck (2026-12-08)
Decision: garment shoulder point 2.5 cm (was 5 cm) above the pose shoulder landmark; anything above it is scaled down vertically so the highest point is at most 6.5 cm above the shoulder joints.
Why: with 5 cm plus the collar height from the photo, tops reached the chin/mouth. A single vertical squeeze keeps the collar's look and the mesh connected; tall collars look a little shorter, which is better than covering the face.

## D-047 Live spine bone pinned to the shoulders; guessed hips are not trusted (2026-12-08)
Decision: in the live pose the spine bone is shifted so its top end sits on the shoulder landmarks (the bind skeleton is unchanged), and hips with visibility < 0.5 are moved to the calibrated torso length below the shoulders.
Why: at a laptop the hips are off-screen and MediaPipe guesses them; the torso stretch from that guess (clamped 0.72-1.38) moved the whole top up or down by several cm. The shoulders are the most reliable joints in view.

## D-048 Direct Windows Kinect v1 RGB capture via Kinect10.dll ctypes (2026-12-10)
Decision: Support `--source kinect` (or `kinect:<index>`) on Windows via a `ctypes` COM wrapper (`src/tryon/platform/kinect_win.py`) calling `C:\Windows\System32\Kinect10.dll` (`INuiSensor` 640x480 RGB), routed from `FrameSource._open()`.
Why: Xbox 360 Kinect v1 does not expose a standard Windows UVC webcam; reading `Kinect10.dll` directly avoids OBS/third-party virtual webcam bridges, adds zero pip dependencies, and keeps OS-specific code inside `src/tryon/platform/`. On Raspberry Pi OS (Linux), the built-in `gspca_kinect` driver exposes the Kinect as a normal `/dev/videoX` index (`--source 0`).
Alternatives: OBS Studio + `obs-kinect` virtual camera (extra running app + added latency); legacy `KinectCam` DirectShow filter (unmaintained binary).

## D-049 Merge phase 7b into main; PC + Kinect quality step before the Pi port (2026-12-10)
Decision: At the user's request, `main` now contains phase 7 and 7b work plus Kinect capture, and garment quality is fixed on the PC with the Kinect (`config/kinect.yaml`) before the Phase 7 Pi port.
Why: `main` was 29 commits behind, so Kinect testing used old garment code. 7b features are merged but not yet marked "approved". `phase-7a-ar-realism` is not on GitHub and is not included.
Finding for later GLB imports: `glb_loader` decimation averages UVs across seams (pinholes, scrambled textures) and long-sleeve re-fitting creates side flaps (synthetic renders). Not fixed: the demo GLBs are removed.

## D-050 Fallback garment cut-out for cluttered flat-lay photos (2026-12-10)
Decision: if the border-colour method finds less than 20 % of the photo, `segment_garment` retries with GrabCut started from a frame 1.2 % inside the photo.
Why: the user's bed photos had other items on the edges, so the border colour was not the background and all garments failed, leaving only demo tubes.
Limit: shaded background enclosed between garment and clutter can be included. Alternative: require clean retakes only (rejected: the existing photos were usable).

## D-051 Automatic wardrobe: hide, report and rebuild; never delete (2026-12-10)
Decision: each batch build records per folder success/failure; the mirror hides items whose folder is gone or whose newest photos failed, writes `data/wardrobe/REPORT.txt` and draws one line on the camera picture.
Why: the user adds clothes by copying photos and must never see an old or missing garment as success. One crashing folder had stopped all later ones.
Cluttered photos: rectangle GrabCut, replaced by a sheet/garment colour-seeded GrabCut when the rectangle result is over 8 % bigger (it swallowed the sheet). Pale garments on pale sheets stay unreliable.
Alternative: a learned background-removal model (rejected: new dependency, size and speed on the Pi).

## D-052 Stable sleeves: swing-based arm roll, faded visibility, plausible bodies only (2026-12-10)
Decision: arm roll comes from the shortest rotation (upper arm from a sideways reference, forearm from the upper arm); low-visibility arms fade (0.25-0.65) to the hanging pose; body segments outside adult limits are estimated at calibration and a saved file containing them is ignored; short sleeves take 60 % of the arm's rotation, ramped over 12 cm.
Why: projecting the torso-forward vector spun sleeves when the arm pointed at the camera; a hard 0.45 switch made them jump; a 1.63 m torso had been saved. Alternative: smoothing the skin matrices over time (rejected: adds lag, hides the cause).

## D-053 Open neck: round front cut, no inner shell, no inner faces (2026-12-10)
Decision: the front neck cut is an ellipse at least 0.48 x neck width deep; the loader skips the inner shell; the garment shader discards back faces.
Why: the user's close-up showed the photographed inside of the back (with label) on the front, plus a dark inside behind the neck. The body fills a worn garment, so inner surfaces are never right. Limit: a very shallow (boat) neckline would be cut deeper than it is.

## D-054 Kinect depth at 320x240, lined up with colour in the capture thread (2026-12-10)
Decision: `camera.depth: true` (Kinect profile) opens a 320x240 depth stream; each frame is mapped to the colour view with the SDK, nearer reading wins, one-pixel gaps filled; `FrameSource.latest_depth()` gives millimetres, mirrored like the picture.
Why: 320x240 is enough to find arms and measure a body and is a quarter of the work. Windows only; without depth everything behaves as before. This comes before the roadmap's Pi port (user approved).

## D-055 Measure each new person automatically from depth (2026-12-10)
Decision: the position guide triggers the calibrator once the person stands well; lengths come from joint pixels back-projected with person-masked depth; the pose-model estimate is used when depth is missing; "nobody for 2 s" means the next person is measured again. Kept in memory only.
Why: pose-only estimates varied widely (torso 43 vs 60 cm in two runs). No correction factor is applied until compared with a tape measure.

## D-056 Depth decides which arm pixels stay in front (2026-12-10)
Decision: around the tracked bare arms and hands only, a pixel is "arm in front" when its depth is 5 cm nearer than the torso (read by row from torso pixels without arms), or, beside the torso, not more than 10 cm behind it. The garment shader skips those pixels; the estimated arm capsules are used only when there is no depth.
Why: the capsules cut band-shaped holes. Limiting depth to the arm area stops noisy depth from eating the shirt. Alternative (whole-image depth test against the 3D garment) rejected: the virtual garment and the real clothes are at nearly the same depth.

## D-057 Hold-to-press hand buttons placed relative to the body (2026-12-10)
Decision: two buttons 1.35 torso lengths beside the shoulders and 0.35 above; 1 s hold, no repeat until the hand leaves; shown only to a measured person standing well; a button that could not change anything is hidden.
Why: fixed screen corners are out of reach at 2 m. Swipes were rejected (accidental, need fast tracking). Keyboard keys still work.

## D-058 Smooth the width that gives a shirt its depth; keep photo colours (2026-12-10)
Decision: 3D roundness uses the photographed width smoothed with a 4.5 cm Gaussian (texture mapping unchanged); the fake armpit crease is removed; the film tone curve is replaced by a highlight-only rolloff with a 1.38 gain and a much lower black floor.
Why: measured causes of the rings, sleeve stripes and grey colours. White clothes now render white, so their folds are shallower than before.

## D-059 Gravity and stiffness as a vertex-shader look-alike (2026-12-10)
Decision: sleeve vertices are pulled by the part of gravity across the upper arm (underside most, up to 3.5 cm); the hem lags a leaning torso (up to 5 cm); both and the existing cloth cage scale by a per-type softness (T-shirt 1.0, jeans 0.2).
Why: costs almost nothing. A real per-vertex cloth simulation was not attempted (unlikely to fit the Pi; not measured). Softness values are chosen by eye.

## D-060 OpenGL 3.1 fallback for the Raspberry Pi (2026-12-10)
Decision: try an OpenGL 3.3 core window first, then 3.1; on 3.1 the shaders are loaded with `#version 140`. A test compiles every shader that way.
Why: the app asked for 3.3 only, and docs/03 says the Pi 5 driver offers about 3.1, so it would probably not have started. GLES 3.0 was not added: it needs different shader rules and cannot be checked here.

## D-061 The arm cut-out starts where this garment's sleeve ends (2026-12-14)
Decision: the sleeve end is read from the garment mesh (upper-arm lengths from the shoulder) and the cut-out uses flat-ended strips below it; hands are always included. The no-depth capsules use the same number. Replaces the fixed 0.62 in D-056.
Why: the real sleeves end at 0.61, 0.66 and 0.88 and the old round-ended line reached back to 0.37, biting holes into them (seen by the user).

## D-062 Snapshots and fit scores (2026-12-14)
Decision: key S saves one frame (picture, depth, joints, mask, profile, outfit) to git-ignored data/captures/; scripts/replay_capture.py redraws it with still cloth and prints coverage, spill, sleeve holes and dark collar pixels.
Why: fit problems must be reproduced and counted. No snapshot of the user was taken by the agent.

## D-063 Body size and distance from the depth sensor (2026-12-14)
Decision: measure chest, waist, hip half widths, neck width and chest half depth; size the garments and the neck shape from them; place clothes at (front of torso + 0.9 half depth). Joint lengths are taken at the same plane. Used only for a person measured with depth.
Why: these were proportions of the shoulder width before. Checked only on simulated bodies (widths within 3 cm).

## D-064 Arm cut-out limits computed per frame (2026-12-14)
Decision: fit a torso surface (curved across, linear down) to the depth without arms; an arm over the body must be nearer than it by 3 x sqrt(sensor noise^2 + fit scatter^2), kept in 1.5-5 cm; beside the body the limit is one measured half depth behind the front. Changes the plan's step 5 (compare with the drawn garment): that would add the garment's placement error to the comparison; this compares sensor with sensor.
Why: the fixed 5 cm / 10 cm missed a quarter of an arm lying towards the side on a simulated chest.

## D-065 Fade clothes when the body cannot be read (2026-12-14)
Decision: with the guide message "too close" or "hips hidden", clothes fade out (kinect profile only; guide.dress_only_with_hips).
Why: garments placed from guessed hips look wrong. Sitting at the desk now shows no clothes, by design.

## D-066 The top is always drawn over the bottoms (2026-12-14)
Decision: near its hem an upper garment moves up to 8 cm along the view ray before the depth test (same screen pixels).
Why: on a larger measured body the jeans showed through the shirt (4022 pixels in the test, then under 1%).

## D-067 "Photo" hand button with a countdown (2026-12-14)
Decision: a third hand button saves the same snapshot as key S, 5 s after it is pressed; buttons are hidden meanwhile.
Why: the user stands far from the keyboard, and without a delay every picture would show the hand on the button.

## D-068 Sleeves and shoulders sized from the wearer (2026-12-15)
Decision: a sleeve is a tube 0.7-2 cm outside the measured upper arm, turning fully with it; the armhole ends 3 cm under the arm; the shoulder line is raised to the measured shoulder top. Pipeline version 7 (rebuild wardrobe). Replaces the 60% follow of short sleeves.
Why: on real snapshots the loose armhole hung like a skirt and raised arms left the sleeves behind. One sleeve measured backwards from a photo made a trumpet, so the photo only chooses within the ease.

## D-069 Chest depth and side views (2026-12-15)
Decision: chest depth is 0.70 x measured width until the person has been seen side-on, then the side-view depth (read once; the outfit reloads). Seen side-on, the near arm needs no margin against the chest, a far arm behind the body cuts nothing, and cut-out edges are blurred.
Why: the front-view curvature reading moved from 20 to 34 cm with the pose; side views read 23-26 cm.

## D-070 Phone app to mirror: design written, build waits for the user (2026-12-15)
Decision: documented the end-to-end flow in `docs/14_PHONE_TO_MIRROR.md`. Proposed: single-photo mode first, `.env` sign-in on the Pi, pairing and a back photo from the phone app later. Status: PROPOSED; nothing built, no change to the read-only rule or the phone-app repo.
Why: the phone app stores one crop per item, the builder needs two photos; a test with one real crop built a valid shirt (4.3 s) with a wrong back print, and 5 of 13 cached crops are too small.

## D-071 Measuring compares the wrapped turn angle (2026-12-15)
Decision: the calibrator wraps BodyState.yaw to [-180, 180] deg before its 20 deg limit; the tracker keeps the unwrapped angle (the renderer and blending need it continuous). Failed attempts list the reject reasons.
Why: after one full turn every frame was rejected (0/20 in the live log, reproduced in a test), so the clothes stayed on the default body.

## D-072 Webcam measures the body from the person outline (2026-12-15)
Decision: without a depth sensor, the pose model's person mask is turned into a flat depth picture at `image_matched_depth` (the distance the renderer draws the body at) and fed to the existing depth measuring. Arm thickness is not read from it (an arm touching the body cannot be told apart).
Why: the chest/waist/depth/neck sizes were rules of thumb on the webcam and Pi; using the renderer's own scale makes a measured width come out as wide on screen as the outline. No new dependency; measuring runs only during the 3 s measurement (side view: 0.13 ms/frame until read).

## D-073 Fitted tops: at most 1.2 cm (T-shirt) / 2 cm (jacket) of ease (2026-12-15)
Decision: the gap between body and top is capped per height (`FITTED_MAX_EASE_M`); tighter photographed parts stay as they are. A measured waist is placed at the height it was measured (0.35 of the torso above the hips), not at the rule-of-thumb height.
Why: the user asked for fitted tops; the shirt width followed the shoulders and the photo, leaving up to 3 cm of air per side on a slim body (+27 % at the waist on screen, now +9 %). 1.2 cm radial = 7.5 cm round the chest, the top of the usual fitted range.

## D-074 Keep measuring the wearer; refit on a worker thread (2026-12-15)
Decision: after (and before) the 3 s measurement, `LiveBodyMeasure` reads the sizes ~10x/s from good frames; widths use the 30th percentile of 10 s, others the median; a change > 1.5 cm refits at most every 5 s on `OutfitRefitter`'s thread, and the GPU keeps the textures of the same garments.
Why: the 3 s window often cannot see the chest (arms against the body). Arms only ever widen an outline, so a low percentile is the honest estimate; the median made the chest swing 30-37 cm and the shirt "breathe". A refit costs 56-93 ms per item, too long for the render loop.

## D-075 Guided setup before the clothes appear (2026-12-17)
Decision: each new person goes through position -> face -> arms out -> measure -> try on (`guide.GuidedSetup`). Measuring counts time only while the pose is right (a wrong pose pauses it), clothes stay hidden until it is done, and after 15 s stuck (25 s without a usable position) the mirror continues with an estimated size.
Why: a person standing 35 deg turned was measured, failed and retried for ever without being told to turn, and arms resting on the body hide the chest width. Messages are drawn on a layer over the clothes, and outfits are built on a worker thread (a load is ~70 ms per item).
The turn and arm limits (15 deg, 16 deg) are first values and have not been tuned on a real person.

## D-076 Sweatshirt garment type (2026-12-17)
Decision: `sweatshirt` = the T-shirt template with long sleeves, a closed top worn instead of a T-shirt (folders `sweatshirt_*`, `sweater_*`, `longsleeve_*`). Photos keep their orientation unless the armpits are only found in a turned view. The measured sleeve width is capped at 1.35x its width near the cuff.
Why: the T-shirt orientation rule turns spread long sleeves on their side, and the slanted armhole line extended to a long cuff counted body pixels as sleeve, which squashed one upper sleeve flat. Both changes apply to sweatshirts only.

## D-077 Sweatshirts: shape from the back photo, chest from the front (2026-12-17)
Decision: for `sweatshirt` items the outline is found by the garment's own colour, the shape and sleeves come from the back photo, and only the body between armpits and hem is taken from the front photo. An unreadable front photo gives a plain front with a warning.
Why: on the user's sweatshirt the general segmentation dropped a sleeve and took in bedding, and the sleeves lay differently in the two photos (outline IoU 0.75), so building from the front outline gave crumpled sleeves. One bad front photo had made the whole garment disappear from the mirror.

## D-078 Database will deliver front + back photos (2026-12-17, team decision)
Decision: the phone app will store a front and a back photo per garment in Supabase, with type and attributes from DeepFashion2 and Fashion-CLIP. The Pi builds the 3D garment from the two photos. Phone-app work comes later; this repo focuses on two photos -> AR try-on.
Why: the builder already works from two photos, so this replaces the single-photo mode proposed in D-070.

## D-079 Phone garments arrive as ordinary photo folders (2026-12-17)
- The mirror downloads `front.jpg` + `back.jpg` into `data/wardrobe_inputs/` instead of building from the database
  directly, so phone photos and hand-copied photos go through the same watcher and builder.
- Only folders listed in `data/cache/phone_photos.json` are ever changed or deleted; hand-made folders are safe.
- A failed item query raises before anything is compared, so being offline never looks like "everything was deleted".
- Polling every 30 s, not Supabase Realtime: simpler, and a new garment takes ~15 s to build anyway.

## D-080 Room light on garments from a blurred copy of the video (2026-12-17)
An evenly lit garment looks pasted on. Instead of estimating real light sources, the frame is shrunk to
80x60, blurred, divided by the median on the person, and the garment shader multiplies by it (clamped
0.68-1.12). Cheap enough for the frame budget (0.34 ms on the laptop). Known limit: very dark or very
bright clothes on the wearer leak a little into the shading.

## D-081 Garment folds are taken from the wearer's real clothes (2026-12-17)
A cloth simulation is too expensive for the Pi and procedural wrinkles do not move with the person. The
video already contains real creases in the right place, so a 320x240 high-pass of the person's brightness
is multiplied onto the garment. Big jumps are suppressed (trousers, skin) and the outline is excluded.
Known limit: a high-contrast print on the wearer's own top can leak through faintly.

## D-082 Mirror interface ("Studio"), 2026-12-17
- Ten screens drawn as an overlay inside the existing app (`src/tryon/ui/`), not a web page: no new dependency, no second program on the Pi.
- The hand is a pointer mapped from a box around the person to the whole window, so far buttons are reachable at any distance. A hanging hand gives no pointer; pressing is holding for 1 s. The mouse does the same for testing.
- Clothes are picked from pages of 4, not a scroll list: scrolling in the air is hard to control.
- A tall window shows the camera picture cropped at the sides (GL viewport larger than the window), so pose and garment math are unchanged.
- Replaces the Next/Photo hand buttons (no photo feature). `ui.enabled: false` brings the old ones back.

## D-083 Collar height follows the measured shoulders, 2026-12-17
- The fixed 6.5 cm neck ceiling (added for the webcam) squashed the collar back down after `_raise_shoulders` had lifted it to the depth-measured shoulders (5-6.6 cm + ease), leaving a flat top away from the neck.
- With `shoulder_rise_m` measured, the ceiling is shoulder top + 5 cm. Without it (webcam) nothing changes.
- Each shoulder is lifted separately, because a shirt photographed tilted has one shoulder ~3 cm lower.

## D-084 Debug screen: one check per pipeline stage, 2026-12-18
- Settings -> Debug lists 10 stages in the order the data flows (camera, tracking, position, measuring, wardrobe, outfit, drawing, screen, phone sync, warnings). The first red stage is where the problem starts; later ones are results of it.
- Each stage names the files to open. `Save report` writes data/debug/report_<time>.txt (git-ignored, no photos, key-like text masked).
- Checks are pure functions of a `DebugInput` (`ui/debug.py`), filled twice a second and only while Settings/Debug is open, so the live loop pays nothing otherwise.

## D-085 Remove the demo-clothes path before the Pi, 2026-12-18
- The mirror now has one way to get clothes (phone photos -> garment builder) and one interface (the hand-controlled screens). The 2D mode, `--demo`, the `.glb` importer, the old item sync and the old text buttons were unused and are gone, so there is less to explain and to carry to the Pi.
- Kept on purpose: the debug screen, `generator.py` (the benchmark and tests need meshes without user photos), `textures.py` (the garment texture type and test presets).
- Removing code does not make the Pi faster; the reason is a smaller, honest project. Recoverable from git history.
- `requirements-pi.txt` is pinned to the Windows-tested versions; each has an aarch64 wheel except `moderngl`, which is built on the Pi.

## D-086 Kinect on Linux through libfreenect (ctypes), 2026-12-18
- The Kinect is the main camera on the Pi. The kernel driver `gspca_kinect` gives colour OR depth, so it cannot feed the depth features (arms in front, measured chest depth, distance).
- `libfreenect_sync` gives both. It is called through ctypes (like the Windows reader), so no new Python dependency; only a system library (apt `libfreenect-dev` or built from source). AGENTS rule 6 is met because no Python package is added.
- Depth format `REGISTERED` (millimetres, lined up with colour), halved to 240x320 to match the Windows reader. libfreenect pictures are not mirrored, so unlike the Windows reader nothing is flipped.
- Risk: written from the header, never run on a real Kinect. Fallback: a USB webcam (`camera.source: 0`, `depth: false`).

## D-087 Camera-only libfreenect.so on Linux for Kinect Model 1473 (2026-12-19)
- Decision: Replace `libfreenect_sync.so` in `src/tryon/platform/kinect_linux.py` with direct `libfreenect.so` calls using `freenect_select_subdevices(ctx, FREENECT_DEVICE_CAMERA)` and synchronous event pumping inside `read()`.
- Why: On the user's Xbox 360 Kinect Model 1473 (`045e:02ad` / `02ae`), Microsoft routed the motor through the audio chip; `libfreenect_sync` always requests Motor + Camera, printing `Could not open audio: -1` and hanging without proprietary audio firmware. Selecting `FREENECT_DEVICE_CAMERA` opens both RGB and registered depth immediately (`init: 0`, `num_devices: 1`, `open: 0` verified on the Pi 5) with no firmware download and no extra threads.
- Alternatives: Building `libfreenect` from source with `-DBUILD_AUDIO=ON` and fetching `audios.bin` firmware (unnecessary complexity since the mirror does not use the motor or microphone).

## D-087 A pin-prick crack in the garment mesh no longer hides the garment, 2026-12-20
- A real phone photo (patterned background, garment touching the edge) gave a mesh with ONE open edge and otherwise perfect numbers. The old rule (any hole = hidden) made the item disappear from the mirror.
- 1 to 4 open edges is now a warning; 5 or more stays an error. 4 is a guess, not measured on many garments: lower it if cracks are ever visible on the mirror.
- The cleaner fix is a better photo (plain sheet, whole garment inside the picture); the report says so.

