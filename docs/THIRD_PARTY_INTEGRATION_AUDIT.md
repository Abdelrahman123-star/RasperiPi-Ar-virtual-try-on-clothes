# Third-party integration audit (Stage 0)

Date: 2026-12-08
Scope: read-only audit of four external repositories plus HALO's own assets before any AR-realism integration.
No production source code was changed for this audit.

Reference workspace (outside the HALO repo, not committed anywhere):
`C:\Users\Samaa\Documents\GitHub\HALO-AR-References\` holding `fashioncraft/`, `softwear/`, `Try-On/`, `PBD_Taichi/`,
plus `_downloads/fashioncraft-0.2.6/` (official portable release zip, SHA-256 verified against the release's `SHA256SUMS.txt`, not extracted or run yet).

## 1. HALO repository state at audit time

- Branch `main`, working tree clean, HEAD `c892e5a Improve universal AR garment fitting`. Branch `phase-7-visual-improvements` is one commit behind `main`.
- `docs/PROGRESS.md`: Phase 6 approved; Phase 7 (Raspberry Pi port) not started on hardware. This integration work is AR-only and does not touch Pi, kiosk or deployment.
- `docs/00_PROJECT_BRIEF.md` lists "cloth physics simulation" as OUT of scope unless the user adds it. The user's 2026-12-08 request explicitly adds it. This must be recorded as a scope change (see DECISIONS).
- HALO already has more than the request assumes:
  - `garments/skeleton.py`: 11-bone rig with LBS and DQS skin matrices.
  - `garments/cloth_sim.py`: 96-particle Verlet displacement cage (secondary motion only, no real cloth constraints).
  - `garments/glb_loader.py`: pure-numpy GLB parser, welding, decimation, auto-skinning, `.npz` cache.
  - `render/renderer.py`: video quad, then depth-only capsule/sphere occluders (arms, hands, head, neck), then garments.
  - `pose.py`: MediaPipe PoseLandmarker (33 image + world landmarks, visibility, optional person mask).
  - `filters.py`: vectorized One Euro filter that uses the real measured `dt`.

## 2. Repository-by-repository findings

### A. FashionCraft (`opopina/fashioncraft`, HEAD `c887aff`, 2026-12-03, release v0.2.6)

| Item | Finding |
|---|---|
| License | MIT (`LICENSE`), copyright erythrofr/ClothCraft contributors and Ricardo Rivadeneira/FashionCraft contributors. |
| Third-party assets | `THIRD_PARTY_NOTICES.md`: MakeHuman base mesh, targets, skins/hair are CC0; Anny calibration data is Apache-2.0 (NAVER); MPFB2 rig/weights CC0. Rust crates keep their own licenses (not vendored). |
| Language / build | Rust 2024 edition, wgpu + egui, ~59k lines in `src/*.rs`. No Rust toolchain installed on this laptop. Official prebuilt Windows MSI and portable zip exist; Linux release is x86-64 only (no aarch64). |
| Runtime use in HALO | **Not possible.** It is a desktop application, not a Python library. `src/bin/fashioncraft-cli.rs` only offers `mcp` / `tools` / `--version`; it explicitly prints `--headless is not supported yet; tools need the open window`. |
| glTF export (`src/gltf_export.rs`) | Writes `POSITION`, `NORMAL`, `TEXCOORD_0` (fabric repeats), `TEXCOORD_1` (pattern UV islands), PBR material per fabric (double-sided), optional morph targets for a recorded take. **No `JOINTS_0` / `WEIGHTS_0`, no skin, no skeleton.** Vertices stay split along seams. Single cloth layer (no thickness). Units metres, Y-up (matches HALO). |
| Maintenance | Very active (first commit 2026-11-21, last 2026-12-03). Self-described early alpha: "slow or restless simulation on dense garments". |
| Verdict | **Use as an offline, hand-operated garment authoring tool only.** Its exports must pass through HALO's existing `glb_loader.py` (welding + auto-skinning). Whether its draped garments beat the current Sketchfab assets must be tested in Stage 3 with real exports; nothing is assumed. |

### B. Softwear (`TechAngelX/softwear`, HEAD `96da72d`, 2026-06-13)

| Item | Finding |
|---|---|
| License | **No `LICENSE` file and no `license` field in `package.json`.** Only the README states "MIT License © 2025 Ricki Angel". This is a weak grant; acceptable for porting small ideas with attribution, but copying files verbatim should be avoided. |
| Assets | 80 files in `public/3dmodels/` (garments, accessories, base bodies) with **no stated source or license**. `public/data/smplx_bone_data.json` is derived from SMPL-X, whose model license (Max Planck) is **non-commercial**. `public/fonts/SFPro*.woff2` are Apple fonts with restrictive terms. **None of these assets may be used.** |
| Build state | **HEAD does not build.** `src/vto/VtoPoseEngine.js` imports `./bodyFrame` and `src/vto/SMPLXBoneMapper.js` imports `./boneRoles`; neither file exists in the repository or its history. |
| "Cloth physics" | `src/vto/garmentPhysics.js` (58 lines, marked TODO) computes a single smoothed horizontal sway scalar from shoulder-midpoint velocity. **It is not a cloth solver.** |
| Pose → garment | `VtoPoseEngine.update()`: root transform only. Depth from nose-to-shoulder-midpoint distance (yaw-invariant size cue); yaw from world-landmark chest normal multiplied by a 1.8 gain and clamped to ~57°; lerp/slerp smoothing. Garment stays vertical (pitch/roll dropped). |
| Arm bones | `SMPLXPoseMapper.applyPoseToRiggedGarment()`: reads each bone's rest direction from the bind pose (child offset), converts the world limb direction into parent-local space, `setFromUnitVectors`, slerp 0.35. Only 4 arm bones, no torso bend, no twist control. |
| Occlusion / segmentation | None for garments. `greenscreen.js` only removes the background. |
| Verdict | **No code to port.** HALO already does everything Softwear does, and more (11-bone rig, DQS, depth occluders, image-matched placement, multi-cue facing hysteresis). One idea is worth recording: the nose-to-shoulder distance as a yaw-invariant scale cue. It is a candidate fallback when shoulder width collapses during side turns, and must be measured before adoption. |

### C. Drakit0 Try-On (`Drakit0/Try-On`, HEAD `64a8f5d`, 2026-09-30)

| Item | Finding |
|---|---|
| License | MIT (`LICENSE`), © 2025 Pablo Tuñón Laguna, Lydia Ruiz Martínez. README: the dress photographs belong to Lady Pipa, are **not distributed** and are **not covered**. Only `assets/garments.json` is present; no images to (mis)use. |
| Dependencies | Streamlit, streamlit-webrtc, aiortc, scipy, scikit-image. **None are needed by HALO**; none may be added to the main `.venv`. |
| Segmentation (`src/segmenter.py`) | `PersonSegmenter` uses MediaPipe Tasks `ImageSegmenter` with `selfie_multiclass_256x256.tflite` in VIDEO mode. Classes: 0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others. Then morphological open/close (`refine_mask`) and Gaussian edge feathering. |
| One Euro (`src/smoothing.py`) | **Defect:** `_alpha()` uses fixed `te = 1/fps` and ignores the measured `dt`, so smoothing is wrong when the camera frame rate varies (our webcam varies 10–30 FPS). HALO's `filters.py` is already correct and vectorized. **Keep HALO's filter.** |
| Occlusion (`src/overlay.py`) | 2D compositing: `compose_with_occlusion()` pastes face/skin mask pixels back over a TPS-warped garment image. This is the 2D overlay approach the user excluded. |
| Verdict | **Adopt the idea, not the code:** run MediaPipe's multiclass selfie segmenter (no new pip dependency, since `mediapipe` is already installed) and use its classes as input to a body-part labelling step. Body-skin alone is not enough (sleeved arms are labelled "clothes"), so HALO must split the person mask into parts using pose bones (see §4). Attribution to Drakit0 for the class-index mapping. |

### D. PBD_Taichi (`yoharol/PBD_Taichi`, HEAD `b8143b0`, 2025-09-12)

| Item | Finding |
|---|---|
| License | **No LICENSE file, no license statement in README or source headers.** Under copyright law, no license means all rights reserved. **Code must not be copied or redistributed.** |
| Dependency compatibility | Requires `taichi` (README targets Python 3.9). Probe on 2026-12-08 with `pip download --only-binary=:all:`: `taichi 1.7.4` has a `cp312 win_amd64` wheel (83 MB) but **no wheel for `manylinux*_aarch64` on Python 3.11 or 3.12**. This violates AGENTS.md rule 6 (wheel needed for Windows AND linux aarch64). Nothing was installed into `.venv`. |
| Algorithm (studied, not copied) | `cons/length.py`: XPBD distance constraint, compliance `alpha/dt²`, Lagrange multiplier accumulation (Macklin et al. 2016). `cons/bend.py`: dihedral-angle bending (Müller et al. 2007, Appendix A). `cons/framework.py`: predict, then reset λ, then solve, then velocity update with damping. `test/cloth_sim.py`: 15 substeps × 1 iteration at 60 FPS, pinned vertices, **no body collision in the cloth demo**. |
| Verdict | **Rejected as code and as a dependency.** HALO will implement an independent XPBD solver in numpy directly from the published papers (Macklin, Müller, Chentanez 2016 "XPBD"; Müller et al. 2007 "Position Based Dynamics"; Macklin et al. 2019 "Small Steps"). PBD_Taichi served only as a reading reference. |

## 3. HALO's own garment assets

All five GLBs embed Sketchfab metadata with license **CC-BY-4.0** (attribution required, commercial use allowed). None contains a skin, joints, weights, animation or morph targets. Thickness, front/back separation and topology quality are evaluated per asset in Stage 3.

| File | Author / source (from embedded `asset.extras`) | In `assets/LICENSES.md`? |
|---|---|---|
| `tshirt.glb` | funlab117, sketchfab.com/3d-models/t-shirt-c1a3e5eb… | yes |
| `longsleeve.glb` | Kodie Russell, sketchfab.com/3d-models/dickies-long-sleeve-shirt-f6f2… | yes |
| `adidas_jacket.glb` | Ryan Maduro, sketchfab.com/3d-models/adidas-jacket-2f69634f… | **missing** |
| `female_sweatshirt_for_metahuman.glb` | Alexander Kurmanin, sketchfab.com/3d-models/female-sweatshirt-for-metahuman-3b58… | **missing** |
| `ride_holidays_19_tshirt_cap_round_cr.glb` | Tineli, sketchfab.com/3d-models/ride-holidays-19-tshirt-cap-round-cr-10e9… | **missing** |

Action: add the three missing rows (one-file docs fix; no license blocker found). Note that the Adidas jacket depicts a trademarked brand. That is fine for a private graduation demo, but avoid it in public marketing material.

## 4. Compatibility and integration matrix

| System | Source studied | Existing HALO system | Proposed integration | License basis | New dependency? | Expected per-frame cost (laptop, to be measured) |
|---|---|---|---|---|---|---|
| Pose tracking | Softwear, MediaPipe | `pose.py` `MediaPipePoseTracker` (lite) | Keep. Evaluate `pose_landmarker_full` on laptop only; add nose–shoulder scale fallback if measured to help in side turns. | MediaPipe Apache-2.0 | No (model file only) | full model ≈ +5–10 ms inference |
| Hand tracking | MediaPipe HandLandmarker | Pose already gives wrist/pinky/index/thumb (4 pts per hand) | Use pose hand points for hand occluder shape first. HandLandmarker stays an **optional, off-by-default** laptop experiment because it adds a third model to the inference thread. | Apache-2.0 | No | +8–15 ms if enabled |
| Segmentation | Drakit0 `segmenter.py` | Binary person mask from PoseLandmarker, soft clipping (off by default) | New `segmentation.py` adapter: multiclass selfie segmenter, then **pose-guided body-part label map** (torso, L/R upper arm, L/R forearm, L/R hand, neck, head) by assigning person pixels to the nearest projected bone capsule. Runs in the existing inference thread, optionally every 2nd frame. | Drakit0 MIT (idea + class map); model card license to be confirmed before download | No (model file only) | ≈ 6–10 ms inference + ≈ 1 ms labelling at 256×144 |
| Garment generation | FashionCraft | `generator.py` (procedural) + Sketchfab GLBs | Offline: author 1–2 test garments in the FashionCraft GUI, export GLB, run through `glb_loader.py`, compare side by side with current assets. Replace an asset only if measured better. | MIT + CC0 avatars | No (external app, not in `.venv`) | 0 at runtime (cached `.npz`) |
| Garment loading | — | `glb_loader.py` | Preserve. Add handling for split seam vertices and `TEXCOORD_1`, only if FashionCraft exports need it. | own | No | 0 |
| Body fitting | FashionCraft measurement concepts, Softwear scale cue | `body.py` `BodyProfile` / `BodyShape`, `fitting.py` | Measure per-segment widths (chest, waist, hip, upper arm, forearm, thigh) from the part-label mask perpendicular to each bone, fuse with pose lengths, smooth and rate-limit, extend the guided calibration (Phase 1 already has a 3 s calibration pose). | own | No | ≈ 0.5 ms (sampled, not per pixel) |
| Skeletal deformation | Softwear bone aiming (concept) | `skeleton.py` LBS/DQS 11 bones, auto-skinning | Keep DQS. Add spine bend (2-segment spine), region-aware weights from semantic regions, forearm twist distribution. | own | No | ≈ 0 (GPU skinning) |
| Cloth physics | PBD_Taichi (study only), XPBD papers | `cloth_sim.py` 96-particle Verlet cage | Independent numpy **XPBD** on a coarse proxy mesh (≈300–600 particles) skinned to the body: stretch + bending constraints, compliance per material, damping, fixed 1/120 s substeps, collision against body capsules. The render mesh follows the proxy through a precomputed embedding. Replaces the Verlet cage behind the same interface. | own (from papers) | No | target ≤ 3 ms laptop; Pi to be measured in Phase 7 |
| Depth & occlusion | Drakit0 compositing (rejected as 2D) | Capsule depth occluders + optional mask clip | Upload the part-label map as a small texture; in `garment.frag` hide garment fragments only where an **arm/hand label** is present **and** that limb's depth (from pose) is in front of the torso. Keep capsule occluders as the geometric fallback. Never draw the whole person mask over the garment. | own | No | ≈ 0.3 ms GPU |
| Rendering | — | moderngl, GLSL 330 | Keep as the only renderer. No second engine, no second context. | own | No | — |

## 5. Rejected items (summary)

| Item | Reason |
|---|---|
| Softwear code and all of its assets | No code worth porting; build broken at HEAD; assets unlicensed or SMPL-X non-commercial; fonts proprietary. |
| PBD_Taichi code | No license (all rights reserved). |
| `taichi` dependency | No Linux aarch64 wheel for Python 3.11/3.12; 83 MB; violates rule 6. |
| Drakit0 TPS warping and 2D overlay | 2D image warp; explicitly excluded by the user. |
| Drakit0 One Euro filter | Ignores measured `dt`; HALO's filter is better. |
| Drakit0 Streamlit/WebRTC stack | Second camera loop and app framework; not needed. |
| FashionCraft as a runtime library | Rust GUI app; no headless mode. |

## 6. Open questions / not yet verified

- License text of the MediaPipe `selfie_multiclass_256x256` model card. Must be read before downloading the model into `models/`.
- MediaPipe 1.3.0 wheel for Linux aarch64 / Python 3.12. Already deferred to Phase 7 (D-003); the multiclass segmenter adds no new package.
- FashionCraft v0.2.6 has not been launched yet. Its export quality is unverified until Stage 3.
- Laptop cost of a second MediaPipe model in the inference thread: to be measured with `scripts/benchmark_pose.py` before enabling by default.
