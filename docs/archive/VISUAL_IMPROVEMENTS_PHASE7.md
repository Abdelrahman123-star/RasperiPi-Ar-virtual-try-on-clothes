# Phase 7 visual improvements

Date: 2026-12-06  
Branch: `phase-7-visual-improvements`

## Scope

This implementation applies the approved visual-improvement direction while preserving the Phase 6 wardrobe, Supabase cache, garment-generation, and offline live-loop behavior. No Supabase credentials or configuration were changed, and no new runtime dependency was added.

## Implemented stages

### Stage 1 — stable body observations and metric body shape

- Added bounded per-frame observation limits and low-visibility hold behavior in [src/tryon/body.py](../src/tryon/body.py).
- Added `BodyShape`, estimated from calibrated metric joints plus the existing person segmentation mask.
- Propagated shape through prediction, blending, and tracking-loss fade paths.
- Added configuration in [config/default.yaml](../config/default.yaml).
- Purpose: reduce landmark spikes and provide proportion-aware garment width scaling without replacing MediaPipe or the custom garment pipeline.

### Stage 2 — garment attachment and proportion fitting

- Added confidence-weighted chest/waist/hip scaling in [src/tryon/render/shaders/garment.vert](../src/tryon/render/shaders/garment.vert).
- Passed the shape estimate through [src/tryon/render/garment_pass.py](../src/tryon/render/garment_pass.py) and [src/tryon/render/renderer.py](../src/tryon/render/renderer.py).
- Existing image-matched placement and calibrated body profile remain the primary anchors; the new scale is a bounded correction.

### Stage 3 — occlusion and silhouette handling

- Preserved the existing depth-only arm/hand/neck occluders and segmentation clipping.
- The body mask is now also available to the renderer’s lighting estimate, keeping the garment-lighting sample focused on the person where sufficient mask pixels exist.

### Stage 4 — temporal stability

- Added observation jump rejection and low-visibility holding before the existing One-Euro filters.
- Existing facing hysteresis, prediction, tracking hold/fade, and latest-frame-wins architecture remain unchanged.

### Stage 5 — lighting consistency

- Updated [src/tryon/render/camera_math.py](../src/tryon/render/camera_math.py) so ambient RGB samples prefer the tracked person region and remain capped to a small subsample.
- The lighting path stays CPU-bounded and does not add disk, network, or per-frame allocation-heavy work.

### Stage 6 — repeatable validation

- Added action labels and per-segment yaw reporting to [scripts/record_session.py](../scripts/record_session.py).
- Added regression tests for body-shape estimation, person-region lighting, and action-plan parsing.
- Local recordings remain under the existing gitignored `data/recordings/` directory.

## Verification

Commands were run serially on Windows AMD64:

```text
python -m pytest -q                         100 passed in 5.71s
python -m ruff check .                      All checks passed
python -m ruff format --check .             84 files already formatted
python scripts/benchmark_pose.py --seconds 5 --warmup 1
python scripts/benchmark_render.py --profile laptop --seconds 5 --warmup 1 --no-vsync --hidden
python -m tryon.app --profile laptop --mode gl --duration 8
python scripts/evaluate_fit.py --profile laptop --seconds 10 --warmup 3
```

Measured results from the latest runs:

| Measurement | Result |
|---|---:|
| Pose benchmark, p50 / p95 | 9.9 / 11.3 ms |
| Pose benchmark, detected frames | 92 / 100 |
| Synthetic render, mean / p95 | 6.33 / 7.46 ms |
| Synthetic render rate | 157.9 FPS |
| Live GL render / pose rate | 144.0 / 20.3 FPS |
| Live GL inference p50 / p95 | 22.1 / 34.8 ms |
| Fit torso overlap | 89.3% |
| Fit spill outside silhouette | 19.0% |
| Shoulder alignment error | 48.3 px |
| Frame jitter mean / p95 | 1.70 / 5.53 px |
| Fit dropouts / facing flips | 0 / 0 |

## Compatibility and performance

- The Python + OpenGL pipeline remains `FrameSource -> PoseTracker -> BodyModel -> GarmentRig -> Renderer -> Display`.
- The custom 2D-to-3D garment generation and cached wardrobe data are not rewritten.
- Shape scaling is a single uniform update per garment draw; it does not change mesh topology or texture memory.
- The lighting mask sample is reduced to a 16-pixel stride and a tiny resized mask before computing ambient color.
- No Raspberry Pi 5 hardware was available, so aarch64 performance, camera drivers, and MediaPipe packaging remain unverified. The new operations are bounded, but Pi validation is still required before deployment.

## Remaining limitations and known failures

- No new labelled action recording was captured because the recording requires a person to perform the actions in front of the camera. The Stage 0 recording is still valid for replay, but its action segments are unlabelled.
- Fit metrics vary with camera framing, clothing, calibration, and motion. The latest fit result is not a controlled before/after experiment against the Stage 0 capture.
- Single-camera monocular depth remains approximate during full side turns; the tracker can reach roughly 75–80 degrees in the available recording rather than a guaranteed geometric 90-degree profile.
- The existing MediaPipe runtime emits a non-fatal `NORM_RECT` warning; it did not prevent tests or the live GL smoke test from completing.
- Visual realism is improved by attachment, fitting, occlusion, and lighting consistency, but it is not a physically simulated cloth solver.

## Suggested next step

Run the labelled recording command below with a human operator, then review the resulting segment metrics before Raspberry Pi deployment:

```text
python scripts/record_session.py --profile laptop --name phase7_labelled --seconds 35 --actions "standing:5,arms-both:5,walking:5,turn-left:5,turn-right:5,lean-forward:5,lean-backward:5" --no-preview
```

## Universal standalone fitting update — 2026-12-06

The scope is now explicitly standalone. The application supports `--standalone`, which
does not construct a Supabase repository or start a remote synchronization thread. The
existing Phase 6 code remains available outside this mode, but no mobile or backend
integration was added.

### Implemented

- Added persistent `GarmentMetadata` to the mesh cache, including category, semantic source,
  calibration status, region list, source geometry counts, and source bounds.
- Bumped the mesh cache schema so old entries regenerate instead of silently lacking metadata.
- Added `BodyMeasurements` and confidence-weighted estimates for shoulder, chest, waist, hip,
  arm, thigh, calf, and leg measurements.
- Added independent temporal smoothing for those measurements.
- Added `fit_category` labels so dresses, skirts, shirts, hoodies, coats, jackets, trousers,
  shorts, and tops are distinguishable even when they temporarily use an existing procedural
  mesh fallback.
- Enabled soft person-mask clipping by default; `[K]` remains available for OFF/ON comparison.
- Removed the permanent translucent alpha factor from the garment fragment shader. Tracking
  fade and mask clipping now control opacity; opaque garment materials render opaque.
- Added `scripts/evaluate_garments.py` for per-GLB structural OpenGL evaluation across front,
  ±45°, ±80°, rear, and 0.70/1.50/2.00 m synthetic cases.

### Per-garment structural render results

Command: `python scripts/evaluate_garments.py`  
Each row represents 18 OpenGL renders. These are structural render results, not human webcam
fit scores.

| Garment | Category | V/T | Semantic status | Render cases | Min/max changed pixels | Result |
|---|---|---:|---|---:|---:|---|
| `tshirt.glb` | tshirt | 11,096 / 22,378 | calibrated, mesh names | 18 | 25,499 / 232,006 | PASS |
| `longsleeve.glb` | longsleeve | 16,017 / 30,908 | fallback-review | 18 | 34,614 / 280,953 | PASS |
| `adidas_jacket.glb` | jacket | 13,467 / 23,696 | fallback-review | 18 | 45,228 / 488,580 | PASS |
| `female_sweatshirt_for_metahuman.glb` | longsleeve | 8,767 / 15,960 | fallback-review | 18 | 27,114 / 392,123 | PASS |
| `ride_holidays_19_tshirt_cap_round_cr.glb` | tshirt | 11,003 / 27,251 | fallback-review | 18 | 31,567 / 325,769 | PASS |

`PASS` here means that the asset loaded, stayed within the vertex budget, rendered finite
pixels across all cases, and did not disappear. It does not mean natural human fit is proven.

### Remaining unsupported semantic cases

- The four generic GLBs require calibration review because their mesh nodes do not expose
  reliable sleeve/body semantic names.
- Cached dresses currently retain a `tshirt` mesh fallback and need a dedicated dress region
  profile before they can be called fully supported.
- Cached skirts currently retain a `pants` mesh fallback and need skirt/hem metadata.
- No real person was visible during the latest standalone webcam smoke test, so human fit,
  arm occlusion, movement stability, and camera-distance alignment remain unverified for this
  update.
