# HALO universal garment fitting audit

Date: 2026-12-06  
Scope: read-only audit before universal fitting implementation.

## Current selection and wardrobe flow

- `app.py::_load_outfit` partitions cached `WardrobeItem` records into `top`, `bottom`, and `outer` slots using `resolve_garment_mapping`.
- The application starts with `use_wardrobe = False`, so `T` emits `next_top` and cycles discovered files in `assets/garments/`; it does not cycle all Supabase wardrobe items.
- `1` emits `next_top_item` and enables cached wardrobe selection. `2` selects bottom items. `3` selects outer items. `G` cycles procedural outfit presets.
- In wardrobe mode, every outer category currently maps to procedural `jacket`; every long-sleeved shirt/hoodie maps to `longsleeve`; dresses map to `tshirt`; trousers and skirts map to `pants`.
- The current cache contains 13 items: 4 long-sleeved shirt/blouse records, 4 short-sleeved shirt records, 2 dresses, 1 shorts record, 1 bomber jacket, and 1 trousers record.

## Registered/cache wardrobe inventory

| Cached records | Source category | Current mapping | Compatibility issue |
|---:|---|---|---|
| 4 | `long_sleeved_shirt` | top / `longsleeve` | Shirt and blouse silhouettes are not distinguished |
| 4 | `short_sleeved_shirt` | top / `tshirt` | Acceptable category fallback, but no sleeve/hem metadata |
| 2 | `long_sleeved_dress` | top / `tshirt` | Incorrect slot and no dress body/skirt region |
| 1 | `shorts` | bottom / `shorts` | Uses generic procedural shorts |
| 1 | `long_sleeved_outwear` | outer / `jacket` | Uses generic procedural jacket; no asset-specific fitting metadata |
| 1 | `trousers` | bottom / `pants` | Uses generic procedural trousers |

## GLB geometry audit

Measurements were obtained by parsing each GLB and then running the existing loader against the default body profile. Bounds are fitted mesh bounds in meters.

| GLB | Inferred type | Raw V/T | Fitted V/T | Fitted bounds (x, y, z) | Semantic parts | Material findings |
|---|---|---:|---:|---|---|---|
| `adidas_jacket.glb` | jacket | 3,879 / 5,924 | 13,467 / 23,696 | `[-0.635,-0.120,-0.177]` to `[0.634,0.627,0.197]` | 3 `generic` | 1 material, `doubleSided=true`, no explicit alpha mode/factor |
| `female_sweatshirt_for_metahuman.glb` | longsleeve | 2,392 / 3,990 | 8,767 / 15,960 | `[-0.540,-0.100,-0.147]` to `[0.541,0.600,0.138]` | 1 `generic` | 1 double-sided material |
| `longsleeve.glb` | longsleeve | 4,147 / 7,727 | 16,017 / 30,908 | `[-0.615,-0.100,-0.161]` to `[0.616,0.596,0.178]` | 1 `generic` | 1 double-sided material |
| `ride_holidays_19_tshirt_cap_round_cr.glb` | tshirt | 138,910 / 260,115 | 11,003 / 27,251 | `[-0.361,-0.100,-0.144]` to `[0.360,0.582,0.145]` | 5 `generic` | 4 double-sided materials; decimated to budget |
| `tshirt.glb` | tshirt | 75,955 / 145,762 | 11,096 / 22,378 | `[-0.302,-0.080,-0.171]` to `[0.300,0.598,0.175]` | collar, body front/back, left/right sleeve | 2 materials; semantic names available |

## Current architecture findings

### Body measurements

`BodyModel` currently exposes calibrated shoulder width, hip width, torso length, arm lengths, and depth through `BodyProfile`. The new `BodyShape` estimates chest/waist/hip width corrections, but there is no reusable stabilized measurement object for upper-arm, forearm, thigh, calf, garment length, or category-specific ease.

### Fitting and skinning

Procedural garments use category-specific generator branches, but the GLB path uses `_infer_role`, `_fit_parts_to_profile`, `_align_long_sleeves_to_arms`, and `_auto_skin_continuous`. Generic GLBs therefore receive heuristic region detection and continuous position-based weights. This is safe as a fallback but cannot guarantee correct sleeves, cuffs, waistbands, or skirts.

### Rendering and occlusion

The render order is video, depth-only body occluders, then garments. Segmentation clipping exists but `config/default.yaml` disables it by default because loose garments can wobble at mask boundaries. Garments use alpha blending; the fragment shader currently emits an alpha derived from tracking confidence and mask coverage. GLB material alpha state is not preserved as metadata in the loaded mesh.

### Caching

GLB meshes and embedded textures are cached by the existing garment cache key. The cache does not currently persist semantic-region metadata, calibration provenance, material alpha policy, or a compatibility verdict.

## Universal implementation plan

### Stage 1 — complete audit and calibration report

Create a machine-readable audit record and a human-readable report for every GLB and wardrobe mapping. Files: `scripts/audit_garments.py`, `docs/UNIVERSAL_FITTING_AUDIT_*.md`, tests for deterministic geometry/material extraction. No runtime behavior change.

### Stage 2 — metadata and semantic regions

Add a reusable `GarmentMetadata`/`GarmentRegion` model and sidecar metadata generated during GLB preprocessing. Region detection will use explicit mesh names first, geometry heuristics second, and an incompatibility status when confidence is insufficient. Support upper, lower, and dress regions without requiring every GLB to contain every region.

### Stage 3 — stabilized body measurements and adaptive fitting

Extend `BodyProfile`/`BodyModel` with confidence-weighted chest, waist, hip, arm, leg, and segment-width measurements. Smooth measurements independently from pose joints and clamp rates of change. Replace global width correction with region-local scale/deformation parameters and category-specific ease.

### Stage 4 — category-aware deformation

Use semantic regions to generate shoulder, sleeve, cuff, waist, hip, knee, calf, and hem anchors. Preserve the existing procedural generator and OpenGL skinning interface. Use region-aware weights where available; use the current heuristic weights only as a documented fallback for generic meshes.

### Stage 5 — universal occlusion and materials

Preserve arm/hand depth proxies for all categories, compare segmentation ON/OFF, and apply mask clipping only where the garment region intersects the person silhouette. Preserve GLB texture pixels while explicitly handling alpha mode, alpha factor, double-sided rendering, depth writes, and blend policy.

### Stage 6 — per-garment evaluation

Add an automated matrix for every registered garment across front, ±45°, side, raised arms, lowered arms, motion, and camera distances. Generate per-garment metrics rather than a wardrobe-wide average. Unsupported meshes must produce a calibration report, not a false pass.

### Stage 7 — Pi validation and optimization

Measure memory, render time, pose time, cache size, and soak behavior on Raspberry Pi 5. Keep preprocessing off the live loop and retain bounded vertex/texture budgets.

## Required implementation files

Likely production changes are limited to `src/tryon/body.py`, `src/tryon/garments/mesh.py`, `src/tryon/garments/glb_loader.py`, `src/tryon/garments/generator.py`, `src/tryon/garments/registry.py`, `src/tryon/garments/skeleton.py`, `src/tryon/render/garment_pass.py`, `src/tryon/render/renderer.py`, shaders, and configuration. The T-key and Supabase repository interfaces should remain stable.

## Known unsupported behavior

- Dresses are currently treated as t-shirts.
- Skirts are currently treated as pants.
- Coats, hoodies, shirts, and tops share fallback categories rather than distinct fitting profiles.
- Generic GLBs without semantic names cannot yet be guaranteed to have correct sleeve/cuff/hem anchors.
- No per-garment dynamic visual evaluation has been run yet.
