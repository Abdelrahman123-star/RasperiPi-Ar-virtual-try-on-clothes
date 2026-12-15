# Automatic garment reconstruction from front + back photos — Stage A (architecture and research)

Status: **proposal, waiting for approval.** No production code was changed in Stage A.
Date: 2026-12-08. Machine: Windows 11 laptop, Python 3.12.5, project venv untouched.

## 1. Summary and recommendation

**Goal:** turn two flat-lay photos of a garment (front, back) into a skinned 3D garment that the
existing HALO OpenGL engine loads, fits and animates, with no Blender and no manual work per item.

**Recommendation: build our own local, deterministic "flat-lay-as-pattern" reconstructor.**

- **Core idea:** a garment laid flat is two stacked, already-cut layers. The front photo is the front
  panel and the back photo is the back panel. At every height, the flat width is half the real
  circumference — the same measurement tailors use.
- **How the 3D garment is built:** cut the two silhouettes into a mesh, then wrap them around the
  existing 11-bone bind skeleton with a category template, which also supplies the regions, side seams,
  thickness and bone weights. Then join (zip) the front and back panels along the shared outline.
- **Textures:** each photo becomes its panel's texture with **no generative model**, so logos, prints
  and seams are preserved exactly, not reinvented.

**None of the three candidate projects can be used directly** (section 4):

- **Clothware:** no license and a 2020-era Linux/CUDA stack.
- **AutoGarmentCode:** sends images to an external LLM API and needs SMPL tools.
- **GarmentCode:** MIT and it runs here, but it needs `numpy<2` and its draping simulator is a
  CUDA-only fork built from source.

We take their *ideas* (category landmarks + warping the photo into a template from Clothware;
parametric, region-labelled panels with stitch definitions from GarmentCode) and implement them with
the libraries we already have (`numpy`, `opencv-contrib-python`, `Pillow`).
**Stage B needs no new dependencies.**

## 2. Requirements accepted as given

**The user flow:**

- **Input:** front + back photos, garment laid flat on a plain background, fully visible.
- **Optional input:** category, size label, one reference measurement (e.g. chest width or an A4 sheet in the frame).
- **What the user never does:** open Blender, model, paint weights, or set up the cloth.
- **Generate once:** each item is generated once and cached; it is regenerated only when its photos change or on request.

**Where the garment must work:**

- **Live AR:** the existing engine.
- **Future animated avatar:** the GLB carries a standard glTF skin with the HALO bone names.

**Constraints:**

- **Privacy:** fully local; photos never leave the machine; no external AI APIs.
- **Honesty:** hidden geometry, thickness and fabric physics are **inferred from the category**, never
  claimed as measured. Every output carries confidence values.

## 3. Audit of what already exists (facts from the code)

| Piece | What it does today | Reuse |
|---|---|---|
| `garments/generator.py` | Procedural T-shirt / pants built from elliptical rings swept along the bind skeleton. Analytic 2-bone weights set per ring (pelvis→spine on the torso; spine→upper arm→forearm on sleeves; pelvis→thigh→shin on legs). Cylindrical UVs with front u ≤ 0.5 / back u ≥ 0.5 | **High.** The weighting pattern and ring parametrisation are exactly what the templates need |
| `garments/skeleton.py` | 11 bones, A-pose bind with a per-garment arm angle, `M = C·B⁻¹` per frame | Used unchanged |
| `garments/glb_loader.py` | Reads positions/normals/UVs only; refits every GLB as a **top**; auto-skins with 6 bones; ignores glTF skins (see `docs/BLENDER_GARMENT_GUIDE.md` §9) | **Not suitable** for generated garments: it would throw away our exact weights and cannot do pants |
| `garments/mesh.py` | `GarmentMesh` (2 bone ids + 2 weights per vertex, AO, metadata), `.npz` cache keyed by spec + `BodyProfile` | Reuse as the runtime target format and cache |
| `garments/textures.py` | Pattern textures, `extract_foreground_mask()` for white-background cutouts, 1024 px texture limit | Reuse the mask code and limits |
| `garments/cloth_sim.py` | 96-particle Verlet **proxy cage** (12×8) displacing the torso; no per-vertex cloth | The sidecar (§10) is designed for a future XPBD solver; the cage keeps working meanwhile |
| `render/garment_pass.py` + `garment.vert` | 2-bone dual-quaternion skinning, per-garment rig, body-shape width scaling, layers | Used unchanged |
| `wardrobe/` | Supabase sync of **front-only** cutouts (`crop_base64`) + DeepFashion2 category + Fashion-CLIP subtype/pattern | Category names reused; front/back capture is new (no RN integration yet, as requested) |

## 4. Candidate projects (cloned to `..\HALO-AR-References\`, not modified)

**URL note:** `https://github.com/korostele/garmentcode` does not exist ("Repository not found"). I inspected the
official repository `https://github.com/maria-korosteleva/GarmentCode` (commit `d449629`, 2025-06-29) instead.
`HaiLin545/AutoGarmentCode` (commit `0d4b27c`, 2026-03-23) is a fork of it that adds a `work/` folder.

### 4.1 Comparison

| | Clothware (`cameronking4`, commit `c5579d1`, 2022) | AutoGarmentCode (`work/` extension) | GarmentCode / pygarment 2.0.2 |
|---|---|---|---|
| **Input** | Front (+ optional back) flat-lay photo + garment type given by hand | One photo of a garment (worn) | Body measurements YAML + design-parameter YAML (no images) |
| **Output** | A fixed template OBJ + one texture made by warping the photo | Sewing pattern + optional simulated mesh | Sewing pattern (JSON/SVG/PNG); 3D "box mesh"; draped mesh only with the simulator |
| **Categories** | `shirt`, `pants` only | Whatever GarmentCode supports | Tops, sleeves, collars, pants, skirts (circle, paneled, levels, godets), dresses, jumpsuits, via `MetaGarment` |
| **Geometry quality** | Fixed template: every shirt has the same shape | GarmentCode's (good after simulation) | Correct tailoring topology and seams. Without simulation it is a stitched "box": front and back panels ~50 cm apart (rendered in Stage A) |
| **Textures** | **Yes**: DeepFashion2 landmarks → thin-plate-spline warp into the template UV; front + back merged | No photo texture (the parameters come from an LLM) | UVs per panel; no photo texture |
| **Body sizing** | None (template scale) | SMPL estimate → GarmentMeasurements (C++) | **Yes**: patterns are made-to-measure from body YAML |
| **Runtime compatibility** | OBJ, no skin | No skin | No skin; units cm, Y-up, body standing (y ≈ 91–141 cm for a tee) |
| **Dependencies** | Python 3.7.9, Ubuntu 20.04, CUDA, PyTorch 1.10.1, mmcv 0.2.13, bundled old mmdetection (KGDet), open3d 0.16; checkpoints + template meshes on Google Drive | GarmentCode + `openai` + ROMP/HybrIK (SMPL) + GarmentMeasurements build + hard-coded Linux paths | `numpy<2`, scipy, svgwrite, svgpathtools, CairoSVG, nicegui, trimesh, libigl, pyrender, **cgal**; draping needs a **custom NVIDIA Warp fork built from source** |
| **License** | **No license at the repo root** → all rights reserved for the IT-JIM code. `kgdet/` MIT (Microsoft), `kgdet/mmdetection/` Apache-2.0; checkpoints and meshes: unknown | MIT (same file as GarmentCode). SMPL models have their own non-commercial license | **MIT** (© 2024 Maria Korosteleva) |
| **Privacy** | Local | **Sends images to an OpenAI-compatible API (`work/agent.py`)**: violates our rule | Local |
| **Measured here** | Not run: needs Linux/CUDA/PyTorch 1.10; not worth porting | Not run: external API + SMPL stack | `pip install pygarment` in a **separate scratch venv** on Python 3.12 / Windows: OK (installed numpy 1.26.4). T-shirt pattern: 8 panels, 16 stitches, import 0.9 s, pattern 1.3 s. Box mesh at 1 cm: 7,175 vertices / 14,086 faces in 0.56–2.0 s. At 2 cm it crashed with a bug in pygarment's own warning code (`'Edge' object has no attribute 'name'`). Simulator not built |
| **Integration effort** | High (rewrite) and legally blocked for copying | Not acceptable (privacy) | Medium–high: separate process (numpy conflict), units/axes conversion, and still no drape without CUDA Warp; not on the Pi |

### 4.2 What we take from each (ideas only, no code copied)

- **Clothware:** use category landmarks to map the photo into the template's UV space, then merge front and back.
  We re-implement the warp with OpenCV's `ThinPlateSplineShapeTransformer` (present in our `opencv-contrib-python 5.1`).
- **GarmentCode:**
  - A garment is a set of **named panels + stitches + edge labels**.
  - Patterns are parametrised by body measurements.
  - Ease is defined per category.

  We use the same vocabulary (panel and seam names) in our metadata, so a GarmentCode backend could
  be added later as an optional *offline* tool for dresses and coats, in its own venv/process.
  It would be MIT, credited in `assets/LICENSES.md`.
- **AutoGarmentCode:** nothing usable. Its key step (an LLM picks the design parameters) is replaced by deterministic measurement of the silhouette.

### 4.3 Other approaches considered (not cloned or tested in Stage A)

- **Generative image-to-3D models** (single-image mesh generators): rejected as the main path. They invent
  hidden detail and logos, need a large GPU model, and give no garment regions or skeleton.
- **Learned "image → sewing pattern" models:** possible future research path. They need PyTorch (not in
  our stack) and training data; not evaluated here.
- **A local background-removal model** (e.g. a U²-Net-style model run through onnxruntime): only if plain-background
  segmentation fails in Stage B. It would need your dependency approval and an aarch64 wheel check first.

## 5. Proposed pipeline

```
data/wardrobe_inputs/<item>/front.jpg, back.jpg, item.yaml (optional hints)   <- never modified
        │
 1 validate      size, blur (Laplacian variance), exposure, garment fully inside frame, plain background
 2 segment       border-colour background model + GrabCut refinement -> clean mask, holes kept (neck)
 3 classify      user hint if given; else silhouette features (sleeve length ratio, leg split,
                 aspect, hood bump) -> category + confidence
 4 orient        is the photo upright? (top = narrow neck opening); is the back image the
                 back? (neckline depth: front neck is lower)
 5 align         mirror the back photo (laid face-down, left and right swap), register its mask to the
                 front mask (similarity transform + small TPS) -> pixel correspondence
 6 landmarks     category landmark set from contour geometry (see 5.1)
 7 measure       pixel->meter scale from reference measurement / A4 sheet / size label / default size;
                 widths and lengths per region with confidence
 8 texture       crop and clean (inpaint small background spill, white balance per pair), keep
                 1024 px max, save texture_front.png / texture_back.png
 9 geometry      category template: triangulate each silhouette, wrap front/back onto the bind
                 body (5.3), zip side seams, add thickness at openings, regions per vertex
10 weights       analytic 2-bone weights from the template parameters (5.4)
11 cloth data    particles, masses, stretch/bend constraints, attachments, material preset
12 validate      all checks in §11; invalid -> NOT registered, reasons in metadata.json
13 export        garment.glb (+ HALO skin), garment.cloth.json, metadata.json, preview.png
```

### 5.1 Landmarks for T-shirts (Stage B)

**Landmarks** (all found from the contour, on a plain background):

- Neck: left/right neck points, front neck centre, back neck centre (from the back photo).
- Shoulders: left/right shoulder points.
- Sleeves: left/right sleeve outer and inner hem corners.
- Underarm: left/right armpit (the deepest concave point between sleeve and body).
- Hem: left/right hem corners.

**Method:** convexity defects give the armpits and the neck notch. Extreme points along the contour give
the hem corners and sleeve tips.

**Confidence:** each landmark gets one, from contour curvature strength and left/right symmetry.

**Fallback:** if a landmark is weak, use the category template proportion and lower the confidence.
This is deterministic and fast. A learned DeepFashion2-style landmark model would need PyTorch, so it
is kept as a later option only if measurements show the geometric method failing.

### 5.2 Scale (real-world size)

**Sources, in order of trust:**

1. A user-entered measurement (e.g. "chest width flat = 52 cm").
2. An A4 sheet or credit card detected in the photo.
3. A size label (S/M/L/XL → a standard size table stored in config).
4. Default size M.

Every measurement in `metadata.json` records which source it came from and its confidence.
**Without a reference, the absolute size is a guess, and the report says so.**

### 5.3 Geometry: "flat-lay as pattern" wrapping

1. **Panel meshes:** triangulate each silhouette in image space: a ~1 cm grid inside the mask plus resampled
   boundary points, so each panel is an evenly spaced triangle mesh. Each vertex keeps its pixel coordinate,
   which becomes its UV into that panel's own texture.
2. **Region labels:** the landmarks split every vertex into `torso_front/back`, `sleeve_l/r_front/back`,
   `neckline`, `hem`, `cuff_l/r` and `side_seam`, with smooth blend weights across the armhole line.
3. **Wrap the torso:** at height y, the flat width w(y) is half the circumference. Place the front panel
   on the front half of an ellipse with perimeter 2·w(y), and the back panel on the back half.
   - The ellipse's depth-to-width ratio comes from the category template, scaled from the body's torso depth.
   - The horizontal image coordinate maps to arc length, so the print is not stretched.
4. **Wrap the sleeves:** do the same around each arm axis of the bind skeleton (A-pose angle from the
   category: 17.5° for tees). Across the armhole band, blend the torso wrap and the sleeve wrap.
5. **Seams:** front and back share the outline after alignment, so their boundary vertices are
   **zipped** at side seams, shoulders and sleeve underarm seams. Neck, hem and cuffs stay open.
6. **Thickness:** an inner shell offset 2–4 mm (by category) with rim strips at the openings, so edges
   look like fabric, not a paper sheet. Thickness is a template value, not a measurement.
7. **Fit to a body:** the garment is stored in *garment space* (metric 2D panels + measurements).
   - **When it runs:** the 3D wrap runs for a given `BodyProfile` and is cached per (item, profile), just as `.npz` garments are cached today.
   - **Ease:** garment circumference minus body circumference, clamped to a category minimum so the garment never goes inside the body. This gives a real "tight / regular / oversized" result instead of always shrinking to the body.
   - **Body measurements used:** shoulder width, chest/waist/hip ratios from the existing `BodyShape`, torso, arm and leg lengths.
   - **Limb widths:** upper-arm and forearm widths are not measured today; they come from category/body ratios and are marked as estimates.

**Why not use the existing runtime refit for generated garments:** it shrinks every GLB to the body
(`_fit_parts_to_profile`), handles tops only, and recomputes weights. Generated garments carry the
right size and weights already.

### 5.4 Bone weights (automatic, 2 per vertex)

Every vertex knows its template parameters (region, height on the torso, position along the sleeve or leg),
so weights are computed analytically, as the existing generator already does. No painting, no heat diffusion:

| Region | Bones (runtime index) | Blend rule |
|---|---|---|
| Torso | pelvis 0 → spine 1 | smoothstep by normalised height (same curve as the existing generator) |
| Neckline / collar | spine 1 (+ ≤ 15 % neck 2 for tall collars/hoods only) | |
| Sleeve | spine 1 → upper arm 3/5 across the armhole; upper arm → forearm 4/6 around the elbow | blend widths scale with the measured sleeve length |
| Pants waistband | pelvis 0 (+ ≤ 15 % spine 1) | |
| Pant legs | pelvis 0 → thigh 7/9 across the crotch/hip band; thigh → shin 8/10 around the knee | |

**Confidence-aware:** when a landmark has low confidence (e.g. the armpit), the blend band widens, so an
uncertain boundary gives a smoother, safer transition instead of a sharp wrong one. Checks:
ids in 0–10, weights sum to 1, at most 2 influences, left sleeve never uses right-arm bones (tested).

### 5.5 Getting generated garments into the runtime

1. **Proposed (Stage C/D, small additive production change):** add a loader for *HALO-generated* GLBs.
   - **How it recognises them:** a marker in the glTF `extras` and a skin whose joint names are the 11 HALO bones.
   - **What it reads:** `JOINTS_0`/`WEIGHTS_0`, remapped **by name** to runtime indices; the top 2 influences, renormalised.
   - **What it does not do:** refit or auto-skin.
   - **The existing loader stays unchanged** for third-party GLBs.
2. **Alternative:** load the cached `.npz` `GarmentMesh` directly and keep the GLB only for exchange.
   Simpler, but then "the GLB loads in the engine" would not really be tested, so I recommend option 1.

**Layers:** tees → layer 1, jackets/hoodies → layer 3, pants/shorts → layer 0, matching the existing registry.

## 6. Category templates

| Category | Regions (semantic ids) | Bind arm angle | Notes |
|---|---|---|---|
| T-shirt (Stage B) | torso_front, torso_back, neckline, shoulder_l/r, sleeve_l/r (front/back), cuff_l/r, side_seam_l/r, hem | 17.5° | first milestone |
| Long-sleeve shirt | as T-shirt + elbow band, longer sleeves | 30–45° | flat-lay sleeves are often folded: require them laid out, flag if not |
| Hoodie | as long-sleeve + hood (front photo shows the hood opening, back photo shows the hood back), kangaroo pocket (texture only), ribbed cuffs/hem | 30–45° | hood shape from template, size from the photo |
| Jacket | front_panel_l/r (split at the centre opening), back_panel, collar, shoulder_l/r, sleeve_l/r, cuff_l/r, side_seam_l/r, hem; thicker shell | 30–45° | layer 3, larger ease; zip/buttons are texture only |
| Pants | waistband, front_l/r, back_l/r, crotch, knee_l/r band, leg_hem_l/r | legs as bind skeleton | legs wrap around thigh/shin axes; crotch from the inseam-top landmark |
| Shorts | as pants, short legs | | |
| Skirt (planned) | waistband, front, back, hem | | cone/flare wrap around the pelvis; optional GarmentCode skirt patterns offline |
| Dress (planned) | bodice (tee/sling regions) + skirt regions | | |
| Coat (planned) | jacket regions, long body | | |

## 7. Output (per item)

```
data/wardrobe/<item_id>/            (gitignored: contains the user's photos)
    input/front.jpg, input/back.jpg   copies, originals never touched
    garment.glb          generated for the default body; HALO skin + extras marker
    garment.cloth.json   §10
    metadata.json        category + confidence, landmarks, measurements (+source, confidence),
                         regions, scale source, pipeline version, input SHA-256s, validation report
    texture_front.png, texture_back.png
    preview.png          front/back/side render through the real engine
```

**Cache key:** SHA-256 of both inputs + hints + pipeline version. Unchanged inputs mean no regeneration.
**Not registered:** an item that fails validation is not added to the wardrobe; its folder keeps `metadata.json` with the reasons.

**Proposed folder name:** `data/wardrobe/`, instead of the `wardrobe/` in the brief, so it sits under `data/`, which keeps
user photos out of Git (needs one `.gitignore` line).

## 8. Automated validation (blocks registration)

| Check | How |
|---|---|
| Empty or degenerate mesh | vertex/triangle counts, zero-area triangles, NaN/inf |
| Normals | unit length, outward on > 95 % of the torso (dot with the radial direction) |
| UVs | inside [0, 1], no flipped triangles in UV space, every vertex has a UV |
| Textures | both PNGs exist, ≤ 1024 px, not mostly background |
| Coordinate system | Y-up, front faces +Z (front texture centroid z > 0), meters (bounds within category limits) |
| Bone data | ids 0–10, ≤ 2 influences, sums = 1 ± 1e-3, left/right never swapped |
| Regions | every required region of the category present and non-empty |
| Proportions | e.g. sleeve length / body length and width / length within category ranges; mesh does not go inside the bind body (sampled distance ≥ 0) |
| Runtime load | the GLB loads through the engine's loader and renders a frame without GL errors |

## 9. Material presets

| Category default | Preset | Areal density (g/m²) | Stretch | Bend | Thickness |
|---|---|---|---|---|---|
| T-shirt, long-sleeve | knit cotton jersey | ~150–180 | soft | very soft | 1.5 mm |
| Hoodie | cotton fleece | ~280–330 | medium | soft | 3 mm |
| Jacket (denim) | denim | ~350–450 | stiff | medium | 2 mm |
| Jacket (synthetic) | woven polyester | ~120–200 | stiff | soft | 2–4 mm |
| Pants | denim / twill | ~250–400 | stiff | medium | 1.5 mm |

These are **typical ranges, stored as estimates** in the sidecar with `"source": "category_default"`.
They can be changed by the Fashion-CLIP fabric attribute or a user hint later. Exact values are tuned in Stage F, not claimed from the photos.

## 10. Cloth sidecar (`garment.cloth.json`, schema v1)

```json
{
  "schema": "halo.cloth/1",
  "units": "meters, kilograms, seconds",
  "rest_positions_ref": "glb:mesh0/POSITION",
  "particles": {"count": 0, "mass_kg": "per-vertex = area-share x areal density"},
  "regions": {"torso_front": [/* vertex ids */]},
  "stretch_constraints": [[0, 1, 0.012]],
  "bend_constraints": [[0, 1, 2, 3, 3.1416]],
  "attachments": [{"vertex": 0, "bone": "spine", "stiffness": 1.0}],
  "collision": {"thickness_m": 0.003, "friction": 0.3, "body_offset_m": 0.004},
  "material": {"preset": "knit_cotton", "stretch_compliance": 0.0, "bend_compliance": 0.0,
               "damping": 0.0, "source": "category_default", "confidence": 0.3},
  "measurements_ref": "metadata.json#/measurements",
  "proxy": {"vertex_ids": [], "note": "reduced particle set for the Pi"}
}
```

- **Stretch constraints:** one per mesh edge (rest length).
- **Bend constraints:** one per pair of adjacent triangles (dihedral rest angle).
- **Attachments:** shoulder/collar vertices for tops, waistband for pants.

Compatible with an XPBD solver (compliances, not stiffness gains). The existing 96-particle cage keeps
working; full per-vertex XPBD is a later stage and must be measured against the Pi budget.

## 11. Privacy and performance

- **Stays local:** photos never leave the machine; no network calls in the pipeline (enforced by a test that patches `socket`).
- **Off the live loop:** reconstruction runs only offline. It is never in the live AR loop (AGENTS.md rule 4).
- **Time target:** < 10 s per item on this laptop, measured in Stage B and reported per step. Model-free on purpose, so it can also run on the Pi 5 later.
- **Dependencies:** none new for Stages B–E. Anything new (e.g. a background-removal model) needs your approval
  plus proof of Windows and aarch64 wheels, as required by AGENTS.md.

## 12. Stage plan (each stage waits for "approved")

| Stage | Scope | Definition of Done |
|---|---|---|
| **B** | T-shirt only: steps 1–8 + geometry + textures + export + `preview.png`. Package `src/tryon/reconstruct/` + CLI `python -m tryon.reconstruct --input data/wardrobe_inputs/<item>` | ≥ 3 real T-shirt photo pairs (different colours/prints) reconstructed with no manual step; validation passes; per-step timings; tests with synthetic silhouettes (masks, landmarks, scale, UVs, zipped seams) |
| **C** | Weights + body fitting + GLB HALO skin + `garment.cloth.json` | weight/region tests; fit to 3 body profiles (default + 2 extremes) without body penetration; GLB passes `verify_reference_rig`-style skin checks |
| **D** | Loader for generated GLBs (§5.5) + load in the live AR engine | Webcam test: front, 90° turns, arms raised/bent, occlusion. Measured render/pose FPS vs baseline, screenshots. **Not "done" from mesh previews alone** |
| **E** | Long-sleeve, hoodie, jacket, pants, shorts templates | each category passes B–D checks |
| **F** | Validation set | photos with varied colours/patterns/sizes × body profiles; reconstruction metrics (silhouette IoU of reprojected garment vs photo mask, measurement error vs tape-measured values, texture seam error) and runtime performance |

## 13. Risks and honest limits

- **Folds and wrinkles in the flat-lay photo** become baked-in texture shading and slightly wrong widths.
  Mitigation: a photo guide plus a validation warning; not fully solvable from two images.
- **Sides and depth** are not visible. Depth/width ratios and side-panel shape come from templates and are marked as estimates.
- **Scale:** without a reference measurement, an A4 sheet or a size label, sizes are guesses (low confidence, stated in the metadata).
- **Back photo alignment:** fails if the garment is laid out differently in each photo (e.g. sleeves folded on one side only). Then the pipeline rejects the pair with a clear reason.
- **Fabric physics** are category guesses.
- **The mirror chirality note** in `docs/BLENDER_GARMENT_GUIDE.md` §2 applies: asymmetric prints appear on the screen side that matches the `l_*` bones.
- **No test photos exist in the repo yet.** Stage B needs real flat-lay photo pairs (section 14).

## 14. Decisions needed from you before Stage B

1. **Approve this architecture**, including the "flat-lay as pattern" approach and **not** adopting GarmentCode/Clothware code for now.
2. **Test photos:** please provide 3–5 T-shirt **front + back** flat-lay pairs on a plain background (ideally
   one with a print/logo, one striped, one plain), plus a tape-measured chest width and body length for at
   least one, for measuring accuracy.
3. **Phase fit:** should this work run as its own phase/branch (e.g. `phase-7b-garment-reconstruction`), with phase-7a Stages 2–7
   paused, or continue on `phase-7a-ar-realism`?
4. **Output folder:** `data/wardrobe/<item_id>/` (gitignored) instead of `wardrobe/<item_id>/`. OK?
