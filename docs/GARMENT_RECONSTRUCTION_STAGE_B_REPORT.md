# Garment reconstruction - Stage B report (T-shirts only)

Branch `phase-7b-garment-reconstruction`, 2026-12-08. Status: implemented, tested on a synthetic photo
pair and in the live AR app. **Not yet tested on real photos of a real T-shirt** (none provided yet).

## How to use (one command)

1. Lay the T-shirt flat on a plain floor/bed sheet that contrasts with it. Photograph the front from
   straight above, turn it over, and photograph the back. The whole garment must be in each photo.
2. Save them as `front.jpg` and `back.jpg` in a folder, e.g. `data/test_inputs/tshirt_001/` (gitignored).
3. Run (optionally with a tape-measured flat chest width, armpit to armpit):

```
python -m tryon.reconstruct data/test_inputs/tshirt_001 --chest-width-cm 52 --try-on
```

This builds `data/wardrobe/<item_id>/` and opens the live AR mirror wearing the T-shirt.
Without `--try-on`, view it later with `python -m tryon.app --halo-garment data/wardrobe/<item_id>`.
Scale priority: `--chest-width-cm` > `--length-cm` > `--size` (S/M/L... average, marked as an estimate).

## Pipeline

front/back photo -> validation (size, blur, exposure) -> segmentation (border-colour model + GrabCut)
-> upright check -> back photo mirrored and registered to the front (ECC affine)
-> landmarks (neck points, front neck depth, shoulders, armpits, sleeve hems, hem)
-> panel mesh (resampled outline + lattice, Delaunay, 1.2 cm spacing, seam/hem/neck/cuff labels)
-> 3D wrap (front/back halves of an eased ellipse around the bind body, sleeves as tubes around the
bind arms, seams zipped) -> inner shell 1.5 mm inside + rims at openings
-> texture atlas (front | back | plain inner colour, 1024 px wide) -> analytic 2-bone weights
-> validation -> `garment.glb` + cloth sidecar + metadata + preview rendered by the AR engine.

Modules: `src/tryon/reconstruct/` (`images, landmarks, panels, tshirt, geometry, texture, cloth,
gltf_io, validate, pipeline, preview, __main__`) and the separate runtime loader
`src/tryon/garments/halo_loader.py` (D-022). The existing generic GLB loader is unchanged.
Dependencies: only OpenCV, NumPy, Pillow (already installed). No network, no Blender.

## Outputs (`data/wardrobe/<item_id>/`, gitignored)

| File | Content |
|---|---|
| `garment.glb` | skinned glTF: 11 runtime joints by name, JOINTS_0/WEIGHTS_0 (2 influences), `_HALO_PANEL`, embedded atlas PNG, double-sided material; opens in Blender |
| `metadata.json` | status, measurements (cm, with source), landmarks, scale source, photo checks, validation report, list of inferred (not observed) properties, timings |
| `garment.cloth.json/.npz` | XPBD-ready data: welded particles, masses, stretch edges with flat rest lengths, bend pairs, attachments; `knit_cotton` preset marked as an estimate |
| `texture_front.png`, `texture_back.png` | the photo crops (RGBA, alpha = garment mask) |
| `preview.png` | engine render: front, 40 deg, side, back |
| `input/` | copies of the two photos (originals are never modified) |

## Results on the synthetic pair (truth known)

| Measurement | Truth | Reconstructed |
|---|---|---|
| Body length (HPS to hem) | 72 cm | 71.5 cm |
| Front neck drop | 9 cm | 9.4 cm |
| Neck width (HPS distance) | 18 cm | 17.4 cm |
| Chest flat | 52 cm (given as scale) | 52.0 cm |
| Back/front outline IoU after alignment | - | 0.996 |

Validation metrics: seam gap 0 mm (153 pairs), 98.9 % of torso triangles face outward, 0 % of torso
vertices inside the body proxy, chest ease 2.4 cm, weights sum to 1, bones used = pelvis, spine,
both upper arms (forearms unused: short sleeves end above the elbow).

## Performance (HP ZBook G6 laptop, measured)

Build (one-off, not in the live loop): total 2.1 s - segmentation 0.79 s, landmarks 0.26 s,
texture 0.26 s, export 0.21 s, preview 0.33 s, panels 0.13 s, geometry 22 ms.

Runtime: load 18 ms (same profile) / 37 ms (refit to another body profile); 13,034 vertices,
25,520 triangles, 1024x491 texture. Offscreen frame cost 4.19 ms p50 / 4.92 ms p95 with the garment
vs 2.68 ms without (`scripts/evaluate_halo_garment.py`). Live app on the Stage 0 recording:
render 124.9 FPS, pose 30.2 FPS, inference p50 21.4 ms / p95 28.4 ms. Raspberry Pi 5: not measured.

## AR validation done

- `python -m tryon.app --halo-garment ...` on the Stage 0 webcam recording: the GLB is loaded through
  the HALO loader and rendered in the live OpenGL window, following the tracked pose
  (screenshots in the item folder `ar_screens/`, gitignored because they show the user).
  Limitation: that recording is a seated close-up with most of the torso out of frame, so tracking is
  poor in several frames; it proves the integration, not the fit quality.
- Controlled engine poses (A-pose, arms down, arms raised 60 deg, bent elbow, turns 45/-80/180):
  `eval_poses.png`. Sleeves follow the arms, back texture appears on the back, arm occluders cut the
  garment behind the arm exactly as in the mirror.
- **Still needed: a standing live webcam session with the user wearing the result.**

## What is inferred, not recovered from the photos

Torso/sleeve depth (ellipse template + body profile), fabric thickness (1.5 mm), inner colour,
side-seam position (outline edge), cloth material values. The metadata lists these explicitly.

## Known inaccuracies / open issues

1. Only tested on synthetic photos. Real photos will bring wrinkles, shadows, low contrast and
   non-flat sleeves; segmentation fails when garment and background colours are similar (warning
   only for noisy backgrounds).
2. The side view has a ridge at the shoulder (front and back meet at z = 0 at the shoulder seam);
   no shoulder rounding yet.
3. Fabric near the shoulders is stretched up to ~18 % (D-023); fine prints right at the collar may
   look slightly elongated.
4. Armpit landmark ~0.7 cm low on the synthetic pair; sleeve weights use a fixed elbow blend, so
   long sleeves are out of scope (T-shirts only).
5. Text on the garment reads correctly on screen (same chirality as all existing textures), which is
   not what a physical mirror shows. Project-wide convention, not changed here.
6. Wrinkles/drape are not simulated (the cloth sidecar is data only); the renderer's existing
   proxy cloth cage and live body-shape scaling also apply to this garment.
7. 13k vertices is near the 20k budget; for the Pi the panel spacing (1.2 cm) can be raised.
8. The synthetic pair's size presets (S-XXL chest widths) are rough averages; real measurement
   is recommended.
9. Mass estimate 0.126 kg (typical T-shirt 0.15-0.2 kg): the areal density is a guess.
