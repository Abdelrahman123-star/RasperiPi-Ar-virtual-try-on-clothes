# 07 — Garment pipeline (no Blender required)

## Idea
Generate garments procedurally as swept surfaces around the tracked skeleton, then skin them to the skeleton with analytic weights. This avoids hand-modeling 3D clothes (the developer has no 3D experience) and gives true 3D shape, so side views work.

## Garment parts as tubes
Build rings (cross-sections) along bones and connect them into a triangle mesh:
- Torso tube: rings from hip level to shoulder level. Each ring is an ellipse (half-width a, half-depth b) from the body measurements plus `ease`. Profile curve: hips -> waist -> chest -> shoulders.
- Sleeve tubes: rings along shoulder->elbow->wrist; sleeve length is a fraction (0 = sleeveless, 0.4 = short, 1.0 = full).
- Leg tubes: rings along hip->knee->ankle; `leg_width` profile (slim/regular/wide); hem length fraction.
- Skirt/dress: cone/flare from waist to hem with a few rings.
- Neckline: open the top ring (round/V controlled by a parameter); cuffs and hems are open boundaries.
Target <= 20k vertices per garment (usually 3-8k is enough).

## Skinning
Linear blend skinning with at most 2 bones per vertex, weights computed from the ring's position between two bones (smooth blend near joints). Pass bone matrices to the vertex shader as a uniform array (<= 24 bones). Bones: pelvis, spine, neck, L/R upper arm, L/R forearm, L/R thigh, L/R shin.

## Fit
Scale rings from the calibrated body profile (docs/06). Per-layer `ease` (meters): underlayer ~0.01, top ~0.02-0.04, outer ~0.05-0.08. Layers must not intersect visibly: outer ease > inner ease.

## Categories -> generator types
The phone app's recognizer returns categories. Keep a registry in `src/tryon/garments/registry.py` mapping them to generator configs in `config/garments/*.yaml`:

| Recognized category (examples) | Generator type |
|---|---|
| t-shirt, tee, top | `tshirt` |
| long sleeve, sweater, shirt | `longsleeve` |
| hoodie, sweatshirt | `hoodie` (longsleeve + hood-shaped collar, higher ease) |
| jacket, coat, blazer | `jacket` (adds front opening, high ease) |
| pants, jeans, trousers | `pants` |
| shorts | `shorts` |
| skirt | `skirt` |
| dress | `dress` |
The real list comes from the phone app. Write it into docs/SCHEMA_NOTES.md in Phase 6; unknown categories fall back to a safe default and log a warning.

## Textures from the wardrobe
Input from the phone app: photo, dominant color, pattern label, category.
1. Prefer a background-removed cutout (ask the phone pipeline to store it; else remove the background ahead of time on laptop/cloud, never on the Pi at runtime).
2. Solid colors: tint with the dominant color; add subtle fabric noise (small tiling normal/albedo variation).
3. Patterns (stripes, checks, floral, etc.): crop a clean swatch from the cutout center, make it tileable (mirror-blend edges), apply with a scale derived from the garment's real-world size.
4. Prints/logos: place on the FRONT panel only (decal). The back is plain/tiled. State this limitation.
5. Texture size <= 1024x1024, generate once, cache under `data/cache/textures/`.

## UVs
Cylindrical mapping around each tube (u = angle, v = distance along the bone) with a front/back split at the side seams so a front decal and a back panel can be assigned separately.

## Optional upgrade (later, only if time remains)
Import rigged `.glb` garments that follow the bone names above. Record licenses in assets/LICENSES.md.

## Tests required
Vertex budget, no NaN/inf, skin weights sum to 1, size scales with measurements, front/back UV split correct, deterministic output for the same parameters.
