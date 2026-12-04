# Garments & assets
- Primary approach (no Blender needed): PROCEDURAL garment generator in Python (see docs/07). Garments are swept surfaces around the body skeleton with analytic skinning weights. Output cached as .npz or .glb.
- Optional later: import rigged `.glb` garments that follow the skeleton naming in docs/07. Only with documented licenses.
- Textures come from the wardrobe images: background-removed cutout -> color + pattern swatch -> tiled/tinted texture. Large printed logos are front-panel only. State this limitation; don't promise photo-exact textures.
- Layer order (inside -> outside): bottom/pants, top, dress, outer (jacket/coat). Use per-layer ease so outer layers are slightly bigger; resolve z-fighting with a small normal offset, not polygon offset hacks.
- Each garment type is a small config (YAML) of parameters (sleeve length, hem, leg width, ease, neckline). Adding a type must not require changing the renderer.
- Keep a `garment_type` registry mapping the recognition categories (from the phone app) to generator types; unknown categories fall back to a safe default and log a warning.
