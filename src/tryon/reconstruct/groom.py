"""Garment grooming: make a photographed garment look clean and well lit in AR.

Runs once at build time on the texture atlas (front | back | plain strip), OpenCV/NumPy only.

1. De-lighting. A flat-lay photo has the room light, floor shadows and crease shadows baked in;
   the live renderer adds its own lighting, so baked shading looks dirty and "printed on". The
   illumination is estimated from the plain fabric only (prints and logos excluded) with a
   normalized (mask-weighted) blur at two scales: large = light gradient over the garment,
   small = crease shadows. Every pixel is multiplied by target / illumination, so prints keep
   their colours and edges while the fabric becomes evenly lit.
2. Fabric relief. Fine photo detail (seams, stitching, pockets, ribbing, denim texture) becomes a
   height field -> tangent-space normal map, so that detail reacts to the live light. Edges of
   prints are damped so logos do not look embossed. Flat-lay creases are NOT turned into relief
   (they are not folds of the worn garment).
3. Material map (glTF ORM: R = occlusion, G = roughness, B = metallic) with a per-fabric roughness
   and a mild cavity occlusion in seams.

The raw photo atlas is kept next to the groomed one (GLB extras) so both can be compared live.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from tryon.reconstruct.texture import TextureAtlas


@dataclass(frozen=True)
class FabricLook:
    roughness: float  # perceptual 0..1 (renderer maps ORM.G -> 0.52..0.96)
    relief_strength: float  # normal-map slope gain
    crease_removal: float  # 0 = keep flat-lay crease shading, 1 = remove it fully ("ironing")
    crease_sigma_mm: float  # size of the shading that counts as creases
    relief_sigma_mm: tuple[float, float]  # band-pass for seams / stitching / weave


FABRICS = {
    # cotton jersey: flat-lay wrinkles are fine (2-5 mm) -> iron them out; relief only for
    # stitching and hems so wrinkles do not get embossed
    "tshirt": FabricLook(
        roughness=0.92,
        relief_strength=1.2,
        crease_removal=0.8,
        crease_sigma_mm=3.5,
        relief_sigma_mm=(0.5, 1.5),
    ),
    # denim: fades/whiskers are part of the design, so only coarse crease shading is evened out;
    # seams, pockets and hems get relief (the twill texture is already in the photo)
    "jeans": FabricLook(
        roughness=0.86,
        relief_strength=1.8,
        crease_removal=0.4,
        crease_sigma_mm=8.0,
        relief_sigma_mm=(0.6, 3.0),
    ),
    # jackets: woven/heavier fabric (denim, canvas, leather look). Fold shading is partly design
    # (structured seams, yokes), so creases are evened out moderately; seams/pockets get relief.
    "jacket": FabricLook(
        roughness=0.84,
        relief_strength=1.6,
        crease_removal=0.5,
        crease_sigma_mm=6.0,
        relief_sigma_mm=(0.6, 2.5),
    ),
    # sweatshirts: thick matte fleece; flat-lay wrinkles are soft and wide, seams and ribbing get relief
    "sweatshirt": FabricLook(
        roughness=0.95,
        relief_strength=1.3,
        crease_removal=0.7,
        crease_sigma_mm=5.0,
        relief_sigma_mm=(0.6, 2.0),
    ),
    # dresses: often light, draped fabric (lace, chiffon, jersey); shop photos are evenly lit, so
    # mostly mild crease evening and fine relief (lace, seams)
    "dress": FabricLook(
        roughness=0.88,
        relief_strength=1.0,
        crease_removal=0.5,
        crease_sigma_mm=4.0,
        relief_sigma_mm=(0.5, 1.5),
    ),
}
LIGHT_SIGMA_M = 0.06  # large-scale illumination (room light gradient)
MAX_GAIN, MIN_GAIN = 1.7, 0.6
RELIEF_KEEP_PERCENTILE = 80.0
_ROUGH_MIN, _ROUGH_MAX = 0.52, 0.96  # garment.frag: roughness = mix(0.52, 0.96, orm.g)


@dataclass
class GroomResult:
    albedo: np.ndarray  # groomed atlas (H, W, 3) uint8
    normal: np.ndarray  # tangent-space normal map, same layout
    orm: np.ndarray  # occlusion / roughness / metallic, same layout
    raw: np.ndarray  # the original photo atlas
    metrics: dict[str, float] = field(default_factory=dict)


def _norm_blur(values: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Mask-weighted Gaussian blur (normalized convolution); defined everywhere weight reaches."""
    num = cv2.GaussianBlur(values * weight, (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)
    return num / np.maximum(den, 1e-4)


def fabric_mask(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixels of the main fabric colour (prints, logos, labels and patches excluded)."""
    inside = mask > 0
    med = np.median(lab[inside], axis=0)
    # chroma/hue distance matters more than lightness (lightness is what de-lighting fixes)
    d = np.sqrt(
        0.35 * (lab[..., 0] - med[0]) ** 2 + (lab[..., 1] - med[1]) ** 2 + (lab[..., 2] - med[2]) ** 2
    )
    spread = float(np.median(d[inside]))
    fab = inside & (d < max(14.0, 3.0 * spread))
    return cv2.erode(fab.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def groom_cell(
    rgb: np.ndarray, mask: np.ndarray, px_per_m: float, look: FabricLook
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """One atlas cell -> (groomed rgb, normal map, ORM map, metrics)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = mask > 0
    fab = fabric_mask(lab, mask)
    w = fab.astype(np.float32)
    lin = _srgb_to_linear(rgb.astype(np.float32) / 255.0)
    lum = (lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)

    # 1. de-lighting (in linear light, so the gain is a physical light ratio)
    s_light = max(2.0, LIGHT_SIGMA_M * px_per_m)
    s_crease = max(1.0, look.crease_sigma_mm * 1e-3 * px_per_m)
    illum_l = _norm_blur(lum, w, s_light)
    illum_s = _norm_blur(lum, w, s_crease)
    target = float(np.median(lum[fab])) if np.any(fab) else float(np.median(lum[inside]))
    gain = (target / np.maximum(illum_l, 1e-4)) * (illum_l / np.maximum(illum_s, 1e-4)) ** look.crease_removal
    gain = np.clip(gain, MIN_GAIN, MAX_GAIN).astype(np.float32)
    out_lin = lin * gain[..., None]
    groomed = (_linear_to_srgb(out_lin) * 255.0 + 0.5).astype(np.uint8)

    # 2. relief from fine detail of the ORIGINAL photo (relative to local brightness)
    rel = np.log(np.maximum(lum, 1e-3))
    s0, s1 = (max(0.5, s * 1e-3 * px_per_m) for s in look.relief_sigma_mm)
    height = cv2.GaussianBlur(rel, (0, 0), s0) - cv2.GaussianBlur(rel, (0, 0), s1)
    # damp print edges: strong colour (a, b) gradients are artwork, not stitching
    ga = cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., 1], cv2.CV_32F, 0, 1) ** 2
    gb = cv2.Sobel(lab[..., 2], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., 2], cv2.CV_32F, 0, 1) ** 2
    print_edge = cv2.GaussianBlur(np.sqrt(ga + gb), (0, 0), 2.0)
    not_fabric = cv2.GaussianBlur((inside & ~fab).astype(np.float32), (0, 0), 2.0)
    damp = 1.0 - np.clip(print_edge / 40.0 + not_fabric, 0.0, 0.85)
    height = height * damp * cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.5)
    # coring: only the strongest ~20 % of detail (seams, pocket edges, hems) becomes relief; the
    # weave/fibre detail is already visible in the photo and doubling it looks grainy
    if np.any(inside):
        t = float(np.percentile(np.abs(height[inside]), RELIEF_KEEP_PERCENTILE))
        height = np.sign(height) * np.maximum(np.abs(height) - t, 0.0)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    k = look.relief_strength * px_per_m / 1000.0  # slope per mm of fabric
    n = np.dstack([-k * gx, -k * gy, np.ones_like(gx)])  # image axes: x right, y down
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    normal = np.clip((n * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # 3. ORM: mild cavity occlusion in seams, per-fabric roughness, no metal
    cavity = np.clip(-cv2.GaussianBlur(height, (0, 0), s0 * 2.0) * 2.0, 0.0, 0.12)
    ao = 1.0 - cavity
    g = (look.roughness - _ROUGH_MIN) / (_ROUGH_MAX - _ROUGH_MIN)
    orm = np.dstack([ao, np.full_like(ao, np.clip(g, 0.0, 1.0)), np.zeros_like(ao)])
    orm = (np.clip(orm, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    def spread(v: np.ndarray) -> float:
        vals = v[fab] if np.any(fab) else v[inside]
        return float(np.std(vals) / max(float(np.mean(vals)), 1e-6))

    metrics = {
        "fabric_fraction": float(np.count_nonzero(fab) / max(np.count_nonzero(inside), 1)),
        "light_variation_before": spread(illum_s),
        "light_variation_after": spread(
            _norm_blur(out_lin @ np.array([0.2126, 0.7152, 0.0722], np.float32), w, s_crease)
        ),
        "gain_min": float(gain[inside].min()),
        "gain_max": float(gain[inside].max()),
        "normal_tilt_p95_deg": float(
            np.degrees(np.arccos(np.clip(np.percentile(n[..., 2][inside], 5), -1, 1)))
        ),
    }
    return groomed, normal, orm, metrics


def groom_atlas(atlas: TextureAtlas, category: str, m_per_px_photo: float) -> GroomResult:
    """Groom both photo cells of the atlas; the plain strip gets a flat normal and the fabric ORM."""
    look = FABRICS.get(category, FABRICS["tshirt"])
    x0, _, x1, _ = atlas.crop
    px_per_m = atlas.cell_w / max((x1 - x0) * m_per_px_photo, 1e-6)  # cell pixels per metre
    if atlas.cell_masks is None:
        raise ValueError("atlas has no cell masks (build_atlas too old)")
    raw = atlas.rgb.copy()
    albedo = raw.copy()
    h, w = raw.shape[:2]
    normal = np.zeros((h, w, 3), np.uint8)
    normal[:] = (128, 128, 255)
    g = int(round((look.roughness - _ROUGH_MIN) / (_ROUGH_MAX - _ROUGH_MIN) * 255.0))
    orm = np.zeros((h, w, 3), np.uint8)
    orm[:] = (255, np.clip(g, 0, 255), 0)
    metrics: dict[str, float] = {"px_per_m": float(px_per_m)}
    cw, ch = atlas.cell_w, atlas.cell_h
    for i, (name, m) in enumerate(zip(("front", "back"), atlas.cell_masks, strict=True)):
        sl = (slice(0, ch), slice(i * cw, (i + 1) * cw))
        a, nrm, o, met = groom_cell(raw[sl], m, px_per_m, look)
        albedo[sl], normal[sl], orm[sl] = a, nrm, o
        metrics.update({f"{name}_{k}": v for k, v in met.items()})
    # the plain strip (inside of the garment) gets the same evening as the fabric median
    return GroomResult(albedo, normal, orm, raw, metrics)
