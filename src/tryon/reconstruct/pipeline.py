"""Two flat-lay photos (front + back) -> rigged, textured HALO garment in data/wardrobe/<item_id>/.

Categories: "tshirt" (top, layer 1) and "jeans" (trousers template, bottom, layer 0). The category is
detected from the outline (two separate legs = trousers) unless the caller sets it.

Runs fully offline with OpenCV/NumPy/Pillow. Nothing here is sent to any server.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon.body import BodyProfile
from tryon.config import PROJECT_ROOT
from tryon.garments.skeleton import BONE_NAMES, GarmentRig, default_body_profile
from tryon.reconstruct.cloth import build_cloth, write_cloth
from tryon.reconstruct.dress import (
    DRESS_EASE_FLAT_M,
    build_dress_panel_mesh,
    build_dress_params,
    detect_dress_landmarks,
    dress_length_m,
    dress_upright_rotation,
    dress_weights,
)
from tryon.reconstruct.geometry import DEFAULT_THICKNESS_M, build_topology, pose_geometry
from tryon.reconstruct.gltf_io import HALO_FORMAT, HaloGlb, write_halo_glb
from tryon.reconstruct.groom import groom_atlas
from tryon.reconstruct.images import (
    PhotoCheck,
    Segmentation,
    align_back_to_front,
    clean_texture_mask,
    load_photo_rgb,
    reattach_striped_parts,
    refine_back_rowwise,
    segment_by_garment_colour,
    segment_garment,
    to_working_size,
    upright_rotation,
    validate_photo,
)
from tryon.reconstruct.landmarks import TeeLandmarks, detect_tee_landmarks
from tryon.reconstruct.panels import build_panel_mesh, front_neckline_y
from tryon.reconstruct.report import ItemReport, write_report
from tryon.reconstruct.texture import build_atlas
from tryon.reconstruct.trousers import (
    HIP_FIT_EASE_FLAT_M,
    TrouserParams,
    body_hip_flat_m,
    build_trouser_panel_mesh,
    build_trouser_params,
    detect_trouser_landmarks,
    is_trousers,
    seat_flat_m,
    slit_mask,
    trim_waist,
    trouser_weights,
    trousers_upright_rotation,
)
from tryon.reconstruct.tshirt import (
    FIT_EASE_FLAT_M,
    WrapResult,
    build_tee_params,
    fit_chest_flat_m,
    tee_weights,
)
from tryon.reconstruct.validate import DRESS_BONES, ValidationReport, validate_tee, validate_trousers

log = logging.getLogger(__name__)

WARDROBE_DIR = PROJECT_ROOT / "data" / "wardrobe"
PIPELINE_VERSION = 7  # 7: sleeves are tubes that turn fully with the arm
PANEL_SPACING_M = 0.012
TROUSER_SPACING_M = 0.016  # longer garment: coarser grid keeps it ~10k vertices (renderer budget)
# Flat chest width (armpit to armpit) per size: rough retail averages, used only when the user gives
# no measurement. Marked as an estimate in metadata.json.
SIZE_CHEST_FLAT_CM = {"XS": 46.0, "S": 49.0, "M": 52.0, "L": 55.0, "XL": 58.0, "XXL": 61.0}
_PHOTO_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
CATEGORIES = ("tshirt", "sweatshirt", "jeans", "jacket", "dress")
_ID_PREFIX = {"tshirt": "tee", "sweatshirt": "sweat", "jeans": "jeans", "jacket": "jacket", "dress": "dress"}
# jacket = T-shirt template with long sleeves (sleeve weights bend at the elbow), outer layer;
# sweatshirt = the same long sleeves on a closed top that is worn instead of a T-shirt
OUTER_LAYER = 2
DRESS_TARGET_VERTICES = 14_000  # renderer budget is 20k per garment
_MESH_NAME = {
    "sweatshirt": "HALO_Sweatshirt",
    "jeans": "HALO_Jeans",
    "jacket": "HALO_Jacket",
    "dress": "HALO_Dress",
}
WARDROBE_INPUTS_DIR = PROJECT_ROOT / "data" / "wardrobe_inputs"  # the user's photo folders
# --all: garment type from words in the folder name, checked in this order ("tshirt" before the
# unsupported "shirt"). Folders with none of these words are detected from the outline.
_NAME_CATEGORY = (
    ("sweatshirt", "sweatshirt"),
    ("sweater", "sweatshirt"),
    ("longsleeve", "sweatshirt"),
    ("tshirt", "tshirt"),
    ("t-shirt", "tshirt"),
    ("tee", "tshirt"),
    ("jeans", "jeans"),
    ("trousers", "jeans"),
    ("pants", "jeans"),
    ("jacket", "jacket"),
    ("dress", "dress"),
)
# no template yet: reported instead of being built as the wrong shape
UNSUPPORTED_NAMES = (
    "coat",
    "blazer",
    "hoodie",
    "shirt",
    "skirt",
    "shorts",
)


class ReconstructionError(RuntimeError):
    """Raised with a user-readable message when the photos cannot produce a valid garment."""


@dataclass
class ScaleInput:
    chest_width_cm: float | None = None
    length_cm: float | None = None
    size: str | None = None  # label size; only used when given and no measurement
    waist_width_cm: float | None = None  # trousers: flat waistband width
    inseam_cm: float | None = None  # trousers: crotch to hem along the inner leg


@dataclass
class Result:
    item_id: str
    out_dir: Path
    status: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    cached: bool = False


def find_photo_pair(input_dir: Path) -> tuple[Path, Path]:
    def pick(stem: str) -> Path:
        photos = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in _PHOTO_EXT]
        # exact "front.jpg" (also "front.jpg.jpeg", extension added twice by Windows) wins; otherwise
        # any photo whose name contains the word, e.g. "Jeansfront.jpeg"
        hits = sorted(p for p in photos if p.name.lower().split(".")[0] == stem)
        hits = hits or sorted(p for p in photos if stem in p.name.lower().split(".")[0])
        if not hits:
            raise ReconstructionError(f"no '{stem}.jpg/.png' (or '*{stem}*') photo in {input_dir}")
        return hits[0]

    if not input_dir.is_dir():
        raise ReconstructionError(f"input folder not found: {input_dir}")
    return pick("front"), pick("back")


def _sha256(paths: list[Path], extra: dict) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    h.update(json.dumps(extra, sort_keys=True).encode())
    return h.hexdigest()


def _run_px(mask: np.ndarray, y: float, cx: float) -> float:
    row = mask[int(round(y))] > 0
    x = int(round(cx))
    if not row[x]:
        return 0.0
    left = x - int(np.argmin(row[x::-1])) if not row[: x + 1].all() else 0
    right = x + int(np.argmin(row[x:])) if not row[x:].all() else len(row)
    return float(right - left)


def measure_px(mask: np.ndarray, lm: TeeLandmarks) -> dict[str, float]:
    """Standard flat measurements in pixels: chest 2.5 % of the body length below the armpits."""
    arm_y = 0.5 * (lm.sleeve_left.armpit[1] + lm.sleeve_right.armpit[1])
    hps_y = 0.5 * (lm.hps_left[1] + lm.hps_right[1])
    hem_y = 0.5 * (lm.hem_left[1] + lm.hem_right[1])
    chest_y = arm_y + 0.025 * (hem_y - hps_y)
    return {
        "chest_flat_px": _run_px(mask, chest_y, lm.center_x),
        "body_length_px": hem_y - hps_y,
        "hem_flat_px": abs(lm.hem_right[0] - lm.hem_left[0]),
    }


def resolve_scale(px: dict[str, float], sc: ScaleInput, ref_profile: BodyProfile) -> tuple[float, dict]:
    """Metres per pixel + where it came from. fit_mode decides how the loader sizes the garment."""
    if sc.chest_width_cm:
        src = {"source": "user chest width", "estimate": False, "fit_mode": "measured"}
        return sc.chest_width_cm / 100.0 / px["chest_flat_px"], src
    if sc.length_cm:
        src = {"source": "user body length", "estimate": False, "fit_mode": "measured"}
        return sc.length_cm / 100.0 / px["body_length_px"], src
    if sc.size:
        size = sc.size.upper()
        if size not in SIZE_CHEST_FLAT_CM:
            raise ReconstructionError(
                f"unknown size '{sc.size}' (use one of {', '.join(SIZE_CHEST_FLAT_CM)})"
            )
        chest = SIZE_CHEST_FLAT_CM[size]
        src = {"source": f"size {size} average chest {chest} cm", "estimate": True, "fit_mode": "measured"}
        return chest / 100.0 / px["chest_flat_px"], src
    # No measurement: "fit to me". The garment keeps its photographed proportions and its chest is
    # sized to the wearer's calibrated chest + ease at load time (rebuilt for every body profile).
    src = {
        "source": f"fit to wearer: body chest + {FIT_EASE_FLAT_M * 100:.1f} cm ease (flat)",
        "estimate": True,
        "fit_mode": "fit_to_body",
    }
    return fit_chest_flat_m(ref_profile) / px["chest_flat_px"], src


MIN_PHOTO_SHORT_PX = 400  # validate_photo's limit
MIN_UPSCALE_SHORT_PX = 250  # smaller web/product photos are enlarged in memory up to the limit


def _prepare(path: Path) -> tuple[np.ndarray, dict]:
    rgb, _ = to_working_size(load_photo_rgb(path))
    upscaled = ""
    short = min(rgb.shape[:2])
    if MIN_UPSCALE_SHORT_PX <= short < MIN_PHOTO_SHORT_PX:
        # e.g. a 327 px wide shop photo of a dress: enlarged in memory only (the file is never
        # changed). Outline and landmarks work; the texture is softer than a real photo.
        k = MIN_PHOTO_SHORT_PX / short
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4)
        upscaled = f"{path.name}: low-resolution photo ({short} px) enlarged x{k:.2f}; texture is soft"
    chk = validate_photo(rgb)
    if not chk.ok:
        raise ReconstructionError(f"{path.name}: " + "; ".join(chk.errors))
    warnings = [*chk.warnings, upscaled] if upscaled else chk.warnings
    return rgb, {"errors": chk.errors, "warnings": warnings, "metrics": chk.metrics}


@dataclass
class _Built:
    """Category-specific build output; the shared export step writes it to disk."""

    geo: object  # GarmentGeometry
    posed: object  # Posed
    uvs: np.ndarray
    ids2: np.ndarray
    w2: np.ndarray
    rep: ValidationReport
    atlas: object
    top_dist: np.ndarray
    bind_arm_angle_deg: float
    extras: dict
    meta: dict
    alignment_iou: float


def _orient(rgb: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if not k:
        return rgb, mask
    return np.ascontiguousarray(np.rot90(rgb, k)), np.ascontiguousarray(np.rot90(mask, k))


def detect_category(mask: np.ndarray) -> str:
    """'jeans' when the outline has two separate legs (in any 90-degree orientation), else 'tshirt'."""
    k = trousers_upright_rotation(mask)
    return "jeans" if is_trousers(np.rot90(mask, k)) else "tshirt"


def jacket_upright_rotation(mask: np.ndarray) -> int:
    """Upright rotation for a jacket (T-shirt guess or its 180-degree flip).

    Long sleeves laid along the body make the T-shirt rule (sleeve band = widest, on top) pick the
    upside-down view (seen on the user's denim jacket: collar at the bottom). Sleeves are sewn on at
    the top, so upright the rows where the outline splits into sleeve | body | sleeve lie in the
    lower part of the garment; upside down they lie in the upper part."""
    k0 = upright_rotation(mask)
    scores = {}
    for k in (k0, (k0 + 2) % 4):
        m = np.rot90(mask, k) > 0
        rows = np.flatnonzero(m.any(axis=1))
        if len(rows) < 10:
            continue
        y0, y1 = rows[0], rows[-1]
        runs = np.count_nonzero(np.diff(m[y0 : y1 + 1].astype(np.int8), axis=1) == 1, axis=1)
        split = np.flatnonzero(runs >= 3)
        scores[k] = float(np.mean(split) / max(y1 - y0, 1)) if len(split) else 0.0
    return max(scores, key=scores.get) if scores else k0


def sweatshirt_upright_rotation(mask: np.ndarray) -> int:
    """Upright rotation for a long-sleeved top: as photographed, unless only a turned view can be read.

    Spread sleeves make the outline wider or taller depending on their angle, so the T-shirt rule
    (widest band on top) turns these photos on their side. Phone photos are already upright."""
    for k in (0, 1, 3, 2):
        turned = np.ascontiguousarray(np.rot90(mask, k))
        try:
            detect_tee_landmarks(turned, np.zeros(turned.shape[:2], np.uint8))
        except ValueError:
            continue
        return k
    return 0


def _low_conf_warning(conf: dict[str, float]) -> list[str]:
    low = {k: v for k, v in conf.items() if v < 0.5}
    if not low:
        return []
    return ["low-confidence landmarks: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(low.items()))]


def sweatshirt_front(
    front: np.ndarray, mask_f: np.ndarray | None, back: np.ndarray, mask_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(front picture, its outline, warnings): the back photo's shape, with the front photo's chest on it.

    Long sleeves never lie the same way twice, so two photos of a sweatshirt do not line up as a whole,
    and the shape comes from the back photo. Only the body between armpits and hem (where a logo is)
    is taken from the front photo. If that photo cannot be read, the front stays plain."""
    shape_rgb = np.ascontiguousarray(back[:, ::-1])
    shape_mask = np.ascontiguousarray(mask_b[:, ::-1])
    plain = ["the front photo could not be read: the front is plain (retake it with both sleeves spread)"]
    if mask_f is None:
        return shape_rgb, shape_mask, plain

    def corners(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        lm = detect_tee_landmarks(mask, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        pts = [lm.sleeve_left.armpit, lm.sleeve_right.armpit, lm.hem_right, lm.hem_left]
        return np.array(pts, np.float32)

    dst = corners(shape_rgb, shape_mask)  # a ValueError here means the back photo is unusable
    try:
        src = corners(front, mask_f)
    except ValueError:
        return shape_rgb, shape_mask, plain
    h, w = shape_mask.shape
    warp = cv2.getPerspectiveTransform(src, dst)
    chest = cv2.warpPerspective(front, warp, (w, h), borderMode=cv2.BORDER_REPLICATE)
    covered = cv2.warpPerspective(mask_f, warp, (w, h), flags=cv2.INTER_NEAREST) > 0
    # from just under the collar down to the hem, between the two sides
    left, right = sorted((dst[0, 0], dst[1, 0]))
    top = float(np.flatnonzero(shape_mask.any(axis=1))[0])
    region = np.zeros((h, w), np.uint8)
    inset = 0.04 * (right - left)
    top_y = int(top + 0.12 * (dst[2:, 1].mean() - top))
    cv2.rectangle(region, (int(left + inset), top_y), (int(right - inset), int(dst[2:, 1].mean())), 255, -1)
    region[~(covered & (shape_mask > 0))] = 0
    inside = region > 0
    if not inside.any():
        return shape_rgb, shape_mask, plain
    gain = np.median(shape_rgb[inside], axis=0) / np.maximum(np.median(chest[inside], axis=0), 1.0)
    chest = np.clip(chest.astype(np.float32) * gain, 0, 255)
    feather = max(3, round(0.03 * (right - left)) | 1)
    alpha = cv2.GaussianBlur(region.astype(np.float32) / 255.0, (0, 0), feather)[..., None]
    out = (1.0 - alpha) * shape_rgb + alpha * chest
    return out.round().astype(np.uint8), shape_mask, []


def _build_tshirt(
    front,
    mask_f,
    back,
    mask_b,
    scale,
    tick,
    t0,
    long_sleeves: bool = False,  # noqa: ANN001
) -> tuple[_Built, float, dict]:
    al = align_back_to_front(mask_f, back, mask_b)
    warnings: list[str] = []
    if al.iou < 0.80:
        raise ReconstructionError(
            f"front and back outlines do not match (IoU {al.iou:.2f}); are both photos of the same T-shirt?"
        )
    if al.iou < 0.92:
        warnings.append(f"front/back outline match is weak (IoU {al.iou:.2f})")
    t0 = tick("alignment", t0)

    lm = detect_tee_landmarks(mask_f, cv2.cvtColor(front, cv2.COLOR_RGB2GRAY))
    warnings += _low_conf_warning(lm.confidence)
    px = measure_px(mask_f, lm)
    s, scale_src = resolve_scale(px, scale, default_body_profile())
    measurements = {k.replace("_px", "_cm"): round(v * s * 100.0, 1) for k, v in px.items()}
    t0 = tick("landmarks", t0)

    pm = build_panel_mesh(mask_f, lm, PANEL_SPACING_M / s)
    params = build_tee_params(mask_f, lm, s, lambda x: front_neckline_y(lm, x), long_sleeves)
    geo = build_topology(pm, params)
    t0 = tick("panels", t0)

    ref_profile = default_body_profile()
    posed = pose_geometry(geo.panel, geo.indices, params, ref_profile)
    t0 = tick("geometry", t0)

    # texture masks without background fringe (geometry keeps the full outline)
    atlas = build_atlas(
        front,
        clean_texture_mask(front, mask_f),
        al.back_rgb,
        clean_texture_mask(al.back_rgb, al.back_mask),
        crop_mask=mask_f,
    )
    n = geo.n_outer
    side = geo.panel[:n, 2]
    uvs = np.concatenate([atlas.uv(geo.pts_px[:n], side), atlas.plain_uv(n)])
    t0 = tick("texture", t0)

    xy = geo.panel[:n, :2].astype(np.float64)
    wrap = WrapResult(posed.positions[:n], posed.beta, posed.sleeve_s, posed.chest_ease_m)
    ids2, w2 = tee_weights(xy, wrap, params, ref_profile)
    ids2, w2 = np.concatenate([ids2, ids2]), np.concatenate([w2, w2])
    t0 = tick("weights", t0)

    rep = validate_tee(
        posed.positions,
        posed.normals,
        uvs,
        ids2,
        w2,
        geo.indices,
        geo.panel,
        atlas.rgb.shape,
        ref_profile,
        beta=posed.beta,
        measurements_cm=measurements,
    )
    t0 = tick("validation", t0)
    top_dist = (
        np.where(
            side > 0,
            np.interp(xy[:, 0], params.top_x, params.top_front),
            np.interp(xy[:, 0], params.top_x, params.top_back),
        )
        - xy[:, 1]
    )
    lm_cm = {
        "hps_distance_cm": round(abs(lm.hps_right[0] - lm.hps_left[0]) * s * 100.0, 1),
        "sleeve_length_left_cm": round(params.sleeve_l.length_m * 100.0, 1),
        "sleeve_length_right_cm": round(params.sleeve_r.length_m * 100.0, 1),
        "front_neck_drop_cm": round(
            (lm.front_neck_y - 0.5 * (lm.hps_left[1] + lm.hps_right[1])) * s * 100.0, 1
        ),
    }
    built = _Built(
        geo=geo,
        posed=posed,
        uvs=uvs,
        ids2=ids2,
        w2=w2,
        rep=rep,
        atlas=atlas,
        top_dist=top_dist,
        bind_arm_angle_deg=params.bind_arm_angle_deg,
        extras={
            "tee_params": params.to_dict(),
            "layer": 1,
            "fit_mode": scale_src["fit_mode"],
            "chest_flat_m": float(px["chest_flat_px"] * s),
            "fit_ease_flat_m": FIT_EASE_FLAT_M,
        },
        meta={
            "scale": {"m_per_px": s, **scale_src},
            "measurements_cm": {**measurements, **lm_cm},
            "landmarks_px": lm.to_dict(),
            "warnings": warnings,
            "mesh_extra": {"chest_ease_m": posed.chest_ease_m},
            "inferred_not_observed": [
                "3D depth/ellipse of the torso and sleeves (template + body profile)",
                "fabric thickness (constant 1.5 mm)",
                "inner surface colour (plain, 85 % of the median front colour)",
                "seam positions on the side (outline edge assumed to be the side seam/fold)",
                "cloth material values (knit_cotton preset estimate)",
            ],
        },
        alignment_iou=al.iou,
    )
    return built, s, t0


def measure_trousers_px(lm, params_px: TrouserParams) -> dict[str, float]:  # noqa: ANN001
    """Flat measurements in pixels (params built with scale 1 px = 1 unit)."""
    # each leg's hem = its lowest outline row (the hem corner points can sit above a tapered hem)
    hem_in = hem_out = 0.5 * (lm.hem_bottom_y[0] + lm.hem_bottom_y[1])
    top = min(lm.waist_left[1], lm.waist_right[1])
    return {
        "waist_flat_px": abs(lm.waist_right[0] - lm.waist_left[0]),
        "seat_flat_px": seat_flat_m(params_px),
        "rise_px": lm.crotch[1] - top,
        "inseam_px": hem_in - lm.crotch[1],
        "outseam_px": hem_out - top,
    }


def resolve_trouser_scale(
    px: dict[str, float], sc: ScaleInput, ref_profile: BodyProfile
) -> tuple[float, dict]:
    if sc.chest_width_cm or sc.length_cm or sc.size:
        raise ReconstructionError(
            "trousers use --waist-width-cm or --inseam-cm (chest/length/size are for tops)"
        )
    if sc.waist_width_cm:
        src = {"source": "user waist width", "estimate": False, "fit_mode": "measured"}
        return sc.waist_width_cm / 100.0 / px["waist_flat_px"], src
    if sc.inseam_cm:
        src = {"source": "user inseam", "estimate": False, "fit_mode": "measured"}
        return sc.inseam_cm / 100.0 / px["inseam_px"], src
    src = {
        "source": f"fit to wearer: hips + {HIP_FIT_EASE_FLAT_M * 100:.1f} cm ease (flat), hem at ankles",
        "estimate": True,
        "fit_mode": "fit_to_body",
    }
    return (body_hip_flat_m(ref_profile) + HIP_FIT_EASE_FLAT_M) / px["seat_flat_px"], src


def _build_trousers(front, mask_f, back, mask_b, scale, tick, t0) -> tuple[_Built, float, dict]:  # noqa: ANN001
    al = align_back_to_front(mask_f, back, mask_b)
    warnings: list[str] = []
    if al.iou < 0.75:
        raise ReconstructionError(
            f"front and back outlines do not match (IoU {al.iou:.2f}); are both photos of the same trousers?"
        )
    affine_iou = al.iou
    lm = detect_trouser_landmarks(mask_f)
    mask_f = trim_waist(mask_f, lm)
    if affine_iou < 0.92:
        # legs lie differently in the two photos: line the back texture up per row and per leg
        try:
            lb = detect_trouser_landmarks(al.back_mask)
            legs_b = (lb.crotch_gap[1], *lb.hem_bottom_y)
            legs_f = (lm.crotch_gap[1], *lm.hem_bottom_y)
        except ValueError:
            legs_f = legs_b = None
        al = refine_back_rowwise(mask_f, al, legs_f, legs_b)
        warnings.append(f"front/back legs lie differently (affine IoU {affine_iou:.2f}); per-leg warp used")
    t0 = tick("alignment", t0)

    warnings += _low_conf_warning(lm.confidence)
    if lm.confidence.get("crotch", 1.0) < 1.0:
        warnings.append("legs touch in the photo; crotch height estimated from the rise rule")
    t0 = tick("landmarks", t0)

    ref_profile = default_body_profile()
    # spacing needs a scale; take it from a 1-unit-per-pixel build first
    sm0 = slit_mask(mask_f, lm, 4.0)
    params_px = build_trouser_params(sm0, lm, 1.0)
    px = measure_trousers_px(lm, params_px)
    s, scale_src = resolve_trouser_scale(px, scale, ref_profile)
    measurements = {k.replace("_px", "_cm"): round(v * s * 100.0, 1) for k, v in px.items()}
    spacing = TROUSER_SPACING_M / s
    sm = slit_mask(mask_f, lm, spacing)
    params = build_trouser_params(sm, lm, s)
    pm = build_trouser_panel_mesh(sm, lm, spacing)
    geo = build_topology(pm, params)
    t0 = tick("panels", t0)

    posed = pose_geometry(geo.panel, geo.indices, params, ref_profile)
    t0 = tick("geometry", t0)

    # texture masks without background fringe (geometry keeps the full outline)
    atlas = build_atlas(
        front,
        clean_texture_mask(front, mask_f),
        al.back_rgb,
        clean_texture_mask(al.back_rgb, al.back_mask),
        crop_mask=mask_f,
    )
    n = geo.n_outer
    side = geo.panel[:n, 2]
    uvs = np.concatenate([atlas.uv(geo.pts_px[:n], side), atlas.plain_uv(n)])
    t0 = tick("texture", t0)

    xy = geo.panel[:n, :2].astype(np.float64)
    wrap = WrapResult(posed.positions[:n], posed.beta, posed.sleeve_s, posed.chest_ease_m)
    ids2, w2 = trouser_weights(xy, wrap, params, ref_profile)
    ids2, w2 = np.concatenate([ids2, ids2]), np.concatenate([w2, w2])
    t0 = tick("weights", t0)

    rep = validate_trousers(
        posed.positions,
        posed.normals,
        uvs,
        ids2,
        w2,
        geo.indices,
        geo.panel,
        atlas.rgb.shape,
        ref_profile,
        measurements_cm=measurements,
    )
    t0 = tick("validation", t0)
    built = _Built(
        geo=geo,
        posed=posed,
        uvs=uvs,
        ids2=ids2,
        w2=w2,
        rep=rep,
        atlas=atlas,
        top_dist=params.waist_y_m - xy[:, 1],
        bind_arm_angle_deg=17.5,  # trousers use no arm bones; the rig default
        extras={
            "trouser_params": params.to_dict(),
            "layer": 0,
            "fit_mode": scale_src["fit_mode"],
            "seat_flat_m": float(px["seat_flat_px"] * s),
            "fit_ease_flat_m": HIP_FIT_EASE_FLAT_M,
        },
        meta={
            "scale": {"m_per_px": s, **scale_src},
            "measurements_cm": measurements,
            "landmarks_px": lm.to_dict(),
            "warnings": warnings,
            "mesh_extra": {"hip_ease_m": posed.chest_ease_m, "affine_alignment_iou": round(affine_iou, 4)},
            "inferred_not_observed": [
                "3D depth/ellipse of the seat and the round leg tubes (template + body profile)",
                "crotch height when the legs touch in the photo (rise = 32 % of waist-to-hem)",
                "fabric thickness (constant 1.5 mm)",
                "inner surface colour (plain, 85 % of the median front colour)",
                "inseam/outseam positions (outline edges assumed to be the seams)",
                "cloth material values (knit_cotton preset estimate; denim is stiffer)",
            ],
        },
        alignment_iou=al.iou,
    )
    return built, s, t0


def _build_dress(front, mask_f, back, mask_b, scale, tick, t0) -> tuple[_Built, float, dict]:  # noqa: ANN001
    """Dress: one body tube from the outline (dress.py). Always fitted to the wearer (no tape input)."""
    al = align_back_to_front(mask_f, back, mask_b)
    warnings: list[str] = []
    if al.iou < 0.80:
        raise ReconstructionError(
            f"front and back outlines do not match (IoU {al.iou:.2f}); are both photos of the same dress?"
        )
    if al.iou < 0.92:
        warnings.append(f"front/back outline match is weak (IoU {al.iou:.2f})")
    if any(v is not None for v in (scale.chest_width_cm, scale.length_cm, scale.size)):
        warnings.append("dress: tape measurements/size are not used yet; fitted to the wearer")
    t0 = tick("alignment", t0)

    try:
        lm = detect_dress_landmarks(mask_f)
    except ValueError as exc:
        raise ReconstructionError(f"dress outline not understood: {exc}") from exc
    warnings += _low_conf_warning(lm.confidence)
    ref_profile = default_body_profile()
    params = build_dress_params(mask_f, lm, ref_profile)
    s = params.scale_x_m_per_px
    t0 = tick("landmarks", t0)

    # long garment: trousers spacing keeps it inside the vertex budget
    # spacing from the vertex budget: front + back, two shells, ~1.15 vertices per spacing^2
    area_px = float(np.count_nonzero(mask_f))
    budget_px = math.sqrt(4.0 * 1.15 * area_px / DRESS_TARGET_VERTICES)
    pm = build_dress_panel_mesh(mask_f, lm, max(TROUSER_SPACING_M / max(s, params.ky_top), budget_px))
    geo = build_topology(pm, params)
    t0 = tick("panels", t0)
    posed = pose_geometry(geo.panel, geo.indices, params, ref_profile)
    t0 = tick("geometry", t0)

    atlas = build_atlas(
        front,
        clean_texture_mask(front, mask_f),
        al.back_rgb,
        clean_texture_mask(al.back_rgb, al.back_mask),
        crop_mask=mask_f,
    )
    n = geo.n_outer
    side = geo.panel[:n, 2]
    uvs = np.concatenate([atlas.uv(geo.pts_px[:n], side), atlas.plain_uv(n)])
    t0 = tick("texture", t0)

    ids2, w2 = dress_weights(posed.positions[:n], ref_profile)
    ids2, w2 = np.concatenate([ids2, ids2]), np.concatenate([w2, w2])
    t0 = tick("weights", t0)

    def flat_cm(y_m: float) -> float:
        return round(2.0 * float(np.interp(y_m, params.prof_y, params.prof_w)) * 100.0, 1)

    measurements = {
        "chest_flat_cm": flat_cm(0.4 * params.waist_y_m),
        "waist_flat_cm": flat_cm(params.waist_y_m),
        "hem_flat_cm": flat_cm(params.hem_y_m),
        "body_length_cm": round(dress_length_m(params) * 100.0, 1),
    }
    rep = validate_tee(
        posed.positions,
        posed.normals,
        uvs,
        ids2,
        w2,
        geo.indices,
        geo.panel,
        atlas.rgb.shape,
        ref_profile,
        beta=None,
        measurements_cm=measurements,
        what="dress",
        allowed_bones=DRESS_BONES,
        height_range_m=(0.6, 1.9),
        length_range_cm=(60.0, 190.0),
    )
    t0 = tick("validation", t0)
    xy = geo.panel[:n, :2].astype(np.float64)
    top_dist = np.interp(xy[:, 0], params.top_x, params.top_front) - xy[:, 1]
    built = _Built(
        geo=geo,
        posed=posed,
        uvs=uvs,
        ids2=ids2,
        w2=w2,
        rep=rep,
        atlas=atlas,
        top_dist=top_dist,
        bind_arm_angle_deg=params.bind_arm_angle_deg,
        extras={
            "dress_params": params.to_dict(),
            "layer": 1,
            "fit_mode": "fit_to_body",
            "chest_flat_m": measurements["chest_flat_cm"] / 100.0,
            "fit_ease_flat_m": DRESS_EASE_FLAT_M,
        },
        meta={
            "scale": {
                "m_per_px": s,
                "source": "fit to wearer: waist on the waist, bodice +2 cm ease, hem above the ankles",
                "estimate": True,
                "fit_mode": "fit_to_body",
                "ky_top_m_per_px": params.ky_top,
                "ky_skirt_m_per_px": params.ky_skirt,
            },
            "measurements_cm": measurements,
            "landmarks_px": {k: v for k, v in asdict(lm).items() if k != "confidence"},
            "warnings": warnings,
            "mesh_extra": {"chest_ease_m": posed.chest_ease_m},
            "inferred_not_observed": [
                "3D depth/ellipse of bodice and skirt (template + body profile)",
                "waist height on the body (proportion of the torso) and skirt length (kept above the ankles)",
                "cap sleeves folded onto the shoulders (no sleeve tubes)",
                "fabric thickness (constant 1.5 mm)",
                "inner surface colour (plain, 85 % of the median front colour)",
            ],
        },
        alignment_iou=al.iou,
    )
    return built, s, t0


def reconstruct_tshirt(
    input_dir: Path,
    item_id: str | None = None,
    scale: ScaleInput | None = None,
    out_root: Path | None = None,
    force: bool = False,
    preview: bool = True,
    groom: bool = True,
) -> Result:
    return reconstruct_garment(input_dir, "tshirt", item_id, scale, out_root, force, preview, groom)


def reconstruct_garment(
    input_dir: Path,
    category: str | None = None,
    item_id: str | None = None,
    scale: ScaleInput | None = None,
    out_root: Path | None = None,
    force: bool = False,
    preview: bool = True,
    groom: bool = True,
) -> Result:
    """Build data/wardrobe/<item_id>/ from front/back photos. category None = detect from the outline.

    groom: de-light the photo texture and add fabric relief/material maps (groom.py); the raw
    photo atlas is stored too."""
    scale = scale or ScaleInput()
    if category is not None and category not in CATEGORIES:
        raise ReconstructionError(f"unknown category '{category}' (use one of {', '.join(CATEGORIES)})")
    front_p, back_p = find_photo_pair(Path(input_dir))
    settings = {
        "version": PIPELINE_VERSION,
        "scale": asdict(scale),
        "category": category or "auto",
        "groom": groom,
    }
    if category == "tshirt" and scale.waist_width_cm is None and scale.inseam_cm is None:
        # keep the T-shirt digest identical to earlier builds (cache stays valid)
        settings["scale"] = {
            k: v for k, v in settings["scale"].items() if k in ("chest_width_cm", "length_cm", "size")
        }
        settings["category"] = "tshirt"
    if category == "sweatshirt":
        settings["sweatshirt_rev"] = (
            2  # 2: shape from the back photo, chest from the front; rebuilds older sweatshirts only
        )
    if category == "tshirt":
        settings["tshirt_rev"] = 2  # 2: striped sleeves are kept whole; rebuilds older T-shirts only
    digest = _sha256([front_p, back_p], settings)

    def cached(out_dir: Path) -> Result | None:
        meta_path = out_dir / "metadata.json"
        if force or not meta_path.exists():
            return None
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("input_sha256") == digest and (out_dir / "garment.glb").exists():
            return Result(
                old["item_id"], out_dir, old.get("status", "unknown"), old.get("timings_ms", {}), True
            )
        return None

    if item_id or category:
        item_id = item_id or f"{_ID_PREFIX[category]}_{digest[:10]}"
        hit = cached((out_root or WARDROBE_DIR) / item_id)
        if hit:
            return hit

    t: dict[str, float] = {}

    def tick(name: str, t0: float) -> float:
        now = time.perf_counter()
        t[name] = round((now - t0) * 1000.0, 1)
        return now

    t0 = t_start = time.perf_counter()
    front, front_chk = _prepare(front_p)
    back, back_chk = _prepare(back_p)
    t0 = tick("load_validate", t0)

    def segment(rgb: np.ndarray) -> Segmentation:
        if category == "sweatshirt" and (mask := segment_by_garment_colour(rgb)) is not None:
            return Segmentation(mask, PhotoCheck(), (1.0, 1.0, 1.0))
        return segment_garment(rgb)

    front_notes: list[str] = []

    seg_f = segment(front)
    seg_b = segment(back)
    for name, seg in (("front", seg_f), ("back", seg_b)):
        if not seg.check.ok and not (name == "front" and category == "sweatshirt"):
            raise ReconstructionError(f"{name} photo segmentation failed: " + "; ".join(seg.check.errors))
    category = category or detect_category(seg_f.mask)
    # a photo taken sideways is rotated upright (T-shirt: sleeve band on top; trousers: waist on top)
    if category == "dress":  # tall outline, wide hem at the bottom
        front, mask_f = _orient(front, seg_f.mask, dress_upright_rotation(seg_f.mask))
        back, mask_b = _orient(back, seg_b.mask, dress_upright_rotation(seg_b.mask))
    elif category == "jacket":  # long sleeves hang beside the body: "widest band on top" is ambiguous
        front, mask_f = _orient(front, seg_f.mask, jacket_upright_rotation(seg_f.mask))
        back, mask_b = _orient(back, seg_b.mask, jacket_upright_rotation(seg_b.mask))
    elif category == "sweatshirt":
        front, mask_f = _orient(front, seg_f.mask, sweatshirt_upright_rotation(seg_f.mask))
        back, mask_b = _orient(back, seg_b.mask, sweatshirt_upright_rotation(seg_b.mask))
        try:
            front, mask_f, front_notes = sweatshirt_front(
                front, mask_f if seg_f.check.ok else None, back, mask_b
            )
        except ValueError as exc:
            raise ReconstructionError(f"back photo: {exc}") from exc
    else:
        upright = trousers_upright_rotation if category == "jeans" else upright_rotation
        if category == "tshirt":
            seg_f.mask = reattach_striped_parts(front, seg_f.mask)
            seg_b.mask = reattach_striped_parts(back, seg_b.mask)
        front, mask_f = _orient(front, seg_f.mask, upright(seg_f.mask))
        back, mask_b = _orient(back, seg_b.mask, upright(seg_b.mask))
    t0 = tick("segmentation", t0)

    if item_id is None:
        item_id = f"{_ID_PREFIX[category]}_{digest[:10]}"
        hit = cached((out_root or WARDROBE_DIR) / item_id)
        if hit:
            return hit
    out_dir = (out_root or WARDROBE_DIR) / item_id

    builder = {
        "jeans": _build_trousers,
        "dress": _build_dress,
        "sweatshirt": partial(_build_tshirt, long_sleeves=True),
    }.get(category, _build_tshirt)
    try:
        b, s, t0 = builder(front, mask_f, back, mask_b, scale, tick, t0)
    except ValueError as exc:  # outline the templates cannot read (e.g. sleeves along the body)
        raise ReconstructionError(str(exc)) from exc
    warnings = list(front_chk["warnings"]) + list(back_chk["warnings"])
    if front_p.read_bytes() == back_p.read_bytes():
        warnings.append("front and back photos are the same image: the back shows the front design")
    warnings += front_notes + seg_f.check.warnings + seg_b.check.warnings + b.meta["warnings"]

    gr = groom_atlas(b.atlas, category, s) if groom else None
    if gr is not None:
        t0 = tick("groom", t0)
    if category == "jacket":
        b.extras["layer"] = OUTER_LAYER

    out_dir.mkdir(parents=True, exist_ok=True)
    inp = out_dir / "input"
    inp.mkdir(exist_ok=True)
    for p, stem in ((front_p, "front"), (back_p, "back")):
        dst = inp / f"{stem}{p.suffix.lower()}"
        if p.resolve() != dst.resolve():
            shutil.copy2(p, dst)  # copies only; the user's original files are never modified

    ref_profile = default_body_profile()
    geo, posed, n = b.geo, b.posed, b.geo.n_outer
    rig = GarmentRig(ref_profile, b.bind_arm_angle_deg)
    joints4 = np.zeros((len(b.ids2), 4), np.uint8)
    joints4[:, :2] = b.ids2
    weights4 = np.zeros((len(b.ids2), 4), np.float32)
    weights4[:, :2] = b.w2
    panel_hash = hashlib.sha256(np.ascontiguousarray(geo.panel).tobytes()).hexdigest()
    cloth = build_cloth(geo.panel, geo.indices, n, b.ids2[:n], b.w2[:n], b.top_dist)
    status = "valid" if b.rep.ok else "invalid"
    extras = {
        "format": HALO_FORMAT,
        "item_id": item_id,
        "category": category,
        "status": status,
        "n_outer": n,
        "thickness_m": DEFAULT_THICKNESS_M,
        "panel_sha256": panel_hash,
        "bind_arm_angle_deg": b.bind_arm_angle_deg,
        "reference_profile": asdict(ref_profile),
        **b.extras,
    }
    write_halo_glb(
        out_dir / "garment.glb",
        HaloGlb(
            positions=posed.positions,
            normals=posed.normals,
            uvs=b.uvs,
            joints=joints4,
            weights=weights4,
            panel=geo.panel,
            indices=geo.indices.reshape(-1, 3),
            joint_names=list(BONE_NAMES),
            bind_frames=rig.bind_frames,
            inverse_bind=rig.inv_bind_frames,
            texture_rgb=gr.albedo if gr is not None else b.atlas.rgb,
            extras=extras,
            normal_rgb=None if gr is None else gr.normal,
            orm_rgb=None if gr is None else gr.orm,
            raw_rgb=None if gr is None else gr.raw,
        ),
        mesh_name=_MESH_NAME.get(category, "HALO_Tshirt"),
    )
    write_cloth(out_dir, cloth)
    Image.fromarray(b.atlas.front_rgba, "RGBA").save(out_dir / "texture_front.png")
    Image.fromarray(b.atlas.back_rgba, "RGBA").save(out_dir / "texture_back.png")
    t0 = tick("export", t0)

    meta = {
        "format": HALO_FORMAT,
        "item_id": item_id,
        "category": category,
        "status": status,
        "pipeline_version": PIPELINE_VERSION,
        "input_sha256": digest,
        "inputs": {"front": front_p.name, "back": back_p.name, "copied_to": "input/"},
        "scale": b.meta["scale"],
        "measurements_cm": b.meta["measurements_cm"],
        "measurement_source": "photo outline x scale (estimate if the scale is an estimate)",
        "landmarks_px": b.meta["landmarks_px"],
        "photo_checks": {"front": front_chk, "back": back_chk},
        "alignment_iou": round(b.alignment_iou, 4),
        "texture": {
            "atlas": list(b.atlas.rgb.shape),
            "back_gain": b.atlas.back_gain,
            "plain_rgb": b.atlas.plain_rgb,
        },
        "mesh": {
            "vertices": len(posed.positions),
            "triangles": len(geo.indices),
            "n_outer": n,
            **b.meta["mesh_extra"],
        },
        "inferred_not_observed": b.meta["inferred_not_observed"],
        "grooming": (
            {"applied": False}
            if gr is None
            else {
                "applied": True,
                "steps": [
                    "de-lighting (photo light + crease shading)",
                    "fabric relief normal map",
                    "ORM map",
                ],
                "metrics": {k: round(v, 4) for k, v in gr.metrics.items()},
            }
        ),
        "validation": b.rep.to_dict(),
        "warnings": warnings,
        "timings_ms": t,
    }
    if preview:
        try:
            from tryon.reconstruct.preview import render_preview

            render_preview(out_dir, out_dir / "preview.png")
            if gr is not None:  # before/after comparison
                render_preview(out_dir, out_dir / "preview_raw.png", groomed=False)
            t0 = tick("preview", t0)
        except Exception as exc:  # noqa: BLE001 - preview needs an OpenGL context; never fail the item for it
            meta["warnings"].append(f"preview not rendered: {exc}")
    t["total"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    if not b.rep.ok:
        log.error("Generated garment failed validation: %s", b.rep.errors)
    return Result(item_id, out_dir, status, t)


def _failed_checks_text(meta: dict) -> str:
    """The real reasons from metadata.json, so REPORT.txt and the debug screen can say what is wrong."""
    errors = [str(e) for e in meta.get("validation", {}).get("errors", [])]
    text = "the generated 3D shape failed its checks"
    return f"{text}: {'; '.join(errors)[:300]}" if errors else text


def category_from_name(name: str) -> str | None:
    """Category from a folder name ('jeans_001' -> 'jeans'); None = detect from the outline.

    Raises ReconstructionError for garment types that have no template yet (dress, jacket, ...)."""
    low = name.lower()
    for word, category in _NAME_CATEGORY:
        if word in low:
            return category
    for word in UNSUPPORTED_NAMES:
        if word in low:
            raise ReconstructionError(f"'{word}' is not supported yet (supported: {', '.join(CATEGORIES)})")
    return None


@dataclass
class BatchEntry:
    name: str
    result: Result | None  # None = skipped or failed
    message: str


def reconstruct_all(
    inputs_root: Path | None = None,
    out_root: Path | None = None,
    force: bool = False,
    preview: bool = True,
    groom: bool = True,
) -> list[BatchEntry]:
    """Build every sub-folder of data/wardrobe_inputs/ as data/wardrobe/<folder name>/.

    Unchanged items come from the cache; a folder that fails is reported and the rest continue."""
    root = Path(inputs_root) if inputs_root is not None else WARDROBE_INPUTS_DIR
    if not root.is_dir():
        raise ReconstructionError(f"input folder not found: {root}")
    entries: list[BatchEntry] = []
    report: dict[str, ItemReport] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            category = category_from_name(folder.name)
            res = reconstruct_garment(
                folder,
                category=category,
                item_id=folder.name,
                out_root=out_root,
                force=force,
                preview=preview,
                groom=groom,
            )
        except Exception as exc:  # noqa: BLE001 - one bad folder must never stop the others
            if not isinstance(exc, ReconstructionError):
                log.exception("%s: build crashed", folder.name)
            log.warning("%s: skipped: %s", folder.name, exc)
            entries.append(BatchEntry(folder.name, None, str(exc)))
            report[folder.name] = ItemReport(False, str(exc))
            continue
        msg = "cached" if res.cached else "built"
        if res.status != "valid":
            msg += f", status={res.status} (see {res.out_dir / 'metadata.json'})"
        entries.append(BatchEntry(folder.name, res, msg))
        meta = json.loads((res.out_dir / "metadata.json").read_text(encoding="utf-8"))
        valid = res.status == "valid"
        problem = "" if valid else _failed_checks_text(meta)
        report[folder.name] = ItemReport(valid, problem, meta.get("warnings", []))
    write_report(Path(out_root) if out_root is not None else WARDROBE_DIR, root, report)
    return entries
