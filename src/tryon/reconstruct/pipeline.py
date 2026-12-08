"""Two flat-lay photos (front + back) -> rigged, textured HALO T-shirt in data/wardrobe/<item_id>/.

Runs fully offline with OpenCV/NumPy/Pillow. Nothing here is sent to any server.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tryon.body import BodyProfile
from tryon.config import PROJECT_ROOT
from tryon.garments.skeleton import BONE_NAMES, GarmentRig, default_body_profile
from tryon.reconstruct.cloth import build_cloth, write_cloth
from tryon.reconstruct.geometry import DEFAULT_THICKNESS_M, build_topology, pose_geometry
from tryon.reconstruct.gltf_io import HALO_FORMAT, HaloGlb, write_halo_glb
from tryon.reconstruct.images import (
    align_back_to_front,
    load_photo_rgb,
    segment_garment,
    to_working_size,
    upright_rotation,
    validate_photo,
)
from tryon.reconstruct.landmarks import TeeLandmarks, detect_tee_landmarks
from tryon.reconstruct.panels import build_panel_mesh, front_neckline_y
from tryon.reconstruct.texture import build_atlas
from tryon.reconstruct.tshirt import (
    FIT_EASE_FLAT_M,
    WrapResult,
    build_tee_params,
    fit_chest_flat_m,
    tee_weights,
)
from tryon.reconstruct.validate import validate_tee

log = logging.getLogger(__name__)

WARDROBE_DIR = PROJECT_ROOT / "data" / "wardrobe"
PIPELINE_VERSION = 1
PANEL_SPACING_M = 0.012
# Flat chest width (armpit to armpit) per size: rough retail averages, used only when the user gives
# no measurement. Marked as an estimate in metadata.json.
SIZE_CHEST_FLAT_CM = {"XS": 46.0, "S": 49.0, "M": 52.0, "L": 55.0, "XL": 58.0, "XXL": 61.0}
_PHOTO_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


class ReconstructionError(RuntimeError):
    """Raised with a user-readable message when the photos cannot produce a valid garment."""


@dataclass
class ScaleInput:
    chest_width_cm: float | None = None
    length_cm: float | None = None
    size: str | None = None  # label size; only used when given and no measurement


@dataclass
class Result:
    item_id: str
    out_dir: Path
    status: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    cached: bool = False


def find_photo_pair(input_dir: Path) -> tuple[Path, Path]:
    def pick(stem: str) -> Path:
        hits = sorted(
            p
            for p in input_dir.iterdir()
            # "front.jpg.jpeg" (extension added twice by Windows) is accepted too
            if p.is_file() and p.name.lower().split(".")[0] == stem and p.suffix.lower() in _PHOTO_EXT
        )
        if not hits:
            raise ReconstructionError(f"no '{stem}.jpg/.png' photo in {input_dir}")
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


def _prepare(path: Path) -> tuple[np.ndarray, dict]:
    rgb, _ = to_working_size(load_photo_rgb(path))
    chk = validate_photo(rgb)
    if not chk.ok:
        raise ReconstructionError(f"{path.name}: " + "; ".join(chk.errors))
    return rgb, {"errors": chk.errors, "warnings": chk.warnings, "metrics": chk.metrics}


def reconstruct_tshirt(
    input_dir: Path,
    item_id: str | None = None,
    scale: ScaleInput | None = None,
    out_root: Path | None = None,
    force: bool = False,
    preview: bool = True,
) -> Result:
    scale = scale or ScaleInput()
    front_p, back_p = find_photo_pair(Path(input_dir))
    settings = {"version": PIPELINE_VERSION, "scale": asdict(scale), "category": "tshirt"}
    digest = _sha256([front_p, back_p], settings)
    item_id = item_id or f"tee_{digest[:10]}"
    out_dir = (out_root or WARDROBE_DIR) / item_id
    meta_path = out_dir / "metadata.json"
    if not force and meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("input_sha256") == digest and (out_dir / "garment.glb").exists():
            return Result(
                item_id, out_dir, old.get("status", "unknown"), old.get("timings_ms", {}), cached=True
            )

    t: dict[str, float] = {}

    def tick(name: str, t0: float) -> float:
        now = time.perf_counter()
        t[name] = round((now - t0) * 1000.0, 1)
        return now

    t0 = t_start = time.perf_counter()
    front, front_chk = _prepare(front_p)
    back, back_chk = _prepare(back_p)
    t0 = tick("load_validate", t0)

    seg_f = segment_garment(front)
    seg_b = segment_garment(back)
    for name, seg in (("front", seg_f), ("back", seg_b)):
        if not seg.check.ok:
            raise ReconstructionError(f"{name} photo segmentation failed: " + "; ".join(seg.check.errors))
    # a photo taken sideways is rotated upright (the sleeve band must be at the top)
    for name in ("front", "back"):
        seg = seg_f if name == "front" else seg_b
        k = upright_rotation(seg.mask)
        if k:
            if name == "front":
                front = np.ascontiguousarray(np.rot90(front, k))
                seg_f.mask = np.ascontiguousarray(np.rot90(seg_f.mask, k))
            else:
                back = np.ascontiguousarray(np.rot90(back, k))
                seg_b.mask = np.ascontiguousarray(np.rot90(seg_b.mask, k))
    t0 = tick("segmentation", t0)

    al = align_back_to_front(seg_f.mask, back, seg_b.mask)
    warnings: list[str] = list(front_chk["warnings"]) + list(back_chk["warnings"])
    warnings += seg_f.check.warnings + seg_b.check.warnings
    if al.iou < 0.80:
        raise ReconstructionError(
            f"front and back outlines do not match (IoU {al.iou:.2f}); are both photos of the same T-shirt?"
        )
    if al.iou < 0.92:
        warnings.append(f"front/back outline match is weak (IoU {al.iou:.2f})")
    t0 = tick("alignment", t0)

    lm = detect_tee_landmarks(seg_f.mask, cv2.cvtColor(front, cv2.COLOR_RGB2GRAY))
    low = {k: v for k, v in lm.confidence.items() if v < 0.5}
    if low:
        warnings.append(
            "low-confidence landmarks: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(low.items()))
        )
    px = measure_px(seg_f.mask, lm)
    s, scale_src = resolve_scale(px, scale, default_body_profile())
    measurements = {k.replace("_px", "_cm"): round(v * s * 100.0, 1) for k, v in px.items()}
    t0 = tick("landmarks", t0)

    pm = build_panel_mesh(seg_f.mask, lm, PANEL_SPACING_M / s)
    params = build_tee_params(seg_f.mask, lm, s, lambda x: front_neckline_y(lm, x))
    geo = build_topology(pm, params)
    t0 = tick("panels", t0)

    ref_profile = default_body_profile()
    posed = pose_geometry(geo.panel, geo.indices, params, ref_profile)
    t0 = tick("geometry", t0)

    atlas = build_atlas(front, seg_f.mask, al.back_rgb, al.back_mask)
    n = geo.n_outer
    side = geo.panel[:n, 2]
    uv_outer = atlas.uv(geo.pts_px[:n], side)
    uvs = np.concatenate([uv_outer, atlas.plain_uv(n)])
    t0 = tick("texture", t0)

    xy = geo.panel[:n, :2].astype(np.float64)
    wrap = WrapResult(posed.positions[:n], posed.beta, posed.sleeve_s, posed.chest_ease_m)
    ids2, w2 = tee_weights(xy, wrap, params, ref_profile)
    ids2 = np.concatenate([ids2, ids2])
    w2 = np.concatenate([w2, w2])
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

    out_dir.mkdir(parents=True, exist_ok=True)
    inp = out_dir / "input"
    inp.mkdir(exist_ok=True)
    for p, stem in ((front_p, "front"), (back_p, "back")):
        dst = inp / f"{stem}{p.suffix.lower()}"
        if p.resolve() != dst.resolve():
            shutil.copy2(p, dst)  # copies only; the user's original files are never modified

    rig = GarmentRig(ref_profile, params.bind_arm_angle_deg)
    joints4 = np.zeros((len(ids2), 4), np.uint8)
    joints4[:, :2] = ids2
    weights4 = np.zeros((len(ids2), 4), np.float32)
    weights4[:, :2] = w2
    panel_hash = hashlib.sha256(np.ascontiguousarray(geo.panel).tobytes()).hexdigest()
    top_dist = (
        np.where(
            side > 0,
            np.interp(xy[:, 0], params.top_x, params.top_front),
            np.interp(xy[:, 0], params.top_x, params.top_back),
        )
        - xy[:, 1]
    )
    cloth = build_cloth(geo.panel, geo.indices, n, ids2[:n], w2[:n], top_dist)
    status = "valid" if rep.ok else "invalid"
    extras = {
        "format": HALO_FORMAT,
        "item_id": item_id,
        "category": "tshirt",
        "status": status,
        "n_outer": n,
        "thickness_m": DEFAULT_THICKNESS_M,
        "panel_sha256": panel_hash,
        "bind_arm_angle_deg": params.bind_arm_angle_deg,
        "reference_profile": asdict(ref_profile),
        "tee_params": params.to_dict(),
        "layer": 1,
        "fit_mode": scale_src["fit_mode"],
        "chest_flat_m": float(px["chest_flat_px"] * s),
        "fit_ease_flat_m": FIT_EASE_FLAT_M,
    }
    write_halo_glb(
        out_dir / "garment.glb",
        HaloGlb(
            positions=posed.positions,
            normals=posed.normals,
            uvs=uvs,
            joints=joints4,
            weights=weights4,
            panel=geo.panel,
            indices=geo.indices.reshape(-1, 3),
            joint_names=list(BONE_NAMES),
            bind_frames=rig.bind_frames,
            inverse_bind=rig.inv_bind_frames,
            texture_rgb=atlas.rgb,
            extras=extras,
        ),
    )
    write_cloth(out_dir, cloth)
    Image.fromarray(atlas.front_rgba, "RGBA").save(out_dir / "texture_front.png")
    Image.fromarray(atlas.back_rgba, "RGBA").save(out_dir / "texture_back.png")
    t0 = tick("export", t0)

    lm_cm = {
        "hps_distance_cm": round(abs(lm.hps_right[0] - lm.hps_left[0]) * s * 100.0, 1),
        "sleeve_length_left_cm": round(params.sleeve_l.length_m * 100.0, 1),
        "sleeve_length_right_cm": round(params.sleeve_r.length_m * 100.0, 1),
        "front_neck_drop_cm": round(
            (lm.front_neck_y - 0.5 * (lm.hps_left[1] + lm.hps_right[1])) * s * 100.0, 1
        ),
    }
    meta = {
        "format": HALO_FORMAT,
        "item_id": item_id,
        "category": "tshirt",
        "status": status,
        "pipeline_version": PIPELINE_VERSION,
        "input_sha256": digest,
        "inputs": {"front": front_p.name, "back": back_p.name, "copied_to": "input/"},
        "scale": {"m_per_px": s, **scale_src},
        "measurements_cm": {**measurements, **lm_cm},
        "measurement_source": "photo outline x scale (estimate if the scale is an estimate)",
        "landmarks_px": lm.to_dict(),
        "photo_checks": {"front": front_chk, "back": back_chk},
        "alignment_iou": round(al.iou, 4),
        "texture": {
            "atlas": list(atlas.rgb.shape),
            "back_gain": atlas.back_gain,
            "plain_rgb": atlas.plain_rgb,
        },
        "mesh": {
            "vertices": len(posed.positions),
            "triangles": len(geo.indices),
            "n_outer": n,
            "chest_ease_m": posed.chest_ease_m,
        },
        "inferred_not_observed": [
            "3D depth/ellipse of the torso and sleeves (template + body profile)",
            "fabric thickness (constant 1.5 mm)",
            "inner surface colour (plain, 85 % of the median front colour)",
            "seam positions on the side (outline edge assumed to be the side seam/fold)",
            "cloth material values (knit_cotton preset estimate)",
        ],
        "validation": rep.to_dict(),
        "warnings": warnings,
        "timings_ms": t,
    }
    if preview:
        try:
            from tryon.reconstruct.preview import render_preview

            render_preview(out_dir, out_dir / "preview.png")
            t0 = tick("preview", t0)
        except Exception as exc:  # noqa: BLE001 - preview needs an OpenGL context; never fail the item for it
            meta["warnings"].append(f"preview not rendered: {exc}")
    t["total"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    meta_path.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    if not rep.ok:
        log.error("Generated garment failed validation: %s", rep.errors)
    return Result(item_id, out_dir, status, t)
