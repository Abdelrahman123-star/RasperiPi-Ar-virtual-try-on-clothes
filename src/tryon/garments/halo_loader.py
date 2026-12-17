"""Loader for HALO-generated garments (data/wardrobe/<item_id>/garment.glb).

Separate from glb_loader.py on purpose: generic downloaded GLBs need refitting, auto-skinning and
category guessing; HALO garments already carry runtime bone weights for the exact 11-bone
skeleton, a front|back photo atlas and their template parameters. This loader therefore:

* maps skin joints to runtime bones BY NAME and rejects any other skeleton;
* keeps the generated weights (top-2 per vertex, renormalized) - no auto-skinning;
* keeps the photo atlas and its UVs - no resizing or category assumptions;
* checks the vertex layout (outer shell, inner shell in the same order) and the panel hash;
* refits to the user's BodyProfile by re-running the same template wrap from the stored panel
  coordinates, so vertex i is still vertex i and its weights still apply.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from tryon.body import BodyProfile
from tryon.garments.mesh import MAX_GARMENT_VERTICES, GarmentMesh, GarmentMetadata
from tryon.garments.skeleton import BONE_NAMES
from tryon.garments.textures import GarmentTexture
from tryon.reconstruct.dress import DressParams, fit_dress_to_body, scale_dress_params_xy
from tryon.reconstruct.geometry import DEFAULT_THICKNESS_M, pose_geometry
from tryon.reconstruct.gltf_io import HALO_FORMAT, read_halo_glb
from tryon.reconstruct.trousers import TrouserParams, fit_trousers_to_body, scale_trouser_params_xy
from tryon.reconstruct.tshirt import FITTED_MAX_EASE_M, TeeParams, fit_tee_to_body, scale_tee_params_xy

log = logging.getLogger(__name__)

SUPPORTED_CATEGORIES = ("tshirt", "sweatshirt", "jeans", "jacket", "dress")
# renderer garment type per category: "pants" gets the hips/knees visibility rule and no torso morph
_RUNTIME_TYPE = {
    "tshirt": "tshirt",
    "sweatshirt": "longsleeve",
    "jeans": "pants",
    "jacket": "jacket",
    "dress": "dress",
}


class HaloGarmentError(ValueError):
    """The file is not a valid HALO garment (message says why)."""


def _profile_close(a: BodyProfile, b: dict) -> bool:
    da = asdict(a)
    return all(abs(float(da[k]) - float(b.get(k, np.nan))) < 1e-6 for k in da)


def _top2(joints: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-weights, axis=1)[:, :2]
    rows = np.arange(len(weights))[:, None]
    ids = joints[rows, order].astype(np.int64)
    w = weights[rows, order].astype(np.float64)
    s = w.sum(axis=1, keepdims=True)
    if np.any(s <= 1e-6):
        raise HaloGarmentError(f"{int(np.count_nonzero(s <= 1e-6))} vertices have no bone weight")
    w /= s
    ids[:, 1] = np.where(w[:, 1] <= 1e-6, ids[:, 0], ids[:, 1])
    return ids, w


def _visible_triangles(indices: np.ndarray, n_outer: int) -> np.ndarray:
    """Drop the inner shell: the body fills the garment, so it only ever showed up as a dark rim
    behind the neck. The opening rims (which join both shells) stay."""
    tri = np.asarray(indices).reshape(-1, 3)
    return tri[~np.all(tri >= n_outer, axis=1)].reshape(-1).astype(np.uint32)


def _rim_normals(normals: np.ndarray, n_outer: int) -> np.ndarray:
    """Only the opening rims still use inner-shell vertices. Their normals point the opposite way to the
    outer ones, so a rim triangle blended from n to -n had no defined direction and shaded at random."""
    out = np.array(normals, np.float32)
    out[n_outer:] = -out[n_outer:]
    return out


def load_halo_garment(
    item_dir: Path, profile: BodyProfile, allow_invalid: bool = False, groomed: bool = True
) -> tuple[GarmentMesh, GarmentTexture]:
    """Load data/wardrobe/<item_id>/ as a renderer-ready (GarmentMesh, GarmentTexture).

    groomed=False shows the raw photo texture without relief/material maps (before/after demo);
    garments built without grooming are always raw."""
    item_dir = Path(item_dir)
    glb_path = item_dir / "garment.glb" if item_dir.is_dir() else item_dir
    if not glb_path.exists():
        raise HaloGarmentError(f"no garment.glb in {item_dir}")
    try:
        g = read_halo_glb(glb_path)
    except (ValueError, KeyError, IndexError) as exc:
        raise HaloGarmentError(f"{glb_path}: {exc}") from exc
    ex = g.extras
    if ex.get("format") != HALO_FORMAT:
        raise HaloGarmentError(f"unsupported format {ex.get('format')!r}")
    category = ex.get("category")
    if category not in SUPPORTED_CATEGORIES:
        raise HaloGarmentError(f"category {category!r} is not supported yet")
    if ex.get("status") != "valid" and not allow_invalid:
        raise HaloGarmentError(f"garment status is {ex.get('status')!r}; see metadata.json validation errors")

    # Skeleton: exactly the 11 runtime bones, mapped by name (JOINTS_0 indexes skin.joints).
    names = g.joint_names
    if sorted(names) != sorted(BONE_NAMES) or len(names) != len(BONE_NAMES):
        raise HaloGarmentError(f"skin joints {names} do not match the runtime skeleton {list(BONE_NAMES)}")
    joint_to_bone = np.array([BONE_NAMES.index(n) for n in names], dtype=np.int64)

    v = len(g.positions)
    n_outer = int(ex.get("n_outer", -1))
    if v != 2 * n_outer:
        raise HaloGarmentError(f"vertex count {v} does not match the outer/inner layout (n_outer={n_outer})")
    if v > MAX_GARMENT_VERTICES:
        raise HaloGarmentError(f"{v} vertices exceeds the renderer budget {MAX_GARMENT_VERTICES}")
    if any(len(a) != v for a in (g.normals, g.uvs, g.joints, g.weights, g.panel)):
        raise HaloGarmentError("vertex attribute counts differ")
    if int(g.indices.max()) >= v:
        raise HaloGarmentError("triangle index out of range")
    if int(g.joints.max()) >= len(names):
        raise HaloGarmentError("JOINTS_0 references a joint outside the skin")
    digest = hashlib.sha256(np.ascontiguousarray(g.panel.astype(np.float32)).tobytes()).hexdigest()
    if digest != ex.get("panel_sha256"):
        raise HaloGarmentError("panel attribute hash mismatch (vertex order changed after export?)")

    ids, w = _top2(g.joints, g.weights)
    ids = joint_to_bone[ids]

    is_bottom = category == "jeans"
    is_dress = category == "dress"
    params: TeeParams | TrouserParams | DressParams
    if is_bottom:
        params = TrouserParams.from_dict(ex["trouser_params"])
    elif is_dress:
        params = DressParams.from_dict(ex["dress_params"])
    else:
        params = TeeParams.from_dict(ex["tee_params"])
    panel = g.panel
    size_k = 1.0
    kx = ky = None
    if ex.get("fit_mode") == "fit_to_body":
        # No tape measurement: fit the photographed garment to this wearer's measured body (pose
        # landmarks): T-shirt -> shoulders, chest, hip line; trousers -> hips (+ outline width), leg
        # length hip->knee->ankle. Hash was checked on the stored panel.
        if isinstance(params, TrouserParams):
            tfit = fit_trousers_to_body(params, profile)
            kx, ky = tfit.kx, tfit.ky
            params = scale_trouser_params_xy(params, kx, ky)
        elif isinstance(params, DressParams):  # waist on the waist, fitted bust, hem above the ankles
            kx, ky = fit_dress_to_body(params, profile)
            params = scale_dress_params_xy(params, kx, ky)
        else:
            fit = fit_tee_to_body(params, float(ex["chest_flat_m"]), profile)
            kx, ky = fit.kx, fit.ky
            params = scale_tee_params_xy(params, kx, ky)
        panel = panel.copy()
        panel[:, 0] *= np.float32(kx)
        panel[:, 1] *= np.float32(ky)
        size_k = float(np.sqrt(kx * ky))
    if kx is None and _profile_close(profile, ex.get("reference_profile", {})):
        positions, normals = g.positions, g.normals
    else:
        posed = pose_geometry(
            panel,
            g.indices,
            params,
            profile,
            float(ex.get("thickness_m", DEFAULT_THICKNESS_M)),
            max_ease_m=FITTED_MAX_EASE_M.get(category, math.inf),
        )
        positions, normals = posed.positions, posed.normals

    lo, hi = positions.min(axis=0), positions.max(axis=0)
    meta = GarmentMetadata(
        category=category,
        semantic_source="halo_reconstruct",
        calibration_status="photo_reconstruction",
        regions=(
            ("hips", "left_leg", "right_leg")
            if is_bottom
            else ("torso", "hips")
            if is_dress
            else ("torso", "left_sleeve", "right_sleeve")
        ),
        has_left_sleeve=not (is_bottom or is_dress),
        has_right_sleeve=not (is_bottom or is_dress),
        has_hem=True,
        has_neckline=not is_bottom,
        source_vertex_count=v,
        source_triangle_count=len(g.indices),
        source_bounds_m=tuple(float(x) for x in (*lo, *hi)),
    )
    mesh = GarmentMesh(
        name=str(ex.get("item_id", item_dir.name)),
        garment_type=_RUNTIME_TYPE[category],
        layer=int(ex.get("layer", 0 if is_bottom else 1)),
        normal_offset_m=0.0,
        positions=np.ascontiguousarray(positions, np.float32),
        normals=_rim_normals(normals, n_outer),
        uvs=np.stack([g.uvs[:, 0], 1.0 - g.uvs[:, 1]], axis=1).astype(np.float32),  # glTF v-down -> OpenGL
        bone_ids=ids.astype(np.uint8),
        bone_weights=w.astype(np.float32),
        indices=_visible_triangles(g.indices, n_outer),
        ao=None,
        bind_arm_angle_deg=float(ex.get("bind_arm_angle_deg", 17.5)),
        metadata=meta,
    )
    use_groom = groomed and g.raw_rgb is not None
    albedo = g.texture_rgb if (use_groom or g.raw_rgb is None) else g.raw_rgb
    plain = np.median(albedo[-4:].reshape(-1, 3), axis=0) / 255.0
    tex = GarmentTexture(
        name=f"{mesh.name}_{'groomed' if use_groom else 'photo'}",
        pattern="photo",
        rgb=np.ascontiguousarray(albedo, np.uint8),
        dominant_color=tuple(float(c) for c in np.clip(plain / 0.85, 0.0, 1.0)),
        cache_path=glb_path,
        normal_rgb=None
        if not use_groom or g.normal_rgb is None
        else np.ascontiguousarray(g.normal_rgb, np.uint8),
        orm_rgb=None if not use_groom or g.orm_rgb is None else np.ascontiguousarray(g.orm_rgb, np.uint8),
    )
    log.info(
        "Loaded HALO garment %s (%d verts, %d tris, fit=%s, scale x%.3f, length %.1f cm) from %s",
        mesh.name,
        v,
        len(g.indices),
        ex.get("fit_mode", "measured"),
        size_k,
        ((params.waist_y_m if isinstance(params, TrouserParams) else params.top_y_m) - params.hem_y_m)
        * 100.0,
        glb_path,
    )
    return mesh, tex


def read_item_status(item_dir: Path) -> dict:
    """metadata.json of a generated item (status, warnings, validation) or {} if missing."""
    p = Path(item_dir) / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


LAYER_TOP_OFFSET_M = 0.004  # top moves out along its normals (renderer offset)
LAYER_TUCK_M = 0.008  # bottom's waist region moves in toward the body axis (geometry)
LAYER_OUTER_OFFSET_M = 0.010  # outer layer (jacket) extra offset over a T-shirt (thick fabric)


def layer_outfit(meshes: list[GarmentMesh]) -> list[GarmentMesh]:
    """Separate a top worn over a bottom so they never z-fight or poke through each other.

    Both garments hug the hips with the same minimum ease, so they can lie 1-2 mm apart and the
    depth test flickers between them. With both present the top moves out by LAYER_TOP_OFFSET_M and
    the bottom's part above the hip line is pulled in by LAYER_TUCK_M (hidden under the top
    anyway). The bottom is moved in geometry, not with a negative normal offset: that would push its
    inner shell (plain inside colour) out through the photo-textured outer shell.
    """
    layers = {m.layer for m in meshes}
    if len(layers) < 2:
        return list(meshes)
    has_bottom = 0 in layers
    has_mid = any(0 < layer < 2 for layer in layers)
    out = []
    for m in meshes:
        if m.layer > 0:
            off = LAYER_TOP_OFFSET_M if has_bottom else 0.0
            if m.layer >= 2 and has_mid:  # jacket over a T-shirt
                off += LAYER_OUTER_OFFSET_M
            out.append(replace(m, normal_offset_m=m.normal_offset_m + off) if off else m)
            continue
        if not has_bottom:
            out.append(m)
            continue
        if m.layer < 0 or m.garment_type not in ("pants", "shorts"):
            out.append(m)
            continue
        pos = m.positions.astype(np.float64).copy()
        y = pos[:, 1]  # bind pose: hip joints at y = 0
        w = np.clip((y + 0.10) / 0.10, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)  # smoothstep: full tuck from the hip line up, none at the crotch
        r = np.hypot(pos[:, 0], pos[:, 2])
        k = np.maximum(r - LAYER_TUCK_M * w, 0.5 * r) / np.maximum(r, 1e-9)
        pos[:, 0] *= k
        pos[:, 2] *= k
        out.append(replace(m, positions=pos.astype(np.float32)))
    return out
