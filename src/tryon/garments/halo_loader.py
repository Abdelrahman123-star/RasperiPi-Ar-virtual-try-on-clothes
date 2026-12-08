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
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tryon.body import BodyProfile
from tryon.garments.mesh import MAX_GARMENT_VERTICES, GarmentMesh, GarmentMetadata
from tryon.garments.skeleton import BONE_NAMES
from tryon.garments.textures import GarmentTexture
from tryon.reconstruct.geometry import DEFAULT_THICKNESS_M, pose_geometry
from tryon.reconstruct.gltf_io import HALO_FORMAT, read_halo_glb
from tryon.reconstruct.tshirt import TeeParams, fit_tee_to_body, scale_tee_params_xy

log = logging.getLogger(__name__)

SUPPORTED_CATEGORIES = ("tshirt",)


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


def load_halo_garment(
    item_dir: Path, profile: BodyProfile, allow_invalid: bool = False
) -> tuple[GarmentMesh, GarmentTexture]:
    """Load data/wardrobe/<item_id>/ as a renderer-ready (GarmentMesh, GarmentTexture)."""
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

    params = TeeParams.from_dict(ex["tee_params"])
    panel = g.panel
    size_k = 1.0
    fit = None
    if ex.get("fit_mode") == "fit_to_body":
        # No tape measurement: fit the photographed garment to this wearer's measured body
        # (shoulders, chest, hip line from the pose landmarks). Hash was checked on the stored panel.
        fit = fit_tee_to_body(params, float(ex["chest_flat_m"]), profile)
        params = scale_tee_params_xy(params, fit.kx, fit.ky)
        panel = panel.copy()
        panel[:, 0] *= np.float32(fit.kx)
        panel[:, 1] *= np.float32(fit.ky)
        size_k = float(np.sqrt(fit.kx * fit.ky))
    if fit is None and _profile_close(profile, ex.get("reference_profile", {})):
        positions, normals = g.positions, g.normals
    else:
        posed = pose_geometry(
            panel, g.indices, params, profile, float(ex.get("thickness_m", DEFAULT_THICKNESS_M))
        )
        positions, normals = posed.positions, posed.normals

    lo, hi = positions.min(axis=0), positions.max(axis=0)
    meta = GarmentMetadata(
        category=category,
        semantic_source="halo_reconstruct",
        calibration_status="photo_reconstruction",
        regions=("torso", "left_sleeve", "right_sleeve"),
        has_left_sleeve=True,
        has_right_sleeve=True,
        has_hem=True,
        has_neckline=True,
        source_vertex_count=v,
        source_triangle_count=len(g.indices),
        source_bounds_m=tuple(float(x) for x in (*lo, *hi)),
    )
    mesh = GarmentMesh(
        name=str(ex.get("item_id", item_dir.name)),
        garment_type=category,
        layer=int(ex.get("layer", 1)),
        normal_offset_m=0.0,
        positions=np.ascontiguousarray(positions, np.float32),
        normals=np.ascontiguousarray(normals, np.float32),
        uvs=np.stack([g.uvs[:, 0], 1.0 - g.uvs[:, 1]], axis=1).astype(np.float32),  # glTF v-down -> OpenGL
        bone_ids=ids.astype(np.uint8),
        bone_weights=w.astype(np.float32),
        indices=g.indices.reshape(-1).astype(np.uint32),
        ao=None,
        bind_arm_angle_deg=float(ex.get("bind_arm_angle_deg", params.bind_arm_angle_deg)),
        metadata=meta,
    )
    plain = np.median(g.texture_rgb[-4:].reshape(-1, 3), axis=0) / 255.0
    tex = GarmentTexture(
        name=f"{mesh.name}_photo",
        pattern="photo",
        rgb=np.ascontiguousarray(g.texture_rgb, np.uint8),
        dominant_color=tuple(float(c) for c in np.clip(plain / 0.85, 0.0, 1.0)),
        cache_path=glb_path,
    )
    log.info(
        "Loaded HALO garment %s (%d verts, %d tris, fit=%s, scale x%.3f, length %.1f cm) from %s",
        mesh.name,
        v,
        len(g.indices),
        ex.get("fit_mode", "measured"),
        size_k,
        (params.top_y_m - params.hem_y_m) * 100.0,
        glb_path,
    )
    return mesh, tex


def read_item_status(item_dir: Path) -> dict:
    """metadata.json of a generated item (status, warnings, validation) or {} if missing."""
    p = Path(item_dir) / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
