"""Pure-Python glTF 2.0 (.glb) garment loader with decimation, BodyProfile fitting, and auto-skinning.

Zero extra dependencies (uses stdlib struct/json + numpy). Produces a standard GarmentMesh that
plugs directly into the .npz disk cache and our 11-bone GPU vertex-shader skinning pipeline.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import struct
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tryon.body import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyProfile,
)
from tryon.config import PROJECT_ROOT
from tryon.garments.fitting import metadata_from_regions
from tryon.garments.mesh import (
    MAX_GARMENT_VERTICES,
    GarmentMesh,
    GarmentSpec,
    load_garment_spec,
)
from tryon.garments.skeleton import (
    BONE_L_FOREARM,
    BONE_L_UPPER_ARM,
    BONE_PELVIS,
    BONE_R_FOREARM,
    BONE_R_UPPER_ARM,
    BONE_SPINE,
    build_bind_joints,
)
from tryon.garments.textures import (
    DEFAULT_TEXTURE_CACHE_DIR,
    MAX_TEXTURE_SIZE,
    GarmentTexture,
)

log = logging.getLogger(__name__)

_GLB_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_COMP_DTYPES: dict[int, Any] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS: dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


@dataclass
class _RawPart:
    role: str  # "collar", "body_front", "body_back", "sleeve_left", "sleeve_right", "generic"
    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    indices: np.ndarray  # (T*3,) uint32
    uvs: np.ndarray | None = None  # (V, 2) float32 (OpenGL v=1 top)


_UNSUPPORTED_GEOM_EXTENSIONS = frozenset({"KHR_draco_mesh_compression", "EXT_meshopt_compression"})


def _parse_glb(path: Path) -> tuple[dict[str, Any], memoryview]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"File too small to be a valid .glb: {path}")
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"Unsupported glTF binary header in {path} (magic={magic!r}, version={version})")

    j_len, j_type = struct.unpack_from("<II", data, 12)
    if j_type != _CHUNK_JSON:
        raise ValueError(f"Missing JSON chunk in {path}")
    gltf: dict[str, Any] = json.loads(data[20 : 20 + j_len].decode("utf-8"))
    req_ext = set(gltf.get("extensionsRequired") or [])
    blocked = req_ext & _UNSUPPORTED_GEOM_EXTENSIONS
    if blocked:
        raise ValueError(f"Unsupported compressed glTF geometry extensions in {path}: {sorted(blocked)}")

    bin_hdr = 20 + j_len
    if bin_hdr + 8 > len(data):
        raise ValueError(f"Missing BIN chunk in {path}")
    b_len, b_type = struct.unpack_from("<II", data, bin_hdr)
    if b_type != _CHUNK_BIN:
        raise ValueError(f"Expected BIN chunk in {path}")
    return gltf, memoryview(data)[bin_hdr + 8 : bin_hdr + 8 + b_len]


def _read_accessor(gltf: dict[str, Any], blob: memoryview, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMP_DTYPES[acc["componentType"]])
    comps = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_bytes = comps * dtype.itemsize

    if stride == 0 or stride == elem_bytes:
        raw = np.frombuffer(blob[offset : offset + count * elem_bytes], dtype=dtype)
        arr = raw.reshape((count, comps)) if comps > 1 else raw
        return arr.copy()

    out = np.empty((count, comps) if comps > 1 else (count,), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        val = np.frombuffer(blob[start : start + elem_bytes], dtype=dtype)
        out[i] = val if comps > 1 else val[0]
    return out


def _infer_role(node_path: str, positions: np.ndarray) -> str:
    lower = node_path.lower()
    if "rib" in lower or "collar" in lower or "neck" in lower:
        return "collar"
    if "sleeve" in lower or "arm" in lower:
        return "sleeve_left" if float(np.mean(positions[:, 0])) >= 0.0 else "sleeve_right"
    if "front" in lower:
        return "body_front"
    if "back" in lower:
        return "body_back"
    return "generic"


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Build 4x4 row-major transform matrix from glTF node `matrix` or TRS properties."""
    if "matrix" in node:
        # glTF stores 4x4 matrices column-major; transpose to row-major.
        return np.asarray(node["matrix"], dtype=np.float32).reshape((4, 4)).T.copy()
    m = np.eye(4, dtype=np.float32)
    s = node.get("scale", [1.0, 1.0, 1.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    t = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    rot = np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )
    rot[:, 0] *= float(s[0])
    rot[:, 1] *= float(s[1])
    rot[:, 2] *= float(s[2])
    m[:3, :3] = rot
    m[:3, 3] = [float(t[0]), float(t[1]), float(t[2])]
    return m


def _walk_mesh_nodes(gltf: dict[str, Any]) -> list[tuple[int, str, np.ndarray]]:
    """Return (mesh_index, ancestor_name_path, world_4x4) for every mesh node in the glTF scene."""
    nodes = gltf.get("nodes", [])
    ident = np.eye(4, dtype=np.float32)
    if not nodes:
        return [(i, m.get("name", ""), ident) for i, m in enumerate(gltf.get("meshes", []))]

    has_parent: set[int] = set()
    for n in nodes:
        has_parent.update(n.get("children", []))
    roots = [i for i in range(len(nodes)) if i not in has_parent]

    found: list[tuple[int, str, np.ndarray]] = []

    def _visit(idx: int, path: str, parent_mat: np.ndarray) -> None:
        node = nodes[idx]
        cur = f"{path}/{node.get('name', '')}"
        world_mat = (parent_mat @ _node_local_matrix(node)).astype(np.float32)
        if "mesh" in node:
            found.append((int(node["mesh"]), cur, world_mat))
        for child in node.get("children", []):
            _visit(int(child), cur, world_mat)

    for r in roots:
        _visit(r, "", ident)
    return found


def _extract_raw_parts(gltf: dict[str, Any], blob: memoryview) -> list[_RawPart]:
    """Read all primitives (applying node transforms & TEXCOORD_0) and drop inner-shell dupes."""
    candidates: list[_RawPart] = []
    for mesh_idx, path, world_mat in _walk_mesh_nodes(gltf):
        mesh_def = gltf["meshes"][mesh_idx]
        rot_scale = world_mat[:3, :3]
        trans = world_mat[:3, 3]
        for prim in mesh_def.get("primitives", []):
            attrs = prim["attributes"]
            if "POSITION" not in attrs:
                continue
            pos_raw = _read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float32)
            pos = (pos_raw @ rot_scale.T + trans[None, :]).astype(np.float32)
            if "NORMAL" in attrs:
                nrm_raw = _read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float32)
                nrm = (nrm_raw @ rot_scale.T).astype(np.float32)
                n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = np.where(
                    n_len > 1e-6, nrm / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], np.float32)
                )
            else:
                nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pos), 1))
            uvs: np.ndarray | None = None
            if "TEXCOORD_0" in attrs:
                uv_raw = _read_accessor(gltf, blob, attrs["TEXCOORD_0"]).astype(np.float32)
                if uv_raw.ndim == 2 and uv_raw.shape[1] >= 2:
                    # glTF uses v=0 at top; flip to OpenGL v=1 at top to match GarmentRenderPass.
                    uvs = np.stack([uv_raw[:, 0], 1.0 - uv_raw[:, 1]], axis=1).astype(np.float32)
            if "indices" in prim:
                idx = _read_accessor(gltf, blob, prim["indices"]).astype(np.uint32).reshape(-1)
            else:
                idx = np.arange(len(pos), dtype=np.uint32)
            candidates.append(_RawPart(_infer_role(path, pos), pos, nrm, idx, uvs=uvs))

    kept: list[_RawPart] = []
    for part in candidates:
        mean_p = part.positions.mean(axis=0)
        mean_n = part.normals.mean(axis=0)
        is_inner_dup = False
        for prev in kept:
            if len(prev.positions) != len(part.positions):
                continue
            if float(np.linalg.norm(prev.positions.mean(axis=0) - mean_p)) < 0.01:
                prev_n = prev.normals.mean(axis=0)
                if float(np.dot(prev_n, mean_n)) < -0.3 * max(
                    float(np.linalg.norm(prev_n) * np.linalg.norm(mean_n)), 1e-6
                ):
                    is_inner_dup = True
                    break
        if not is_inner_dup:
            kept.append(part)
    return kept


def _strip_inner_lining_triangles(part: _RawPart) -> _RawPart:
    """Remove 1 mm inner-lining triangles from double-sided tubular parts (sleeves & collar)."""
    if part.role not in ("sleeve_left", "sleeve_right", "collar"):
        return part
    tris = part.indices.reshape(-1, 3)
    if len(tris) < 10:
        return part
    centers = part.positions[tris].mean(axis=1)
    fn = np.cross(
        part.positions[tris[:, 1]] - part.positions[tris[:, 0]],
        part.positions[tris[:, 2]] - part.positions[tris[:, 0]],
    )
    if part.role in ("sleeve_left", "sleeve_right"):
        c0 = part.positions.mean(axis=0)
        _, _, vh = np.linalg.svd(part.positions - c0, full_matrices=False)
        axis = vh[0]
        rel = centers - c0
        rad = rel - np.sum(rel * axis, axis=1, keepdims=True) * axis
    else:
        c0 = np.array(
            [
                float(part.positions[:, 0].mean()),
                float(part.positions[:, 1].mean()),
                float(part.positions[:, 2].mean()),
            ],
            dtype=np.float32,
        )
        rad = centers - c0
        rad[:, 1] = 0.0

    dots = np.sum(fn * rad, axis=1)
    outward = dots >= 0.0
    inward = dots < 0.0
    # Only strip if the part is genuinely double-sided (both shells ~35-65% of triangles).
    if outward.sum() < 0.30 * len(tris) or inward.sum() < 0.30 * len(tris):
        return part

    kept_tris = tris[outward]
    used, inv = np.unique(kept_tris.reshape(-1), return_inverse=True)
    return _RawPart(
        role=part.role,
        positions=part.positions[used].copy(),
        normals=part.normals[used].copy(),
        indices=inv.astype(np.uint32),
        uvs=part.uvs[used].copy() if part.uvs is not None else None,
    )


def _recompute_normals(positions: np.ndarray, indices: np.ndarray, ref_normals: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    face_n = np.cross(
        positions[tris[:, 1]] - positions[tris[:, 0]], positions[tris[:, 2]] - positions[tris[:, 0]]
    )
    for k in range(3):
        np.add.at(normals, tris[:, k], face_n)
    # Keep orientation consistent with averaged source normals.
    flip = np.sum(normals * ref_normals, axis=1) < 0.0
    normals[flip] = -normals[flip]

    # Weld normals across duplicate UV-seam vertices sharing the same 3D position (<= 0.5 mm)
    # so shoulder/sleeve UV borders never show hard lighting crease lines.
    if len(positions) > 0:
        origin = positions.min(axis=0)
        q = np.round((positions - origin) / 0.0005).astype(np.int64)
        packed = (q[:, 0] << 40) ^ (q[:, 1] << 20) ^ q[:, 2]
        _, inv = np.unique(packed, return_inverse=True)
        n_grp = int(inv.max()) + 1
        if n_grp < len(positions):
            welded = np.zeros((n_grp, 3), dtype=np.float32)
            for c in range(3):
                welded[:, c] = np.bincount(inv, weights=normals[:, c], minlength=n_grp)
            normals = welded[inv]

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(norms > 1e-6, norms, 1.0)
    out = normals / safe
    out[norms[:, 0] <= 1e-6] = ref_normals[norms[:, 0] <= 1e-6]
    return out.astype(np.float32)


def _subdivide_phong_once(part: _RawPart) -> _RawPart:
    """1-to-4 Phong midpoint subdivision for low-poly .glb meshes (<= 4500 verts -> ~15k verts).

    Curves blocky 5-6 cm sleeve polygons into smooth cylinders while keeping UV seams crack-free
    because normals are pre-welded across identical 3D positions.
    """
    n_v = len(part.positions)
    tris = part.indices.reshape(-1, 3)
    n_t = len(tris)
    if n_v > 4500 or n_t > 8500 or n_t < 10:
        return part

    # Build unique undirected edges (min_id, max_id) preserving UV-seam splits cleanly.
    e01 = np.sort(tris[:, [0, 1]], axis=1)
    e12 = np.sort(tris[:, [1, 2]], axis=1)
    e20 = np.sort(tris[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20]).astype(np.int64)
    edge_keys = (all_edges[:, 0] << 32) | all_edges[:, 1]
    uniq_keys, first_idx, inv = np.unique(edge_keys, return_index=True, return_inverse=True)
    n_e = len(uniq_keys)
    if n_v + n_e > MAX_GARMENT_VERTICES:
        return part

    u_edges = all_edges[first_idx]
    ia, ib = u_edges[:, 0], u_edges[:, 1]
    pa, pb = part.positions[ia], part.positions[ib]
    na, nb = part.normals[ia], part.normals[ib]

    # Phong tessellation midpoint: project linear midpoint gently onto endpoint tangent planes.
    mid = 0.5 * (pa + pb)
    proj_a = mid - np.sum((mid - pa) * na, axis=1, keepdims=True) * na
    proj_b = mid - np.sum((mid - pb) * nb, axis=1, keepdims=True) * nb
    mid_pos = (0.65 * mid + 0.35 * 0.5 * (proj_a + proj_b)).astype(np.float32)

    mid_nrm = na + nb
    n_len = np.linalg.norm(mid_nrm, axis=1, keepdims=True)
    mid_nrm = np.where(n_len > 1e-6, mid_nrm / np.maximum(n_len, 1e-6), na).astype(np.float32)

    new_pos = np.vstack([part.positions, mid_pos]).astype(np.float32)
    new_nrm = np.vstack([part.normals, mid_nrm]).astype(np.float32)
    new_uvs: np.ndarray | None = None
    if part.uvs is not None:
        mid_uv = (0.5 * (part.uvs[ia] + part.uvs[ib])).astype(np.float32)
        new_uvs = np.vstack([part.uvs, mid_uv]).astype(np.float32)

    m01 = (inv[:n_t] + n_v).astype(np.uint32)
    m12 = (inv[n_t : 2 * n_t] + n_v).astype(np.uint32)
    m20 = (inv[2 * n_t :] + n_v).astype(np.uint32)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    new_tris = np.vstack(
        [
            np.stack([v0, m01, m20], axis=1),
            np.stack([v1, m12, m01], axis=1),
            np.stack([v2, m20, m12], axis=1),
            np.stack([m01, m12, m20], axis=1),
        ]
    ).astype(np.uint32)
    final_nrm = _recompute_normals(new_pos, new_tris.reshape(-1), new_nrm)
    return _RawPart(part.role, new_pos, final_nrm, new_tris.reshape(-1), uvs=new_uvs)


def _decimate_part(part: _RawPart, cell_size_m: float) -> _RawPart:
    """Fast Rossignac-Borrel spatial voxel clustering decimation (pure numpy)."""
    if cell_size_m <= 1e-6 or len(part.positions) < 200:
        return part
    origin = part.positions.min(axis=0)
    keys = np.floor((part.positions - origin) / cell_size_m).astype(np.int64)
    # Pack 3D voxel coords into a single 64-bit sort key for fast np.unique clustering.
    packed = (keys[:, 0] << 40) ^ (keys[:, 1] << 20) ^ keys[:, 2]
    _, inverse = np.unique(packed, return_inverse=True)
    n_new = int(inverse.max()) + 1

    counts = np.bincount(inverse, minlength=n_new).astype(np.float32)[:, None]
    new_pos = np.zeros((n_new, 3), dtype=np.float32)
    new_nrm = np.zeros((n_new, 3), dtype=np.float32)
    for c in range(3):
        new_pos[:, c] = np.bincount(inverse, weights=part.positions[:, c], minlength=n_new)
        new_nrm[:, c] = np.bincount(inverse, weights=part.normals[:, c], minlength=n_new)
    new_pos /= np.maximum(counts, 1.0)
    new_uvs: np.ndarray | None = None
    if part.uvs is not None:
        new_uvs = np.zeros((n_new, 2), dtype=np.float32)
        for c in range(2):
            new_uvs[:, c] = np.bincount(inverse, weights=part.uvs[:, c], minlength=n_new)
        new_uvs /= np.maximum(counts, 1.0)
    n_len = np.linalg.norm(new_nrm, axis=1, keepdims=True)
    new_nrm = np.where(n_len > 1e-6, new_nrm / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], np.float32))

    tris = inverse[part.indices].reshape(-1, 3)
    valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    new_idx = tris[valid].reshape(-1).astype(np.uint32)
    if len(new_idx) == 0:
        return part
    final_nrm = _recompute_normals(new_pos, new_idx, new_nrm.astype(np.float32))
    return _RawPart(part.role, new_pos, final_nrm, new_idx, uvs=new_uvs)


def _decimate_to_budget(parts: list[_RawPart], target_vertices: int) -> list[_RawPart]:
    """Choose a spatial cell size so total vertices across all parts stay <= target_vertices."""
    budget = min(target_vertices, MAX_GARMENT_VERTICES)
    total = sum(len(p.positions) for p in parts)
    if total <= budget:
        return parts

    all_pos = np.concatenate([p.positions for p in parts], axis=0)
    extent = float(np.max(np.ptp(all_pos, axis=0)))
    cell = max(extent / 180.0, 0.002)
    result = parts
    for _ in range(10):
        result = [_decimate_part(p, cell) for p in parts]
        cur_total = sum(len(p.positions) for p in result)
        if cur_total <= budget:
            break
        cell *= math.sqrt(cur_total / max(budget * 0.90, 1.0))
    return result


def _fit_parts_to_profile(
    parts: list[_RawPart], spec: GarmentSpec, profile: BodyProfile
) -> tuple[float, float]:
    """Scale and center raw .glb parts in place to match our A-pose bind skeleton (meters).

    Returns (torso_half_width_m, shoulder_y_m) for continuous armhole skinning.
    """
    body_parts = [p for p in parts if p.role in ("body_front", "body_back")]
    all_pos = np.concatenate([p.positions for p in parts], axis=0)
    y_min = float(all_pos[:, 1].min())
    y_max = float(all_pos[:, 1].max())
    if body_parts:
        ref_pos = np.concatenate([p.positions for p in body_parts], axis=0)
        src_half_w = max(0.5 * float(ref_pos[:, 0].max() - ref_pos[:, 0].min()), 1e-3)
    else:
        # Single-mesh garment (e.g. A/T-pose long-sleeve shirt): measure torso width from bottom 22%
        # within central torso bounds (excluding low-hanging sleeve cuffs).
        ref_pos = all_pos
        y_span = max(y_max - y_min, 1e-6)
        x_mid = 0.5 * float(all_pos[:, 0].min() + all_pos[:, 0].max())
        lower_band = all_pos[
            (all_pos[:, 1] <= y_min + 0.22 * y_span) & (np.abs(all_pos[:, 0] - x_mid) <= 0.42 * y_span)
        ]
        if len(lower_band) < 16:
            lower_band = all_pos[all_pos[:, 1] <= y_min + 0.22 * y_span]
        src_half_w = max(0.5 * float(lower_band[:, 0].max() - lower_band[:, 0].min()), 1e-6)

    x_center = 0.5 * float(ref_pos[:, 0].min() + ref_pos[:, 0].max())
    z_center = 0.5 * float(ref_pos[:, 2].min() + ref_pos[:, 2].max())
    src_d = max(float(ref_pos[:, 2].max() - ref_pos[:, 2].min()), 1e-3)

    # Measure actual shoulder seam height (outer upper body within torso width, not collar tip).
    outer_mask = (
        (np.abs(ref_pos[:, 0] - x_center) > 0.65 * src_half_w)
        & (np.abs(ref_pos[:, 0] - x_center) <= 1.15 * src_half_w)
        & (ref_pos[:, 1] > y_min + 0.68 * (y_max - y_min))
    )
    outer_upper = ref_pos[outer_mask]
    y_sh_src = float(np.percentile(outer_upper[:, 1], 95)) if len(outer_upper) > 20 else y_max
    src_h_sh = max(y_sh_src - y_min, 1e-3)

    # Fit torso half-width to actual shoulder span * chest ratio + ease + shoulder coverage margin.
    target_half_w = 0.52 * profile.shoulder_width_m * profile.chest_width_ratio + spec.ease_m
    target_y_bot = -spec.hem_drop_m
    # Shoulder seam sits ~5.2 cm above MediaPipe shoulder joint centers so it covers the full deltoid.
    target_y_sh = profile.torso_length_m + 0.052
    target_h_sh = max(target_y_sh - target_y_bot, 0.25)
    target_d = 2.0 * (0.31 * profile.shoulder_width_m + spec.ease_m)

    sx = target_half_w / src_half_w
    sy = target_h_sh / src_h_sh
    # Keep tall stand-up collars (e.g. track jackets) below the chin (<= +10.0 cm above shoulder joint).
    max_top_y = profile.torso_length_m + 0.100
    if (y_max - y_min) * sy + target_y_bot > max_top_y:
        sy = max((max_top_y - target_y_bot) / max(y_max - y_min, 1e-3), 0.25)
    sz = float(np.clip(target_d / src_d, sx * 0.78, sx * 1.18))

    for part in parts:
        p = part.positions
        p[:, 0] = (p[:, 0] - x_center) * sx
        p[:, 1] = (p[:, 1] - y_min) * sy + target_y_bot
        p[:, 2] = (p[:, 2] - z_center) * sz
        # Add gentle regular-fit fullness below the chest (torso only, not outstretched sleeves).
        torso_mask = np.abs(p[:, 0]) <= target_half_w * 1.15
        belly_t = 1.0 - _smoothstep_arr(target_y_bot, profile.torso_length_m - 0.06, p[:, 1])
        belly_scale = np.where(torso_mask, 1.0 + 0.16 * belly_t, 1.0)
        p[:, 0] *= belly_scale
        p[:, 2] *= np.where(torso_mask, 1.0 + 0.14 * belly_t, 1.0)

        # For single-mesh long-sleeve garments, fit sleeves cleanly to the bind arm axis so
        # cuffs end at the wrist (not past fingers) and sleeves stay centered on the arm bone.
        if not body_parts and spec.bind_arm_angle_deg >= 30.0:
            _align_long_sleeves_to_arms(p, target_half_w, profile, spec.bind_arm_angle_deg, spec.ease_m)

    return target_half_w, profile.torso_length_m


def _align_long_sleeves_to_arms(
    positions: np.ndarray,
    torso_half_w: float,
    profile: BodyProfile,
    bind_arm_angle_deg: float,
    ease_m: float = 0.020,
) -> None:
    """Smoothly fit outstretched long sleeves to shoulder->wrist length, axis, and natural width."""
    joints = build_bind_joints(profile, arm_angle_deg=bind_arm_angle_deg)
    sh_x = float(abs(joints[LEFT_SHOULDER, 0]))
    target_arm_len = 0.94 * (profile.upper_arm_m + profile.forearm_m)
    # Regular shirts stay ~12.8 cm diameter; outer jackets scale fuller with garment ease.
    max_sleeve_r = 0.064 + max(ease_m - 0.020, 0.0) * 0.72

    for is_left in (True, False):
        side_x = positions[:, 0] if is_left else -positions[:, 0]
        sleeve_mask = side_x > max(sh_x * 1.15, torso_half_w * 1.05)
        if int(np.sum(sleeve_mask)) < 30:
            continue
        sh = joints[LEFT_SHOULDER if is_left else RIGHT_SHOULDER]
        wr = joints[LEFT_WRIST if is_left else RIGHT_WRIST]
        arm_vec = wr - sh
        arm_dir = arm_vec / max(float(np.linalg.norm(arm_vec)), 1e-4)

        rel = positions - sh[None, :]
        s = np.sum(rel * arm_dir[None, :], axis=1)
        src_max_s = float(np.percentile(s[sleeve_mask], 99))
        if src_max_s < 0.12:
            continue
        len_scale = target_arm_len / src_max_s

        perp = rel - s[:, None] * arm_dir[None, :]
        mid_mask = sleeve_mask & (s > 0.10)
        if not np.any(mid_mask):
            mid_mask = sleeve_mask
        mean_perp = np.mean(perp[mid_mask], axis=0).astype(np.float32)
        perp_centered = perp - mean_perp[None, :]
        cur_r = float(np.percentile(np.linalg.norm(perp_centered[mid_mask], axis=1), 90))
        r_scale = min(1.0, max_sleeve_r / max(cur_r, 1e-3))

        s_new = s * len_scale
        perp_new = perp_centered * r_scale
        target_pos = sh[None, :] + s_new[:, None] * arm_dir[None, :] + perp_new

        w = _smoothstep_arr(sh_x * 0.95, sh_x * 1.48, side_x)[:, None]
        positions[:] = (1.0 - w) * positions + w * target_pos


def _smoothstep_arr(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _auto_skin_continuous(
    positions: np.ndarray,
    torso_half_w: float,
    profile: BodyProfile,
    bind_arm_angle_deg: float = 17.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign 100% spatially continuous 2-bone LBS weights across the entire welded garment.

    Continuous position-based weights guarantee zero tearing at armholes or collar seams at any pose.
    """
    n = len(positions)
    bids = np.zeros((n, 2), dtype=np.uint8)
    bwts = np.zeros((n, 2), dtype=np.float32)
    joints = build_bind_joints(profile, arm_angle_deg=bind_arm_angle_deg)
    x = positions[:, 0]
    y = positions[:, 1]

    # Base torso weighting: smooth pelvis -> spine from bottom hem up to upper chest.
    # Collar stays 100% spine (never BONE_NECK) so head tilts do not warp the neckline.
    y_min = float(y.min())
    y_max = float(y.max())
    t_h = np.clip((y - y_min) / max(y_max - y_min, 1e-3), 0.0, 1.0)
    w_spine = _smoothstep_arr(0.10, 0.62, t_h)
    bids[:, 0], bids[:, 1] = BONE_PELVIS, BONE_SPINE
    bwts[:, 0], bwts[:, 1] = 1.0 - w_spine, w_spine

    # Smooth sleeve transition anchored to the shoulder joint without grabbing waist/ribcage vertices.
    sh_x = float(abs(joints[LEFT_SHOULDER, 0]))
    sh_y = float(joints[LEFT_SHOULDER, 1])
    if bind_arm_angle_deg < 30.0:
        # Short-sleeve tees hang close to the torso: keep armhole strictly above the armpit.
        armhole_x = torso_half_w * 0.92
        near_body_y_mask = _smoothstep_arr(sh_y - 0.16, sh_y - 0.04, y)
    else:
        # Outstretched A-pose long-sleeve / jacket: smooth shoulder-cap blend from anatomical shoulder.
        armhole_x = min(sh_x * 0.82, torso_half_w * 0.88)
        near_body_y_mask = _smoothstep_arr(sh_y - 0.22, sh_y - 0.06, y)

    for is_left in (True, False):
        side_x = x if is_left else -x
        far_out = _smoothstep_arr(torso_half_w * 1.24, torso_half_w * 1.42, side_x)
        y_gate = np.maximum(near_body_y_mask, far_out)
        w_arm = _smoothstep_arr(armhole_x, armhole_x + 0.12, side_x) * y_gate
        mask = w_arm > 1e-3
        if not np.any(mask):
            continue
        b_up = BONE_L_UPPER_ARM if is_left else BONE_R_UPPER_ARM
        b_low = BONE_L_FOREARM if is_left else BONE_R_FOREARM
        bids[mask, 0] = BONE_SPINE
        bids[mask, 1] = b_up
        bwts[mask, 0] = 1.0 - w_arm[mask]
        bwts[mask, 1] = w_arm[mask]

        # Long-sleeve support: blend upper arm -> forearm past the elbow.
        sh = joints[LEFT_SHOULDER if is_left else RIGHT_SHOULDER]
        el = joints[LEFT_ELBOW if is_left else RIGHT_ELBOW]
        arm_vec = el - sh
        arm_len = max(float(np.linalg.norm(arm_vec)), 1e-3)
        proj = np.sum((positions[mask] - sh) * (arm_vec / arm_len), axis=1)
        past_elbow = proj > arm_len * 0.85
        if np.any(past_elbow):
            idx_e = np.flatnonzero(mask)[past_elbow]
            w_low = _smoothstep_arr(arm_len * 0.85, arm_len * 1.15, proj[past_elbow])
            bids[idx_e, 0] = b_up
            bids[idx_e, 1] = b_low
            bwts[idx_e, 0] = 1.0 - w_low
            bwts[idx_e, 1] = w_low

    return bids, bwts


def _weld_parts(parts: list[_RawPart]) -> _RawPart:
    """Merge all raw parts into one single mesh before decimation so seams weld cleanly."""
    all_pos, all_nrm, all_idx, all_uvs = [], [], [], []
    has_uvs = all(p.uvs is not None for p in parts)
    offset = 0
    for p in parts:
        all_pos.append(p.positions)
        all_nrm.append(p.normals)
        all_idx.append(p.indices + np.uint32(offset))
        if has_uvs and p.uvs is not None:
            all_uvs.append(p.uvs)
        offset += len(p.positions)
    return _RawPart(
        role="merged",
        positions=np.concatenate(all_pos, axis=0),
        normals=np.concatenate(all_nrm, axis=0),
        indices=np.concatenate(all_idx, axis=0),
        uvs=np.concatenate(all_uvs, axis=0) if has_uvs else None,
    )


def _compute_front_back_uvs(positions: np.ndarray) -> np.ndarray:
    """Compute cylindrical UVs with front (+Z) in u in [0, 0.5] and back (-Z) in [0.5, 1.0]."""
    theta = np.arctan2(positions[:, 2], -positions[:, 0])
    theta = np.where(theta < 0.0, theta + 2.0 * math.pi, theta)
    u = theta / (2.0 * math.pi)
    y_min = float(positions[:, 1].min())
    y_span = max(float(positions[:, 1].max() - y_min), 1e-3)
    v = (positions[:, 1] - y_min) / y_span
    return np.stack([u, v], axis=1).astype(np.float32)


def _bake_cloth_ao(
    positions: np.ndarray,
    normals: np.ndarray,
    indices: np.ndarray,
    torso_half_w: float,
    sh_y: float,
) -> np.ndarray:
    """Bake per-vertex ambient occlusion [0.55..1.0] once at load time (zero per-frame cost).

    Darkens concave fabric fold valleys (Laplacian curvature) plus subtle armpit/collar contact areas.
    """
    n = len(positions)
    tris = indices.reshape(-1, 3)
    neigh_sum = np.zeros_like(positions, dtype=np.float32)
    deg = np.zeros((n,), dtype=np.float32)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ia, ib = tris[:, a], tris[:, b]
        np.add.at(neigh_sum, ia, positions[ib])
        np.add.at(neigh_sum, ib, positions[ia])
        np.add.at(deg, ia, 1.0)
        np.add.at(deg, ib, 1.0)

    mean_neigh = neigh_sum / np.maximum(deg[:, None], 1.0)
    # Positive dot -> concave valley (neighbors sit further along outward normal than vertex).
    concavity = np.sum((mean_neigh - positions) * normals, axis=1)
    fold_ao = 1.0 - np.clip(concavity * 26.0, 0.0, 0.36)

    # Subtle armpit contact darkening near (|x| ~ torso_half_w, y ~ sh_y - 0.12).
    ax = np.abs(positions[:, 0]) - torso_half_w * 0.92
    ay = positions[:, 1] - (sh_y - 0.13)
    armpit_d2 = ax * ax + ay * ay
    armpit_ao = 1.0 - 0.18 * np.exp(-armpit_d2 / (0.065 * 0.065))

    return np.clip(fold_ao * armpit_ao, 0.52, 1.0).astype(np.float32)


def _resolve_texture_image_def(gltf: dict[str, Any], tex_ref: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(tex_ref, dict):
        return None
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    tex_idx = int(tex_ref.get("index", -1))
    if 0 <= tex_idx < len(textures):
        src_idx = textures[tex_idx].get("source")
        if src_idx is not None and 0 <= int(src_idx) < len(images):
            return images[int(src_idx)]
    return None


def _decode_glb_image_rgb(
    gltf: dict[str, Any], blob: memoryview, img_def: dict[str, Any] | None
) -> np.ndarray | None:
    if img_def is None:
        return None
    img_bytes: bytes | None = None
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][int(img_def["bufferView"])]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv["byteLength"])
        img_bytes = bytes(blob[off : off + ln])
    elif isinstance(img_def.get("uri"), str) and "base64," in img_def["uri"]:
        img_bytes = base64.b64decode(img_def["uri"].split("base64,", 1)[1])
    if not img_bytes:
        return None
    pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
    if max(pil_img.size) > MAX_TEXTURE_SIZE:
        pil_img.thumbnail((MAX_TEXTURE_SIZE, MAX_TEXTURE_SIZE), Image.Resampling.LANCZOS)
    return np.asarray(pil_img, dtype=np.uint8)


def _find_pbr_material_maps(
    gltf: dict[str, Any],
) -> tuple[
    dict[str, Any] | None,
    tuple[float, float, float] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Locate (baseColor_img, baseColorFactor, normal_img, orm_img) from the first textured material."""
    for mat in gltf.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        bc_img = _resolve_texture_image_def(gltf, pbr.get("baseColorTexture"))
        factor_raw = pbr.get("baseColorFactor")
        if bc_img is None:
            # Support legacy Sketchfab KHR_materials_pbrSpecularGlossiness diffuseTexture.
            sg = (mat.get("extensions") or {}).get("KHR_materials_pbrSpecularGlossiness")
            if isinstance(sg, dict):
                bc_img = _resolve_texture_image_def(gltf, sg.get("diffuseTexture"))
                factor_raw = sg.get("diffuseFactor")
        if bc_img is None:
            continue
        factor = (
            (float(factor_raw[0]), float(factor_raw[1]), float(factor_raw[2]))
            if isinstance(factor_raw, list) and len(factor_raw) >= 3
            else None
        )
        nrm_img = _resolve_texture_image_def(gltf, mat.get("normalTexture"))
        orm_img = _resolve_texture_image_def(
            gltf, pbr.get("metallicRoughnessTexture")
        ) or _resolve_texture_image_def(gltf, mat.get("occlusionTexture"))
        return bc_img, factor, nrm_img, orm_img
    return None, None, None, None


def _find_base_color_image_and_factor(
    gltf: dict[str, Any],
) -> tuple[dict[str, Any] | None, tuple[float, float, float] | None]:
    bc_img, factor, _, _ = _find_pbr_material_maps(gltf)
    return bc_img, factor


def extract_glb_embedded_texture(
    glb_path: Path,
    cache_dir: Path | None = None,
) -> GarmentTexture | None:
    """Extract & cache (<= 1024x1024 PNGs) PBR baseColor + optional normal & ORM maps from `.glb`."""
    if not glb_path.exists():
        return None
    st = glb_path.stat()
    cdir = cache_dir or DEFAULT_TEXTURE_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"pbr_v2:{glb_path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[
        :16
    ]
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in glb_path.stem)
    png_path = cdir / f"glb_{safe}_{key}.png"
    nrm_path = cdir / f"glb_{safe}_{key}_nrm.png"
    orm_path = cdir / f"glb_{safe}_{key}_orm.png"
    none_marker = cdir / f"glb_{safe}_{key}.notex"
    if none_marker.exists():
        return None
    if png_path.exists():
        rgb = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.uint8)
        nrm = np.asarray(Image.open(nrm_path).convert("RGB"), dtype=np.uint8) if nrm_path.exists() else None
        orm = np.asarray(Image.open(orm_path).convert("RGB"), dtype=np.uint8) if orm_path.exists() else None
        med = np.median(rgb.reshape(-1, 3), axis=0) / 255.0
        return GarmentTexture(
            name=glb_path.stem,
            pattern="glb_embedded",
            rgb=rgb,
            dominant_color=(float(med[0]), float(med[1]), float(med[2])),
            cache_path=png_path,
            normal_rgb=nrm,
            orm_rgb=orm,
        )

    gltf, blob = _parse_glb(glb_path)
    bc_def, factor, nrm_def, orm_def = _find_pbr_material_maps(gltf)
    rgb = _decode_glb_image_rgb(gltf, blob, bc_def)
    if rgb is None:
        none_marker.write_text("none", encoding="utf-8")
        return None
    if factor is not None:
        rgb = np.clip(rgb.astype(np.float32) * np.asarray(factor, dtype=np.float32), 0, 255).astype(np.uint8)

    nrm = _decode_glb_image_rgb(gltf, blob, nrm_def)
    orm = _decode_glb_image_rgb(gltf, blob, orm_def)

    Image.fromarray(rgb, mode="RGB").save(png_path, format="PNG")
    if nrm is not None:
        Image.fromarray(nrm, mode="RGB").save(nrm_path, format="PNG")
    if orm is not None:
        Image.fromarray(orm, mode="RGB").save(orm_path, format="PNG")

    med = np.median(rgb.reshape(-1, 3), axis=0) / 255.0
    dom = (float(med[0]), float(med[1]), float(med[2]))
    log.info(
        "Extracted PBR .glb textures for %s (%dx%d, normal=%s, orm=%s) -> %s",
        glb_path.name,
        rgb.shape[1],
        rgb.shape[0],
        nrm is not None,
        orm is not None,
        png_path.name,
    )
    return GarmentTexture(
        name=glb_path.stem,
        pattern="glb_embedded",
        rgb=rgb,
        dominant_color=dom,
        cache_path=png_path,
        normal_rgb=nrm,
        orm_rgb=orm,
    )


def discover_glb_garments(garments_dir: Path | None = None) -> list[Path]:
    """Return all `.glb` files in `assets/garments/` (keeping `tshirt.glb`/`longsleeve.glb` first)."""
    gdir = garments_dir or (PROJECT_ROOT / "assets" / "garments")
    if not gdir.exists():
        return []
    found = sorted(gdir.glob("*.glb"), key=lambda p: p.name.lower())
    priority = {"tshirt.glb": 0, "longsleeve.glb": 1}
    found.sort(key=lambda p: (priority.get(p.name.lower(), 10), p.name.lower()))
    return found


def infer_glb_spec(glb_path: Path, config_dir: Path | None = None) -> GarmentSpec:
    """Return matching YAML `GarmentSpec` if present, else auto-detect sleeve angle & type from `.glb`."""
    cdir = config_dir or (PROJECT_ROOT / "config" / "garments")
    yaml_path = cdir / f"{glb_path.stem}.yaml"
    if yaml_path.exists():
        return load_garment_spec(glb_path.stem, config_dir=cdir)

    gltf, blob = _parse_glb(glb_path)
    parts = _extract_raw_parts(gltf, blob)
    if not parts:
        raise ValueError(f"No valid mesh primitives found in {glb_path}")
    all_pos = np.concatenate([p.positions for p in parts], axis=0)
    y_min, y_max = float(all_pos[:, 1].min()), float(all_pos[:, 1].max())
    y_span = max(y_max - y_min, 1e-6)
    x_center = 0.5 * float(all_pos[:, 0].min() + all_pos[:, 0].max())
    lower = all_pos[
        (all_pos[:, 1] <= y_min + 0.22 * y_span) & (np.abs(all_pos[:, 0] - x_center) <= 0.42 * y_span)
    ]
    if len(lower) < 16:
        lower = all_pos[all_pos[:, 1] <= y_min + 0.22 * y_span]
    torso_w = max(float(lower[:, 0].max() - lower[:, 0].min()), 1e-6)
    total_w = float(all_pos[:, 0].max() - all_pos[:, 0].min())

    lower_name = glb_path.stem.lower()
    is_outer = any(k in lower_name for k in ("jacket", "coat", "blazer", "hoodie", "parka", "cardigan"))
    is_tshirt_name = any(k in lower_name for k in ("tshirt", "t_shirt", "t-shirt", "tee"))
    is_long = total_w > 2.0 * torso_w or (
        not is_tshirt_name
        and any(
            k in lower_name
            for k in ("long", "sleeve", "sweater", "sweatshirt", "hoodie", "jacket", "coat", "shirt")
        )
    )

    arm_angle = 17.5
    if total_w > 2.0 * torso_w:
        # Auto-estimate A-pose / T-pose sleeve angle from outer sleeve vertices.
        right_arm = all_pos[all_pos[:, 0] > x_center + 0.65 * torso_w]
        if len(right_arm) > 20:
            x_hi = float(np.percentile(right_arm[:, 0], 92))
            x_lo = float(np.percentile(right_arm[:, 0], 15))
            near_cuff = right_arm[right_arm[:, 0] >= x_hi - 0.10 * (x_hi - x_lo)]
            near_sh = right_arm[right_arm[:, 0] <= x_lo + 0.15 * (x_hi - x_lo)]
            if len(near_cuff) > 0 and len(near_sh) > 0:
                dx = max(float(near_cuff[:, 0].mean() - near_sh[:, 0].mean()), 1e-3)
                dy = max(float(near_sh[:, 1].mean() - near_cuff[:, 1].mean()), 1e-3)
                arm_angle = float(np.clip(math.degrees(math.atan2(dx, dy)), 18.0, 82.0))
        else:
            arm_angle = 50.0

    gtype = "jacket" if is_outer else ("longsleeve" if is_long else "tshirt")
    layer = 3 if is_outer else 1
    ease = 0.045 if is_outer else 0.020
    offset = 0.010 if is_outer else 0.004
    log.info(
        "Auto-inferred spec for %s -> type=%s, layer=%d, bind_arm_angle=%.1f deg",
        glb_path.name,
        gtype,
        layer,
        arm_angle,
    )
    return GarmentSpec(
        name=glb_path.stem,
        garment_type=gtype,
        layer=layer,
        ease_m=ease,
        normal_offset_m=offset,
        sleeve_length=1.0 if is_long else 0.36,
        hem_drop_m=0.12 if is_outer else 0.10,
        mesh_file=str(glb_path),
        target_vertices=12000,
        bind_arm_angle_deg=arm_angle,
    )


def load_glb_garment(glb_path: Path, spec: GarmentSpec, profile: BodyProfile) -> GarmentMesh:
    """Load, strip inner lining, weld, decimate (<=20k verts), fit, bake AO, and auto-skin."""
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB garment asset not found: {glb_path}")
    gltf, blob = _parse_glb(glb_path)
    has_embedded_tex = _find_base_color_image_and_factor(gltf)[0] is not None
    raw_parts = [_strip_inner_lining_triangles(p) for p in _extract_raw_parts(gltf, blob)]
    if not raw_parts:
        raise ValueError(f"No valid mesh primitives found in {glb_path}")
    source_positions = np.concatenate([p.positions for p in raw_parts], axis=0)
    source_vertices = len(source_positions)
    source_triangles = sum(len(p.indices) // 3 for p in raw_parts)
    explicit_regions = {p.role for p in raw_parts if p.role != "generic"}
    if explicit_regions:
        regions = {
            "torso" if x in {"body_front", "body_back"} else "neckline" if x == "collar" else x
            for x in explicit_regions
        }
        if "torso" in regions:
            regions.add("shoulders")
        semantic_source = "mesh-names"
    else:
        # Generic meshes are supported conservatively: record the fallback and require
        # calibration review instead of silently claiming semantic certainty.
        regions = {"torso", "shoulders", "hem"}
        if spec.garment_type in ("tshirt", "longsleeve", "hoodie", "jacket", "coat"):
            regions |= {"left_sleeve", "right_sleeve"}
        if spec.garment_type in ("pants", "shorts", "skirt"):
            regions |= {"hips", "thighs"}
        semantic_source = "geometry-fallback"

    # Fit first so decimation cell size and continuous armhole skinning operate in real meters.
    torso_half_w, sh_y = _fit_parts_to_profile(raw_parts, spec, profile)
    merged = _weld_parts(raw_parts)
    decimated = _decimate_to_budget([merged], target_vertices=spec.target_vertices)[0]
    decimated = _RawPart(
        decimated.role,
        decimated.positions,
        _recompute_normals(decimated.positions, decimated.indices, decimated.normals),
        decimated.indices,
        uvs=decimated.uvs,
    )
    # Smoothly subdivide low-poly .glb meshes (< 4.5k verts) so sleeves & elbows curve naturally.
    decimated = _subdivide_phong_once(decimated)
    bids, bwts = _auto_skin_continuous(decimated.positions, torso_half_w, profile, spec.bind_arm_angle_deg)
    ao = _bake_cloth_ao(decimated.positions, decimated.normals, decimated.indices, torso_half_w, sh_y)
    # Preserve native .glb TEXCOORD_0 when an embedded texture exists; else use cylindrical front/back UVs.
    final_uvs = (
        decimated.uvs
        if (has_embedded_tex and decimated.uvs is not None)
        else _compute_front_back_uvs(decimated.positions)
    )

    mesh = GarmentMesh(
        name=spec.name,
        garment_type=spec.garment_type,
        layer=spec.layer,
        normal_offset_m=spec.normal_offset_m,
        positions=decimated.positions,
        normals=decimated.normals,
        uvs=final_uvs,
        bone_ids=bids,
        bone_weights=bwts,
        indices=decimated.indices,
        ao=ao,
        bind_arm_angle_deg=spec.bind_arm_angle_deg,
        metadata=metadata_from_regions(
            spec.garment_type,
            semantic_source,
            regions,
            source_positions,
            source_vertices,
            source_triangles,
        ),
    )
    if mesh.vertex_count > MAX_GARMENT_VERTICES:
        raise ValueError(f"GLB garment exceeded vertex budget: {mesh.vertex_count} > {MAX_GARMENT_VERTICES}")
    log.info(
        "Loaded GLB garment %s (%d verts, %d tris, native_uv=%s) from %s",
        spec.name,
        mesh.vertex_count,
        mesh.triangle_count,
        has_embedded_tex and decimated.uvs is not None,
        glb_path,
    )
    return mesh
