"""Pure-Python glTF 2.0 (.glb) garment loader with decimation, BodyProfile fitting, and auto-skinning.

Zero extra dependencies (uses stdlib struct/json + numpy). Produces a standard GarmentMesh that
plugs directly into the .npz disk cache and our 11-bone GPU vertex-shader skinning pipeline.
"""

from __future__ import annotations

import json
import logging
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tryon.body import LEFT_ELBOW, LEFT_SHOULDER, RIGHT_ELBOW, RIGHT_SHOULDER, BodyProfile
from tryon.garments.mesh import MAX_GARMENT_VERTICES, GarmentMesh, GarmentSpec
from tryon.garments.skeleton import (
    BONE_L_FOREARM,
    BONE_L_UPPER_ARM,
    BONE_NECK,
    BONE_PELVIS,
    BONE_R_FOREARM,
    BONE_R_UPPER_ARM,
    BONE_SPINE,
    build_bind_joints,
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
    if gltf.get("extensionsRequired"):
        raise ValueError(f"Unsupported required glTF extensions in {path}: {gltf['extensionsRequired']}")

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


def _walk_mesh_nodes(gltf: dict[str, Any]) -> list[tuple[int, str]]:
    """Return (mesh_index, ancestor_name_path) for every mesh node in the glTF scene."""
    nodes = gltf.get("nodes", [])
    if not nodes:
        return [(i, m.get("name", "")) for i, m in enumerate(gltf.get("meshes", []))]

    has_parent: set[int] = set()
    for n in nodes:
        has_parent.update(n.get("children", []))
    roots = [i for i in range(len(nodes)) if i not in has_parent]

    found: list[tuple[int, str]] = []

    def _visit(idx: int, path: str) -> None:
        node = nodes[idx]
        cur = f"{path}/{node.get('name', '')}"
        if "mesh" in node:
            found.append((int(node["mesh"]), cur))
        for child in node.get("children", []):
            _visit(int(child), cur)

    for r in roots:
        _visit(r, "")
    return found


def _extract_raw_parts(gltf: dict[str, Any], blob: memoryview) -> list[_RawPart]:
    """Read all primitives and drop inner-shell duplicates (same centroid, opposite normals)."""
    candidates: list[_RawPart] = []
    for mesh_idx, path in _walk_mesh_nodes(gltf):
        mesh_def = gltf["meshes"][mesh_idx]
        for prim in mesh_def.get("primitives", []):
            attrs = prim["attributes"]
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float32)
            if "NORMAL" in attrs:
                nrm = _read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float32)
            else:
                nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pos), 1))
            if "indices" in prim:
                idx = _read_accessor(gltf, blob, prim["indices"]).astype(np.uint32).reshape(-1)
            else:
                idx = np.arange(len(pos), dtype=np.uint32)
            candidates.append(_RawPart(_infer_role(path, pos), pos, nrm, idx))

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
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(norms > 1e-6, norms, 1.0)
    out = normals / safe
    out[norms[:, 0] <= 1e-6] = ref_normals[norms[:, 0] <= 1e-6]
    return out.astype(np.float32)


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
    n_len = np.linalg.norm(new_nrm, axis=1, keepdims=True)
    new_nrm = np.where(n_len > 1e-6, new_nrm / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], np.float32))

    tris = inverse[part.indices].reshape(-1, 3)
    valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    new_idx = tris[valid].reshape(-1).astype(np.uint32)
    if len(new_idx) == 0:
        return part
    final_nrm = _recompute_normals(new_pos, new_idx, new_nrm.astype(np.float32))
    return _RawPart(part.role, new_pos, final_nrm, new_idx)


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


def _fit_parts_to_profile(parts: list[_RawPart], spec: GarmentSpec, profile: BodyProfile) -> None:
    """Scale and center raw .glb parts in place to match our A-pose bind skeleton (meters)."""
    body_parts = [p for p in parts if p.role in ("body_front", "body_back", "generic")]
    ref_pos = np.concatenate([p.positions for p in (body_parts or parts)], axis=0)
    all_pos = np.concatenate([p.positions for p in parts], axis=0)

    x_center = 0.5 * float(ref_pos[:, 0].min() + ref_pos[:, 0].max())
    z_center = 0.5 * float(ref_pos[:, 2].min() + ref_pos[:, 2].max())
    y_min = float(all_pos[:, 1].min())
    y_max = float(all_pos[:, 1].max())

    src_w = max(float(ref_pos[:, 0].max() - ref_pos[:, 0].min()), 1e-3)
    src_h = max(y_max - y_min, 1e-3)
    src_d = max(float(ref_pos[:, 2].max() - ref_pos[:, 2].min()), 1e-3)

    target_w = 2.0 * (0.56 * profile.shoulder_width_m + spec.ease_m)
    target_y_bot = -spec.hem_drop_m
    target_y_top = profile.torso_length_m + 0.06
    target_h = max(target_y_top - target_y_bot, 0.25)
    target_d = 2.0 * (0.34 * profile.shoulder_width_m + spec.ease_m)

    sx = target_w / src_w
    sy = target_h / src_h
    sz = float(np.clip(target_d / src_d, sx * 0.75, sx * 1.25))

    for part in parts:
        p = part.positions
        p[:, 0] = (p[:, 0] - x_center) * sx
        p[:, 1] = (p[:, 1] - y_min) * sy + target_y_bot
        p[:, 2] = (p[:, 2] - z_center) * sz


def _smoothstep_arr(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _auto_skin_part(part: _RawPart, profile: BodyProfile) -> tuple[np.ndarray, np.ndarray]:
    """Assign smooth analytic 2-bone LBS weights for one fitted .glb part."""
    n = len(part.positions)
    bids = np.zeros((n, 2), dtype=np.uint8)
    bwts = np.zeros((n, 2), dtype=np.float32)
    joints = build_bind_joints(profile)
    pos = part.positions

    if part.role == "collar":
        bids[:, 0], bids[:, 1] = BONE_SPINE, BONE_NECK
        bwts[:, 0], bwts[:, 1] = 0.85, 0.15
        return bids, bwts

    if part.role in ("sleeve_left", "sleeve_right"):
        is_left = part.role == "sleeve_left"
        sh = joints[LEFT_SHOULDER if is_left else RIGHT_SHOULDER]
        el = joints[LEFT_ELBOW if is_left else RIGHT_ELBOW]
        arm_vec = el - sh
        arm_len = max(float(np.linalg.norm(arm_vec)), 1e-3)
        arm_dir = arm_vec / arm_len
        proj = np.sum((pos - sh) * arm_dir, axis=1)
        b_up = BONE_L_UPPER_ARM if is_left else BONE_R_UPPER_ARM
        b_low = BONE_L_FOREARM if is_left else BONE_R_FOREARM

        w_up = _smoothstep_arr(-0.04, 0.09, proj)
        near_elbow = proj > arm_len * 0.82
        bids[:, 0], bids[:, 1] = BONE_SPINE, b_up
        bwts[:, 0], bwts[:, 1] = 1.0 - w_up, w_up
        if np.any(near_elbow):
            w_low = _smoothstep_arr(arm_len * 0.82, arm_len * 1.12, proj[near_elbow])
            bids[near_elbow, 0], bids[near_elbow, 1] = b_up, b_low
            bwts[near_elbow, 0], bwts[near_elbow, 1] = 1.0 - w_low, w_low
        return bids, bwts

    # Torso panel (or generic single-mesh fallback): pelvis -> spine -> collar blend.
    y = pos[:, 1]
    t_h = np.clip((y - float(y.min())) / max(float(y.max() - y.min()), 1e-3), 0.0, 1.0)
    w_spine = _smoothstep_arr(0.12, 0.65, t_h)
    bids[:, 0], bids[:, 1] = BONE_PELVIS, BONE_SPINE
    bwts[:, 0], bwts[:, 1] = 1.0 - w_spine, w_spine

    # Gently pull extreme outer sleeve regions on single-mesh generic exports onto upper arms.
    if part.role == "generic":
        sh_x = abs(float(joints[LEFT_SHOULDER, 0]))
        arm_y = float(joints[LEFT_SHOULDER, 1]) - 0.16
        l_mask = (pos[:, 0] > sh_x * 1.08) & (y > arm_y)
        r_mask = (pos[:, 0] < -sh_x * 1.08) & (y > arm_y)
        if np.any(l_mask):
            w = _smoothstep_arr(sh_x * 1.08, sh_x * 1.35, pos[l_mask, 0])
            bids[l_mask, 0], bids[l_mask, 1] = BONE_SPINE, BONE_L_UPPER_ARM
            bwts[l_mask, 0], bwts[l_mask, 1] = 1.0 - w, w
        if np.any(r_mask):
            w = _smoothstep_arr(sh_x * 1.08, sh_x * 1.35, -pos[r_mask, 0])
            bids[r_mask, 0], bids[r_mask, 1] = BONE_SPINE, BONE_R_UPPER_ARM
            bwts[r_mask, 0], bwts[r_mask, 1] = 1.0 - w, w

    return bids, bwts


def _compute_front_back_uvs(positions: np.ndarray) -> np.ndarray:
    """Compute cylindrical UVs with front (+Z) in u in [0, 0.5] and back (-Z) in [0.5, 1.0]."""
    theta = np.arctan2(positions[:, 2], -positions[:, 0])
    theta = np.where(theta < 0.0, theta + 2.0 * math.pi, theta)
    u = theta / (2.0 * math.pi)
    y_min = float(positions[:, 1].min())
    y_span = max(float(positions[:, 1].max() - y_min), 1e-3)
    v = (positions[:, 1] - y_min) / y_span
    return np.stack([u, v], axis=1).astype(np.float32)


def load_glb_garment(glb_path: Path, spec: GarmentSpec, profile: BodyProfile) -> GarmentMesh:
    """Load, decimate (<=20k verts), auto-fit, and auto-skin a static .glb garment."""
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB garment asset not found: {glb_path}")
    gltf, blob = _parse_glb(glb_path)
    raw_parts = [_strip_inner_lining_triangles(p) for p in _extract_raw_parts(gltf, blob)]
    if not raw_parts:
        raise ValueError(f"No valid mesh primitives found in {glb_path}")

    parts = _decimate_to_budget(raw_parts, target_vertices=spec.target_vertices)
    _fit_parts_to_profile(parts, spec, profile)

    all_pos, all_nrm, all_bids, all_bwts, all_idx = [], [], [], [], []
    offset = 0
    for part in parts:
        bids, bwts = _auto_skin_part(part, profile)
        all_pos.append(part.positions)
        all_nrm.append(part.normals)
        all_bids.append(bids)
        all_bwts.append(bwts)
        all_idx.append(part.indices + np.uint32(offset))
        offset += len(part.positions)

    positions = np.concatenate(all_pos, axis=0)
    mesh = GarmentMesh(
        name=spec.name,
        garment_type=spec.garment_type,
        layer=spec.layer,
        normal_offset_m=spec.normal_offset_m,
        positions=positions,
        normals=np.concatenate(all_nrm, axis=0),
        uvs=_compute_front_back_uvs(positions),
        bone_ids=np.concatenate(all_bids, axis=0),
        bone_weights=np.concatenate(all_bwts, axis=0),
        indices=np.concatenate(all_idx, axis=0),
    )
    if mesh.vertex_count > MAX_GARMENT_VERTICES:
        raise ValueError(f"GLB garment exceeded vertex budget: {mesh.vertex_count} > {MAX_GARMENT_VERTICES}")
    log.info(
        "Loaded GLB garment %s (%d verts, %d tris) from %s",
        spec.name,
        mesh.vertex_count,
        mesh.triangle_count,
        glb_path,
    )
    return mesh
