"""Procedural 3D garment generators (swept elliptical tubes + analytic 2-bone skinning weights).

Generates t-shirts and pants directly from calibrated BodyProfile measurements + GarmentSpec YAML.
No external 3D modeling tools required; every garment is deterministic and cached as .npz on disk.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tryon.body import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyProfile,
)
from tryon.config import PROJECT_ROOT
from tryon.garments.fitting import metadata_from_regions
from tryon.garments.glb_loader import (
    extract_glb_embedded_texture,
    infer_glb_spec,
    load_glb_garment,
)
from tryon.garments.mesh import (
    DEFAULT_CACHE_DIR,
    MAX_GARMENT_VERTICES,
    GarmentMesh,
    GarmentSpec,
    cache_key,
    load_garment_cache,
    load_garment_spec,
    save_garment_cache,
)
from tryon.garments.skeleton import (
    BONE_L_FOREARM,
    BONE_L_SHIN,
    BONE_L_THIGH,
    BONE_L_UPPER_ARM,
    BONE_NECK,
    BONE_PELVIS,
    BONE_R_FOREARM,
    BONE_R_SHIN,
    BONE_R_THIGH,
    BONE_R_UPPER_ARM,
    BONE_SPINE,
    build_bind_joints,
)
from tryon.garments.textures import GarmentTexture

log = logging.getLogger(__name__)

_LEG_WIDTH_SCALE: dict[str, float] = {"slim": 0.86, "regular": 1.0, "wide": 1.18}


@dataclass(frozen=True)
class _Ring:
    center: np.ndarray  # (3,) meters
    x_axis: np.ndarray  # (3,) unit
    y_axis: np.ndarray  # (3,) unit (for axial offsets like neckline)
    z_axis: np.ndarray  # (3,) unit (+Z = front)
    rx: float  # half-width meters
    rz: float  # half-depth meters
    v: float  # texture V in [0..1]
    b0: int
    b1: int
    w0: float
    w1: float
    neck_dip_m: float = 0.0
    neck_style: str = "round"


@dataclass(frozen=True)
class _TubePart:
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    bone_ids: np.ndarray
    bone_weights: np.ndarray
    indices: np.ndarray


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _compute_smooth_normals(positions: np.ndarray, indices: np.ndarray, stride: int) -> np.ndarray:
    """Compute area-weighted vertex normals and weld them along the u=0/u=1 side seam."""
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    p0 = positions[tris[:, 0]]
    p1 = positions[tris[:, 1]]
    p2 = positions[tris[:, 2]]
    face_n = np.cross(p1 - p0, p2 - p0)
    for k in range(3):
        np.add.at(normals, tris[:, k], face_n)

    # Weld normals across the duplicated side-seam column (col 0 == col stride-1).
    n_rings = positions.shape[0] // stride
    for r in range(n_rings):
        i0 = r * stride
        i1 = i0 + stride - 1
        avg = normals[i0] + normals[i1]
        normals[i0] = avg
        normals[i1] = avg

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(norms > 1e-6, norms, 1.0)
    out = normals / safe
    # Fallback normal if a vertex had zero area.
    zero_mask = norms[:, 0] <= 1e-6
    out[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return out.astype(np.float32)


def _build_swept_tube(rings: list[_Ring], segments: int, flip_winding: bool = False) -> _TubePart:
    """Connect elliptical rings into a triangle mesh with front/back UV split at side seams."""
    n_rings = len(rings)
    stride = segments + 1
    n_verts = n_rings * stride

    pos = np.empty((n_verts, 3), dtype=np.float32)
    uv = np.empty((n_verts, 2), dtype=np.float32)
    bids = np.empty((n_verts, 2), dtype=np.uint8)
    bwts = np.empty((n_verts, 2), dtype=np.float32)

    for r_idx, ring in enumerate(rings):
        w_sum = max(ring.w0 + ring.w1, 1e-6)
        w0, w1 = ring.w0 / w_sum, ring.w1 / w_sum
        for s in range(stride):
            u = s / segments
            theta = 2.0 * math.pi * u
            # theta in [0, pi] -> sin >= 0 -> front (+Z), u in [0.0, 0.5]
            # theta in [pi, 2pi] -> sin <= 0 -> back (-Z), u in [0.5, 1.0]
            ct, st = math.cos(theta), math.sin(theta)
            pt = ring.center + (-ring.rx * ct) * ring.x_axis + (ring.rz * st) * ring.z_axis
            if ring.neck_dip_m > 0.0 and st > 0.0:
                dip_factor = st if ring.neck_style == "v" else (st * st)
                pt = pt - (ring.neck_dip_m * dip_factor) * ring.y_axis

            v_idx = r_idx * stride + s
            pos[v_idx] = pt
            uv[v_idx] = (u, ring.v)
            bids[v_idx] = (ring.b0, ring.b1)
            bwts[v_idx] = (w0, w1)

    idx_list: list[int] = []
    for r_idx in range(n_rings - 1):
        row0 = r_idx * stride
        row1 = (r_idx + 1) * stride
        for s in range(segments):
            a, b = row0 + s, row0 + s + 1
            c, d = row1 + s, row1 + s + 1
            if flip_winding:
                idx_list.extend([a, c, b, b, c, d])
            else:
                idx_list.extend([a, b, c, b, d, c])

    indices = np.asarray(idx_list, dtype=np.uint32)
    normals = _compute_smooth_normals(pos, indices, stride)
    return _TubePart(pos, normals, uv, bids, bwts, indices)


def _merge_parts(spec: GarmentSpec, parts: list[_TubePart]) -> GarmentMesh:
    """Concatenate multiple tube parts into one single-draw-call GarmentMesh."""
    offset = 0
    idx_arrays: list[np.ndarray] = []
    for part in parts:
        idx_arrays.append(part.indices + np.uint32(offset))
        offset += part.positions.shape[0]

    mesh = GarmentMesh(
        name=spec.name,
        garment_type=spec.garment_type,
        layer=spec.layer,
        normal_offset_m=spec.normal_offset_m,
        positions=np.concatenate([p.positions for p in parts], axis=0),
        normals=np.concatenate([p.normals for p in parts], axis=0),
        uvs=np.concatenate([p.uvs for p in parts], axis=0),
        bone_ids=np.concatenate([p.bone_ids for p in parts], axis=0),
        bone_weights=np.concatenate([p.bone_weights for p in parts], axis=0),
        indices=np.concatenate(idx_arrays, axis=0),
        metadata=metadata_from_regions(
            spec.garment_type,
            "procedural",
            {"torso", "shoulders", "hem", "neckline"}
            | (
                {"left_sleeve", "right_sleeve"}
                if spec.garment_type in ("tshirt", "longsleeve", "hoodie", "jacket")
                else set()
            )
            | ({"hips", "thighs", "calves"} if spec.garment_type in ("pants", "shorts") else set()),
            np.concatenate([p.positions for p in parts], axis=0),
            sum(len(p.positions) for p in parts),
            sum(len(p.indices) // 3 for p in parts),
        ),
    )
    if mesh.vertex_count > MAX_GARMENT_VERTICES:
        raise ValueError(
            f"Garment '{spec.name}' exceeded vertex budget: {mesh.vertex_count} > {MAX_GARMENT_VERTICES}"
        )
    return mesh


def _build_torso_rings(spec: GarmentSpec, profile: BodyProfile) -> list[_Ring]:
    x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_ax = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    y_bot = -spec.hem_drop_m
    y_top = profile.torso_length_m + 0.03
    hip_rx = 0.50 * profile.hip_width_m + spec.ease_m
    hip_rz = 0.30 * profile.hip_width_m + spec.ease_m
    sh_rx = 0.56 * profile.shoulder_width_m + spec.ease_m
    sh_rz = 0.32 * profile.shoulder_width_m + spec.ease_m
    neck_rx = max(0.5 * spec.neckline_width_ratio * profile.shoulder_width_m, 0.055)
    neck_rz = neck_rx * 0.72

    rings: list[_Ring] = []
    for i in range(spec.torso_rings + 1):
        t = i / spec.torso_rings
        y = y_bot + t * (y_top - y_bot)
        if t < 0.35:
            # Slight natural taper from hip hem up to waist.
            u = t / 0.35
            rx = hip_rx * (1.0 - 0.06 * u)
            rz = hip_rz * (1.0 - 0.05 * u)
        elif t < 0.84:
            # Waist smoothly expands to chest / shoulders.
            u = _smoothstep(0.35, 0.84, t)
            rx = (hip_rx * 0.94) * (1.0 - u) + sh_rx * u
            rz = (hip_rz * 0.95) * (1.0 - u) + sh_rz * u
        else:
            # Shoulder slope narrows inward to open collar ring.
            u = _smoothstep(0.84, 1.0, t)
            rx = sh_rx * (1.0 - u) + neck_rx * u
            rz = sh_rz * (1.0 - u) + neck_rz * u

        dip = spec.neckline_depth_m * _smoothstep(0.76, 1.0, t)
        if t <= 0.86:
            w_spine = _smoothstep(0.15, 0.68, t)
            b0, b1, w0, w1 = BONE_PELVIS, BONE_SPINE, 1.0 - w_spine, w_spine
        else:
            w_neck = 0.15 * _smoothstep(0.86, 1.0, t)
            b0, b1, w0, w1 = BONE_SPINE, BONE_NECK, 1.0 - w_neck, w_neck

        rings.append(
            _Ring(
                center=np.array([0.0, y, 0.0], dtype=np.float32),
                x_axis=x_ax,
                y_axis=y_ax,
                z_axis=z_ax,
                rx=rx,
                rz=rz,
                v=t,
                b0=b0,
                b1=b1,
                w0=w0,
                w1=w1,
                neck_dip_m=dip,
                neck_style=spec.neckline,
            )
        )
    return rings


def _build_limb_tube(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    length_fraction: float,
    r_start: float,
    r_mid: float,
    r_end: float,
    n_rings: int,
    segments: int,
    bone_parent: int,
    bone_upper: int,
    bone_lower: int,
    root_tuck_m: float = 0.025,
) -> _TubePart:
    """Build a 2-segment swept limb tube (sleeve or pant leg) with smooth joint weight blending."""
    d_upper = p1 - p0
    d_lower = p2 - p1
    len_u = max(float(np.linalg.norm(d_upper)), 1e-4)
    len_l = max(float(np.linalg.norm(d_lower)), 1e-4)
    u_dir = d_upper / len_u
    l_dir = d_lower / len_l
    total_len = (len_u + len_l) * float(np.clip(length_fraction, 0.05, 1.05))
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    rings: list[_Ring] = []
    for i in range(n_rings + 1):
        frac = i / n_rings
        dist = -root_tuck_m + frac * (total_len + root_tuck_m)
        if dist <= len_u:
            center = p0 + dist * u_dir
            axis = u_dir
        else:
            center = p1 + (dist - len_u) * l_dir
            axis = l_dir

        # Cross-section X axis perpendicular to bone axis and forward +Z.
        x_ax = np.cross(axis, z_ax)
        x_norm = float(np.linalg.norm(x_ax))
        x_ax = (x_ax / x_norm) if x_norm > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

        joint_frac = dist / max(len_u + len_l, 1e-4)
        knee_pos = len_u / max(len_u + len_l, 1e-4)
        if joint_frac <= knee_pos:
            u = max(joint_frac, 0.0) / max(knee_pos, 1e-4)
            rad = r_start * (1.0 - u) + r_mid * u
        else:
            u = (joint_frac - knee_pos) / max(1.0 - knee_pos, 1e-4)
            rad = r_mid * (1.0 - u) + r_end * u

        if dist < 0.25 * len_u:
            w_up = _smoothstep(-root_tuck_m, 0.25 * len_u, dist)
            b0, b1, w0, w1 = bone_parent, bone_upper, 1.0 - w_up, w_up
        elif dist < len_u - 0.12 * len_u:
            b0, b1, w0, w1 = bone_upper, bone_lower, 1.0, 0.0
        elif dist < len_u + 0.12 * len_l:
            w_low = _smoothstep(len_u - 0.12 * len_u, len_u + 0.12 * len_l, dist)
            b0, b1, w0, w1 = bone_upper, bone_lower, 1.0 - w_low, w_low
        else:
            b0, b1, w0, w1 = bone_lower, bone_upper, 1.0, 0.0

        rings.append(_Ring(center, x_ax.astype(np.float32), axis, z_ax, rad, rad, frac, b0, b1, w0, w1))

    # Axis runs downward/outward from parent -> child, so flip winding to keep normals outward.
    return _build_swept_tube(rings, segments=segments, flip_winding=True)


def generate_tshirt(spec: GarmentSpec, profile: BodyProfile) -> GarmentMesh:
    """Generate a skinned 3D t-shirt (torso + optional sleeves) fitted to `profile`."""
    joints = build_bind_joints(profile)
    parts: list[_TubePart] = [_build_swept_tube(_build_torso_rings(spec, profile), spec.radial_segments)]

    if spec.sleeve_length > 0.02:
        r_sh = 0.068 + 0.65 * spec.ease_m
        r_el = 0.056 + 0.55 * spec.ease_m
        r_wr = 0.048 + 0.45 * spec.ease_m
        parts.append(
            _build_limb_tube(
                joints[LEFT_SHOULDER],
                joints[LEFT_ELBOW],
                joints[LEFT_WRIST],
                spec.sleeve_length,
                r_sh,
                r_el,
                r_wr,
                spec.sleeve_rings,
                spec.sleeve_segments,
                BONE_SPINE,
                BONE_L_UPPER_ARM,
                BONE_L_FOREARM,
            )
        )
        parts.append(
            _build_limb_tube(
                joints[RIGHT_SHOULDER],
                joints[RIGHT_ELBOW],
                joints[RIGHT_WRIST],
                spec.sleeve_length,
                r_sh,
                r_el,
                r_wr,
                spec.sleeve_rings,
                spec.sleeve_segments,
                BONE_SPINE,
                BONE_R_UPPER_ARM,
                BONE_R_FOREARM,
            )
        )
    return _merge_parts(spec, parts)


def generate_pants(spec: GarmentSpec, profile: BodyProfile) -> GarmentMesh:
    """Generate skinned 3D pants (pelvis/waistband + left/right legs) fitted to `profile`."""
    joints = build_bind_joints(profile)
    x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_ax = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    width_scale = _LEG_WIDTH_SCALE.get(spec.leg_width, 1.0)
    pelvis_rx = 0.52 * profile.hip_width_m + spec.ease_m
    pelvis_rz = 0.31 * profile.hip_width_m + spec.ease_m

    pelvis_rings: list[_Ring] = []
    y_bot, y_top = -0.14, spec.waist_rise_m
    for i in range(spec.pelvis_rings + 1):
        t = i / spec.pelvis_rings
        y = y_bot + t * (y_top - y_bot)
        hip_curve = 0.94 + 0.06 * math.sin(t * math.pi)
        w_sp = 0.15 * _smoothstep(0.6, 1.0, t)
        pelvis_rings.append(
            _Ring(
                center=np.array([0.0, y, 0.0], dtype=np.float32),
                x_axis=x_ax,
                y_axis=y_ax,
                z_axis=z_ax,
                rx=pelvis_rx * hip_curve,
                rz=pelvis_rz * hip_curve,
                v=t,
                b0=BONE_PELVIS,
                b1=BONE_SPINE,
                w0=1.0 - w_sp,
                w1=w_sp,
            )
        )

    # Start legs slightly below hip_center and tucked inside pelvis width so they join seamlessly.
    hip_in = 0.22 * profile.hip_width_m
    l_hip_start = joints[LEFT_HIP] + np.array([-hip_in, -0.05, 0.0], dtype=np.float32)
    r_hip_start = joints[RIGHT_HIP] + np.array([hip_in, -0.05, 0.0], dtype=np.float32)
    r_thigh = (0.24 * profile.hip_width_m + spec.ease_m) * width_scale
    r_knee = (0.19 * profile.hip_width_m + spec.ease_m) * width_scale
    r_ankle = (0.17 * profile.hip_width_m + spec.ease_m) * width_scale
    parts: list[_TubePart] = [
        _build_swept_tube(pelvis_rings, spec.radial_segments),
        _build_limb_tube(
            l_hip_start,
            joints[LEFT_KNEE],
            joints[LEFT_ANKLE],
            spec.hem_length,
            r_thigh,
            r_knee,
            r_ankle,
            spec.leg_rings,
            spec.leg_segments,
            BONE_PELVIS,
            BONE_L_THIGH,
            BONE_L_SHIN,
            root_tuck_m=0.0,
        ),
        _build_limb_tube(
            r_hip_start,
            joints[RIGHT_KNEE],
            joints[RIGHT_ANKLE],
            spec.hem_length,
            r_thigh,
            r_knee,
            r_ankle,
            spec.leg_rings,
            spec.leg_segments,
            BONE_PELVIS,
            BONE_R_THIGH,
            BONE_R_SHIN,
            root_tuck_m=0.0,
        ),
    ]
    return _merge_parts(spec, parts)


def generate_garment(spec: GarmentSpec, profile: BodyProfile) -> GarmentMesh:
    """Load an optional .glb asset or dispatch to the procedural generator."""
    if spec.mesh_file:
        path = Path(spec.mesh_file)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.exists():
            return load_glb_garment(path, spec, profile)
        log.warning(
            "Configured mesh_file %s not found; falling back to procedural %s", path, spec.garment_type
        )
    if spec.garment_type in ("tshirt", "longsleeve", "hoodie", "jacket"):
        return generate_tshirt(spec, profile)
    if spec.garment_type in ("pants", "shorts"):
        return generate_pants(spec, profile)
    raise ValueError(f"Unsupported garment_type: {spec.garment_type!r}")


def load_or_generate_garment(
    garment_type: str,
    profile: BodyProfile,
    cache_dir: Path | None = None,
    config_dir: Path | None = None,
) -> tuple[GarmentSpec, GarmentMesh]:
    """Load a cached GarmentMesh from disk, or generate and cache it once."""
    spec = load_garment_spec(garment_type, config_dir=config_dir)
    c_dir = cache_dir or DEFAULT_CACHE_DIR
    cache_path = c_dir / f"{cache_key(spec, profile)}.npz"
    cached = load_garment_cache(cache_path)
    if cached is not None:
        log.debug(
            "Loaded cached garment %s (%d verts) from %s", garment_type, cached.vertex_count, cache_path
        )
        return spec, cached

    mesh = generate_garment(spec, profile)
    save_garment_cache(mesh, cache_path)
    log.info(
        "Generated & cached garment %s (%d verts, %d tris) -> %s",
        garment_type,
        mesh.vertex_count,
        mesh.triangle_count,
        cache_path,
    )
    return spec, mesh


def load_or_generate_glb_garment(
    glb_path: Path,
    profile: BodyProfile,
    cache_dir: Path | None = None,
    texture_cache_dir: Path | None = None,
) -> tuple[GarmentSpec, GarmentMesh, GarmentTexture | None]:
    """Load any `.glb` file (auto-inferring spec if no YAML exists), caching mesh & embedded texture."""
    spec = infer_glb_spec(glb_path)
    c_dir = cache_dir or DEFAULT_CACHE_DIR
    cache_path = c_dir / f"{cache_key(spec, profile)}.npz"
    mesh = load_garment_cache(cache_path)
    if mesh is None:
        mesh = load_glb_garment(glb_path, spec, profile)
        save_garment_cache(mesh, cache_path)
    embedded_tex = extract_glb_embedded_texture(glb_path, cache_dir=texture_cache_dir)
    return spec, mesh, embedded_tex
