"""Checks a generated (or loaded) HALO garment before it may be registered or rendered."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tryon.body import BodyProfile
from tryon.garments.skeleton import (
    BONE_L_FOREARM,
    BONE_L_UPPER_ARM,
    BONE_NECK,
    BONE_PELVIS,
    BONE_R_FOREARM,
    BONE_R_UPPER_ARM,
    BONE_SPINE,
    NUM_BONES,
)
from tryon.reconstruct.panels import LABEL_SEAM
from tryon.reconstruct.tshirt import body_half_axes

TEE_BONES = {
    BONE_PELVIS,
    BONE_SPINE,
    BONE_NECK,
    BONE_L_UPPER_ARM,
    BONE_L_FOREARM,
    BONE_R_UPPER_ARM,
    BONE_R_FOREARM,
}
MAX_VERTICES = 20_000
MAX_TEXTURE = 1024


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "metrics": self.metrics}


def validate_tee(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    bone_ids: np.ndarray,
    bone_w: np.ndarray,
    indices: np.ndarray,
    panel: np.ndarray,
    texture_shape: tuple[int, ...],
    profile: BodyProfile,
    beta: np.ndarray | None = None,
    measurements_cm: dict[str, float] | None = None,
) -> ValidationReport:
    r = ValidationReport()
    v = len(positions)
    tri = np.asarray(indices).reshape(-1, 3)
    if v == 0 or len(tri) == 0:
        r.errors.append("empty mesh")
        return r
    if v > MAX_VERTICES:
        r.errors.append(f"{v} vertices exceeds the renderer budget {MAX_VERTICES}")
    for name, arr in (("positions", positions), ("normals", normals), ("uvs", uvs), ("weights", bone_w)):
        if len(arr) != v:
            r.errors.append(f"{name} count {len(arr)} != vertex count {v}")
        elif not np.all(np.isfinite(arr)):
            r.errors.append(f"{name} contain NaN/Inf")
    if r.errors:
        return r
    if tri.max() >= v:
        r.errors.append("triangle index out of range")
    nl = np.linalg.norm(normals, axis=1)
    r.metrics["normal_len_err_max"] = float(np.abs(nl - 1).max())
    if np.abs(nl - 1).max() > 1e-3:
        r.errors.append("normals are not unit length")
    if uvs.min() < -1e-4 or uvs.max() > 1 + 1e-4:
        r.errors.append("UVs outside [0, 1]")
    if max(texture_shape[:2]) > MAX_TEXTURE:
        r.errors.append(f"texture {texture_shape[1]}x{texture_shape[0]} exceeds {MAX_TEXTURE}")

    # skinning
    if bone_ids.max() >= NUM_BONES:
        r.errors.append(f"bone index {int(bone_ids.max())} outside the {NUM_BONES}-bone skeleton")
    w = bone_w[:, :2]
    if np.any(bone_w[:, 2:] > 1e-6):
        r.errors.append("more than 2 bone influences")
    sums = w.sum(axis=1)
    r.metrics["weight_sum_err_max"] = float(np.abs(sums - 1).max())
    if np.abs(sums - 1).max() > 1e-3:
        r.errors.append("bone weights do not sum to 1")
    used = set(np.unique(bone_ids[:, :2][w > 1e-4]).tolist())
    r.metrics["bones_used"] = float(len(used))
    if not used <= TEE_BONES:
        r.errors.append(f"T-shirt weighted to non-upper-body bones {sorted(used - TEE_BONES)}")

    # coordinate system + proportions (meters, Y-up, +Z = front)
    n_outer = len(panel) // 2
    outer = positions[:n_outer]
    side = panel[:n_outer, 2]
    lo, hi = outer.min(axis=0), outer.max(axis=0)
    r.metrics.update(
        {"width_m": float(hi[0] - lo[0]), "height_m": float(hi[1] - lo[1]), "depth_m": float(hi[2] - lo[2])}
    )
    if not (0.3 < hi[1] - lo[1] < 1.2):
        r.errors.append(f"height {hi[1] - lo[1]:.2f} m is not a T-shirt (expected 0.3-1.2 m)")
    if not (0.35 < hi[0] - lo[0] < 1.6):
        r.errors.append(f"width {hi[0] - lo[0]:.2f} m is implausible")
    if abs(float(outer[:, 0].mean())) > 0.04:
        r.warnings.append("garment is not centred on X (asymmetric photo or landmarks)")
    fz, bz = float(outer[side > 0, 2].mean()), float(outer[side < 0, 2].mean())
    if not (fz > 0 > bz):
        r.errors.append("front panel is not in front of the body (+Z) - coordinate system mismatch")
    if not (hi[1] > profile.torso_length_m > lo[1]):
        r.errors.append("garment does not span the shoulder height of the bind body")

    # orientation: outer shell faces away from the body
    ot = tri[np.all(tri < n_outer, axis=1)]
    fn = np.cross(positions[ot[:, 1]] - positions[ot[:, 0]], positions[ot[:, 2]] - positions[ot[:, 0]])
    cen = positions[ot].mean(axis=1)
    rad = cen * np.array([1.0, 0.0, 1.0])
    central = np.abs(cen[:, 0]) < 0.12
    frac_out = float(np.mean(np.sum(fn[central] * rad[central], axis=1) > 0)) if np.any(central) else 0.0
    r.metrics["outward_fraction"] = frac_out
    if frac_out < 0.95:
        r.errors.append(f"only {frac_out:.0%} of torso triangles face outward")

    # inside-body check on the torso (body proxy = the profile ellipses)
    torso = np.ones(n_outer, bool) if beta is None else beta[:n_outer] < 0.05
    yy = outer[:, 1]
    torso &= (yy > 0.02) & (yy < profile.torso_length_m - 0.06)
    if np.any(torso):
        a, b = body_half_axes(yy[torso].astype(np.float64), profile)
        q = (outer[torso, 0] / a) ** 2 + (outer[torso, 2] / b) ** 2
        inside = float(np.mean(q < 1.0))
        r.metrics["torso_inside_body_fraction"] = inside
        if inside > 0.02:
            r.errors.append(f"{inside:.1%} of torso vertices are inside the body")

    # seams are closed
    lab = panel[:n_outer, 3].astype(int)
    key = np.round(panel[:n_outer, :2].astype(np.float64) / 1e-6).astype(np.int64)
    back = {tuple(key[i]): i for i in np.flatnonzero((lab == LABEL_SEAM) & (side < 0))}
    gaps = [
        float(np.linalg.norm(outer[i] - outer[back[tuple(key[i])]]))
        for i in np.flatnonzero((lab == LABEL_SEAM) & (side > 0))
        if tuple(key[i]) in back
    ]
    r.metrics["seam_pairs"] = float(len(gaps))
    r.metrics["seam_gap_max_m"] = max(gaps) if gaps else 0.0
    if not gaps:
        r.errors.append("no front/back seam pairs found")
    elif max(gaps) > 1e-4:
        r.errors.append(f"seam not closed (max gap {max(gaps) * 1000:.1f} mm)")

    if measurements_cm:
        chest = measurements_cm.get("chest_flat_cm", 0.0)
        length = measurements_cm.get("body_length_cm", 0.0)
        if not (30 <= chest <= 85):
            r.errors.append(f"flat chest width {chest:.1f} cm is implausible (check the scale input)")
        if not (40 <= length <= 110):
            r.errors.append(f"body length {length:.1f} cm is implausible (check the scale input)")
    return r
