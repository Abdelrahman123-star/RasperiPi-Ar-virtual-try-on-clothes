"""Checks a generated (or loaded) HALO garment before it may be registered or rendered."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tryon.body import LEFT_ANKLE, LEFT_HIP, LEFT_KNEE, RIGHT_ANKLE, RIGHT_HIP, RIGHT_KNEE, BodyProfile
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
    NUM_BONES,
    build_bind_joints,
)
from tryon.reconstruct.panels import LABEL_INTERIOR, LABEL_SEAM
from tryon.reconstruct.tshirt import body_half_axes

TEE_BONES = {
    BONE_PELVIS,
    BONE_SPINE,
    BONE_NECK,
    BONE_L_UPPER_ARM,
    BONE_L_FOREARM,
    BONE_L_SHIN,
    BONE_L_THIGH,
    BONE_R_UPPER_ARM,
    BONE_R_FOREARM,
    BONE_R_SHIN,
    BONE_R_THIGH,
}
TROUSER_BONES = {BONE_PELVIS, BONE_L_THIGH, BONE_L_SHIN, BONE_R_THIGH, BONE_R_SHIN}
DRESS_BONES = {BONE_SPINE, BONE_PELVIS, BONE_L_THIGH, BONE_R_THIGH}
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


# One to four open edges is a pin-prick crack (a single bad triangle from a rough photo outline), not a
# visible hole: found on a real phone photo on 2026-12-20 whose garment was otherwise fully valid.
MAX_TINY_HOLE_EDGES = 4


def _report_holes(r: ValidationReport, holes: int) -> None:
    r.metrics["hole_edges"] = float(holes)
    if holes > MAX_TINY_HOLE_EDGES:
        r.errors.append(f"mesh has holes ({holes} open edges inside the panel)")
    elif holes:
        r.warnings.append(f"tiny crack in the mesh ({holes} open edges), garment kept")


def _check_seams(r: ValidationReport, panel: np.ndarray, outer: np.ndarray, indices: np.ndarray) -> None:
    """Seams closed (front/back vertices with the same 2D point coincide in 3D) and no holes."""
    n_outer = len(outer)
    side = panel[:n_outer, 2]
    lab = panel[:n_outer, 3].astype(int)
    key = np.round(panel[:n_outer, :2].astype(np.float64) / 1e-6).astype(np.int64)
    back = {tuple(key[i]): i for i in np.flatnonzero((lab == LABEL_SEAM) & (side < 0))}
    gaps = [
        float(np.linalg.norm(outer[i] - outer[back[tuple(key[i])]]))
        for i in np.flatnonzero((lab == LABEL_SEAM) & (side > 0))
        if tuple(key[i]) in back
    ]
    # holes: an open edge of the outer shell must lie on the outline (seam or opening), never inside
    tri = np.asarray(indices).reshape(-1, 3)
    ot = tri[np.all(tri < n_outer, axis=1)].astype(np.int64)
    e = np.sort(np.concatenate([ot[:, [0, 1]], ot[:, [1, 2]], ot[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    open_e = uniq[cnt == 1]
    holes = int(
        np.count_nonzero((lab[open_e[:, 0]] == LABEL_INTERIOR) & (lab[open_e[:, 1]] == LABEL_INTERIOR))
    )
    _report_holes(r, holes)
    r.metrics["seam_pairs"] = float(len(gaps))
    r.metrics["seam_gap_max_m"] = max(gaps) if gaps else 0.0
    if not gaps:
        r.errors.append("no front/back seam pairs found")
    elif max(gaps) > 1e-4:
        r.errors.append(f"seam not closed (max gap {max(gaps) * 1000:.1f} mm)")


def _check_basic(
    r: ValidationReport,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    bone_ids: np.ndarray,
    bone_w: np.ndarray,
    tri: np.ndarray,
    texture_shape: tuple[int, ...],
    allowed_bones: set[int],
    what: str,
) -> bool:
    """Counts, finiteness, unit normals, UVs, texture size and skinning. False = stop checking."""
    v = len(positions)
    if v == 0 or len(tri) == 0:
        r.errors.append("empty mesh")
        return False
    if v > MAX_VERTICES:
        r.errors.append(f"{v} vertices exceeds the renderer budget {MAX_VERTICES}")
    for name, arr in (("positions", positions), ("normals", normals), ("uvs", uvs), ("weights", bone_w)):
        if len(arr) != v:
            r.errors.append(f"{name} count {len(arr)} != vertex count {v}")
        elif not np.all(np.isfinite(arr)):
            r.errors.append(f"{name} contain NaN/Inf")
    if r.errors:
        return False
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
    if not used <= allowed_bones:
        r.errors.append(f"{what} weighted to unexpected bones {sorted(used - allowed_bones)}")
    return True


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
    what: str = "T-shirt",
    allowed_bones: set[int] | None = None,
    height_range_m: tuple[float, float] = (0.3, 1.2),
    length_range_cm: tuple[float, float] = (40.0, 110.0),
) -> ValidationReport:
    """Upper-body garments: T-shirt, jacket (long sleeves) and dress (what/bones/ranges)."""
    r = ValidationReport()
    tri = np.asarray(indices).reshape(-1, 3)
    bones = TEE_BONES if allowed_bones is None else allowed_bones
    if not _check_basic(r, positions, normals, uvs, bone_ids, bone_w, tri, texture_shape, bones, what):
        return r

    # coordinate system + proportions (meters, Y-up, +Z = front)
    n_outer = len(panel) // 2
    outer = positions[:n_outer]
    side = panel[:n_outer, 2]
    lo, hi = outer.min(axis=0), outer.max(axis=0)
    r.metrics.update(
        {"width_m": float(hi[0] - lo[0]), "height_m": float(hi[1] - lo[1]), "depth_m": float(hi[2] - lo[2])}
    )
    h0, h1 = height_range_m
    if not (h0 < hi[1] - lo[1] < h1):
        r.errors.append(f"height {hi[1] - lo[1]:.2f} m is not a {what} (expected {h0}-{h1} m)")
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

    _check_seams(r, panel, outer, indices)

    if measurements_cm:
        chest = measurements_cm.get("chest_flat_cm", 0.0)
        length = measurements_cm.get("body_length_cm", 0.0)
        if not (30 <= chest <= 85):
            r.errors.append(f"flat chest width {chest:.1f} cm is implausible (check the scale input)")
        if not (length_range_cm[0] <= length <= length_range_cm[1]):
            r.errors.append(f"body length {length:.1f} cm is implausible (check the scale input)")
    return r


def validate_trousers(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    bone_ids: np.ndarray,
    bone_w: np.ndarray,
    indices: np.ndarray,
    panel: np.ndarray,
    texture_shape: tuple[int, ...],
    profile: BodyProfile,
    measurements_cm: dict[str, float] | None = None,
) -> ValidationReport:
    """Same contract as validate_tee for the trousers template (bind body: hip joints at y = 0)."""
    from tryon.reconstruct.trousers import CROTCH_BELOW_HIP_M, _leg_axis, leg_body_radius

    r = ValidationReport()
    tri = np.asarray(indices).reshape(-1, 3)
    if not _check_basic(
        r, positions, normals, uvs, bone_ids, bone_w, tri, texture_shape, TROUSER_BONES, "Trousers"
    ):
        return r

    n_outer = len(panel) // 2
    outer = positions[:n_outer].astype(np.float64)
    side = panel[:n_outer, 2]
    yg = panel[:n_outer, 1].astype(np.float64)  # garment frame: 0 at the crotch
    lo, hi = outer.min(axis=0), outer.max(axis=0)
    r.metrics.update(
        {"width_m": float(hi[0] - lo[0]), "height_m": float(hi[1] - lo[1]), "depth_m": float(hi[2] - lo[2])}
    )
    if not (0.25 < hi[1] - lo[1] < 1.3):
        r.errors.append(f"height {hi[1] - lo[1]:.2f} m is not trousers/shorts (expected 0.25-1.3 m)")
    if not (0.25 < hi[0] - lo[0] < 1.0):
        r.errors.append(f"width {hi[0] - lo[0]:.2f} m is implausible")
    if abs(float(outer[:, 0].mean())) > 0.04:
        r.warnings.append("garment is not centred on X (asymmetric photo or landmarks)")
    fz, bz = float(outer[side > 0, 2].mean()), float(outer[side < 0, 2].mean())
    if not (fz > 0 > bz):
        r.errors.append("front panel is not in front of the body (+Z) - coordinate system mismatch")
    if not (hi[1] > 0.0 > lo[1]):
        r.errors.append("garment does not cover the hip joints of the bind body")

    # orientation: seat triangles face away from the pelvis axis
    ot = tri[np.all(tri < n_outer, axis=1)]
    fn = np.cross(outer[ot[:, 1]] - outer[ot[:, 0]], outer[ot[:, 2]] - outer[ot[:, 0]])
    cen = outer[ot].mean(axis=1)
    seat_t = (yg[ot].mean(axis=1) > 0.03) & (np.abs(cen[:, 0]) < 0.12)
    rad = cen * np.array([1.0, 0.0, 1.0])
    frac_out = float(np.mean(np.sum(fn[seat_t] * rad[seat_t], axis=1) > 0)) if np.any(seat_t) else 0.0
    r.metrics["outward_fraction"] = frac_out
    if frac_out < 0.95:
        r.errors.append(f"only {frac_out:.0%} of seat triangles face outward")

    # inside-body checks: seat against the hip ellipse, legs against the leg cylinders
    joints = build_bind_joints(profile)
    seat = (yg > 0.02) & (outer[:, 1] < profile.torso_length_m * 0.3)
    inside_n, total_n = 0, 0
    if np.any(seat):
        a, b = body_half_axes(outer[seat, 1], profile)
        inside_n += int(np.count_nonzero((outer[seat, 0] / a) ** 2 + (outer[seat, 2] / b) ** 2 < 1.0))
        total_n += int(np.count_nonzero(seat))
    leg_zone = yg < -0.12
    for sign, hip_i, knee_i, ank_i in (
        (1, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        (-1, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    ):
        sel = leg_zone & (outer[:, 0] * sign > 0)
        if not np.any(sel):
            continue
        axis_pt, t = _leg_axis(joints, hip_i, knee_i, ank_i, outer[sel, 1])
        d = np.linalg.norm((outer[sel] - axis_pt)[:, [0, 2]], axis=1)
        inside_n += int(np.count_nonzero(d < leg_body_radius(t) - 1e-4))
        total_n += int(np.count_nonzero(sel))
    inside = inside_n / max(total_n, 1)
    r.metrics["inside_body_fraction"] = float(inside)
    if inside > 0.02:
        r.errors.append(f"{inside:.1%} of trouser vertices are inside the body")
    r.metrics["crotch_below_hip_m"] = CROTCH_BELOW_HIP_M

    _check_seams(r, panel, outer, indices)

    if measurements_cm:
        waist = measurements_cm.get("waist_flat_cm", 0.0)
        inseam = measurements_cm.get("inseam_cm", 0.0)
        if not (20 <= waist <= 80):
            r.errors.append(f"flat waist width {waist:.1f} cm is implausible (check the scale input)")
        if not (5 <= inseam <= 110):
            r.errors.append(f"inseam {inseam:.1f} cm is implausible (check the scale input)")
    return r
