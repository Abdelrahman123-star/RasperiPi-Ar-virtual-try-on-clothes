"""Dress template: one long body tube (bodice + skirt) wrapped from the front-view outline.

Differences from the T-shirt template (tshirt.py), whose torso wrap it reuses:

* no sleeves: short cap sleeves stay part of the top edge and fold onto the shoulders;
* vertical scale in two parts: the bodice is scaled so the narrowest row (the waist) sits on the
  wearer's waist; the skirt keeps that scale unless the hem would go below the ankles, then it is
  compressed (shop photos are often drawn with long legs, measured on the user's dress: 1.97 m);
* weights: spine/pelvis like a T-shirt; the skirt below the hips follows the thighs partly, more at
  the sides than at the centre front/back, so each vertex still has at most two bones and the
  centre never tears;
* the outline may be a flat-lay or a dress on a mannequin: either way the width scale is the one
  that gives the bodice a small, fixed ease over the body (fit to the wearer).

Garment frame: meters, X = wearer's left (+), Y = 0 at the shoulder seam, up positive.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from tryon.body import BodyProfile
from tryon.garments.skeleton import BONE_L_THIGH, BONE_PELVIS, BONE_R_THIGH, BONE_SPINE, NUM_BONES
from tryon.reconstruct.landmarks import _row_run, _top_profile
from tryon.reconstruct.panels import LABEL_HEM, LABEL_NECK, LABEL_SEAM, PanelMesh, mesh_outline, path_between
from tryon.reconstruct.tshirt import (
    SHOULDER_SEAM_ABOVE_JOINT_M,
    TEE_BIND_ARM_ANGLE_DEG,
    WrapResult,
    _ellipse_perimeter,
    _smoothstep,
    _torso_map,
    body_half_axes,
)

WAIST_ABOVE_HIP_FRAC = 0.38  # natural waist this fraction of the torso length above the hip joints
HEM_ABOVE_ANKLE_M = 0.03  # a floor-length skirt ends just above the ankle joints (no floor clipping)
DRESS_EASE_FLAT_M = 0.02  # fitted bodice: flat width = body + 2 cm (a T-shirt has 3.5 cm)
LEG_FOLLOW = 0.6  # at most this share of a skirt vertex follows the thigh (sides), 0 at the centre


@dataclass
class DressLandmarks:
    center_x: float
    top_y: float  # highest outline row (collar / straps)
    shoulder_y: float  # widest row near the top = shoulder seam level
    waist_y: float  # narrowest bodice row
    hem_y: float
    hps_left: tuple[float, float]  # neck edge points (image left / right)
    hps_right: tuple[float, float]
    hem_left: tuple[float, float]
    hem_right: tuple[float, float]
    confidence: dict[str, float]


def dress_upright_rotation(mask: np.ndarray) -> int:
    """90-degree CCW turns that make a dress upright: taller than wide, wide hem at the bottom."""
    best_k, best = 0, -1e9
    for k in range(4):
        m = np.rot90(mask, k) > 0
        rows = np.flatnonzero(m.any(axis=1))
        cols = np.flatnonzero(m.any(axis=0))
        if len(rows) < 10:
            continue
        w = np.array([np.ptp(np.flatnonzero(m[r])) if m[r].any() else 0 for r in rows], dtype=np.float32)
        q = max(len(w) // 4, 1)
        score = float(w[-q:].mean() - w[:q].mean()) / max(float(w.max()), 1.0)
        score += 1.0 if len(rows) > len(cols) else 0.0
        if score > best:
            best_k, best = k, score
    return best_k


def detect_dress_landmarks(mask: np.ndarray) -> DressLandmarks:
    """Landmarks of an upright dress outline. Raises ValueError if it is not dress-like."""
    m = mask > 0
    rows = np.flatnonzero(m.any(axis=1))
    if len(rows) < 100:
        raise ValueError("silhouette too small")
    y0, y1 = int(rows[0]), int(rows[-1])
    h = y1 - y0
    band_cols = (np.flatnonzero(m[y]) for y in range(y0 + h // 4, y0 + h // 2))
    mids = [0.5 * (c.min() + c.max()) for c in band_cols]
    cx = float(np.median(mids))
    icx = round(cx)
    width = np.zeros(m.shape[0])
    for y in range(y0, y1 + 1):
        r = _row_run(m[y], icx)
        if r is not None:
            width[y] = r[1] - r[0]
    top_band = np.arange(y0, y0 + max(int(0.15 * h), 3))
    shoulder_y = int(top_band[np.argmax(width[top_band])])
    lo, hi = shoulder_y + int(0.05 * h), shoulder_y + int(0.40 * h)
    band = np.arange(lo, hi)
    band = band[width[band] > 0]
    if len(band) < 10:
        raise ValueError("no bodice found below the shoulders")
    waist_y = int(band[np.argmin(width[band])])
    if width[waist_y] > 0.9 * width[shoulder_y]:
        raise ValueError("no waist found (not a dress outline?)")

    # neck edges: a high neck is a run at the centre of the top rows, an open neckline a gap
    top = _top_profile(m)
    probe_y = round(y0 + 0.35 * (shoulder_y - y0))
    run = _row_run(m[probe_y], icx)
    if run is not None and (run[1] - run[0]) < 0.8 * width[shoulder_y]:
        neck_half = 0.5 * (run[1] - run[0])
    else:
        gap_l = icx
        while gap_l > 0 and not m[shoulder_y, gap_l]:
            gap_l -= 1
        gap_r = icx
        while gap_r < m.shape[1] - 1 and not m[shoulder_y, gap_r]:
            gap_r += 1
        neck_half = max(0.5 * (gap_r - gap_l), 0.08 * width[shoulder_y])
    xl, xr = cx - neck_half, cx + neck_half
    hps_l = (float(xl), float(top[round(xl)]))
    hps_r = (float(xr), float(top[round(xr)]))

    hem_row = y1 - 2
    hem_cols = np.flatnonzero(m[hem_row])
    hr = _row_run(m[hem_row], icx) or (int(hem_cols.min()), int(hem_cols.max()))
    left_w, right_w = cx - hr[0], hr[1] - cx
    sym = 1.0 - min(1.0, abs(left_w - right_w) / max(left_w + right_w, 1.0))
    return DressLandmarks(
        center_x=cx,
        top_y=float(y0),
        shoulder_y=float(shoulder_y),
        waist_y=float(waist_y),
        hem_y=float(hem_row),
        hps_left=hps_l,
        hps_right=hps_r,
        hem_left=(float(hr[0]), float(hem_row)),
        hem_right=(float(hr[1]), float(hem_row)),
        confidence={
            "symmetry": float(sym),
            "waist": float(1.0 - width[waist_y] / max(width[shoulder_y], 1.0)),
        },
    )


def build_dress_panel_mesh(mask: np.ndarray, lm: DressLandmarks, spacing_px: float) -> PanelMesh:
    points, nb, tri = mesh_outline(mask, spacing_px, strict_edges=True)
    boundary = points[:nb]
    labels = np.zeros(len(points), dtype=np.uint8)
    labels[:nb] = LABEL_SEAM

    def nearest(pt: tuple[float, float]) -> int:
        return int(np.argmin(((boundary - np.asarray(pt)) ** 2).sum(axis=1)))

    labels[path_between(nb, nearest(lm.hps_left), nearest(lm.hps_right))] = LABEL_NECK
    labels[path_between(nb, nearest(lm.hem_left), nearest(lm.hem_right))] = LABEL_HEM
    return PanelMesh(points, labels, tri, tri.copy(), float(spacing_px))


@dataclass
class DressParams:
    scale_x_m_per_px: float
    ky_top: float  # m per px above the waist row
    ky_skirt: float  # m per px below it
    center_x_px: float
    ref_y_px: float  # pixel row of Y_g = 0 (shoulder seam)
    waist_y_px: float
    prof_y: list[float]  # outline profile (ascending Y): centre and flat half width
    prof_c: list[float]
    prof_w: list[float]
    top_x: list[float]  # top edge over X (front = back: one outline)
    top_front: list[float]
    top_back: list[float]
    neck_half_m: float
    neck_center_m: float
    waist_y_m: float
    hem_y_m: float
    top_y_m: float
    bind_arm_angle_deg: float = TEE_BIND_ARM_ANGLE_DEG

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> DressParams:
        return DressParams(**d)

    def px_to_garment(self, pts_px: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_px, dtype=np.float64)
        y = p[:, 1]
        above = (self.ref_y_px - y) * self.ky_top
        below = (self.ref_y_px - self.waist_y_px) * self.ky_top - (y - self.waist_y_px) * self.ky_skirt
        gy = np.where(y <= self.waist_y_px, above, below)
        return np.stack([(p[:, 0] - self.center_x_px) * self.scale_x_m_per_px, gy], axis=1)


def _waist_bind_y(profile: BodyProfile) -> float:
    return WAIST_ABOVE_HIP_FRAC * profile.torso_length_m


def _anchor(profile: BodyProfile) -> float:
    return profile.torso_length_m + SHOULDER_SEAM_ABOVE_JOINT_M  # bind y of Y_g = 0


def _hem_limit_bind_y(profile: BodyProfile) -> float:
    return -(profile.thigh_m + profile.shin_m) + HEM_ABOVE_ANKLE_M


def _required_half_width(y_bind: np.ndarray, profile: BodyProfile) -> np.ndarray:
    a, b = body_half_axes(y_bind, profile)
    return 0.25 * _ellipse_perimeter(a, b) + 0.5 * DRESS_EASE_FLAT_M


def _bust_band(y: np.ndarray, waist_y: float) -> np.ndarray:
    """Rows between 20 % and 60 % of the way from the shoulder seam (Y = 0) to the waist."""
    return (y < 0.2 * waist_y) & (y > 0.6 * waist_y)


def build_dress_params(mask: np.ndarray, lm: DressLandmarks, profile: BodyProfile) -> DressParams:
    """Measure the outline and scale it onto `profile` (bodice fitted, waist on the waist)."""
    m = mask > 0
    icx = round(lm.center_x)
    rows, cs, ws = [], [], []
    for y in range(round(lm.top_y), round(lm.hem_y) + 1, 2):
        r = _row_run(m[y], icx)
        if r is None:
            continue
        rows.append(y)
        cs.append(0.5 * (r[0] + r[1]) - lm.center_x)
        ws.append(0.5 * (r[1] - r[0]))
    rows_a, cs_a, ws_a = np.array(rows, float), np.array(cs), np.array(ws)

    ky_top = (_anchor(profile) - _waist_bind_y(profile)) / max(lm.waist_y - lm.shoulder_y, 1.0)
    waist_y_m = -(lm.waist_y - lm.shoulder_y) * ky_top
    skirt_m = _waist_bind_y(profile) - _hem_limit_bind_y(profile)
    ky_skirt = min(ky_top, skirt_m / max(lm.hem_y - lm.waist_y, 1.0))
    tmp = DressParams(
        1.0, ky_top, ky_skirt, lm.center_x, lm.shoulder_y, lm.waist_y, [], [], [], [], [], [], 0, 0, 0, 0, 0
    )
    gy = tmp.px_to_garment(np.stack([np.zeros_like(rows_a), rows_a], axis=1))[:, 1]
    # width scale from the bust band: DRESS_EASE over the body there. Where the body is wider than the
    # photo (a mannequin's narrow waist) the wrap keeps the 6 mm minimum gap: the fabric hugs.
    bodice = _bust_band(gy, waist_y_m) & (ws_a > 0)
    need = _required_half_width(_anchor(profile) + gy[bodice], profile)
    sx = float(np.max(need / ws_a[bodice]))

    top = _top_profile(m)
    cols = np.flatnonzero(np.isfinite(top))
    top_y_g = tmp.px_to_garment(np.stack([cols.astype(float), top[cols]], axis=1))[:, 1]
    order = np.argsort(gy)
    return DressParams(
        scale_x_m_per_px=sx,
        ky_top=ky_top,
        ky_skirt=ky_skirt,
        center_x_px=lm.center_x,
        ref_y_px=lm.shoulder_y,
        waist_y_px=lm.waist_y,
        prof_y=[float(v) for v in gy[order]],
        prof_c=[float(v) for v in cs_a[order] * sx],
        prof_w=[float(v) for v in ws_a[order] * sx],
        top_x=[float(v) for v in (cols - lm.center_x) * sx],
        top_front=[float(v) for v in top_y_g],
        top_back=[float(v) for v in top_y_g],
        neck_half_m=float(0.5 * (lm.hps_right[0] - lm.hps_left[0]) * sx),
        neck_center_m=float((0.5 * (lm.hps_left[0] + lm.hps_right[0]) - lm.center_x) * sx),
        waist_y_m=float(waist_y_m),
        hem_y_m=float(gy.min()),
        top_y_m=float(gy.max() if len(gy) else 0.0),
    )


def scale_dress_params_xy(p: DressParams, kx: float, ky: float) -> DressParams:
    d = p.to_dict()
    d["scale_x_m_per_px"] *= kx
    d["ky_top"] *= ky
    d["ky_skirt"] *= ky
    for k in ("prof_c", "prof_w", "top_x"):
        d[k] = [v * kx for v in d[k]]
    for k in ("prof_y", "top_front", "top_back"):
        d[k] = [v * ky for v in d[k]]
    d["neck_half_m"] *= kx
    d["neck_center_m"] *= kx
    for k in ("waist_y_m", "hem_y_m", "top_y_m"):
        d[k] *= ky
    return DressParams(**d)


def fit_dress_to_body(p: DressParams, profile: BodyProfile) -> tuple[float, float]:
    """(kx, ky) that refit a built dress to another body: waist on the waist, hem above the ankles,
    fitted bodice."""
    ky = (_anchor(profile) - _waist_bind_y(profile)) / max(-p.waist_y_m, 1e-3)
    ky_hem = (_anchor(profile) - _hem_limit_bind_y(profile)) / max(-p.hem_y_m, 1e-3)
    ky = min(ky, ky_hem)
    y = np.asarray(p.prof_y) * ky
    w = np.asarray(p.prof_w)
    bodice = _bust_band(y, p.waist_y_m * ky) & (w > 1e-3)
    if not np.any(bodice):
        return 1.0, float(ky)
    kx = float(np.max(_required_half_width(_anchor(profile) + y[bodice], profile) / w[bodice]))
    return kx, float(ky)


def wrap_dress(xy: np.ndarray, side: np.ndarray, p: DressParams, profile: BodyProfile) -> WrapResult:
    """Garment-frame panel points (V, 2), side +1 front / -1 back -> bind space (one body tube)."""
    xy = np.asarray(xy, dtype=np.float64)
    side = np.asarray(side, dtype=np.float64)
    pos, _, gap = _torso_map(xy, side, p, profile, _anchor(profile))
    yc = profile.torso_length_m - 0.12
    chest_rows = np.abs(pos[:, 1] - yc) < 0.03
    chest_ease = float(np.median(gap[chest_rows])) if np.any(chest_rows) else float(np.median(gap))
    n = len(xy)
    return WrapResult(pos.astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), chest_ease)


def dress_weights(positions: np.ndarray, profile: BodyProfile) -> tuple[np.ndarray, np.ndarray]:
    """2-bone weights from bind positions: spine/pelvis above the hips, pelvis/thigh in the skirt."""
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    x, y = pos[:, 0], pos[:, 1]
    tl = profile.torso_length_m
    full = np.zeros((n, NUM_BONES))
    ws = _smoothstep(0.30 * tl, 0.68 * tl, y)
    leg = LEG_FOLLOW * (1.0 - _smoothstep(-0.45, -0.05, y))
    side = np.clip(x / (0.5 * profile.hip_width_m + 0.06), -1.0, 1.0)
    lw = leg * np.abs(side)
    full[:, BONE_SPINE] = ws
    full[:, BONE_PELVIS] = (1.0 - ws) * (1.0 - lw)
    full[:, BONE_L_THIGH] = np.where(x > 0, lw, 0.0)
    full[:, BONE_R_THIGH] = np.where(x <= 0, lw, 0.0)
    order = np.argsort(-full, axis=1)[:, :2]
    rows = np.arange(n)[:, None]
    w2 = full[rows, order]
    w2 = w2 / np.maximum(w2.sum(axis=1, keepdims=True), 1e-9)
    order[:, 1] = np.where(w2[:, 1] <= 1e-6, order[:, 0], order[:, 1])
    return order.astype(np.uint8), w2.astype(np.float32)


def dress_length_m(p: DressParams) -> float:
    return float(p.top_y_m - p.hem_y_m) if math.isfinite(p.hem_y_m) else 0.0
