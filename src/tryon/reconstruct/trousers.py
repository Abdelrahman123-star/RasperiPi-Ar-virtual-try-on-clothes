"""Trousers / jeans template: flat front/back photos -> 3D trousers on the HALO bind body.

Garment frame (meters, from the front photo): X_g = wearer's left (+), Y_g = up (+), 0 at the
crotch. Flat-lay width = half the real circumference, so:

* above the crotch (seat/waist): the front panel covers the front half of an eased ellipse around
  the pelvis, the back panel the back half (like the T-shirt torso);
* below the crotch: each leg is a tube around the bind thigh/shin bones whose circumference is
  2 x the flat leg width; inseam (inner edge) and outseam (outer edge) are where front meets back;
* a 10 cm band below the crotch blends the hip ellipse into the two leg tubes.

Hidden properties (depth, roundness, back rise, thickness) come from this template and the body
profile, never from the photos.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from tryon.body import LEFT_ANKLE, LEFT_HIP, LEFT_KNEE, RIGHT_ANKLE, RIGHT_HIP, RIGHT_KNEE, BodyProfile
from tryon.garments.skeleton import (
    BONE_L_SHIN,
    BONE_L_THIGH,
    BONE_PELVIS,
    BONE_R_SHIN,
    BONE_R_THIGH,
    NUM_BONES,
    build_bind_joints,
)
from tryon.reconstruct.panels import (
    LABEL_LEG_HEM_L,
    LABEL_LEG_HEM_R,
    LABEL_SEAM,
    LABEL_WAIST,
    PanelMesh,
    mesh_outline,
    path_between,
)
from tryon.reconstruct.tshirt import (
    WrapResult,
    _ellipse_point_at_arc,
    _garment_ellipse,
    _smoothstep,
    body_half_axes,
)

CROTCH_BELOW_HIP_M = 0.06  # crotch seam this far below the MediaPipe hip joints
HEM_BELOW_ANKLE_M = 0.04  # full-length hem a little below the ankle joints
LEG_BLEND_M = 0.10  # hip ellipse -> leg tubes blend band below the crotch
HIP_FIT_EASE_FLAT_M = 0.02  # fitted: flat seat width >= body half hip circumference + this
LEG_MIN_GAP_M = 0.006
HIP_FLARE_OF_RISE = 0.8  # share of the rise over which the hips widen to the legs
# In a flat-lay the inner legs lie against each other below the real crotch, so the visible gap
# starts too low. Pattern rule of thumb: rise (waist -> crotch) ~ 32 % of the waist -> hem length.
RISE_FRACTION = 0.32
CROTCH_TOLERANCE = 0.03  # a gap this close to the rule is a normal photo, not touching legs


def leg_body_radius(t: np.ndarray) -> np.ndarray:
    """Approximate leg radius (m) at fraction t of hip->ankle (0 = hip, 1 = ankle)."""
    return np.interp(t, [0.0, 0.5, 1.0], [0.075, 0.052, 0.040])


# ---------------------------------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------------------------------
@dataclass
class TrouserLandmarks:
    center_x: float
    waist_left: tuple[float, float]  # image left end of the waistband top
    waist_right: tuple[float, float]
    crotch: tuple[float, float]  # crotch point used by the template (may be estimated, see confidence)
    crotch_gap: tuple[float, float]  # apex of the visible gap between the legs in the photo
    hem_left_outer: tuple[float, float]  # image-left leg (wearer's right on the front photo)
    hem_left_inner: tuple[float, float]
    hem_right_outer: tuple[float, float]
    hem_right_inner: tuple[float, float]
    confidence: dict[str, float] = field(default_factory=dict)
    hem_bottom_y: tuple[float, float] = (0.0, 0.0)  # lowest outline row of the image-left / -right leg

    def to_dict(self) -> dict:
        return asdict(self)


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def two_leg_rows(mask: np.ndarray, min_run: int = 8) -> np.ndarray:
    """Boolean per row: the row crosses two separate legs (two wide runs)."""
    m = mask > 0
    out = np.zeros(m.shape[0], bool)
    for y in range(m.shape[0]):
        r = [run for run in _runs(m[y]) if run[1] - run[0] >= min_run]
        out[y] = len(r) >= 2
    return out


def is_trousers(mask: np.ndarray) -> bool:
    """Category check: trousers have two separate legs in the lower part of the outline."""
    rows = np.flatnonzero((mask > 0).any(axis=1))
    if len(rows) < 20:
        return False
    two = two_leg_rows(mask)[rows]
    n = len(rows)
    return bool(two[n // 2 :].mean() > 0.5 and two[: n // 4].mean() < 0.2)


def trousers_upright_rotation(mask: np.ndarray) -> int:
    """90-degree CCW rotations that put the waist on top (legs = the end with two runs)."""
    best_k, best = 0, -1e9
    for k in range(4):
        m = np.rot90(mask, k)
        rows = np.flatnonzero(m.any(axis=1))
        if len(rows) < 20:
            continue
        two = two_leg_rows(m)[rows]
        n = len(rows)
        score = float(two[n // 2 :].mean() - two[: n // 2].mean())
        if score > best:
            best_k, best = k, score
    return best_k


def detect_trouser_landmarks(mask: np.ndarray) -> TrouserLandmarks:
    m = (mask > 0).astype(np.uint8)
    rows = np.flatnonzero(m.any(axis=1))
    y_top, y_bot = int(rows[0]), int(rows[-1])
    two = two_leg_rows(m)
    conf: dict[str, float] = {}

    # Crotch: top of the longest continuous block of rows that cross two legs (the legs may end
    # at different heights, so the very last rows can contain only one leg).
    d = np.diff(np.concatenate([[0], two.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(starts) == 0:
        raise ValueError("could not find the two legs (is this a pair of trousers?)")
    k = int(np.argmax(ends - starts))
    crotch_y = int(starts[k])
    runs = [r for r in _runs(m[crotch_y] > 0) if r[1] - r[0] >= 8]
    if len(runs) < 2:
        raise ValueError("could not find the two legs (is this a pair of trousers?)")
    gap_x = 0.5 * (runs[0][1] + runs[1][0])
    gap_y = crotch_y

    # Waistband corners: the outline points that are far out to the side AND high up (score =
    # sideways distance - 3 x drop below the top). Robust to sides that flare out below the waist
    # and to a jagged/concave waistband top in real photos.
    band_h = max(3, int(0.15 * (y_bot - y_top)))
    ys, xs = np.nonzero(m[y_top : y_top + band_h])
    mid = float(np.median(xs))
    drop = ys.astype(np.float64)
    wl_i = int(np.argmax((mid - xs) - 3.0 * drop))
    wr_i = int(np.argmax((xs - mid) - 3.0 * drop))
    waist_left = (float(xs[wl_i]), float(y_top + ys[wl_i]))
    waist_right = (float(xs[wr_i]), float(y_top + ys[wr_i]))
    cx = 0.5 * (waist_left[0] + waist_right[0])

    # Hems: per leg, the bottom edge from approxPolyDP of the leg region.
    def leg_hem(sel_left: bool) -> tuple[tuple[float, float], tuple[float, float], float]:
        leg = m.copy()
        leg[: crotch_y + 1] = 0
        if sel_left:
            leg[:, int(gap_x) :] = 0
        else:
            leg[:, : int(gap_x) + 1] = 0
        cnts, _ = cv2.findContours(leg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        lowest = c[:, 1].max()
        width = np.ptp(c[:, 0])
        near = c[c[:, 1] > lowest - 0.08 * max(width, 1.0) * 1.5]
        outer = near[np.argmin(near[:, 0])] if sel_left else near[np.argmax(near[:, 0])]
        inner = near[np.argmax(near[:, 0])] if sel_left else near[np.argmin(near[:, 0])]
        return (float(outer[0]), float(outer[1])), (float(inner[0]), float(inner[1])), float(lowest)

    hlo, hli, bot_l = leg_hem(True)
    hro, hri, bot_r = leg_hem(False)
    hem_y = max(bot_l, bot_r)
    rule_y = y_top + RISE_FRACTION * (hem_y - y_top)
    if gap_y > rule_y + CROTCH_TOLERANCE * (hem_y - y_top):
        crotch_y = int(round(rule_y))
        conf["crotch"] = 0.4  # estimated from the rise rule, the photo shows the legs touching
    else:
        conf["crotch"] = 1.0
    len_l = bot_l - y_top
    len_r = bot_r - y_top
    conf["symmetry"] = float(np.clip(1.0 - abs(len_l - len_r) / max(len_l, len_r, 1.0) / 0.1, 0.0, 1.0))
    return TrouserLandmarks(
        center_x=float(cx),
        waist_left=waist_left,
        waist_right=waist_right,
        crotch=(float(gap_x), float(crotch_y)),
        crotch_gap=(float(gap_x), float(gap_y)),
        hem_left_outer=hlo,
        hem_left_inner=hli,
        hem_right_outer=hro,
        hem_right_inner=hri,
        confidence=conf,
        hem_bottom_y=(bot_l, bot_r),
    )


def trim_waist(mask: np.ndarray, lm: TrouserLandmarks) -> np.ndarray:
    """Remove everything above the straight line between the two waistband corners.

    In a flat-lay the waist opening shows the inside of the back waistband (often with a label)
    above the front waistband; it is not part of the front panel and would stick up as flaps.
    """
    out = mask.copy()
    (x0, y0), (x1, y1) = lm.waist_left, lm.waist_right
    xs = np.arange(mask.shape[1], dtype=np.float64)
    if abs(y1 - y0) < 0.08 * abs(x1 - x0):
        # nearly level: a flat-lay waistband top is horizontal; the higher "corner" is usually the
        # back waistband peeking out, so cut level with the lower one
        line = np.full_like(xs, max(y0, y1))
    else:  # clearly tilted photo: follow the corners
        line = y0 + (y1 - y0) * (xs - x0) / max(x1 - x0, 1e-6)
    rows = np.arange(mask.shape[0])[:, None]
    out[rows < np.floor(line)[None, :]] = 0
    return out


def slit_mask(mask: np.ndarray, lm: TrouserLandmarks, spacing_px: float) -> np.ndarray:
    """Cut the outline from the (estimated) crotch down to the visible leg gap so the legs separate."""
    out = (mask > 0).astype(np.uint8) * 255
    if lm.crotch_gap[1] > lm.crotch[1] + 1:
        x = round(lm.crotch[0])
        cv2.line(
            out,
            (x, round(lm.crotch[1])),
            (x, round(lm.crotch_gap[1]) + 2),
            0,
            max(3, round(0.5 * spacing_px)),
        )
    return out


def build_trouser_panel_mesh(mask: np.ndarray, lm: TrouserLandmarks, spacing_px: float) -> PanelMesh:
    """`mask` must already contain the crotch slit (slit_mask)."""
    points, nb, tri = mesh_outline(mask, spacing_px, strict_edges=True)
    boundary = points[:nb]
    labels = np.zeros(len(points), dtype=np.uint8)
    labels[:nb] = LABEL_SEAM

    def nearest(pt: tuple[float, float]) -> int:
        return int(np.argmin(((boundary - np.asarray(pt)) ** 2).sum(axis=1)))

    labels[path_between(nb, nearest(lm.waist_left), nearest(lm.waist_right))] = LABEL_WAIST
    # image-right leg = wearer's left on the front photo
    labels[path_between(nb, nearest(lm.hem_right_inner), nearest(lm.hem_right_outer))] = LABEL_LEG_HEM_L
    labels[path_between(nb, nearest(lm.hem_left_outer), nearest(lm.hem_left_inner))] = LABEL_LEG_HEM_R
    return PanelMesh(points, labels, tri, tri.copy(), float(spacing_px))


# ---------------------------------------------------------------------------------------------
# Template parameters (meters, garment frame)
# ---------------------------------------------------------------------------------------------
@dataclass
class TrouserParams:
    scale_m_per_px: float
    center_x_px: float
    ref_y_px: float  # pixel row of Y_g = 0 (crotch)
    crotch_x_m: float
    waist_y_m: float
    hem_y_m: float  # lowest hem (negative)
    prof_y: list[float]  # outer extent profile over the whole height (ascending Y)
    prof_c: list[float]
    prof_w: list[float]
    leg_y: list[float]  # leg profiles below the crotch (ascending Y, all <= 0)
    l_in: list[float]  # wearer's left leg (X > crotch): inner (inseam) and outer edges
    l_out: list[float]
    r_in: list[float]  # wearer's right leg: inner edge (larger X) and outer edge (smaller X)
    r_out: list[float]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> TrouserParams:
        return TrouserParams(**d)

    def px_to_garment(self, pts_px: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_px, dtype=np.float64)
        return (
            np.stack([(p[:, 0] - self.center_x_px), (self.ref_y_px - p[:, 1])], axis=1) * self.scale_m_per_px
        )


def build_trouser_params(mask: np.ndarray, lm: TrouserLandmarks, scale: float) -> TrouserParams:
    m = mask > 0
    cx, ref_y = lm.center_x, lm.crotch[1]
    rows = np.flatnonzero(m.any(axis=1))
    prof, legs = [], []
    last_l: tuple[int, int] | None = None
    last_r: tuple[int, int] | None = None
    for y in range(int(rows[0]), int(rows[-1]) + 1, 2):
        xs = np.flatnonzero(m[y])
        if len(xs) == 0:
            continue
        gy = (ref_y - y) * scale
        prof.append((gy, 0.5 * (xs[0] + xs[-1] - 2 * cx) * scale, 0.5 * (xs[-1] - xs[0]) * scale))
        if y > ref_y:
            # per leg: the widest run on its side of the crotch; a leg that already ended (legs of
            # different length in the photo) keeps its last edges so the profile never jumps
            runs = [r for r in _runs(m[y]) if r[1] - r[0] >= 4]
            img_l = [r for r in runs if 0.5 * (r[0] + r[1]) < lm.crotch[0]]
            img_r = [r for r in runs if 0.5 * (r[0] + r[1]) >= lm.crotch[0]]
            if img_l:
                last_l = max(img_l, key=lambda r: r[1] - r[0])
            if img_r:
                last_r = max(img_r, key=lambda r: r[1] - r[0])
            if last_l is not None and last_r is not None and (img_l or img_r):
                legs.append(
                    (
                        gy,
                        (last_r[0] - cx) * scale,  # wearer-left inner (image-right leg)
                        (last_r[1] - cx) * scale,  # wearer-left outer
                        (last_l[1] - cx) * scale,  # wearer-right inner (image-left leg)
                        (last_l[0] - cx) * scale,  # wearer-right outer
                    )
                )
    if len(legs) < 5:
        raise ValueError("leg profiles could not be measured")
    prof.sort()
    legs.sort()
    py, pc, pw = (list(map(float, c)) for c in zip(*prof, strict=True))
    ly, li, lo, ri, ro = (list(map(float, c)) for c in zip(*legs, strict=True))
    hem_px = max(lm.hem_bottom_y)
    return TrouserParams(
        scale_m_per_px=float(scale),
        center_x_px=float(cx),
        ref_y_px=float(ref_y),
        crotch_x_m=float((lm.crotch[0] - cx) * scale),
        waist_y_m=float((ref_y - min(lm.waist_left[1], lm.waist_right[1])) * scale),
        hem_y_m=float((ref_y - hem_px) * scale),
        prof_y=py,
        prof_c=pc,
        prof_w=pw,
        leg_y=ly,
        l_in=li,
        l_out=lo,
        r_in=ri,
        r_out=ro,
    )


def scale_trouser_params_xy(p: TrouserParams, kx: float, ky: float) -> TrouserParams:
    def xs(v: list[float]) -> list[float]:
        return [float(x) * kx for x in v]

    def ys(v: list[float]) -> list[float]:
        return [float(y) * ky for y in v]

    return TrouserParams(
        scale_m_per_px=p.scale_m_per_px * math.sqrt(kx * ky),
        center_x_px=p.center_x_px,
        ref_y_px=p.ref_y_px,
        crotch_x_m=p.crotch_x_m * kx,
        waist_y_m=p.waist_y_m * ky,
        hem_y_m=p.hem_y_m * ky,
        prof_y=ys(p.prof_y),
        prof_c=xs(p.prof_c),
        prof_w=xs(p.prof_w),
        leg_y=ys(p.leg_y),
        l_in=xs(p.l_in),
        l_out=xs(p.l_out),
        r_in=xs(p.r_in),
        r_out=xs(p.r_out),
    )


# ---------------------------------------------------------------------------------------------
# Fit to the wearer (pose landmarks -> BodyProfile)
# ---------------------------------------------------------------------------------------------
def body_hip_flat_m(profile: BodyProfile) -> float:
    a, b = body_half_axes(np.array([-CROTCH_BELOW_HIP_M + 0.02]), profile)
    return float(math.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))[0]) * 0.5


@dataclass
class TrouserFit:
    kx: float
    ky: float
    seat_flat_m: float
    inseam_m: float


def seat_flat_m(p: TrouserParams) -> float:
    """Flat width of the seat just above the crotch (widest part of the hip section)."""
    y = np.asarray(p.prof_y)
    w = np.asarray(p.prof_w)
    sel = (y > 0.0) & (y < 0.6 * p.waist_y_m)
    return float(2.0 * (w[sel].max() if np.any(sel) else w.max()))


def fit_trousers_to_body(p: TrouserParams, profile: BodyProfile) -> TrouserFit:
    """Width: seat never tighter than the body's hips + ease (keeps the photographed cut otherwise
    the jeans are sized so the seat is exactly that); length: crotch below the hip joints, hem at
    the ankles (thigh + shin from the pose landmarks)."""
    seat = seat_flat_m(p)
    kx = (body_hip_flat_m(profile) + HIP_FIT_EASE_FLAT_M) / max(seat, 1e-3)
    inseam_target = profile.thigh_m + profile.shin_m + HEM_BELOW_ANKLE_M - CROTCH_BELOW_HIP_M
    ky = float(np.clip(inseam_target / max(-p.hem_y_m, 1e-3), 0.6 * kx, 1.6 * kx))
    return TrouserFit(kx, ky, seat * kx, -p.hem_y_m * ky)


# ---------------------------------------------------------------------------------------------
# 3D wrap and weights
# ---------------------------------------------------------------------------------------------
def _leg_axis(
    joints: np.ndarray, hip: int, knee: int, ankle: int, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Point on the bind leg polyline at height y, and the hip->ankle fraction there."""
    h, k, a = (
        joints[hip].astype(np.float64),
        joints[knee].astype(np.float64),
        joints[ankle].astype(np.float64),
    )
    ys = np.array([a[1], k[1], h[1]])
    t = np.interp(y, ys, [1.0, 0.5, 0.0])
    pts = np.where(
        (t <= 0.5)[:, None],
        h + (k - h) * (t / 0.5)[:, None],
        k + (a - k) * ((t - 0.5) / 0.5)[:, None],
    )
    below = y < a[1]
    pts[below] = a + np.array([0.0, 1.0, 0.0]) * (y[below] - a[1])[:, None]
    return pts, t


def wrap_trousers(xy: np.ndarray, side: np.ndarray, p: TrouserParams, profile: BodyProfile) -> WrapResult:
    xy = np.asarray(xy, dtype=np.float64)
    side = np.asarray(side, dtype=np.float64)
    X, Y = xy[:, 0], xy[:, 1]  # noqa: N806 - garment-frame axes
    joints = build_bind_joints(profile)
    y_body = Y - CROTCH_BELOW_HIP_M

    # hip / seat section: front or back half of an eased ellipse around the pelvis
    c = np.interp(Y, p.prof_y, p.prof_c)
    w = np.maximum(np.interp(Y, p.prof_y, p.prof_w), 0.03)
    xn = np.clip((X - c) / w, -1.0, 1.0)
    a_b, b_b = body_half_axes(y_body, profile)
    a, b, gap = _garment_ellipse(2.0 * w, a_b, b_b)
    # The leg tubes sit on the hip joints and can reach further out than the pelvis ellipse, which
    # showed as a bulge at the top of the thighs. Widen the hips smoothly down to the leg width.
    r_top = max(
        float(np.interp(0.0, p.leg_y, np.abs(np.subtract(e_out, e_in)))) / math.pi
        for e_in, e_out in ((p.l_in, p.l_out), (p.r_in, p.r_out))
    )
    r_top = max(r_top, float(leg_body_radius(np.zeros(1))[0]) + LEG_MIN_GAP_M)
    leg_outer = max(abs(float(joints[i][0])) for i in (LEFT_HIP, RIGHT_HIP)) + r_top
    toward_legs = 1.0 - _smoothstep(0.0, max(HIP_FLARE_OF_RISE * p.waist_y_m, 0.05), Y)
    a = a + np.maximum(leg_outer - a, 0.0) * toward_legs
    hx, hz = _ellipse_point_at_arc(a, b, 0.5 * (1.0 - xn))
    hip = np.stack([hx, y_body, hz * side], axis=1)

    pos = hip.copy()
    beta = np.zeros(len(xy))
    s_leg = np.zeros(len(xy))
    below = Y < 0.0
    if np.any(below):
        for sign, hip_i, knee_i, ank_i, e_in, e_out in (
            (+1, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, p.l_in, p.l_out),
            (-1, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, p.r_in, p.r_out),
        ):
            sel = below & ((X - p.crotch_x_m) * sign > 0)
            if not np.any(sel):
                continue
            yq = np.clip(Y[sel], p.leg_y[0], p.leg_y[-1])
            x_in = np.interp(yq, p.leg_y, e_in)
            x_out = np.interp(yq, p.leg_y, e_out)
            width = np.maximum(np.abs(x_out - x_in), 0.02)
            u = np.clip((X[sel] - x_in) / (x_out - x_in + 1e-9 * sign), 0.0, 1.0)  # 0 inseam, 1 outseam
            axis_pt, t = _leg_axis(joints, hip_i, knee_i, ank_i, y_body[sel])
            r = np.maximum(width / math.pi, leg_body_radius(t) + LEG_MIN_GAP_M)
            phi = math.pi * u
            n_in = np.array([-float(sign), 0.0, 0.0])
            leg = axis_pt + r[:, None] * (
                np.cos(phi)[:, None] * n_in
                + np.sin(phi)[:, None] * side[sel][:, None] * np.array([0.0, 0.0, 1.0])
            )
            bl = _smoothstep(0.0, LEG_BLEND_M, -Y[sel])
            pos[sel] = (1.0 - bl[:, None]) * hip[sel] + bl[:, None] * leg
            beta[sel] = bl
            s_leg[sel] = t * (profile.thigh_m + profile.shin_m)
    hip_rows = np.abs(Y - 0.5 * p.waist_y_m) < 0.04
    ease = float(np.median(gap[hip_rows])) if np.any(hip_rows) else float(np.median(gap))
    return WrapResult(pos.astype(np.float32), beta.astype(np.float32), s_leg.astype(np.float32), ease)


def trouser_weights(
    xy: np.ndarray, wrap: WrapResult, p: TrouserParams, profile: BodyProfile
) -> tuple[np.ndarray, np.ndarray]:
    """2-bone weights: pelvis for the seat, thigh -> shin along each leg (runtime bone indices)."""
    n = len(xy)
    full = np.zeros((n, NUM_BONES), dtype=np.float64)
    Y = xy[:, 1]  # noqa: N806
    leg = _smoothstep(-0.02, 0.14, -Y)  # thighs take over from a little above the crotch
    s = wrap.sleeve_s.astype(np.float64)
    th = profile.thigh_m
    to_shin = _smoothstep(0.85 * th, 1.15 * th, s)
    left = (xy[:, 0] - p.crotch_x_m) > 0
    full[:, BONE_PELVIS] = 1.0 - leg
    full[:, BONE_L_THIGH] = np.where(left, leg * (1.0 - to_shin), 0.0)
    full[:, BONE_L_SHIN] = np.where(left, leg * to_shin, 0.0)
    full[:, BONE_R_THIGH] = np.where(~left, leg * (1.0 - to_shin), 0.0)
    full[:, BONE_R_SHIN] = np.where(~left, leg * to_shin, 0.0)
    order = np.argsort(-full, axis=1)[:, :2]
    rows = np.arange(n)[:, None]
    w2 = full[rows, order]
    w2 = w2 / np.maximum(w2.sum(axis=1, keepdims=True), 1e-9)
    order[:, 1] = np.where(w2[:, 1] <= 1e-6, order[:, 0], order[:, 1])
    return order.astype(np.uint8), w2.astype(np.float32)
