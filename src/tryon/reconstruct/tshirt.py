"""T-shirt template: wraps the flat front/back panels around the HALO bind body.

Garment frame (meters, from the front photo): X_g = wearer's left (+), Y_g = up (+), 0 at the
shoulder-point level. A flat-lay width at a given height is half the real circumference, so:

* torso: the front panel covers the front half of an ellipse whose perimeter is 2 x flat width,
  the back panel the back half (sides are therefore real 3D geometry, not a plane);
* top edge: the panel "rolls" from the shoulder seam (z = 0) / neck ring forward over the
  shoulders into the torso ellipse, conserving the flat length;
* sleeves: tubes around the bind arms (circumference 2 x flat sleeve width), blended from the
  armhole oval into the circle, and blended with the torso across the armhole line.

Everything hidden (ellipse depth, sleeve roundness, thickness) comes from this template and the
body profile, not from the photos. All inputs needed to rebuild the shape for another body are
stored in `TeeParams` so the runtime loader can refit without the photos.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from tryon.body import LEFT_SHOULDER, RIGHT_SHOULDER, WAIST_ROW, BodyProfile
from tryon.garments.skeleton import (
    BONE_L_FOREARM,
    BONE_L_UPPER_ARM,
    BONE_PELVIS,
    BONE_R_FOREARM,
    BONE_R_UPPER_ARM,
    BONE_SPINE,
    NUM_BONES,
    build_bind_joints,
)
from tryon.reconstruct.landmarks import TeeLandmarks

TEE_BIND_ARM_ANGLE_DEG = 17.5
# The pose shoulder landmark sits inside the shoulder; the garment's shoulder point (sleeve seam) rests
# on top of it. 5 cm put every top's neckline on the chin, 2.5 cm matches a laptop webcam.
SHOULDER_SEAM_ABOVE_JOINT_M = 0.025
# Highest any upper garment may reach above the shoulder joints (the base of the neck). Taller
# collars / high necklines are squeezed down so they never cover the chin or face.
NECK_CEILING_ABOVE_JOINT_M = 0.065
# With the shoulders measured (depth camera) the ceiling moves with them: the base of the neck is
# this far above the top of the shoulder. The fixed ceiling alone flattened the fitted collar.
NECK_ABOVE_SHOULDER_M = 0.05
MIN_EASE_M = 0.006  # never closer than this to the body ellipse (knit stretches)
ARM_RADIUS_M = 0.055  # upper arm with a sleeve under it, used until measured by the depth sensor
SHOULDER_EASE_M = 0.008  # the shoulder line sits this far above the measured top of the shoulder
ARMPIT_EASE_M = 0.03  # the underarm seam, this far below the underside of the arm
SLEEVE_EASE_M = (0.007, 0.02)  # a sleeve tube stays this far outside the arm (min, max)
SLEEVE_RAMP_M = 0.08  # distance from the shoulder joint over which the sleeve picks up the arm
# "Fit to me" sizing (no tape measurement): the garment's flat chest = the wearer's half chest
# circumference + this ease, i.e. ~7 cm of room around the chest (a regular-fit T-shirt).
FIT_EASE_FLAT_M = 0.035
# Fitted sizing from the camera's body landmarks (see fit_tee_to_body).
# Shoulder seam this far outside each shoulder joint: the pose joint lies well inside the deltoid
# (measured on the Kinect: joints 32-36 cm apart, shoulders about 47 cm wide), and 3 cm drew a tube.
FIT_SHOULDER_MARGIN_M = 0.055
HEM_BELOW_HIP_M = 0.04  # regular T-shirt hem a little below the hip joints
# Fitted look on the wearer: the most air between body and garment at any height (radial, metres).
# A T-shirt hangs free of the body: at 1.2 cm it looked painted on, narrower than the wearer's own
# top, so it gets 2.8 cm. A jacket is worn over a shirt. Where the photographed garment is tighter,
# it stays as photographed.
FITTED_MAX_EASE_M = {"tshirt": 0.028, "sweatshirt": 0.02, "jacket": 0.02}
# A long sleeve's measured width is capped at this many times its width near the cuff.
LONG_SLEEVE_MAX_WIDENING = 1.35


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class SleeveParams:
    mid: tuple[float, float]  # armhole-line midpoint (garment frame)
    shoulder: tuple[float, float]
    armpit: tuple[float, float]
    axis: tuple[float, float]  # unit, towards the sleeve hem
    up: tuple[float, float]  # unit, perpendicular to axis, towards the top edge
    length_m: float
    prof_s: list[float]  # sleeve width profile along the axis
    prof_lo: list[float]
    prof_hi: list[float]


@dataclass
class TeeParams:
    """Everything the wrap needs, in meters (garment frame). Serialized into metadata.json."""

    scale_m_per_px: float
    center_x_px: float
    ref_y_px: float  # pixel row of Y_g = 0 (shoulder-point level)
    prof_y: list[float]  # torso profile (ascending Y)
    prof_c: list[float]
    prof_w: list[float]  # flat half width
    top_x: list[float]  # top-edge profiles over X (ascending)
    top_front: list[float]
    top_back: list[float]
    neck_half_m: float
    neck_center_m: float
    hem_y_m: float
    top_y_m: float
    armpit_y_m: float
    sleeve_l: SleeveParams  # wearer's left (+X)
    sleeve_r: SleeveParams
    armhole_band_m: float
    bind_arm_angle_deg: float = TEE_BIND_ARM_ANGLE_DEG

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> TeeParams:
        d = dict(d)
        d["sleeve_l"] = SleeveParams(**d["sleeve_l"])
        d["sleeve_r"] = SleeveParams(**d["sleeve_r"])
        return TeeParams(**d)

    def px_to_garment(self, pts_px: np.ndarray) -> np.ndarray:
        p = np.asarray(pts_px, dtype=np.float64)
        return (
            np.stack([(p[:, 0] - self.center_x_px), (self.ref_y_px - p[:, 1])], axis=1) * self.scale_m_per_px
        )


ARMPIT_BLEND_M = 0.04  # rows under the armpit taken from a clean row below
WIDTH_SMOOTH_M = 0.045  # smoothing of the torso width used for 3D depth


def build_tee_params(
    mask: np.ndarray,
    lm: TeeLandmarks,
    scale: float,
    front_neck_y_fn,  # noqa: ANN001
    long_sleeves: bool = False,
) -> TeeParams:
    """Measure the profiles the wrap needs from the outline mask and landmarks.

    long_sleeves: cap the measured sleeve width. The armhole line is slanted, so extended down to a
    long sleeve's cuff it cuts off a corner of the body, which was measured as sleeve and squashed it."""
    m = mask > 0
    cx = lm.center_x
    ref_y = 0.5 * (lm.sleeve_left.shoulder[1] + lm.sleeve_right.shoulder[1])

    def G(x: float, y: float) -> tuple[float, float]:  # noqa: N802
        return ((x - cx) * scale, (ref_y - y) * scale)

    # Torso profile: below the armpits the run around the centre column, above it the armhole line.
    # Image-right = wearer-left, so the wearer-left armhole is sleeve_right in image terms.
    sl_img_l, sl_img_r = lm.sleeve_left, lm.sleeve_right

    def armhole_x(sl, y: float) -> float:  # noqa: ANN001
        (x0, y0), (x1, y1) = sl.shoulder, sl.armpit
        t = np.clip((y - y0) / max(y1 - y0, 1e-6), 0.0, 1.0)
        return float(x0 + t * (x1 - x0))

    ys = np.arange(int(min(lm.hps_left[1], lm.hps_right[1])), int(lm.hem_left[1]) + 1, 2)
    arm_y = 0.5 * (sl_img_l.armpit[1] + sl_img_r.armpit[1])
    prof = []
    icx = round(cx)

    def torso_run(y: int) -> tuple[int, int] | None:
        row = m[y]
        if not row[icx]:
            return None
        lx = rx = icx
        while lx > 0 and row[lx - 1]:
            lx -= 1
        while rx < len(row) - 1 and row[rx + 1]:
            rx += 1
        return lx, rx

    # Just under the armpit the sleeve is often still joined to the body in the photo; those rows
    # are too wide and made a ridge round the chest. Blend from the armpit to a clean row instead.
    clean_y = min(int(arm_y + ARMPIT_BLEND_M / scale), int(lm.hem_left[1]))
    clean = torso_run(clean_y)
    for y in ys:
        if y < arm_y:
            lx, rx = armhole_x(sl_img_l, y), armhole_x(sl_img_r, y)
        else:
            run = torso_run(int(y))
            if run is None:
                continue
            lx, rx = run
            if y < clean_y and clean is not None:
                t = (y - arm_y) / max(clean_y - arm_y, 1e-6)
                lx = (1.0 - t) * armhole_x(sl_img_l, arm_y) + t * clean[0]
                rx = (1.0 - t) * armhole_x(sl_img_r, arm_y) + t * clean[1]
        gy = (ref_y - y) * scale
        prof.append((gy, 0.5 * (lx + rx - 2 * cx) * scale, 0.5 * (rx - lx) * scale))
    prof.sort()
    py, pc, pw = (list(map(float, c)) for c in zip(*prof, strict=True))

    # Top edges (silhouette top = back neckline; front cut by the front neckline).
    cols = np.flatnonzero(m.any(axis=0))
    top = np.argmax(m[:, cols], axis=0).astype(np.float64)
    top_front = top.copy()
    xl, xr = lm.hps_left[0], lm.hps_right[0]
    span = (cols > xl) & (cols < xr)
    top_front[span] = np.maximum(top[span], front_neck_y_fn(cols[span].astype(np.float64)))
    tx = (cols - cx) * scale

    def sleeve(sl, wearer_sign: int) -> SleeveParams:  # noqa: ANN001
        sh = np.array(G(*sl.shoulder))
        ap = np.array(G(*sl.armpit))
        ht = np.array(G(*sl.hem_top))
        hb = np.array(G(*sl.hem_bottom))
        mid = 0.5 * (sh + ap)
        axis = 0.5 * (ht + hb) - mid
        length = float(np.linalg.norm(axis))
        axis /= max(length, 1e-6)
        up = np.array([-axis[1], axis[0]])
        if up[1] < 0:
            up = -up
        # width profile from the silhouette pixels on this side beyond the armhole line
        yy, xx = np.nonzero(m)
        gx = (xx - cx) * scale
        gy = (ref_y - yy) * scale
        sel = gx * wearer_sign > 0
        rel = np.stack([gx[sel], gy[sel]], axis=1) - mid
        s = rel @ axis
        r = rel @ up
        n_line = np.array([ap[1] - sh[1], -(ap[0] - sh[0])])
        n_line /= max(float(np.linalg.norm(n_line)), 1e-9)
        if n_line[0] * wearer_sign < 0:
            n_line = -n_line
        beyond = (np.stack([gx[sel], gy[sel]], axis=1) - sh) @ n_line > 0
        s, r = s[beyond], r[beyond]
        bins = np.linspace(0.0, length, 12)
        ps, lo, hi = [], [], []
        ds = 0.5 * (bins[1] - bins[0]) + 1e-4
        for b in bins:
            k = np.abs(s - b) < ds
            if np.count_nonzero(k) > 10:
                ps.append(float(b))
                lo.append(float(r[k].min()))
                hi.append(float(r[k].max()))
        if len(ps) < 3:
            raise ValueError("sleeve width profile could not be measured")
        if long_sleeves:
            # nearer the armhole a bin also catches body pixels; a sleeve is about as wide as its lower half
            widths = [h_ - l_ for s_, l_, h_ in zip(ps, lo, hi, strict=True) if s_ > 0.6 * length]
            if widths:
                widest = LONG_SLEEVE_MAX_WIDENING * float(np.median(widths))
                lo = [max(l_, h_ - widest) for l_, h_ in zip(lo, hi, strict=True)]
        return SleeveParams(
            mid=(float(mid[0]), float(mid[1])),
            shoulder=(float(sh[0]), float(sh[1])),
            armpit=(float(ap[0]), float(ap[1])),
            axis=(float(axis[0]), float(axis[1])),
            up=(float(up[0]), float(up[1])),
            length_m=length,
            prof_s=ps,
            prof_lo=lo,
            prof_hi=hi,
        )

    arm_conf = float(lm.confidence.get("armpits", 0.5))
    return TeeParams(
        scale_m_per_px=float(scale),
        center_x_px=float(cx),
        ref_y_px=float(ref_y),
        prof_y=py,
        prof_c=pc,
        prof_w=pw,
        top_x=[float(v) for v in tx],
        top_front=[float(v) for v in (ref_y - top_front) * scale],
        top_back=[float(v) for v in (ref_y - top) * scale],
        neck_half_m=float(0.5 * (xr - xl) * scale),
        neck_center_m=float((0.5 * (xl + xr) - cx) * scale),
        hem_y_m=float((ref_y - 0.5 * (lm.hem_left[1] + lm.hem_right[1])) * scale),
        top_y_m=float((ref_y - min(lm.hps_left[1], lm.hps_right[1])) * scale),
        armpit_y_m=float((ref_y - arm_y) * scale),
        sleeve_l=sleeve(sl_img_r, +1),
        sleeve_r=sleeve(sl_img_l, -1),
        armhole_band_m=float(0.035 * (1.0 + (1.0 - arm_conf))),
    )


def scale_tee_params_xy(p: TeeParams, kx: float, ky: float) -> TeeParams:
    """Resize the garment by kx (width) and ky (length) about the shoulder-point level (Y_g = 0)."""
    a = np.array([kx, ky])

    def xs(v: list[float]) -> list[float]:
        return [float(x) * kx for x in v]

    def ys(v: list[float]) -> list[float]:
        return [float(y) * ky for y in v]

    def pt(q: tuple[float, float]) -> tuple[float, float]:
        return (float(q[0] * kx), float(q[1] * ky))

    def sp(sl: SleeveParams) -> SleeveParams:
        ax = a * np.asarray(sl.axis)
        k_s = float(np.linalg.norm(ax))
        ax /= max(k_s, 1e-9)
        up = np.array([-ax[1], ax[0]])
        if up[1] < 0:
            up = -up
        k_r = float(abs((a * np.asarray(sl.up)) @ up))  # width scale across the sleeve
        return SleeveParams(
            mid=pt(sl.mid),
            shoulder=pt(sl.shoulder),
            armpit=pt(sl.armpit),
            axis=(float(ax[0]), float(ax[1])),
            up=(float(up[0]), float(up[1])),
            length_m=sl.length_m * k_s,
            prof_s=[float(v) * k_s for v in sl.prof_s],
            prof_lo=[float(v) * k_r for v in sl.prof_lo],
            prof_hi=[float(v) * k_r for v in sl.prof_hi],
        )

    return TeeParams(
        scale_m_per_px=p.scale_m_per_px * math.sqrt(kx * ky),
        center_x_px=p.center_x_px,
        ref_y_px=p.ref_y_px,
        prof_y=ys(p.prof_y),
        prof_c=xs(p.prof_c),
        prof_w=xs(p.prof_w),
        top_x=xs(p.top_x),
        top_front=ys(p.top_front),
        top_back=ys(p.top_back),
        neck_half_m=p.neck_half_m * kx,
        neck_center_m=p.neck_center_m * kx,
        hem_y_m=p.hem_y_m * ky,
        top_y_m=p.top_y_m * ky,
        armpit_y_m=p.armpit_y_m * ky,
        sleeve_l=sp(p.sleeve_l),
        sleeve_r=sp(p.sleeve_r),
        armhole_band_m=p.armhole_band_m * math.sqrt(kx * ky),
        bind_arm_angle_deg=p.bind_arm_angle_deg,
    )


def scale_tee_params(p: TeeParams, k: float) -> TeeParams:
    """Uniformly resize the garment (about the shoulder-point level, Y_g = 0) by factor k."""
    return scale_tee_params_xy(p, k, k)


@dataclass
class BodyFit:
    kx: float  # width factor applied to the photographed garment
    ky: float  # length factor
    shoulder_span_m: float  # fitted garment shoulder-point span
    chest_flat_m: float
    length_m: float  # shoulder point to hem


def fit_tee_to_body(p: TeeParams, chest_flat_m: float, profile: BodyProfile) -> BodyFit:
    """Fit a photographed T-shirt to a measured body (from the camera's pose landmarks).

    * width: shoulder seams sit just outside the wearer's shoulder joints, but the chest is never
      tighter than the body + 1.2 cm (flat);
    * length: the hem lands on the wearer's hip line (MediaPipe hip joints) + HEM_BELOW_HIP_M;
    * the print keeps its look: length/width factors may differ by at most +-20 %.
    """
    span = float(p.sleeve_l.shoulder[0] - p.sleeve_r.shoulder[0])
    kx_sh = (profile.shoulder_width_m + 2.0 * FIT_SHOULDER_MARGIN_M) / max(span, 1e-3)
    kx_min = (body_chest_flat_m(profile) + 0.012) / max(chest_flat_m, 1e-3)
    kx = max(kx_sh, kx_min)
    # Y_g = 0 is the shoulder-point level, placed SHOULDER_SEAM_ABOVE_JOINT_M above the shoulder
    # joints; the hip joints are torso_length below the shoulder joints.
    hem_target = -(profile.torso_length_m + SHOULDER_SEAM_ABOVE_JOINT_M + HEM_BELOW_HIP_M)
    ky = float(np.clip(hem_target / min(p.hem_y_m, -1e-3), 0.8 * kx, 1.2 * kx))
    return BodyFit(kx, ky, span * kx, chest_flat_m * kx, (p.top_y_m - p.hem_y_m) * ky)


def body_chest_flat_m(profile: BodyProfile) -> float:
    """Half the chest circumference of the body proxy (what a skin-tight garment would measure flat)."""
    a, b = body_half_axes(np.array([profile.torso_length_m - 0.12]), profile)
    return float(_ellipse_perimeter(a, b)[0]) * 0.5


def fit_chest_flat_m(profile: BodyProfile) -> float:
    return body_chest_flat_m(profile) + FIT_EASE_FLAT_M


# ---------------------------------------------------------------------------------------------
# Body model used for ease (approximate torso cross-section ellipses, meters)
# ---------------------------------------------------------------------------------------------
def body_half_axes(y: np.ndarray, profile: BodyProfile) -> tuple[np.ndarray, np.ndarray]:
    sw, hw, tl = profile.shoulder_width_m, profile.hip_width_m, profile.torso_length_m
    cr = float(getattr(profile, "chest_width_ratio", 1.0) or 1.0)
    chest_a, chest_b = 0.42 * sw * cr, 0.31 * sw
    hr = float(getattr(profile, "hip_width_ratio", 1.0) or 1.0)
    if hr > 1.05:
        # real hip width measured from the person outline: depth ~ 0.7 x width
        hip_a, hip_b = 0.5 * hw * hr, 0.35 * hw * hr
    else:
        hip_a, hip_b = 0.5 * hw + 0.03, 0.37 * hw
    # what the depth sensor measured replaces the proportions above
    if profile.hip_half_width_m > 0:
        hip_a, hip_b = profile.hip_half_width_m, 0.7 * profile.hip_half_width_m
    if profile.chest_half_width_m > 0:
        chest_a = profile.chest_half_width_m
    if profile.chest_half_depth_m > 0:
        chest_b = hip_b = profile.chest_half_depth_m  # one measured depth, not a second guess for hips
    waist_a = profile.waist_half_width_m or 0.46 * (chest_a + hip_a)
    # a measured waist sits at the height it was measured at; the rule of thumb keeps its old height
    waist_y = (1.0 - WAIST_ROW) * tl if profile.waist_half_width_m > 0 else 0.45 * tl
    ky = [-0.10, 0.0, waist_y, tl - 0.12, tl + 0.03]
    ka = [hip_a, hip_a, waist_a, chest_a, 0.5 * sw + 0.035]
    kb = [hip_b, hip_b, 0.95 * chest_b, chest_b, 0.27 * sw]
    return np.interp(y, ky, ka), np.interp(y, ky, kb)


def _ellipse_perimeter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return math.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def _garment_ellipse(half_perimeter: np.ndarray, a_b: np.ndarray, b_b: np.ndarray) -> tuple[np.ndarray, ...]:
    """Offset the body ellipse by a gap g so the perimeter equals 2 * half_perimeter (bisection)."""
    target = 2.0 * half_perimeter
    lo = np.full_like(target, MIN_EASE_M)
    hi = np.full_like(target, 0.6)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        too_small = _ellipse_perimeter(a_b + mid, b_b + mid) < target
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)
    g = 0.5 * (lo + hi)
    return a_b + g, b_b + g, g


def _ellipse_point_at_arc(a: np.ndarray, b: np.ndarray, frac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Point on the upper half ellipse (z >= 0) at arc fraction frac in [0, 1] from (+a, 0) to (-a, 0)."""
    k = 64
    th = np.linspace(0.0, math.pi, k)[None, :]
    speed = np.sqrt((a[:, None] * np.sin(th)) ** 2 + (b[:, None] * np.cos(th)) ** 2)
    arc = np.concatenate(
        [
            np.zeros((len(a), 1)),
            np.cumsum(0.5 * (speed[:, 1:] + speed[:, :-1]) * (math.pi / (k - 1)), axis=1),
        ],
        axis=1,
    )
    target = np.clip(frac, 0.0, 1.0) * arc[:, -1]
    idx = np.clip((arc < target[:, None]).sum(axis=1), 1, k - 1)
    rows = np.arange(len(a))
    a0, a1 = arc[rows, idx - 1], arc[rows, idx]
    t = (target - a0) / np.maximum(a1 - a0, 1e-12)
    theta = (idx - 1 + t) * (math.pi / (k - 1))
    return a * np.cos(theta), b * np.sin(theta)


# ---------------------------------------------------------------------------------------------
# Wrap
# ---------------------------------------------------------------------------------------------
@dataclass
class WrapResult:
    positions: np.ndarray  # (V, 3) float32 bind-space meters
    beta: np.ndarray  # (V,) sleeve blend 0 = torso, 1 = sleeve
    sleeve_s: np.ndarray  # (V,) distance along the arm from the shoulder joint (meters)
    chest_ease_m: float


def _smooth_profile(y: np.ndarray, prof_y: list[float], prof_w: list[float]) -> np.ndarray:
    """prof_w(y) after a Gaussian of WIDTH_SMOOTH_M along the height (ends held)."""
    step = 0.005
    grid = np.arange(prof_y[0], prof_y[-1] + step, step)
    values = np.interp(grid, prof_y, prof_w)
    half = int(round(3 * WIDTH_SMOOTH_M / step))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * step / WIDTH_SMOOTH_M) ** 2)
    smooth = np.convolve(np.pad(values, half, mode="edge"), kernel / kernel.sum(), mode="valid")
    return np.interp(y, grid, smooth)


def _torso_map(  # noqa: ANN202
    xy: np.ndarray,
    side: np.ndarray,
    p: TeeParams,
    profile: BodyProfile,
    y_anchor: float,
    max_ease_m: float = math.inf,
):
    X, Y = xy[:, 0], xy[:, 1]  # noqa: N806 - garment-frame axes
    c = np.interp(Y, p.prof_y, p.prof_c)
    w = np.maximum(np.interp(Y, p.prof_y, p.prof_w), 0.02)
    xn_raw = (X - c) / w
    outside_m = np.abs(X - c) - w  # > 0 beyond the torso edge (metric)
    xn = np.clip(xn_raw, -1.0, 1.0)

    y_top_g = np.where(side > 0, np.interp(X, p.top_x, p.top_front), np.interp(X, p.top_x, p.top_back))
    d = np.maximum(y_top_g - Y, 0.0)
    y_flat = y_anchor + Y
    a_b, b_b = body_half_axes(y_flat, profile)
    # The roundness uses a smoothed width: bumps in the photographed edge would become rings.
    w_round = np.maximum(_smooth_profile(Y, p.prof_y, p.prof_w), 0.02)
    a, b, g = _garment_ellipse(2.0 * w_round, a_b, b_b)
    if math.isfinite(max_ease_m):  # fitted: never further from the body than max_ease_m
        g = np.minimum(g, max(max_ease_m, MIN_EASE_M))
        a, b = a_b + g, b_b + g
    frac = 0.5 * (1.0 - xn)  # 0 at wearer-left side seam, 1 at wearer-right side seam
    x_body, z_body = _ellipse_point_at_arc(a, b, frac)
    z_body = z_body * side

    # Roll from the top edge (shoulder seam z = 0 / neck ring) into the torso ellipse.
    an = max(p.neck_half_m, 0.03)
    xr = (X - p.neck_center_m) / an
    ring = np.sqrt(np.clip(1.0 - xr**2, 0.0, 1.0))
    z_top = side * 0.8 * an * ring
    x_top = np.clip(X, -a, a)
    delta = z_body - z_top
    L = np.maximum(1.6 * np.abs(delta), 0.03)  # noqa: N806
    u = np.minimum(d / L, 1.0)
    f = np.sin(0.5 * math.pi * u)
    z = z_top + delta * f
    x = x_top + (x_body - x_top) * f
    # Vertical position follows the flat panel exactly (y = anchor + Y): horizontal photo features
    # (stripes, hem) stay horizontal on the body. The short roll therefore stretches the fabric a
    # little near the shoulders (<= ~18 % over a few cm) instead of lifting the centre-front hem.
    y = y_anchor + Y
    return np.stack([x, y, z], axis=1), outside_m, g


def _sleeve_coords(xy: np.ndarray, sp: SleeveParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel = xy - np.asarray(sp.mid)
    s = rel @ np.asarray(sp.axis)
    r = rel @ np.asarray(sp.up)
    lo = np.interp(np.clip(s, sp.prof_s[0], sp.prof_s[-1]), sp.prof_s, sp.prof_lo)
    hi = np.interp(np.clip(s, sp.prof_s[0], sp.prof_s[-1]), sp.prof_s, sp.prof_hi)
    rn = np.clip((r - 0.5 * (lo + hi)) / np.maximum(0.5 * (hi - lo), 0.01), -1.0, 1.0)
    return s, rn, 0.5 * (hi - lo)


def _sleeve_half_width(sp: SleeveParams, frac: np.ndarray) -> np.ndarray:
    """Flat half width of a sleeve at a fraction of its length (0 armhole, 1 cuff)."""
    s = frac * sp.length_m
    return 0.5 * (np.interp(s, sp.prof_s, sp.prof_hi) - np.interp(s, sp.prof_s, sp.prof_lo))


def _raise_shoulders(
    pos: np.ndarray, beta: np.ndarray, s_arm: np.ndarray, profile: BodyProfile, joints: np.ndarray
) -> None:
    """Lift the yoke and collar (in place) until the shoulder line rests on the measured shoulders.

    Each shoulder gets its own lift: a shirt photographed slightly tilted has one side lower."""
    joint = joints[LEFT_SHOULDER]
    jx = abs(float(joint[0]))
    lifts = []
    for side in (-1.0, 1.0):
        at_joint = (np.abs(pos[:, 0] - side * jx) < 0.02) & (beta < 0.5)
        if not np.any(at_joint):
            return
        top = float(pos[at_joint, 1].max()) - float(joint[1])
        lifts.append(min(max(profile.shoulder_rise_m + SHOULDER_EASE_M - top, 0.0), 0.07))
    lift = np.interp(pos[:, 0], [-jx, jx], lifts)
    yoke = _smoothstep(float(joint[1]) - 0.15, float(joint[1]), pos[:, 1])
    on_arm = beta * _smoothstep(0.0, SLEEVE_RAMP_M, s_arm)  # the tube stays around the arm
    pos[:, 1] += lift * yoke * (1.0 - on_arm)


def wrap_tee(
    xy: np.ndarray, side: np.ndarray, p: TeeParams, profile: BodyProfile, max_ease_m: float = math.inf
) -> WrapResult:
    """Map garment-frame panel points (V, 2) with side +1 (front) / -1 (back) into bind space.

    max_ease_m: fitted look, see FITTED_MAX_EASE_M (inf = the photographed width everywhere)."""
    xy = np.asarray(xy, dtype=np.float64)
    side = np.asarray(side, dtype=np.float64)
    joints = build_bind_joints(profile, arm_angle_deg=p.bind_arm_angle_deg)
    y_anchor = float(profile.torso_length_m + SHOULDER_SEAM_ABOVE_JOINT_M)
    torso, outside_m, gap = _torso_map(xy, side, p, profile, y_anchor, max_ease_m)

    pos = torso.copy()
    beta = np.zeros(len(xy))
    s_arm = np.zeros(len(xy))
    alpha = math.radians(p.bind_arm_angle_deg)
    for sign, sp, j_idx in ((+1, p.sleeve_l, LEFT_SHOULDER), (-1, p.sleeve_r, RIGHT_SHOULDER)):
        sel = xy[:, 0] * sign > 0
        if not np.any(sel):
            continue
        q = xy[sel]
        sh, ap = np.asarray(sp.shoulder), np.asarray(sp.armpit)
        n_line = np.array([ap[1] - sh[1], -(ap[0] - sh[0])])
        n_line /= max(float(np.linalg.norm(n_line)), 1e-9)
        if n_line[0] * sign < 0:
            n_line = -n_line
        d_line = (q - sh) @ n_line
        below = q[:, 1] < sp.armpit[1]
        b_band = _smoothstep(-p.armhole_band_m, p.armhole_band_m, d_line)
        # below the armpit only points clearly beyond the torso edge belong to a (drooping) sleeve
        b = np.where(below, _smoothstep(0.005, 0.02, outside_m[sel]), b_band)

        s, rn, _ = _sleeve_coords(q, sp)
        # further down the arm nothing belongs to the body any more: a half-and-half vertex would stay
        # behind when the arm moves and stretch the sleeve into a wing
        b = np.where(b > 0.02, np.maximum(b, _smoothstep(0.03, SLEEVE_RAMP_M, s)), b)
        phi = 0.5 * (1.0 - rn) * math.pi  # 0 = top edge, pi = underarm edge
        S = joints[j_idx].astype(np.float64)  # noqa: N806
        u = np.array([sign * math.sin(alpha), -math.cos(alpha), 0.0])
        n_up = np.array([sign * math.cos(alpha), math.sin(alpha), 0.0])
        zf = np.array([0.0, 0.0, 1.0])
        sd = side[sel][:, None]
        # armhole oval through the torso-mapped shoulder point (top) and armpit (bottom)
        ends, _, _ = _torso_map(np.stack([sh, ap]), np.array([1.0, 1.0]), p, profile, y_anchor, max_ease_m)
        T3, B3 = ends[0], ends[1].copy()  # noqa: N806
        # the armhole goes around the arm: one as deep as a loosely laid shirt hangs below a raised
        # arm like a skirt
        arm_r = profile.upper_arm_radius_m or ARM_RADIUS_M
        B3[1] = max(B3[1], S[1] - (arm_r + ARMPIT_EASE_M))
        C = 0.5 * (T3 + B3)  # noqa: N806
        v = 0.5 * float(np.linalg.norm(T3 - B3))
        e = (T3 - B3) / max(2.0 * v, 1e-9)
        b_ah = arm_r + SLEEVE_EASE_M[1]
        oval = C + v * np.cos(phi)[:, None] * e + b_ah * np.sin(phi)[:, None] * sd * zf
        s_off = float((C - S) @ u)
        # A tube around the arm. Its size comes from the arm; the photo only chooses within the ease,
        # using the narrower of the two sleeves (one badly measured sleeve made a trumpet shape).
        frac = np.clip(s / max(sp.length_m, 1e-3), 0.0, 1.0)
        photo_half = np.minimum(_sleeve_half_width(p.sleeve_l, frac), _sleeve_half_width(p.sleeve_r, frac))
        R = np.clip(2.0 * photo_half / math.pi, arm_r + SLEEVE_EASE_M[0], arm_r + SLEEVE_EASE_M[1])  # noqa: N806
        axis_pt = S + (np.maximum(s, 0.0) + s_off)[:, None] * u
        circ = axis_pt + R[:, None] * (np.cos(phi)[:, None] * n_up + np.sin(phi)[:, None] * sd * zf)
        s_b = float(np.clip(0.5 * sp.length_m, 0.04, 0.10))
        t = _smoothstep(0.0, s_b, s)[:, None]
        sleeve_pos = (1.0 - t) * oval + t * circ
        bb = b[:, None]
        pos[sel] = (1.0 - bb) * torso[sel] + bb * sleeve_pos
        beta[sel] = b
        s_arm[sel] = np.maximum(s, 0.0) + s_off

    if profile.shoulder_rise_m > 0:
        _raise_shoulders(pos, beta, s_arm, profile, joints)

    yc = profile.torso_length_m - 0.12
    chest_rows = np.abs(pos[:, 1] - yc) < 0.03
    chest_ease = float(np.median(gap[chest_rows])) if np.any(chest_rows) else float(np.median(gap))
    return WrapResult(pos.astype(np.float32), beta.astype(np.float32), s_arm.astype(np.float32), chest_ease)


def tee_weights(
    xy: np.ndarray, wrap: WrapResult, p: TeeParams, profile: BodyProfile
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic 2-bone weights (runtime indices) from template parameters; rows sum to 1."""
    n = len(xy)
    full = np.zeros((n, NUM_BONES), dtype=np.float64)
    t_h = np.clip((xy[:, 1] - p.hem_y_m) / max(p.top_y_m - p.hem_y_m, 1e-3), 0.0, 1.0)
    ws = _smoothstep(0.15, 0.68, t_h)
    sl = wrap.beta.astype(np.float64)
    left = xy[:, 0] > 0
    # The sleeve is a tube on the arm: beyond the shoulder it turns fully with it, so a raised arm
    # does not leave the sleeve behind.
    sl = sl * _smoothstep(-0.02, SLEEVE_RAMP_M, wrap.sleeve_s.astype(np.float64))
    torso = 1.0 - sl
    full[:, BONE_PELVIS] = torso * (1.0 - ws)
    full[:, BONE_SPINE] = torso * ws
    ua = profile.upper_arm_m
    wf = _smoothstep(0.85 * ua, 1.15 * ua, wrap.sleeve_s.astype(np.float64))
    full[:, BONE_L_UPPER_ARM] = np.where(left, sl * (1.0 - wf), 0.0)
    full[:, BONE_L_FOREARM] = np.where(left, sl * wf, 0.0)
    full[:, BONE_R_UPPER_ARM] = np.where(~left, sl * (1.0 - wf), 0.0)
    full[:, BONE_R_FOREARM] = np.where(~left, sl * wf, 0.0)
    order = np.argsort(-full, axis=1)[:, :2]
    rows = np.arange(n)[:, None]
    w2 = full[rows, order]
    w2 = w2 / np.maximum(w2.sum(axis=1, keepdims=True), 1e-9)
    # single-influence vertices: second slot repeats bone 0 with weight 0 (shader-safe)
    order[:, 1] = np.where(w2[:, 1] <= 1e-6, order[:, 0], order[:, 1])
    return order.astype(np.uint8), w2.astype(np.float32)


def zip_seams(front: np.ndarray, back: np.ndarray, seam: np.ndarray) -> None:
    """Weld front/back seam vertices (same 2D point) to one position, in place.

    Front and back map a seam point to (nearly) the same place by construction; averaging makes the
    seam exactly closed so the garment never shows a crack along the sides, shoulders or sleeves.
    """
    avg = 0.5 * (front[seam] + back[seam])
    front[seam] = avg
    back[seam] = avg
